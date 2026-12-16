"""Per-simulation tool-call latency and correctness metrics.

The metrics in this module are derived from the persisted full-duplex tick
trajectory. Latencies use simulation audio time rather than wall-clock log
timestamps, while interaction rounds use deterministic user-utterance bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean
from typing import Iterable, Optional

from pydantic import BaseModel, Field

from tau2.data_model.message import Tick, ToolCall
from tau2.data_model.simulation import ActionCheck, SimulationRun
from tau2.data_model.tasks import Action, RewardType, Task
from tau2.evaluator.action_equivalence import is_known_write_tool
from tau2.evaluator.evaluator_action import (
    ActionMatchingContext,
    _check_actions,
    _failed_tool_call_indices,
    _full_duplex_completed_user_utterances_by_call_index,
    _successful_tool_call_results,
    parameter_correct_call_indices,
    _navigation_dependency_checks,
    _cross_read_matches,
)
from tau2.evaluator.trace_evidence import collect_tick_evidence, EvaluationEvidenceError
from tau2.evaluator.evaluator_interruption_action import (
    _driving_context_precheck_results,
    _evaluate_interruption_writes,
    _extract_interruption_boundary,
    _extract_timed_agent_calls,
)


class TaskToolCallMetrics(BaseModel):
    """Tool-call metrics for one simulation/task trial."""

    task_id: int | str
    trial: Optional[int] = None
    applicable: bool = False
    status: str = "not_applicable"
    action_success: Optional[bool] = None
    instruction_end_tick: Optional[int] = None
    tick_duration_ms: Optional[int] = None

    first_correct_action_latency_ms: Optional[float] = None
    mean_logical_action_latency_ms: Optional[float] = None
    all_actions_completion_latency_ms: Optional[float] = None

    parameter_correct_rate: Optional[float] = None
    unexecutable_tool_output_count: int = 0

    parameter_eligible_call_count: int = 0
    parameter_correct_call_count: int = 0
    logical_action_count: int = 0
    logical_action_match_count: int = 0
    logical_action_coverage_rate: Optional[float] = None

    necessary_interaction_rounds: Optional[int] = None
    actual_interaction_rounds: Optional[int] = None
    normalized_extra_rounds: Optional[float] = None


class ToolCallMetricsSummary(BaseModel):
    """Aggregated macro/micro tool-call metrics across task trials."""

    task_metrics: list[TaskToolCallMetrics] = Field(default_factory=list)
    applicable_count: int = 0
    latency_sample_count: int = 0
    normalized_extra_rounds_sample_count: int = 0
    action_success_count: int = 0
    unexecutable_tool_output_count: int = 0

    avg_first_correct_action_latency_ms: Optional[float] = None
    avg_mean_logical_action_latency_ms: Optional[float] = None
    avg_all_actions_completion_latency_ms: Optional[float] = None
    avg_parameter_correct_rate: Optional[float] = None
    avg_logical_action_coverage_rate: Optional[float] = None
    avg_normalized_extra_rounds: Optional[float] = None

    micro_parameter_correct_rate: Optional[float] = None
    micro_logical_action_coverage_rate: Optional[float] = None
    action_success_rate: Optional[float] = None


@dataclass(frozen=True)
class _LogicalActionEvaluation:
    """Logical replacement-intent match selected for coverage and timing."""

    checks: list[ActionCheck]
    match_count: int
    success: bool
    uses_equivalent_plan: bool = False


def _assistant_actions(task: Task) -> list[Action]:
    if task.evaluation_criteria is None:
        return []
    return [
        action
        for action in (task.evaluation_criteria.actions or [])
        if action.requestor == "assistant"
    ]


def _tick_duration_ms(ticks: list[Tick]) -> Optional[int]:
    for tick in ticks:
        if tick.tick_duration_seconds is not None:
            return int(round(tick.tick_duration_seconds * 1000))
    return None


def _simulation_succeeded(simulation: SimulationRun) -> bool:
    """Return whether the persisted final task reward represents success."""
    reward_info = simulation.reward_info
    return reward_info is not None and (1 - 1e-6) <= reward_info.reward <= (1 + 1e-6)


def _is_backchannel_start(chunk: object) -> bool:
    """Return whether a chunk starts scripted or ordinary listener feedback."""
    turn_action = getattr(chunk, "turn_taking_action", None)
    if getattr(turn_action, "action", None) == "backchannel":
        return True
    raw_data = getattr(chunk, "raw_data", None)
    if not isinstance(raw_data, dict):
        return False
    event = raw_data.get("scripted_interruption")
    return (
        isinstance(event, dict)
        and event.get("event_type") == "scripted_branch_selected"
        and event.get("event_kind") == "backchannel"
    )


def _user_utterance_start_ticks(ticks: list[Tick]) -> list[int]:
    """Return instruction-bearing user round starts, excluding backchannels."""
    starts: list[int] = []
    utterance_active = False
    ignored_backchannel_active = False
    for tick in ticks:
        chunk = tick.user_chunk
        if chunk is None:
            continue
        if _is_backchannel_start(chunk):
            ignored_backchannel_active = True
        if ignored_backchannel_active:
            if chunk.is_final_chunk:
                ignored_backchannel_active = False
            continue
        if chunk.contains_speech and not utterance_active:
            starts.append(tick.tick_id)
            utterance_active = True
        if chunk.is_final_chunk and utterance_active:
            utterance_active = False
    return starts


def _actual_interaction_rounds(
    ticks: list[Tick],
    call_tick_ids: list[int],
    source_indices: set[int],
    stage_start_tick: int,
) -> Optional[int]:
    """Return the user-led round where all necessary actions first complete."""
    if not source_indices:
        return None
    completion_tick = max(call_tick_ids[index] for index in source_indices)
    if completion_tick < stage_start_tick:
        return None
    round_starts = {stage_start_tick}
    round_starts.update(
        tick_id
        for tick_id in _user_utterance_start_ticks(ticks)
        if stage_start_tick < tick_id <= completion_tick
    )
    return len(round_starts)


def _actual_interaction_rounds_through_tick(
    ticks: list[Tick],
    stage_start_tick: int,
    completion_tick: int,
) -> Optional[int]:
    """Return the user-led round containing a semantic completion tick."""
    if completion_tick < stage_start_tick:
        return None
    round_starts = {stage_start_tick}
    round_starts.update(
        tick_id
        for tick_id in _user_utterance_start_ticks(ticks)
        if stage_start_tick < tick_id <= completion_tick
    )
    return len(round_starts)


def _round_metric_is_eligible(
    simulation: SimulationRun,
    *,
    is_interruption: bool,
) -> bool:
    """Require final success and the matching action component in the basis."""
    reward_info = simulation.reward_info
    if not _simulation_succeeded(simulation) or reward_info is None:
        return False
    required_basis = (
        RewardType.INTERRUPTION_ACTION if is_interruption else RewardType.ACTION
    )
    return required_basis in (reward_info.reward_basis or [])


def _first_user_utterance_end_tick(ticks: list[Tick]) -> Optional[int]:
    """Return the audio boundary after the first complete user utterance."""
    utterance_started = False
    for tick in ticks:
        chunk = tick.user_chunk
        if chunk is None:
            continue
        if chunk.contains_speech:
            utterance_started = True
        if utterance_started and chunk.is_final_chunk:
            # The chunk occupies this tick and reaches the agent at the next
            # tick boundary, matching scripted intent-delivery metadata.
            return tick.tick_id + 1
    return None


def _observed_agent_calls(
    ticks: list[Tick],
) -> tuple[list[ToolCall], list[int], set[int], dict[int, object]]:
    calls: list[ToolCall] = []
    tick_ids: list[int] = []
    results = []
    for tick in ticks:
        calls.extend(tick.agent_tool_calls)
        tick_ids.extend([tick.tick_id] * len(tick.agent_tool_calls))
        results.extend(tick.agent_tool_results)
    return (
        calls,
        tick_ids,
        _failed_tool_call_indices(calls, results),
        _successful_tool_call_results(calls, results),
    )


def _unexecutable_tool_output_count(ticks: list[Tick]) -> int:
    """Count recorded malformed completed outputs without fabricating actions.

    Kept separate from action matching and parameter accuracy: an absent tool
    name has no meaningful golden-action parameter denominator.
    """
    return sum(
        1
        for tick in ticks
        for error in (
            (tick.agent_chunk.raw_data or {}).get("tool_output_errors", [])
            if tick.agent_chunk is not None
            else []
        )
        if error.get("eligible_for_scoring", False)
    )


def _call_matches_payload(tool_call: ToolCall, payload: dict) -> bool:
    payload_id = payload.get("id")
    if payload_id and tool_call.id:
        return payload_id == tool_call.id
    return (
        payload.get("name") == tool_call.name
        and payload.get("arguments") == tool_call.arguments
        and payload.get("requestor", "assistant") == tool_call.requestor
    )


def _payload_calls(check: ActionCheck) -> list[dict]:
    payload = check.matched_tool_call
    if not isinstance(payload, dict):
        return []
    equivalent = payload.get("equivalent_tool_calls")
    if isinstance(equivalent, list):
        return [item for item in equivalent if isinstance(item, dict)]
    if "name" in payload and "arguments" in payload:
        return [payload]
    return []


def _matched_call_indices(
    checks: Iterable[ActionCheck],
    calls: list[ToolCall],
) -> set[int]:
    matched: set[int] = set()
    for check in checks:
        if not check.action_match:
            continue
        for payload in _payload_calls(check):
            reusable_index: Optional[int] = None
            for index, tool_call in enumerate(calls):
                if not _call_matches_payload(tool_call, payload):
                    continue
                if index not in matched:
                    reusable_index = index
                    break
                if reusable_index is None:
                    reusable_index = index
            if reusable_index is not None:
                # Prefer a distinct physical call for repeated id-less calls,
                # but permit one compound call (for example ALL) to satisfy
                # multiple logical golden actions exactly as _check_actions does.
                matched.add(reusable_index)
    return matched


def _logical_action_source_indices(
    checks: list[ActionCheck],
    calls: list[ToolCall],
) -> list[list[int]]:
    sources: list[list[int]] = []
    consumed: set[int] = set()
    for check in checks:
        indices: list[int] = []
        for payload in _payload_calls(check):
            reusable_index: Optional[int] = None
            for index, tool_call in enumerate(calls):
                if not _call_matches_payload(tool_call, payload):
                    continue
                if index not in consumed:
                    reusable_index = index
                    break
                if reusable_index is None:
                    reusable_index = index
            if reusable_index is not None:
                indices.append(reusable_index)
                consumed.add(reusable_index)
        sources.append(sorted(set(indices)))
    return sources


def _replacement_actions(task: Task) -> list[Action]:
    plan = task.scripted_interruption
    if plan is None or plan.intent_after is None:
        return []
    return [
        Action(
            action_id=f"{plan.intent_after.id}::action_{index}",
            requestor=tool_call.requestor,
            name=tool_call.name,
            arguments=tool_call.arguments,
        )
        for index, tool_call in enumerate(plan.intent_after.expected_tool_calls)
        if tool_call.requestor == "assistant" and is_known_write_tool(tool_call.name)
    ]


def _actions_from_tool_calls(
    action_id_prefix: str,
    tool_calls: list[ToolCall],
) -> list[Action]:
    """Convert one configured replacement path into metric actions."""
    return [
        Action(
            action_id=f"{action_id_prefix}::action_{index}",
            requestor=tool_call.requestor,
            name=tool_call.name,
            arguments=tool_call.arguments,
        )
        for index, tool_call in enumerate(tool_calls)
        if tool_call.requestor == "assistant" and is_known_write_tool(tool_call.name)
    ]


def _evaluate_replacement_logical_actions(
    task: Task,
    calls: list[ToolCall],
    failed_indices: set[int],
    selected_action_plan_ids: list[str],
) -> _LogicalActionEvaluation:
    """Match intent B against its canonical or selected equivalent path."""
    logical_actions = _replacement_actions(task)
    canonical_checks = _check_actions(
        calls,
        logical_actions,
        failed_predicted_indices=failed_indices,
    )[: len(logical_actions)]
    canonical_match_count = sum(1 for check in canonical_checks if check.action_match)
    if canonical_checks and canonical_match_count == len(logical_actions):
        return _LogicalActionEvaluation(
            checks=canonical_checks,
            match_count=len(logical_actions),
            success=True,
        )

    plan = task.scripted_interruption
    if plan is not None:
        selected_ids = set(selected_action_plan_ids)
        for action_plan in plan.action_policy.allowed_equivalent_write_plans:
            if action_plan.id not in selected_ids:
                continue
            candidate_actions = _actions_from_tool_calls(
                action_plan.id,
                action_plan.tool_calls,
            )
            candidate_checks = _check_actions(
                calls,
                candidate_actions,
                failed_predicted_indices=failed_indices,
            )[: len(candidate_actions)]
            if candidate_checks and all(
                check.action_match for check in candidate_checks
            ):
                return _LogicalActionEvaluation(
                    checks=candidate_checks,
                    match_count=len(logical_actions),
                    success=bool(logical_actions),
                    uses_equivalent_plan=True,
                )

    return _LogicalActionEvaluation(
        checks=canonical_checks,
        match_count=canonical_match_count,
        success=False,
    )


def _interruption_allowed_tool_names(task: Task) -> set[str]:
    names = {action.name for action in _assistant_actions(task)}
    plan = task.scripted_interruption
    if plan is None:
        return names
    for intent in (plan.intent_before, plan.intent_after):
        if intent is not None:
            names.update(
                call.name
                for call in intent.expected_tool_calls
                if call.requestor == "assistant"
            )
    for action_plan in plan.action_policy.allowed_equivalent_write_plans:
        names.update(
            call.name
            for call in action_plan.tool_calls
            if call.requestor == "assistant"
        )
    return names


def _authorized_replacement_call_indices(
    checks: list[ActionCheck],
) -> list[int]:
    """Extract original call indices authorized specifically for intent B."""
    replacement_check_types = {
        "authorized_replacement_intent_write",
        "authorized_equivalent_replacement_write",
    }
    indices: list[int] = []
    for check in checks:
        if not check.action_match or check.check_type not in replacement_check_types:
            continue
        prefix = "interruption_write_"
        if not check.action.action_id.startswith(prefix):
            continue
        try:
            indices.append(int(check.action.action_id[len(prefix) :]))
        except ValueError:
            continue
    return sorted(set(indices))


def _mean(values: list[float]) -> Optional[float]:
    return fmean(values) if values else None


def _compute_task_tool_call_metrics(
    task: Task,
    simulation: SimulationRun,
    matching_context: Optional[ActionMatchingContext] = None,
) -> TaskToolCallMetrics:
    """Compute the agreed tool-call metrics for one simulation."""
    if matching_context is None and simulation.action_matching_context:
        persisted = simulation.action_matching_context
        matching_context = ActionMatchingContext(
            tool_argument_defaults=dict(persisted.get("tool_argument_defaults", {})),
            golden_tool_results=dict(persisted.get("golden_tool_results", {})),
        )
    configured_actions = _assistant_actions(task)
    reward_basis = (
        task.evaluation_criteria.reward_basis
        if task.evaluation_criteria is not None
        else []
    )
    is_interruption = RewardType.INTERRUPTION_ACTION in reward_basis
    logical_actions = (
        _replacement_actions(task) if is_interruption else configured_actions
    )
    detail = TaskToolCallMetrics(
        task_id=task.id,
        trial=simulation.trial,
        applicable=bool(configured_actions),
        logical_action_count=len(logical_actions),
        logical_action_coverage_rate=(0.0 if logical_actions else None),
        unexecutable_tool_output_count=_unexecutable_tool_output_count(
            simulation.ticks or []
        ),
    )
    if not configured_actions:
        return detail

    ticks = simulation.ticks or []
    if not ticks:
        detail.status = "missing_ticks"
        return detail

    tick_ms = _tick_duration_ms(ticks)
    detail.tick_duration_ms = tick_ms

    calls, call_tick_ids, failed_indices, successful_results = _observed_agent_calls(
        ticks
    )
    evidence = collect_tick_evidence(ticks, agent_only=True)
    replacement_state_equivalence_used = False

    if is_interruption:
        boundary = _extract_interruption_boundary(ticks)
        if boundary is None:
            detail.status = "missing_interruption_boundary"
            return detail
        instruction_end_tick = boundary.completed_at_tick
        utterance_starts = _user_utterance_start_ticks(ticks)
        round_stage_start_tick = utterance_starts[0] if utterance_starts else None

        timed_calls = _extract_timed_agent_calls(ticks)
        semantic_checks, semantic_info = _evaluate_interruption_writes(
            task,
            ticks,
            timed_calls,
            boundary,
            tool_types=None,
        )
        semantic_checks = [
            *_driving_context_precheck_results(task, timed_calls),
            *semantic_checks,
        ]

        replacement_indices = _authorized_replacement_call_indices(semantic_checks)
        replacement_calls = [calls[index] for index in replacement_indices]
        replacement_failed = {
            local_index
            for local_index, global_index in enumerate(replacement_indices)
            if global_index in failed_indices
        }
        logical_evaluation = _evaluate_replacement_logical_actions(
            task,
            replacement_calls,
            replacement_failed,
            semantic_info.get("selected_action_plan_ids", []),
        )
        replacement_state_equivalence_used = bool(
            semantic_info.get("replacement_state_equivalence_used")
        )
        if (
            replacement_state_equivalence_used
            and semantic_info.get("completed_replacement_plan_id") is not None
        ):
            logical_evaluation = _LogicalActionEvaluation(
                checks=logical_evaluation.checks,
                match_count=len(logical_actions),
                success=True,
                uses_equivalent_plan=(
                    semantic_info.get("completed_replacement_plan_id")
                    != "intent_after_canonical"
                ),
            )
        logical_checks = logical_evaluation.checks
        logical_call_tick_ids = [call_tick_ids[index] for index in replacement_indices]
    else:
        instruction_end_tick = _first_user_utterance_end_tick(ticks)
        utterance_starts = _user_utterance_start_ticks(ticks)
        round_stage_start_tick = utterance_starts[0] if utterance_starts else None
        semantic_checks = _check_actions(
            calls,
            configured_actions,
            failed_predicted_indices=failed_indices,
            predicted_tool_results=successful_results,
            matching_context=matching_context,
            call_evidence=evidence,
            completed_user_utterances_by_call_index=(
                _full_duplex_completed_user_utterances_by_call_index(ticks)
            ),
        )
        coverage_checks = _check_actions(
            calls,
            configured_actions,
            failed_predicted_indices=failed_indices,
            predicted_tool_results=successful_results,
            matching_context=matching_context,
            call_evidence=evidence,
        )
        semantic_checks = _navigation_dependency_checks(
            ticks, configured_actions, calls, semantic_checks
        )
        # Coverage measures whether the required tool effects were observed.
        # Explicit utterance-count/selection barriers remain part of the
        # ACTION result; confirmation/cancellation text is not evaluated.
        # These barriers must not erase an otherwise observed
        # tool call when the persisted trajectory lacks a user-turn boundary.
        logical_checks = coverage_checks[: len(logical_actions)]
        logical_evaluation = _LogicalActionEvaluation(
            checks=logical_checks,
            match_count=sum(1 for check in logical_checks if check.action_match),
            success=bool(logical_checks)
            and all(check.action_match for check in logical_checks),
        )
        replacement_calls = calls
        logical_call_tick_ids = call_tick_ids

    detail.instruction_end_tick = instruction_end_tick
    detail.logical_action_match_count = logical_evaluation.match_count
    detail.logical_action_coverage_rate = (
        detail.logical_action_match_count / detail.logical_action_count
        if detail.logical_action_count
        else None
    )
    if instruction_end_tick is None or round_stage_start_tick is None:
        detail.status = "missing_instruction_boundary"
        return detail

    allowed_names = (
        _interruption_allowed_tool_names(task)
        if is_interruption
        else {action.name for action in configured_actions}
    )
    correct_tool_indices = {
        index
        for index, tool_call in enumerate(calls)
        if tool_call.name in allowed_names
    }
    # An accepted information-equivalent READ has a valid tool-name contract
    # too; do not charge it as an absent/wrong tool in parameter metrics.
    equivalent_read_indices = {
        index
        for index, observed in enumerate(evidence)
        if any(
            _cross_read_matches(action, configured_actions, observed)
            for action in configured_actions
        )
    }
    correct_tool_indices |= equivalent_read_indices
    parameter_actions = list(configured_actions)
    if is_interruption:
        plan = task.scripted_interruption
        alternatives = list(plan.intent_before.expected_tool_calls) + list(
            plan.intent_after.expected_tool_calls
        )
        for alternative in plan.action_policy.allowed_equivalent_write_plans:
            alternatives.extend(alternative.tool_calls)
        parameter_actions.extend(
            Action(
                action_id=f"parameter_{i}",
                name=c.name,
                arguments=c.arguments,
                requestor=c.requestor,
            )
            for i, c in enumerate(alternatives)
        )
    parameter_correct_indices = parameter_correct_call_indices(
        calls, parameter_actions, successful_results, matching_context
    )
    parameter_correct_indices |= equivalent_read_indices
    parameter_correct_indices &= correct_tool_indices
    detail.parameter_eligible_call_count = len(correct_tool_indices)
    detail.parameter_correct_call_count = len(parameter_correct_indices)
    detail.parameter_correct_rate = (
        len(parameter_correct_indices) / len(correct_tool_indices)
        if correct_tool_indices
        else (None if replacement_state_equivalence_used else 0.0)
    )

    semantic_success = all(check.action_match for check in semantic_checks)
    if not is_interruption:
        semantic_success = bool(semantic_checks) and semantic_success
    logical_success = logical_evaluation.success
    detail.action_success = semantic_success and logical_success
    detail.status = "success" if detail.action_success else "action_failed"

    logical_sources: list[list[int]] = []
    if logical_success:
        if replacement_state_equivalence_used:
            source_indices = set(range(len(replacement_calls)))
            completion_tick = (
                max(logical_call_tick_ids)
                if logical_call_tick_ids
                else instruction_end_tick
            )
            actual_rounds = _actual_interaction_rounds_through_tick(
                ticks,
                round_stage_start_tick,
                completion_tick,
            )
            sources_complete = True
        else:
            logical_sources = _logical_action_source_indices(
                logical_checks,
                replacement_calls,
            )
            source_indices = {index for indices in logical_sources for index in indices}
            actual_rounds = _actual_interaction_rounds(
                ticks,
                logical_call_tick_ids,
                source_indices,
                round_stage_start_tick,
            )
            sources_complete = bool(logical_sources) and all(
                indices for indices in logical_sources
            )
        necessary_rounds = (
            task.evaluation_criteria.necessary_interaction_rounds
            if task.evaluation_criteria is not None
            else None
        )
        if (
            detail.action_success
            and _round_metric_is_eligible(
                simulation,
                is_interruption=is_interruption,
            )
            and sources_complete
            and necessary_rounds is not None
            and necessary_rounds > 0
            and actual_rounds is not None
            and actual_rounds >= necessary_rounds
        ):
            detail.necessary_interaction_rounds = necessary_rounds
            detail.actual_interaction_rounds = actual_rounds
            detail.normalized_extra_rounds = (
                actual_rounds - necessary_rounds
            ) / necessary_rounds

    if not detail.action_success:
        return detail

    if tick_ms is None:
        detail.status = "missing_tick_duration"
        return detail

    if replacement_state_equivalence_used:
        # State-equivalent targets contribute to semantic coverage, but they
        # are not physical tool calls and therefore must not be injected as
        # artificial 0 ms action-latency samples.
        physical_latencies = [
            float(max(0, tick_id + 1 - instruction_end_tick) * tick_ms)
            for tick_id in logical_call_tick_ids
        ]
        if not physical_latencies:
            return detail
        detail.first_correct_action_latency_ms = min(physical_latencies)
        detail.mean_logical_action_latency_ms = fmean(physical_latencies)
        detail.all_actions_completion_latency_ms = max(physical_latencies)
        return detail

    if logical_evaluation.uses_equivalent_plan:
        equivalent_sources = sorted(
            {index for indices in logical_sources for index in indices}
        )
        # The declared plan is one indivisible alternative realization of the
        # canonical intent-B actions.  Every canonical action is considered
        # complete only when that whole plan has completed; the first-action
        # metric still uses the plan's first matched physical call below.
        logical_sources = [
            equivalent_sources for _ in range(detail.logical_action_count)
        ]
    if not logical_sources or any(not indices for indices in logical_sources):
        detail.status = "missing_action_timing"
        detail.action_success = False
        return detail

    logical_latencies: list[float] = []
    all_source_indices: set[int] = set()
    for source_indices in logical_sources:
        all_source_indices.update(source_indices)
        completion_tick = (
            max(logical_call_tick_ids[index] for index in source_indices) + 1
        )
        logical_latencies.append(
            float(max(0, completion_tick - instruction_end_tick) * tick_ms)
        )

    first_completion_tick = (
        min(logical_call_tick_ids[index] for index in all_source_indices) + 1
    )
    detail.first_correct_action_latency_ms = float(
        max(0, first_completion_tick - instruction_end_tick) * tick_ms
    )
    detail.mean_logical_action_latency_ms = fmean(logical_latencies)
    detail.all_actions_completion_latency_ms = max(logical_latencies)
    return detail


def compute_task_tool_call_metrics(task, simulation, matching_context=None):
    """Incomplete execution evidence is not an agent failure or latency sample."""
    try:
        return _compute_task_tool_call_metrics(task, simulation, matching_context)
    except EvaluationEvidenceError as exc:
        return TaskToolCallMetrics(
            task_id=task.id,
            trial=simulation.trial,
            status=f"needs_reevaluation: {exc}",
            applicable=False,
            unexecutable_tool_output_count=_unexecutable_tool_output_count(
                simulation.ticks or []
            ),
        )


def summarize_tool_call_metrics(
    tasks: list[Task],
    simulations: list[SimulationRun],
    matching_contexts: Optional[dict[str, ActionMatchingContext]] = None,
) -> ToolCallMetricsSummary:
    """Compute per-task details and macro/micro aggregates for a run."""
    tasks_by_id = {task.id: task for task in tasks}
    details = [
        compute_task_tool_call_metrics(
            tasks_by_id[simulation.task_id],
            simulation,
            (matching_contexts or {}).get(simulation.task_id),
        )
        for simulation in simulations
        if simulation.task_id in tasks_by_id
    ]
    applicable = [detail for detail in details if detail.applicable]
    action_success_count = sum(
        1 for detail in applicable if detail.action_success is True
    )
    latency_samples = [
        detail
        for detail in applicable
        if detail.action_success
        and detail.first_correct_action_latency_ms is not None
        and detail.mean_logical_action_latency_ms is not None
        and detail.all_actions_completion_latency_ms is not None
    ]
    normalized_extra_rounds_samples = [
        detail for detail in applicable if detail.normalized_extra_rounds is not None
    ]
    parameter_eligible_call_count = sum(
        detail.parameter_eligible_call_count for detail in applicable
    )
    parameter_correct_call_count = sum(
        detail.parameter_correct_call_count for detail in applicable
    )
    logical_action_count = sum(detail.logical_action_count for detail in applicable)
    logical_action_match_count = sum(
        detail.logical_action_match_count for detail in applicable
    )

    return ToolCallMetricsSummary(
        task_metrics=details,
        applicable_count=len(applicable),
        latency_sample_count=len(latency_samples),
        normalized_extra_rounds_sample_count=len(normalized_extra_rounds_samples),
        action_success_count=action_success_count,
        unexecutable_tool_output_count=sum(
            detail.unexecutable_tool_output_count for detail in details
        ),
        avg_first_correct_action_latency_ms=_mean(
            [detail.first_correct_action_latency_ms for detail in latency_samples]
        ),
        avg_mean_logical_action_latency_ms=_mean(
            [detail.mean_logical_action_latency_ms for detail in latency_samples]
        ),
        avg_all_actions_completion_latency_ms=_mean(
            [detail.all_actions_completion_latency_ms for detail in latency_samples]
        ),
        avg_parameter_correct_rate=_mean(
            [
                detail.parameter_correct_rate
                for detail in applicable
                if detail.parameter_correct_rate is not None
            ]
        ),
        avg_logical_action_coverage_rate=_mean(
            [
                detail.logical_action_coverage_rate
                for detail in applicable
                if detail.logical_action_coverage_rate is not None
            ]
        ),
        avg_normalized_extra_rounds=_mean(
            [
                detail.normalized_extra_rounds
                for detail in normalized_extra_rounds_samples
            ]
        ),
        micro_parameter_correct_rate=(
            parameter_correct_call_count / parameter_eligible_call_count
            if parameter_eligible_call_count
            else None
        ),
        micro_logical_action_coverage_rate=(
            logical_action_match_count / logical_action_count
            if logical_action_count
            else None
        ),
        action_success_rate=(
            action_success_count / len(applicable) if applicable else None
        ),
    )
