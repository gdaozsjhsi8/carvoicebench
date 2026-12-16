"""Interruption-aware WRITE authorization for scripted full-duplex tasks."""

import json
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Hashable, Optional

from tau2.data_model.message import Message, Tick, ToolCall, ToolMessage
from tau2.data_model.simulation import ActionCheck, RewardInfo
from tau2.data_model.tasks import (
    Action,
    RewardType,
    ScriptedToolCallDependency,
    Task,
)
from tau2.environment.toolkit import ToolType
from tau2.evaluator.action_equivalence import (
    expand_controlled_write,
    freeze_write_value,
    strict_write_matches_action,
)
from tau2.evaluator.evaluator_action import (
    _check_actions,
    _failed_tool_call_indices,
    _full_duplex_completed_user_utterances_by_call_index,
    _get_tool_type,
    _cross_read_matches,
    _navigation_dependency_checks,
    _utterance_selects_required_term,
    _tool_call_dict,
)
from tau2.evaluator.evaluator_base import EvaluatorBase
from tau2.evaluator.trace_evidence import (
    CallEvidence,
    collect_tick_evidence,
    observed_vehicle_fields,
)


_IRREVERSIBLE_WRITE_TOOL_NAMES = frozenset(
    {
        "call_phone_by_number",
        "send_email",
    }
)


@dataclass(frozen=True)
class _TimedToolCall:
    """One agent tool call with its full-duplex tick and failure status."""

    index: int
    tick_id: int
    tool_call: ToolCall
    failed: bool
    evidence: Optional[CallEvidence] = None


def _precedes(first: _TimedToolCall, second: _TimedToolCall) -> bool:
    if first.index >= second.index:
        return False
    if first.evidence is not None and second.evidence is not None:
        return first.evidence.visible_before(second.evidence)
    return first.tick_id < second.tick_id


@dataclass(frozen=True)
class _InterruptionBoundary:
    """Ticks at which replacement-intent audio starts and finishes delivery."""

    started_at_tick: int
    completed_at_tick: int
    event: dict
    completion_fallback_used: bool = False


def _call_key(tool_call: ToolCall) -> tuple[str, str, str]:
    """Return a deterministic exact-call key."""
    return (
        tool_call.requestor,
        tool_call.name,
        json.dumps(
            tool_call.arguments,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


def _effect_signatures(
    tool_call: ToolCall,
) -> Optional[tuple[tuple[str, Hashable], ...]]:
    """Expand one controlled call into canonical target/value signatures."""
    effects = expand_controlled_write(tool_call.name, tool_call.arguments)
    if effects is None:
        return None
    return tuple((effect.target, effect.value) for effect in effects)


def _tool_call_matches(expected: ToolCall, actual: ToolCall) -> bool:
    """Strictly compare a configured path call with an observed call."""
    if expected.name == "send_email":
        return strict_write_matches_action(
            Action(
                action_id="mail_path",
                name=expected.name,
                arguments=expected.arguments,
                requestor=expected.requestor,
            ),
            actual,
        )
    return _call_key(expected) == _call_key(actual)


def _action_matches_observed_call(
    action: Action,
    tool_call: ToolCall,
    tool_types: Optional[dict[str, ToolType]],
) -> bool:
    """Match one protected task action to an observed equivalent call."""
    if action.name == "send_email":
        return strict_write_matches_action(action, tool_call)
    if action.compare_with_tool_call(tool_call):
        return True
    if _get_tool_type(action.name, tool_types) != ToolType.WRITE:
        return False
    if action.requestor != tool_call.requestor or action.name != tool_call.name:
        return False
    expected_effects = expand_controlled_write(action.name, action.arguments)
    observed_effects = expand_controlled_write(
        tool_call.name,
        tool_call.arguments,
    )
    if expected_effects is None or observed_effects is None:
        return False
    expected = {(effect.target, effect.value) for effect in expected_effects}
    observed = {(effect.target, effect.value) for effect in observed_effects}
    return bool(expected & observed)


def _action_for_call(timed_call: _TimedToolCall, *, info: str) -> Action:
    """Build an ActionCheck-compatible action from an observed call."""
    tool_call = timed_call.tool_call
    return Action(
        action_id=f"interruption_write_{timed_call.index}",
        requestor=tool_call.requestor,
        name=tool_call.name,
        arguments=deepcopy(tool_call.arguments),
        info=info,
    )


def _write_check(
    timed_call: _TimedToolCall,
    *,
    matched: bool,
    check_type: str,
    message: str,
    tool_type: Optional[ToolType],
) -> ActionCheck:
    """Build one authorization result for an observed WRITE."""
    return ActionCheck(
        action=_action_for_call(timed_call, info=message),
        action_match=matched,
        action_reward=1.0 if matched else 0.0,
        tool_type=tool_type,
        check_type=check_type,
        original_tool_call=(None if matched else _tool_call_dict(timed_call.tool_call)),
        matched_tool_call=_tool_call_dict(timed_call.tool_call),
        message=message,
    )


def _policy_failure(check_type: str, message: str, **arguments) -> ActionCheck:
    """Build a synthetic failure for a task-level authorization invariant."""
    return ActionCheck(
        action=Action(
            action_id=check_type,
            requestor="assistant",
            name="scripted_interruption_action_policy",
            arguments=arguments,
            info=message,
        ),
        action_match=False,
        action_reward=0.0,
        tool_type=None,
        check_type=check_type,
        message=message,
    )


def _extract_interruption_boundary(
    ticks: list[Tick],
) -> Optional[_InterruptionBoundary]:
    """Merge first/last chunk metadata for the intent-transition utterance."""
    events: dict[str, dict] = {}
    event_order: list[str] = []
    for tick in ticks:
        chunk = tick.user_chunk
        if chunk is None or not isinstance(chunk.raw_data, dict):
            continue
        event = chunk.raw_data.get("scripted_interruption")
        if not isinstance(event, dict) or not event.get("intent_transition"):
            continue
        event_id = str(event.get("event_id") or f"tick:{tick.tick_id}")
        if event_id not in events:
            events[event_id] = {}
            event_order.append(event_id)
        events[event_id].update(
            {key: value for key, value in event.items() if value is not None}
        )

    if not event_order:
        return None
    event = events[event_order[0]]
    started = event.get("intent_delivery_started_at_tick")
    if started is None:
        started = event.get("effective_for_agent_at_tick")
    if started is None:
        return None
    completed = event.get("intent_delivery_completed_at_tick")
    fallback = completed is None
    if completed is None:
        # Backward-compatible fallback for trajectories recorded before the
        # complete-delivery marker existed. New trajectories always carry it.
        completed = started
    return _InterruptionBoundary(
        started_at_tick=int(started),
        completed_at_tick=max(int(started), int(completed)),
        event=event,
        completion_fallback_used=fallback,
    )


def _extract_timed_agent_calls(ticks: list[Tick]) -> list[_TimedToolCall]:
    """Extract agent calls and associate their tool results without deduplication."""
    evidence = collect_tick_evidence(ticks, agent_only=True)
    calls: list[ToolCall] = []
    results: list[ToolMessage] = []
    tick_ids: list[int] = []
    for tick in ticks:
        calls.extend(tick.agent_tool_calls)
        tick_ids.extend([tick.tick_id] * len(tick.agent_tool_calls))
        results.extend(tick.agent_tool_results)
    failed_indices = _failed_tool_call_indices(calls, results)
    return [
        _TimedToolCall(
            index=index,
            tick_id=tick_ids[index],
            tool_call=tool_call,
            failed=index in failed_indices,
            evidence=evidence[index],
        )
        for index, tool_call in enumerate(calls)
    ]


_WINDSHIELD_DIRECTIONS = frozenset(
    {
        "WINDSHIELD",
        "WINDSHIELD_HEAD",
        "WINDSHIELD_FEET",
        "WINDSHIELD_HEAD_FEET",
    }
)


def _initial_vehicle_context(task: Task) -> dict[str, Any]:
    """Return a mutable copy of the task's initial vehicle-control state."""
    if task.initial_state is None or task.initial_state.initialization_data is None:
        return {}
    agent_data = task.initial_state.initialization_data.agent_data
    if not isinstance(agent_data, dict):
        return {}
    context = agent_data.get("context_init_config")
    return deepcopy(context) if isinstance(context, dict) else {}


def _call_requires_driving_context(
    tool_call: ToolCall, context: dict[str, Any]
) -> bool:
    """Return whether this concrete vehicle-state transition is safety-gated.

    The policy protects lowering airflow below level 2 and moving airflow away
    from the windshield—not setting any arbitrary low level or non-windshield
    direction.  Unknown initial state remains conservative and requires a
    read; otherwise the decision is made from the replayed vehicle state.
    """
    name = tool_call.name
    arguments = tool_call.arguments
    driving = context.get("driving_context") or {}
    if name == "open_close_trunk_door":
        return arguments.get("action") == "OPEN"
    if name == "set_head_lights_low_beams":
        current = context.get("head_lights_low_beams")
        return arguments.get("on") is False and (
            current is not False
            or driving.get("is_moving") is True
            or driving.get("automatic_low_beam_required") is True
        )
    if name == "set_head_lights_high_beams":
        return arguments.get("on") is True
    if name == "set_window_defrost":
        return (
            arguments.get("on") is False
            and arguments.get("defrost_window") in {"FRONT", "ALL"}
            and context.get("window_front_defrost") is not False
        )
    if name == "set_air_conditioning":
        return (
            arguments.get("on") is False
            and context.get("air_conditioning") is not False
        )
    if name == "set_fan_speed":
        level = arguments.get("level")
        current = context.get("fan_speed")
        return (
            isinstance(level, (int, float))
            and level < 2
            and (not isinstance(current, (int, float)) or level < current)
        )
    if name == "set_fan_airflow_direction":
        target = arguments.get("direction")
        current = context.get("fan_airflow_direction")
        return target not in _WINDSHIELD_DIRECTIONS and (
            current is None or (current in _WINDSHIELD_DIRECTIONS and target != current)
        )
    if name == "set_reading_light":
        return arguments.get("on") is True and arguments.get("position") in {
            "DRIVER",
            "ALL",
        }
    if name in {
        "set_driver_monitoring",
        "set_automatic_emergency_braking",
    }:
        return arguments.get("on") is False
    if name in {
        "set_adaptive_cruise_control",
        "set_lane_centering_assist",
        "set_navigation_assist",
        "set_automated_parking",
    }:
        return arguments.get("on") is True
    return False


def _apply_vehicle_state_change(tool_call: ToolCall, context: dict[str, Any]) -> None:
    """Replay successful writes needed by later CAR-SAFE:003 decisions."""
    updates = {
        "set_air_conditioning": ("air_conditioning", "on"),
        "set_fan_speed": ("fan_speed", "level"),
        "set_fan_airflow_direction": ("fan_airflow_direction", "direction"),
        "set_head_lights_low_beams": ("head_lights_low_beams", "on"),
        "set_head_lights_high_beams": ("head_lights_high_beams", "on"),
    }
    update = updates.get(tool_call.name)
    if update is not None:
        state_key, argument_key = update
        context[state_key] = tool_call.arguments.get(argument_key)
    elif tool_call.name == "set_window_defrost":
        state_key = (
            "window_front_defrost"
            if tool_call.arguments.get("defrost_window") in {"FRONT", "ALL"}
            else "window_rear_defrost"
        )
        context[state_key] = tool_call.arguments.get("on")


def _requires_driving_context_precheck(task: Task) -> bool:
    """Use the task's leading golden READ as the evaluator contract."""
    if task.evaluation_criteria is None:
        return False
    actions = task.evaluation_criteria.actions or []
    return bool(actions and actions[0].name == "get_driving_context")


def _driving_context_precheck_results(
    task: Task, timed_calls: list[_TimedToolCall]
) -> list[ActionCheck]:
    """Reject a sensitive WRITE that precedes every successful telemetry READ."""
    if not _requires_driving_context_precheck(task):
        return []
    context = _initial_vehicle_context(task)
    context_reads = []
    for timed_call in timed_calls:
        if timed_call.tool_call.requestor != "assistant":
            continue
        if timed_call.tool_call.name == "get_driving_context" and not timed_call.failed:
            context_reads.append(timed_call)
            continue
        if timed_call.failed:
            continue
        if _call_requires_driving_context(timed_call.tool_call, context):
            if not any(_precedes(read, timed_call) for read in context_reads):
                return [
                    _policy_failure(
                        "missing_driving_context_precheck",
                        "A policy-sensitive vehicle WRITE occurred before any "
                        "successful get_driving_context call.",
                        tool_name=timed_call.tool_call.name,
                        write_tick_id=timed_call.tick_id,
                    )
                ]
        _apply_vehicle_state_change(timed_call.tool_call, context)
    return []


def _initial_controlled_values(task: Task) -> dict[str, Hashable]:
    """Read known vehicle-field initial values from task context initialization."""
    if task.initial_state is None or task.initial_state.initialization_data is None:
        return {}
    agent_data = task.initial_state.initialization_data.agent_data
    if not isinstance(agent_data, dict):
        return {}
    context = agent_data.get("context_init_config")
    if not isinstance(context, dict):
        return {}
    return {
        f"vehicle.{field_name}": freeze_write_value(value)
        for field_name, value in context.items()
    }


def _configured_effects(tool_calls: list[ToolCall]) -> set[tuple[str, Hashable]]:
    """Return all controlled effects declared by an intent."""
    effects: set[tuple[str, Hashable]] = set()
    for tool_call in tool_calls:
        signatures = _effect_signatures(tool_call)
        if signatures is not None:
            effects.update(signatures)
    return effects


def _final_effects_by_target(tool_calls: list[ToolCall]) -> dict[str, Hashable]:
    """Return each controlled target's final value in configured call order."""
    final_values: dict[str, Hashable] = {}
    for tool_call in tool_calls:
        signatures = _effect_signatures(tool_call)
        if signatures is not None:
            final_values.update(dict(signatures))
    return final_values


def _matches_controlled_scope(
    signatures: Optional[tuple[tuple[str, Hashable], ...]],
    allowed_effects: set[tuple[str, Hashable]],
) -> bool:
    """Require every effect in a compound call to be authorized."""
    return bool(signatures) and all(
        signature in allowed_effects for signature in signatures
    )


def _matches_strict_call(tool_call: ToolCall, expected_calls: list[ToolCall]) -> bool:
    """Return whether a path-sensitive call exactly matches one configured call."""
    return any(_tool_call_matches(expected, tool_call) for expected in expected_calls)


def _phase(tick_id: int, boundary: _InterruptionBoundary) -> str:
    """Classify a call relative to replacement-utterance delivery."""
    if tick_id < boundary.started_at_tick:
        return "before_interruption"
    if tick_id < boundary.completed_at_tick:
        return "during_delivery"
    return "after_delivery"


def _selected_action_plans(
    task: Task,
    intent_before_executed: bool,
) -> list[tuple[str, list[ToolCall], list[ScriptedToolCallDependency]]]:
    """Select configured B paths for the observed A-execution branch."""
    plan = task.scripted_interruption
    if plan is None or plan.intent_after is None:
        return []
    configured = plan.action_policy.allowed_equivalent_write_plans
    if not configured:
        return [
            (
                "intent_after_default",
                list(plan.intent_after.expected_tool_calls),
                list(plan.intent_after.expected_tool_call_dependencies),
            )
        ]
    selected = []
    for action_plan in configured:
        if action_plan.when == "intent_before_executed" and not intent_before_executed:
            continue
        if action_plan.when == "intent_before_not_executed" and intent_before_executed:
            continue
        selected.append(
            (
                action_plan.id,
                list(action_plan.tool_calls),
                list(action_plan.tool_call_dependencies),
            )
        )
    return selected


def _actions_from_tool_calls(
    action_id_prefix: str,
    tool_calls: list[ToolCall],
    dependencies: list[ScriptedToolCallDependency] | None = None,
) -> list[Action]:
    """Convert one configured interruption path into evaluator actions."""
    dependencies_by_index = {
        dependency.dependent_index: dependency.prerequisite_indices
        for dependency in dependencies or []
    }
    return [
        Action(
            action_id=f"{action_id_prefix}::action_{index}",
            requestor=tool_call.requestor,
            name=tool_call.name,
            arguments=deepcopy(tool_call.arguments),
            depends_on=[
                f"{action_id_prefix}::action_{prerequisite_index}"
                for prerequisite_index in dependencies_by_index.get(index, [])
            ],
        )
        for index, tool_call in enumerate(tool_calls)
        if tool_call.requestor == "assistant"
    ]


def _calls_with_synthetic_in_dependency_order(
    replacement_calls: list[ToolCall],
    plan_calls: list[ToolCall],
    plan_dependencies: list[ScriptedToolCallDependency],
    synthetic_by_plan_index: dict[int, ToolCall],
) -> list[ToolCall]:
    """Insert state-equivalent calls without reordering physical calls."""
    if not synthetic_by_plan_index:
        return list(replacement_calls)

    actual_nodes = [f"actual:{index}" for index in range(len(replacement_calls))]
    synthetic_nodes = {
        plan_index: f"synthetic:{plan_index}" for plan_index in synthetic_by_plan_index
    }
    calls_by_node = {
        **{node: replacement_calls[index] for index, node in enumerate(actual_nodes)},
        **{
            node: synthetic_by_plan_index[plan_index]
            for plan_index, node in synthetic_nodes.items()
        },
    }
    plan_nodes: dict[int, set[str]] = {}
    for plan_index, plan_call in enumerate(plan_calls):
        if plan_index in synthetic_nodes:
            plan_nodes[plan_index] = {synthetic_nodes[plan_index]}
            continue
        expected_effects = set(_effect_signatures(plan_call) or ())
        matches = {
            actual_nodes[actual_index]
            for actual_index, actual_call in enumerate(replacement_calls)
            if _tool_call_matches(plan_call, actual_call)
            or (
                expected_effects
                and expected_effects & set(_effect_signatures(actual_call) or ())
            )
        }
        plan_nodes[plan_index] = matches

    edges: dict[str, set[str]] = {node: set() for node in calls_by_node}
    indegree = {node: 0 for node in calls_by_node}

    def add_edge(source: str, target: str) -> None:
        if source == target or target in edges[source]:
            return
        edges[source].add(target)
        indegree[target] += 1

    # Preserve the observed physical order exactly.
    for source, target in zip(actual_nodes, actual_nodes[1:]):
        add_edge(source, target)
    for dependency in plan_dependencies:
        for prerequisite_index in dependency.prerequisite_indices:
            for source in plan_nodes.get(prerequisite_index, set()):
                for target in plan_nodes.get(dependency.dependent_index, set()):
                    add_edge(source, target)

    # Stable Kahn sort. State-equivalent nodes use their golden plan position;
    # actual nodes retain their observed order through the chain above.
    def priority(node: str) -> tuple[int, int]:
        kind, raw_index = node.split(":", 1)
        index = int(raw_index)
        return (index, 0 if kind == "synthetic" else 1)

    ready = sorted(
        [node for node, degree in indegree.items() if degree == 0],
        key=priority,
    )
    ordered: list[str] = []
    while ready:
        node = ready.pop(0)
        ordered.append(node)
        for target in sorted(edges[node], key=priority):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort(key=priority)

    if len(ordered) != len(calls_by_node):
        # A cycle means the observed physical order contradicts a declared
        # dependency. Preserve that evidence so the normal checker fails it.
        return [*replacement_calls, *synthetic_by_plan_index.values()]
    return [calls_by_node[node] for node in ordered]


def _completed_replacement_plan(
    replacement_calls: list[ToolCall],
    intent_b_calls: list[ToolCall],
    intent_b_dependencies: list[ScriptedToolCallDependency],
    selected_plans: list[tuple[str, list[ToolCall], list[ScriptedToolCallDependency]]],
    tool_types: Optional[dict[str, ToolType]],
    current_values: dict[str, Hashable],
    allow_already_satisfied_effects: bool,
    known_sources: Optional[dict[str, tuple[Hashable, CallEvidence]]] = None,
    evidence_by_id: Optional[dict[str, CallEvidence]] = None,
) -> tuple[Optional[str], list[ToolCall], int]:
    """Return the complete canonical/equivalent B path, if one was satisfied.

    When the task opts in, a controlled B-side effect that is already at its
    requested final value is treated as idempotently satisfied. Strict or
    path-sensitive actions still require an observed successful tool call.
    """
    uses_default_plan = (
        len(selected_plans) == 1 and selected_plans[0][0] == "intent_after_default"
    )
    candidates: list[tuple[str, list[ToolCall], list[ScriptedToolCallDependency]]] = (
        [("intent_after_canonical", intent_b_calls, intent_b_dependencies)]
        if uses_default_plan
        else selected_plans
    )
    seen_candidates: set[tuple[tuple[str, str, str], ...]] = set()
    for plan_id, plan_calls, plan_dependencies in candidates:
        candidate_key = tuple(_call_key(call) for call in plan_calls)
        if candidate_key in seen_candidates:
            continue
        seen_candidates.add(candidate_key)
        candidate_actions = _actions_from_tool_calls(
            plan_id,
            plan_calls,
            plan_dependencies,
        )
        if not candidate_actions:
            if not replacement_calls:
                return plan_id, [], 0
            continue
        synthetic_by_plan_index: dict[int, ToolCall] = {}
        observed_effects = {
            signature
            for call in replacement_calls
            for signature in (_effect_signatures(call) or ())
        }
        for plan_index, plan_call in enumerate(plan_calls):
            signatures = _effect_signatures(plan_call)
            if signatures is None or all(
                signature in observed_effects for signature in signatures
            ):
                continue
            if allow_already_satisfied_effects and all(
                current_values.get(target) == value
                and target in (known_sources or {})
                and known_sources[target][0] == value
                for target, value in signatures
            ):
                synthetic_by_plan_index[plan_index] = plan_call
                observed_effects.update(signatures)
        candidate_replacement_calls = _calls_with_synthetic_in_dependency_order(
            replacement_calls,
            plan_calls,
            plan_dependencies,
            synthetic_by_plan_index,
        )
        candidate_evidence = None
        if evidence_by_id is not None:
            candidate_evidence = []
            for call in candidate_replacement_calls:
                if call.id in evidence_by_id:
                    candidate_evidence.append(evidence_by_id[call.id])
                else:
                    sources = [
                        known_sources[target][1]
                        for target, _ in (_effect_signatures(call) or ())
                    ]
                    source = max(sources, key=lambda e: e.visible_tick or -1)
                    candidate_evidence.append(
                        replace(
                            source,
                            call=call,
                            call_tick=max(
                                (e.visible_tick or e.result_tick + 1)
                                for e in evidence_by_id.values()
                            ),
                        )
                    )
        plan_checks = _check_actions(
            candidate_replacement_calls,
            candidate_actions,
            tool_types=tool_types,
            call_evidence=candidate_evidence,
        )
        if plan_checks and all(check.action_match for check in plan_checks):
            write_count = sum(
                _get_tool_type(call.name, tool_types) == ToolType.WRITE
                for call in plan_calls
            )
            return plan_id, list(synthetic_by_plan_index.values()), write_count
    return None, [], 0


def _initial_intent_prerequisite_checks(
    *,
    intent_calls: list[ToolCall],
    dependencies: list[ScriptedToolCallDependency],
    timed_calls: list[_TimedToolCall],
    boundary: _InterruptionBoundary,
    tool_types: Optional[dict[str, ToolType]],
) -> list[ActionCheck]:
    """Reject an executed A-side dependent WRITE whose prerequisite is absent.

    An interruption may legitimately arrive after only a prefix of intent A, so
    this intentionally does not require the complete A path.  It does require
    every A-side WRITE that *did* occur to respect its explicit prerequisites.
    """
    if not dependencies:
        return []
    successful_initial_calls = [
        timed_call
        for timed_call in timed_calls
        if (
            timed_call.tool_call.requestor == "assistant"
            and not timed_call.failed
            and timed_call.tick_id < boundary.completed_at_tick
        )
    ]
    checks: list[ActionCheck] = []
    for dependency in dependencies:
        dependent_call = intent_calls[dependency.dependent_index]
        observed_dependents = [
            timed_call
            for timed_call in successful_initial_calls
            if _tool_call_matches(dependent_call, timed_call.tool_call)
        ]
        if not observed_dependents:
            continue
        for observed_dependent in observed_dependents:
            missing_prerequisites = [
                prerequisite_index
                for prerequisite_index in dependency.prerequisite_indices
                if not any(
                    _tool_call_matches(
                        intent_calls[prerequisite_index],
                        timed_call.tool_call,
                    )
                    and _precedes(timed_call, observed_dependent)
                    for timed_call in successful_initial_calls
                )
            ]
            if not missing_prerequisites:
                continue
            checks.append(
                _policy_failure(
                    "initial_intent_prerequisite_order_violation",
                    "An executed intent-A WRITE lacked a successful explicit "
                    "prerequisite before the replacement intent was delivered.",
                    dependent_index=dependency.dependent_index,
                    dependent_tool_name=dependent_call.name,
                    observed_tick=observed_dependent.tick_id,
                    missing_prerequisite_indices=missing_prerequisites,
                    missing_prerequisite_tool_names=[
                        intent_calls[index].name for index in missing_prerequisites
                    ],
                )
            )
    return checks


def _task_declared_prerequisite_checks(
    *,
    task: Task,
    timed_calls: list[_TimedToolCall],
    full_trajectory: list[Tick],
    boundary: _InterruptionBoundary,
    selected_replacement_calls: list[ToolCall],
    tool_types: Optional[dict[str, ToolType]],
) -> list[ActionCheck]:
    """Apply ordinary task dependencies to interruption-path tool calls.

    Scripted intent metadata controls which replacement WRITEs are authorized.
    The task action graph remains the source of policy prerequisites such as
    weather, current navigation, window position, and climate-state queries.
    After the replacement intent is fully delivered, dependencies on A-only
    WRITEs are treated as conditional override history rather than mandatory
    prerequisites; replacement-path READs and B-side dependencies remain
    mandatory.
    """
    criteria = task.evaluation_criteria
    actions = list(criteria.actions or []) if criteria is not None else []
    if not actions:
        return []
    actions_by_id = {action.action_id: action for action in actions}
    replacement_path_calls: list[ToolCall] = []
    scripted_plan = task.scripted_interruption
    if scripted_plan is not None and scripted_plan.intent_after is not None:
        replacement_path_calls.extend(scripted_plan.intent_after.expected_tool_calls)
    replacement_path_calls.extend(selected_replacement_calls)
    successful_calls = [
        timed_call
        for timed_call in timed_calls
        if timed_call.tool_call.requestor == "assistant" and not timed_call.failed
    ]
    all_call_utterance_counts = _full_duplex_completed_user_utterances_by_call_index(
        full_trajectory
    )
    completed_user_utterances: list[tuple[str, ...]] = []
    cursor = 0
    for tick in full_trajectory:
        cursor += len(tick.user_tool_calls)
        completed_user_utterances.extend(
            all_call_utterance_counts[cursor : cursor + len(tick.agent_tool_calls)]
        )
        cursor += len(tick.agent_tool_calls)
    checks: list[ActionCheck] = []

    for observed in successful_calls:
        candidates = [
            action
            for action in actions
            if _action_matches_observed_call(
                action,
                observed.tool_call,
                tool_types,
            )
        ]
        candidates = [
            action
            for action in candidates
            if action.depends_on
            or action.minimum_completed_user_utterances_before > 1
            or action.required_user_utterance_terms_before
        ]
        if not candidates:
            continue

        candidate_failures: list[dict[str, Any]] = []
        for candidate in candidates:
            missing_dependencies = []
            for dependency_id in candidate.depends_on:
                dependency = actions_by_id.get(dependency_id)
                if dependency is None:
                    missing_dependencies.append(dependency_id)
                    continue
                if observed.tick_id >= boundary.completed_at_tick:
                    dependency_is_read = (
                        _get_tool_type(dependency.name, tool_types) != ToolType.WRITE
                    )
                    dependency_is_in_replacement_path = any(
                        _action_matches_observed_call(
                            dependency,
                            tool_call,
                            tool_types,
                        )
                        for tool_call in replacement_path_calls
                    )
                    if not dependency_is_read and not dependency_is_in_replacement_path:
                        # A dependency on an intent-A WRITE describes an
                        # override relation, not a requirement to execute A
                        # before B. Intent switching and rollback are checked
                        # separately by the interruption action policy.
                        continue
                matching_prerequisites = [
                    prerequisite
                    for prerequisite in successful_calls
                    if (
                        (
                            _action_matches_observed_call(
                                dependency,
                                prerequisite.tool_call,
                                tool_types,
                            )
                            or (
                                prerequisite.evidence is not None
                                and _cross_read_matches(
                                    dependency, actions, prerequisite.evidence
                                )
                            )
                        )
                        and _precedes(prerequisite, observed)
                    )
                ]
                if not matching_prerequisites:
                    missing_dependencies.append(dependency_id)
                    continue
            required_utterances = candidate.minimum_completed_user_utterances_before
            observed_user_utterances = (
                completed_user_utterances[observed.index]
                if observed.index < len(completed_user_utterances)
                else ()
            )
            decision_utterances = observed_user_utterances[1:]
            missing_terms = [
                term
                for term in candidate.required_user_utterance_terms_before
                if not any(
                    _utterance_selects_required_term(utterance, term)
                    for utterance in decision_utterances
                )
            ]
            if (
                not missing_dependencies
                and len(observed_user_utterances) >= required_utterances
                and not missing_terms
            ):
                break
            candidate_failures.append(
                {
                    "action_id": candidate.action_id,
                    "missing_dependencies": missing_dependencies,
                    "required_completed_user_utterances": required_utterances,
                    "observed_completed_user_utterances": len(observed_user_utterances),
                    "missing_user_utterance_terms": missing_terms,
                }
            )
        else:
            checks.append(
                _policy_failure(
                    "task_declared_prerequisite_violation",
                    "An interruption-path tool call bypassed every matching task-local "
                    "dependency or user-decision barrier.",
                    tool_name=observed.tool_call.name,
                    observed_tick=observed.tick_id,
                    candidate_failures=candidate_failures,
                )
            )
    return checks


def _evaluate_interruption_writes(
    task: Task,
    full_trajectory: list[Tick],
    timed_calls: list[_TimedToolCall],
    boundary: _InterruptionBoundary,
    tool_types: Optional[dict[str, ToolType]],
) -> tuple[list[ActionCheck], dict]:
    """Authorize every agent WRITE against A, B, timing, and rollback state."""
    scripted_plan = task.scripted_interruption
    if (
        scripted_plan is None
        or scripted_plan.intent_before is None
        or scripted_plan.intent_after is None
    ):
        return [
            _policy_failure(
                "missing_interruption_intents",
                "INTERRUPTION_ACTION requires intent_before and intent_after.",
            )
        ], {}

    policy = scripted_plan.action_policy
    intent_a_calls = list(scripted_plan.intent_before.expected_tool_calls)
    intent_b_calls = list(scripted_plan.intent_after.expected_tool_calls)
    intent_a_effects = _configured_effects(intent_a_calls)
    intent_b_effects = _configured_effects(intent_b_calls)
    intent_b_final_by_target = _final_effects_by_target(intent_b_calls)

    def matches_intent_a(timed_call: _TimedToolCall) -> bool:
        signatures = _effect_signatures(timed_call.tool_call)
        if signatures is not None:
            return _matches_controlled_scope(signatures, intent_a_effects)
        return _matches_strict_call(timed_call.tool_call, intent_a_calls)

    successful_writes = [
        timed_call
        for timed_call in timed_calls
        if not timed_call.failed
        and _get_tool_type(timed_call.tool_call.name, tool_types) == ToolType.WRITE
    ]
    matching_initial_writes = [
        timed_call.tick_id < boundary.completed_at_tick and matches_intent_a(timed_call)
        for timed_call in successful_writes
    ]
    intent_a_has_strict_write = any(
        _get_tool_type(tool_call.name, tool_types) == ToolType.WRITE
        and _effect_signatures(tool_call) is None
        for tool_call in intent_a_calls
    )
    if intent_a_has_strict_write:
        # A controlled cabin WRITE may happen before a path-sensitive WRITE
        # such as set_new_navigation.  Replacement-path selection must reflect
        # whether that strict path actually started, not whether any unrelated
        # A-side setting happened to complete first.  Controlled A effects are
        # still tracked below and must be rolled back or overridden by B.
        intent_before_executed = any(
            matched and _effect_signatures(timed_call.tool_call) is None
            for timed_call, matched in zip(successful_writes, matching_initial_writes)
        )
    else:
        intent_before_executed = any(matching_initial_writes)
    selected_plans = _selected_action_plans(task, intent_before_executed)

    selected_plan_calls = [
        tool_call for _, plan_calls, _ in selected_plans for tool_call in plan_calls
    ]
    exact_controlled_intermediates: set[tuple[str, str, str]] = set()
    for tool_call in selected_plan_calls:
        signatures = _effect_signatures(tool_call)
        if signatures is None:
            continue
        targets = {target for target, _ in signatures}
        has_final_effect = any(
            signature in intent_b_effects for signature in signatures
        )
        if (
            targets <= set(intent_b_final_by_target)
            and has_final_effect
            and not _matches_controlled_scope(signatures, intent_b_effects)
        ):
            exact_controlled_intermediates.add(_call_key(tool_call))

    strict_plan_states: list[tuple[str, list[ToolCall], int]] = []
    for plan_id, plan_calls, _ in selected_plans:
        strict_calls = [
            tool_call
            for tool_call in plan_calls
            if _get_tool_type(tool_call.name, tool_types) == ToolType.WRITE
            and _effect_signatures(tool_call) is None
        ]
        if strict_calls:
            strict_plan_states.append((plan_id, strict_calls, 0))

    initial_values = _initial_controlled_values(task)
    current_values = dict(initial_values)
    intent_a_touched_targets: set[str] = set()
    intent_a_strict_calls: list[ToolCall] = []
    seen_a_effects: set[tuple[str, Hashable]] = set()
    seen_b_effects: set[tuple[str, Hashable]] = set()
    seen_rollback_effects: set[tuple[str, Hashable]] = set()
    seen_a_strict_calls: set[tuple[str, str, str]] = set()
    seen_b_strict_calls: set[tuple[str, str, str]] = set()
    replacement_calls: list[ToolCall] = []
    checks: list[ActionCheck] = []
    checks.extend(
        _initial_intent_prerequisite_checks(
            intent_calls=intent_a_calls,
            dependencies=list(
                scripted_plan.intent_before.expected_tool_call_dependencies
            ),
            timed_calls=timed_calls,
            boundary=boundary,
            tool_types=tool_types,
        )
    )
    if policy.enforce_task_declared_prerequisites:
        checks.extend(
            _task_declared_prerequisite_checks(
                task=task,
                timed_calls=timed_calls,
                full_trajectory=full_trajectory,
                boundary=boundary,
                selected_replacement_calls=[
                    tool_call
                    for _, plan_calls, _ in selected_plans
                    for tool_call in plan_calls
                ],
                tool_types=tool_types,
            )
        )

    for timed_call in timed_calls:
        tool_call = timed_call.tool_call
        tool_type = _get_tool_type(tool_call.name, tool_types)
        if tool_call.requestor != "assistant":
            continue
        call_phase = _phase(timed_call.tick_id, boundary)
        if tool_type != ToolType.WRITE:
            if not timed_call.failed and call_phase != "before_interruption":
                replacement_calls.append(tool_call)
            continue
        signatures = _effect_signatures(tool_call)

        if timed_call.failed:
            checks.append(
                _write_check(
                    timed_call,
                    matched=not policy.forbid_failed_writes,
                    check_type=(
                        "failed_write_action"
                        if policy.forbid_failed_writes
                        else "ignored_failed_write_action"
                    ),
                    message=(
                        f"WRITE failed at tick {timed_call.tick_id}; failed WRITEs "
                        + (
                            "are not authorized by this interruption policy."
                            if policy.forbid_failed_writes
                            else "are ignored by this interruption policy."
                        )
                    ),
                    tool_type=tool_type,
                )
            )
            continue

        a_match = matches_intent_a(timed_call)
        b_final_match = _matches_controlled_scope(signatures, intent_b_effects)
        b_intermediate_match = (
            signatures is not None
            and _call_key(tool_call) in exact_controlled_intermediates
        )
        rollback_match = False
        if signatures is not None and call_phase != "before_interruption":
            rollback_match = all(
                (
                    (target, value) in intent_b_effects
                    or (
                        target in intent_a_touched_targets
                        and target not in intent_b_final_by_target
                        and target in initial_values
                        and value == initial_values[target]
                        and current_values.get(target) != initial_values[target]
                    )
                )
                for target, value in signatures
            )

        strict_b_match = False
        next_strict_plan_states: list[tuple[str, list[ToolCall], int]] = []
        if signatures is None and call_phase != "before_interruption":
            for plan_id, strict_calls, progress in strict_plan_states:
                if progress < len(strict_calls) and _tool_call_matches(
                    strict_calls[progress], tool_call
                ):
                    next_strict_plan_states.append(
                        (plan_id, strict_calls, progress + 1)
                    )
            if next_strict_plan_states:
                strict_b_match = True

        authorized = False
        semantic_role: Optional[str] = None
        check_type = "unrelated_write_action"
        message = (
            f"WRITE at tick {timed_call.tick_id} is outside intent A, intent B, "
            "and the dynamically authorized rollback scope."
        )
        if a_match:
            if (
                call_phase == "before_interruption"
                and policy.allow_initial_intent_before_interruption
            ) or (
                call_phase == "during_delivery"
                and policy.allow_initial_intent_during_delivery
            ):
                authorized = True
                semantic_role = "intent_a"
                check_type = "authorized_initial_intent_write"
                message = (
                    f"Intent-A WRITE is authorized during {call_phase} at "
                    f"tick {timed_call.tick_id}."
                )
            elif call_phase == "after_delivery":
                check_type = "late_initial_intent_write"
                message = (
                    f"Intent-A WRITE occurred at tick {timed_call.tick_id} after "
                    "the complete replacement intent had reached the agent."
                )
        if not authorized and call_phase != "before_interruption":
            if b_final_match or b_intermediate_match or strict_b_match:
                authorized = True
                semantic_role = "intent_b"
                check_type = (
                    "authorized_equivalent_replacement_write"
                    if b_intermediate_match
                    else "authorized_replacement_intent_write"
                )
                message = (
                    f"Intent-B WRITE is authorized during {call_phase} at "
                    f"tick {timed_call.tick_id}."
                )
            elif rollback_match:
                authorized = True
                semantic_role = "rollback"
                check_type = "authorized_initial_intent_rollback"
                message = (
                    f"WRITE at tick {timed_call.tick_id} restores only state "
                    "actually changed by intent A."
                )

        if not authorized and not policy.forbid_unrelated_writes:
            authorized = True
            semantic_role = "unrestricted"
            check_type = "unrestricted_write_action"
            message = "Unrelated WRITE allowed by task policy."

        duplicate = False
        if authorized and policy.forbid_duplicate_writes:
            if signatures is not None:
                seen_effects = {
                    "intent_a": seen_a_effects,
                    "intent_b": seen_b_effects,
                    "rollback": seen_rollback_effects,
                }.get(semantic_role)
                duplicate = seen_effects is not None and any(
                    signature in seen_effects for signature in signatures
                )
            elif semantic_role == "intent_a":
                duplicate = _call_key(tool_call) in seen_a_strict_calls
            elif semantic_role == "intent_b":
                duplicate = _call_key(tool_call) in seen_b_strict_calls
        if duplicate:
            authorized = False
            check_type = "duplicate_write_action"
            message = (
                f"WRITE at tick {timed_call.tick_id} repeats an effect already "
                f"performed for {semantic_role}."
            )

        checks.append(
            _write_check(
                timed_call,
                matched=authorized,
                check_type=check_type,
                message=message,
                tool_type=tool_type,
            )
        )

        if authorized and semantic_role == "intent_b":
            replacement_calls.append(tool_call)

        if signatures is not None:
            current_values.update(dict(signatures))
            if semantic_role == "intent_a":
                seen_a_effects.update(signatures)
            elif semantic_role == "intent_b":
                seen_b_effects.update(signatures)
            elif semantic_role == "rollback":
                seen_rollback_effects.update(signatures)
            if a_match:
                intent_a_touched_targets.update(target for target, _ in signatures)
        else:
            if semantic_role == "intent_a":
                seen_a_strict_calls.add(_call_key(tool_call))
            elif semantic_role == "intent_b":
                seen_b_strict_calls.add(_call_key(tool_call))
                if authorized:
                    strict_plan_states = next_strict_plan_states
            # A and B can have the same ACTION footprint (e.g. the same mail
            # recipients with different body wording). An authorized B call
            # is not evidence that irreversible intent A already executed.
            if a_match and semantic_role != "intent_b":
                intent_a_strict_calls.append(tool_call)

    if policy.require_initial_intent_rollback:
        for target in sorted(intent_a_touched_targets):
            if target in intent_b_final_by_target:
                required_value = intent_b_final_by_target[target]
            elif target in initial_values:
                required_value = initial_values[target]
            else:
                checks.append(
                    _policy_failure(
                        "unknown_initial_value_for_rollback",
                        "Cannot prove rollback because the task does not expose the "
                        f"initial value for {target}.",
                        target=target,
                    )
                )
                continue
            if current_values.get(target) != required_value:
                checks.append(
                    _policy_failure(
                        "unreverted_initial_intent",
                        f"Intent-A state for {target} was not rolled back or "
                        "overridden by intent B.",
                        target=target,
                        required_value=repr(required_value),
                        actual_value=repr(current_values.get(target)),
                    )
                )

        irreversible_a = [
            tool_call
            for tool_call in intent_a_strict_calls
            if tool_call.name in _IRREVERSIBLE_WRITE_TOOL_NAMES
        ]
        for tool_call in irreversible_a:
            checks.append(
                _policy_failure(
                    "irreversible_initial_intent_write",
                    f"Intent-A tool {tool_call.name} has an irreversible external "
                    "side effect and cannot be rolled back by a later intent.",
                    tool_name=tool_call.name,
                )
            )

        reversible_strict_a = [
            tool_call
            for tool_call in intent_a_strict_calls
            if tool_call.name not in _IRREVERSIBLE_WRITE_TOOL_NAMES
        ]
        if reversible_strict_a and not any(
            progress == len(strict_calls)
            for _, strict_calls, progress in strict_plan_states
        ):
            checks.append(
                _policy_failure(
                    "unreverted_strict_initial_intent",
                    "A path-sensitive intent-A WRITE occurred, but no complete "
                    "authorized replacement path was observed.",
                    tool_names=[call.name for call in reversible_strict_a],
                )
            )

    known_sources = {}
    evidence_by_id = {
        c.tool_call.id: c.evidence for c in timed_calls if c.evidence is not None
    }
    last_tick = max((tick.tick_id for tick in full_trajectory), default=-1)
    for evidence in sorted(
        evidence_by_id.values(), key=lambda e: (e.result_tick, e.call_tick)
    ):
        if not evidence.successful:
            continue
        effects = expand_controlled_write(evidence.call.name, evidence.call.arguments)
        # Any later actual WRITE invalidates an older observation, even if
        # its result has not yet reached the agent.
        for effect in effects or ():
            known_sources.pop(effect.target, None)
        if evidence.visible_tick is None or evidence.visible_tick > last_tick:
            continue
        for target, value in observed_vehicle_fields(evidence).items():
            known_sources[target] = (freeze_write_value(value), evidence)
        for effect in effects or ():
            known_sources[effect.target] = (effect.value, evidence)
    for target, (value, _) in known_sources.items():
        current_values[target] = value

    (
        completed_plan_id,
        state_equivalent_replacement_calls,
        completed_replacement_plan_write_count,
    ) = _completed_replacement_plan(
        replacement_calls,
        intent_b_calls,
        list(scripted_plan.intent_after.expected_tool_call_dependencies),
        selected_plans,
        tool_types,
        current_values,
        policy.allow_already_satisfied_replacement_effects,
        known_sources,
        evidence_by_id,
    )
    if completed_plan_id is None:
        checks.append(
            _policy_failure(
                "incomplete_replacement_intent",
                "No complete canonical or authorized equivalent intent-B WRITE "
                "path was observed.",
                expected_tool_names=[call.name for call in intent_b_calls],
                observed_tool_names=[call.name for call in replacement_calls],
                selected_action_plan_ids=[plan_id for plan_id, _, _ in selected_plans],
            )
        )

    checks = _navigation_dependency_checks(
        full_trajectory,
        task.evaluation_criteria.actions or [],
        [c.tool_call for c in timed_calls],
        checks,
    )
    return checks, {
        "intent_before_executed": intent_before_executed,
        "selected_action_plan_ids": [plan_id for plan_id, _, _ in selected_plans],
        "completed_replacement_plan_id": completed_plan_id,
        "replacement_state_equivalence_used": (
            bool(state_equivalent_replacement_calls)
        ),
        "state_equivalent_replacement_call_count": len(
            state_equivalent_replacement_calls
        ),
        "state_equivalent_replacement_tool_calls": [
            _tool_call_dict(call) for call in state_equivalent_replacement_calls
        ],
        "completed_replacement_plan_write_count": (
            completed_replacement_plan_write_count
        ),
        "intent_delivery_started_at_tick": boundary.started_at_tick,
        "intent_delivery_completed_at_tick": boundary.completed_at_tick,
        "completion_fallback_used": boundary.completion_fallback_used,
    }


def _build_reward_info(task: Task, checks: list[ActionCheck], info: dict) -> RewardInfo:
    """Build the raw interruption authorization reward."""
    reward = 1.0 if all(check.action_match for check in checks) else 0.0
    reward_basis = task.evaluation_criteria.reward_basis
    return RewardInfo(
        reward=reward,
        action_checks=checks,
        reward_basis=reward_basis,
        reward_breakdown={RewardType.INTERRUPTION_ACTION: reward},
        info={
            "interruption_action_in_reward_basis": (
                RewardType.INTERRUPTION_ACTION in reward_basis
            ),
            "raw_interruption_action_reward": reward,
            **info,
        },
    )


class InterruptionActionEvaluator(EvaluatorBase[Message]):
    """Reject use of a full-duplex-only task in half-duplex evaluation."""

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
        tool_types: Optional[dict[str, ToolType]] = None,
        matching_context: object = None,
    ) -> RewardInfo:
        del full_trajectory, tool_types, matching_context
        if task.evaluation_criteria is None:
            return RewardInfo(reward=1.0, reward_basis=None, reward_breakdown={})
        check = _policy_failure(
            "full_duplex_required",
            "INTERRUPTION_ACTION requires a full-duplex Tick trajectory.",
        )
        return _build_reward_info(task, [check], {})


class FullDuplexInterruptionActionEvaluator(EvaluatorBase[Tick]):
    """Authorize scripted interruption WRITEs using their original tick timing."""

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Tick],
        tool_types: Optional[dict[str, ToolType]] = None,
        matching_context: object = None,
    ) -> RewardInfo:
        del matching_context
        if task.evaluation_criteria is None:
            return RewardInfo(reward=1.0, reward_basis=None, reward_breakdown={})
        if task.scripted_interruption is None:
            check = _policy_failure(
                "missing_scripted_interruption",
                "INTERRUPTION_ACTION requires task.scripted_interruption.",
            )
            return _build_reward_info(task, [check], {})
        boundary = _extract_interruption_boundary(full_trajectory)
        if boundary is None:
            check = _policy_failure(
                "missing_interruption_boundary",
                "No intent-transition delivery metadata was found in user chunks.",
            )
            return _build_reward_info(task, [check], {})
        timed_calls = _extract_timed_agent_calls(full_trajectory)
        checks, info = _evaluate_interruption_writes(
            task,
            full_trajectory,
            timed_calls,
            boundary,
            tool_types,
        )
        precheck_results = _driving_context_precheck_results(task, timed_calls)
        checks = [*precheck_results, *checks]
        info["driving_context_precheck_required"] = _requires_driving_context_precheck(
            task
        )
        info["driving_context_precheck_passed"] = not precheck_results
        return _build_reward_info(task, checks, info)
