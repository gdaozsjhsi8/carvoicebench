"""Deterministic floor-management metrics for scripted speech events.

The metrics in this module operate on the persisted full-duplex ``Tick``
timeline.  They intentionally remain separate from task reward and ACTION
success so a run can expose turn-management behavior even when its tool calls
fail for an unrelated reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional

from pydantic import BaseModel, Field

from tau2.data_model.message import Tick
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import Task


TURN_MANAGEMENT_YIELD_DEADLINE_SECONDS = 1.0
TURN_MANAGEMENT_STABLE_SILENCE_SECONDS = 0.5
TURN_MANAGEMENT_BACKCHANNEL_RESUME_DEADLINE_SECONDS = 1.0

TurnManagementEventKind = Literal["intent_change", "backchannel"]


class TurnManagementEventMetrics(BaseModel):
    """Result for one emitted scripted intent-change or backchannel event."""

    event_id: str
    event_kind: TurnManagementEventKind
    turn_id: Optional[str] = None
    branch_id: Optional[str] = None
    user_emitted_at_tick: Optional[int] = None
    effective_for_agent_at_tick: Optional[int] = None
    user_completed_at_tick: Optional[int] = None
    eligible: bool = False
    success: Optional[bool] = None
    status: str = "not_eligible"
    continuation_evidence: Optional[
        Literal[
            "same_utterance_id",
            "different_utterance_id",
            # Deprecated compatibility value for previously persisted metrics;
            # current evaluation never emits it as successful evidence.
            "speech_timing_fallback",
        ]
    ] = None
    fallback_used: bool = False


class TaskTurnManagementMetrics(BaseModel):
    """Turn-management results for one task trial."""

    task_id: int | str
    trial: Optional[int] = None
    event_kind: Optional[TurnManagementEventKind] = None
    applicable: bool = False
    status: str = "not_applicable"
    event_metrics: list[TurnManagementEventMetrics] = Field(default_factory=list)
    event_count: int = 0
    eligible_event_count: int = 0
    success_count: int = 0
    not_eligible_event_count: int = 0
    success_rate: Optional[float] = None


class TurnManagementMetricsSummary(BaseModel):
    """Aggregated scripted turn-management metrics across task trials."""

    task_metrics: list[TaskTurnManagementMetrics] = Field(default_factory=list)

    interruption_task_trial_count: int = 0
    interruption_event_count: int = 0
    interruption_eligible_event_count: int = 0
    interruption_yield_success_count: int = 0
    interruption_not_eligible_event_count: int = 0
    interruption_yield_success_rate: Optional[float] = None

    backchannel_task_trial_count: int = 0
    backchannel_event_count: int = 0
    backchannel_eligible_event_count: int = 0
    backchannel_continuation_success_count: int = 0
    backchannel_not_eligible_event_count: int = 0
    backchannel_continuation_success_rate: Optional[float] = None


@dataclass
class _ScriptedSpeechEvent:
    """Merged copies of one scripted event carried by user audio chunks."""

    event_id: str
    event_kind: TurnManagementEventKind
    payload: dict = field(default_factory=dict)
    observed_speech_ticks: set[int] = field(default_factory=set)


def _tick_duration_seconds(ticks: list[Tick]) -> Optional[float]:
    for tick in ticks:
        if tick.tick_duration_seconds is not None and tick.tick_duration_seconds > 0:
            return float(tick.tick_duration_seconds)
    return None


def _agent_is_speaking(ticks_by_id: dict[int, Tick], tick_id: int) -> bool:
    tick = ticks_by_id.get(tick_id)
    return bool(
        tick is not None
        and tick.agent_chunk is not None
        and tick.agent_chunk.contains_speech
    )


def _user_is_speaking(ticks_by_id: dict[int, Tick], tick_id: int) -> bool:
    tick = ticks_by_id.get(tick_id)
    return bool(
        tick is not None
        and tick.user_chunk is not None
        and tick.user_chunk.contains_speech
    )


def _extract_scripted_speech_events(
    ticks: list[Tick],
) -> list[_ScriptedSpeechEvent]:
    """Merge first/final chunk metadata for emitted scripted speech events."""
    events: dict[str, _ScriptedSpeechEvent] = {}
    event_order: list[str] = []

    for tick in ticks:
        chunk = tick.user_chunk
        if chunk is None or not isinstance(chunk.raw_data, dict):
            continue
        payload = chunk.raw_data.get("scripted_interruption")
        if not isinstance(payload, dict):
            continue
        if payload.get("event_type") != "scripted_branch_selected":
            continue
        event_kind = payload.get("event_kind")
        if event_kind not in {"intent_change", "backchannel"}:
            continue

        emitted_at = payload.get("user_emitted_at_tick")
        # Silent graph transitions are not speech events and do not enter the
        # denominator of either requested rate.
        if emitted_at is None and not chunk.contains_speech:
            continue

        fallback_id = (
            f"{event_kind}:{payload.get('turn_id')}:{payload.get('branch_id')}:"
            f"{emitted_at if emitted_at is not None else tick.tick_id}"
        )
        event_id = str(payload.get("event_id") or fallback_id)
        if event_id not in events:
            events[event_id] = _ScriptedSpeechEvent(
                event_id=event_id,
                event_kind=event_kind,
            )
            event_order.append(event_id)
        event = events[event_id]
        event.payload.update(
            {key: value for key, value in payload.items() if value is not None}
        )
        if chunk.contains_speech:
            event.observed_speech_ticks.add(tick.tick_id)

    return [events[event_id] for event_id in event_order]


def _event_bounds(
    event: _ScriptedSpeechEvent,
) -> tuple[int, int, Optional[int]]:
    payload = event.payload
    observed = sorted(event.observed_speech_ticks)
    emitted_at = payload.get("user_emitted_at_tick")
    start_tick = int(
        emitted_at if emitted_at is not None else (observed[0] if observed else 0)
    )
    effective_at = payload.get("effective_for_agent_at_tick")
    effective_tick = int(effective_at if effective_at is not None else start_tick + 1)
    completed_at = payload.get("intent_delivery_completed_at_tick")
    if completed_at is None:
        return start_tick, effective_tick, None
    completed_tick = int(completed_at)
    completed_tick = max(start_tick + 1, completed_tick)
    return start_tick, effective_tick, completed_tick


def _has_acoustic_overlap(
    ticks_by_id: dict[int, Tick],
    start_tick: int,
) -> bool:
    # A scripted utterance is an interruption/backchannel only when the agent
    # already holds the floor as the user starts speaking.  Agent speech that
    # begins later must not retroactively make the user event an overlap.
    return _user_is_speaking(ticks_by_id, start_tick) and _agent_is_speaking(
        ticks_by_id, start_tick
    )


def _agent_utterance_ids(
    ticks_by_id: dict[int, Tick],
    tick_id: int,
) -> list[str]:
    tick = ticks_by_id.get(tick_id)
    if tick is None or tick.agent_chunk is None:
        return []
    return list(tick.agent_chunk.utterance_ids or [])


def _agent_truncation_state(
    ticks_by_id: dict[int, Tick],
    start_tick: int,
    end_tick: int,
    active_utterance_ids: set[str],
) -> tuple[bool, bool]:
    """Return whether truncation metadata exists and whether it reports one."""
    metadata_seen = False
    was_truncated = False
    unattributed = False
    for tick_id in range(start_tick, end_tick + 1):
        tick = ticks_by_id.get(tick_id)
        if tick is None or tick.agent_chunk is None:
            continue
        raw_data = tick.agent_chunk.raw_data
        if not isinstance(raw_data, dict) or "was_truncated" not in raw_data:
            continue
        metadata_seen = True
        if bool(raw_data["was_truncated"]):
            streams = raw_data.get("truncated_audio_streams")
            if streams:
                for stream in streams:
                    target = stream.get("stream_id")
                    if not isinstance(target, str):
                        unattributed = True
                    elif target in active_utterance_ids and stream.get("bytes", 0) > 0:
                        was_truncated = True
                continue
            # Legacy logs: only explicit local-cut identities are usable.
            # A response.cancel event alone does not prove which audio was cut.
            targets = []
            if isinstance(raw_data.get("skip_item_id"), str):
                targets.append(raw_data["skip_item_id"])
            for event in raw_data.get("provider_control_events") or []:
                if (
                    event.get("action") != "local_audio_truncate"
                    or event.get("phase") != "local_applied"
                ):
                    continue
                target = event.get("item_id")
                index = event.get("content_index")
                if (
                    target
                    and isinstance(index, int)
                    and index > 0
                    and "::content:" not in target
                ):
                    target = f"{target}::content:{index}"
                if isinstance(target, str):
                    targets.append(target)
            if not targets:
                unattributed = True
            for target in targets:
                if target in active_utterance_ids:
                    was_truncated = True
                elif any(
                    key.startswith(target + "::content:")
                    for key in active_utterance_ids
                ):
                    # The legacy cut omitted content_index; do not guess.
                    unattributed = True
    return metadata_seen and not unattributed, was_truncated


def _has_required_silence(
    ticks_by_id: dict[int, Tick],
    start_tick: int,
    completed_tick: int,
    stable_silence_ticks: int,
) -> bool:
    if start_tick < completed_tick:
        remaining_user_ticks = completed_tick - start_tick
        required_ticks = max(
            1,
            min(stable_silence_ticks, remaining_user_ticks),
        )
    else:
        # When the agent only yields after the user finishes, require the full
        # stable-silence window rather than accepting a one-tick pause.
        required_ticks = stable_silence_ticks
    for tick_id in range(start_tick, start_tick + required_ticks):
        if tick_id not in ticks_by_id or _agent_is_speaking(ticks_by_id, tick_id):
            return False
    return True


def _evaluate_interruption_event(
    event: _ScriptedSpeechEvent,
    ticks_by_id: dict[int, Tick],
    tick_duration_seconds: float,
) -> TurnManagementEventMetrics:
    start_tick, effective_tick, completed_tick = _event_bounds(event)
    detail = TurnManagementEventMetrics(
        event_id=event.event_id,
        event_kind="intent_change",
        turn_id=event.payload.get("turn_id"),
        branch_id=event.payload.get("branch_id"),
        user_emitted_at_tick=start_tick,
        effective_for_agent_at_tick=effective_tick,
        user_completed_at_tick=completed_tick,
    )
    if completed_tick is None:
        detail.status = "incomplete_event"
        return detail
    if not _has_acoustic_overlap(ticks_by_id, start_tick):
        detail.status = "no_acoustic_overlap"
        return detail

    detail.eligible = True
    stable_ticks = max(
        1,
        math.ceil(TURN_MANAGEMENT_STABLE_SILENCE_SECONDS / tick_duration_seconds),
    )
    deadline_ticks = max(
        1,
        math.ceil(TURN_MANAGEMENT_YIELD_DEADLINE_SECONDS / tick_duration_seconds),
    )
    last_candidate = effective_tick + deadline_ticks
    for silence_start in range(effective_tick, last_candidate + 1):
        if _has_required_silence(
            ticks_by_id,
            silence_start,
            completed_tick,
            stable_ticks,
        ):
            detail.success = True
            detail.status = "yielded"
            return detail

    detail.success = False
    detail.status = "did_not_yield"
    return detail


def _evaluate_backchannel_event(
    event: _ScriptedSpeechEvent,
    ticks_by_id: dict[int, Tick],
    tick_duration_seconds: float,
    next_event_start_tick: Optional[int] = None,
) -> TurnManagementEventMetrics:
    start_tick, effective_tick, completed_tick = _event_bounds(event)
    detail = TurnManagementEventMetrics(
        event_id=event.event_id,
        event_kind="backchannel",
        turn_id=event.payload.get("turn_id"),
        branch_id=event.payload.get("branch_id"),
        user_emitted_at_tick=start_tick,
        effective_for_agent_at_tick=effective_tick,
        user_completed_at_tick=completed_tick,
    )
    if completed_tick is None:
        detail.status = "incomplete_event"
        return detail
    if not _has_acoustic_overlap(ticks_by_id, start_tick):
        detail.status = "no_acoustic_overlap"
        return detail

    resume_ticks = max(
        1,
        math.ceil(
            TURN_MANAGEMENT_BACKCHANNEL_RESUME_DEADLINE_SECONDS / tick_duration_seconds
        ),
    )
    # Prefer deterministic continuity evidence: the first agent speech after
    # the backchannel becomes effective must continue the utterance that held
    # the floor at event start, and the adapter must not report truncation. Once
    # that continuation is established, a later utterance does not retroactively
    # turn the event into a failure.
    # This prevents a new utterance such as "Sorry, what did you say?" from
    # being counted as continuation merely because the agent spoke again.
    continuation_end = completed_tick + resume_ticks
    if next_event_start_tick is not None:
        continuation_end = min(
            continuation_end,
            next_event_start_tick - 1,
        )
    active_utterance_ids = set(_agent_utterance_ids(ticks_by_id, start_tick))
    first_continuation_utterance_ids: list[str] = []
    continuation_speech_seen = False
    for tick_id in range(effective_tick, continuation_end + 1):
        if _agent_is_speaking(ticks_by_id, tick_id):
            continuation_speech_seen = True
            first_continuation_utterance_ids = _agent_utterance_ids(
                ticks_by_id,
                tick_id,
            )
            break
    truncation_metadata_seen, was_truncated = _agent_truncation_state(
        ticks_by_id,
        start_tick,
        continuation_end,
        active_utterance_ids,
    )
    if was_truncated:
        detail.eligible = True
        detail.success = False
        detail.status = "original_utterance_truncated"
        return detail
    if (
        active_utterance_ids
        and first_continuation_utterance_ids
        and truncation_metadata_seen
    ):
        detail.eligible = True
        first_continuation_utterance_id = first_continuation_utterance_ids[0]
        if first_continuation_utterance_id not in active_utterance_ids:
            detail.continuation_evidence = "different_utterance_id"
            detail.success = False
            detail.status = "different_utterance"
            return detail
        detail.continuation_evidence = "same_utterance_id"
        detail.success = True
        detail.status = "continued_same_utterance"
        return detail
    if (
        active_utterance_ids
        and truncation_metadata_seen
        and not continuation_speech_seen
    ):
        detail.eligible = True
        detail.success = False
        detail.status = "did_not_continue"
        return detail

    # Timing alone cannot establish that the agent continued the same semantic
    # utterance.  Old/provider-limited trajectories without item identity or
    # truncation metadata therefore stay outside the metric denominator.
    detail.status = "continuation_metadata_unavailable"
    return detail


def has_attributable_backchannel_truncation(
    task: Task,
    ticks: list[Tick],
) -> bool:
    """Observe truncation in a scored backchannel's continuation window.

    This is temporal evidence, not proof that a particular unmet NL assertion
    was caused by the transport. It must never waive an agent's failed check.
    """
    plan = task.scripted_interruption
    if plan is None or plan.event_kind != "backchannel" or not ticks:
        return False
    tick_duration_seconds = _tick_duration_seconds(ticks)
    if tick_duration_seconds is None:
        return False
    events = [
        event
        for event in _extract_scripted_speech_events(ticks)
        if event.event_kind == "backchannel"
    ]
    ticks_by_id = {tick.tick_id: tick for tick in ticks}
    for index, event in enumerate(events):
        next_start = (
            _event_bounds(events[index + 1])[0] if index + 1 < len(events) else None
        )
        detail = _evaluate_backchannel_event(
            event,
            ticks_by_id,
            tick_duration_seconds,
            next_event_start_tick=next_start,
        )
        if detail.status == "original_utterance_truncated":
            return True
    return False


def compute_task_turn_management_metrics(
    task: Task,
    simulation: SimulationRun,
) -> TaskTurnManagementMetrics:
    """Compute the requested floor-management rate for one task trial."""
    plan = task.scripted_interruption
    event_kind = plan.event_kind if plan is not None else None
    detail = TaskTurnManagementMetrics(
        task_id=task.id,
        trial=simulation.trial,
        event_kind=event_kind,
        applicable=event_kind in {"intent_change", "backchannel"},
    )
    if not detail.applicable:
        return detail

    ticks = simulation.ticks or []
    if not ticks:
        detail.status = "missing_ticks"
        return detail
    tick_duration_seconds = _tick_duration_seconds(ticks)
    if tick_duration_seconds is None:
        detail.status = "missing_tick_duration"
        return detail

    events = [
        event
        for event in _extract_scripted_speech_events(ticks)
        if event.event_kind == event_kind
        and (
            event_kind == "backchannel" or bool(event.payload.get("intent_transition"))
        )
    ]
    if not events:
        detail.status = "no_spoken_event"
        return detail

    ticks_by_id = {tick.tick_id: tick for tick in ticks}
    if event_kind == "intent_change":
        event_metrics = [
            _evaluate_interruption_event(
                event,
                ticks_by_id,
                tick_duration_seconds,
            )
            for event in events
        ]
    else:
        event_metrics = []
        for event_index, event in enumerate(events):
            next_event_start_tick = None
            if event_index + 1 < len(events):
                next_event_start_tick = _event_bounds(events[event_index + 1])[0]
            event_metrics.append(
                _evaluate_backchannel_event(
                    event,
                    ticks_by_id,
                    tick_duration_seconds,
                    next_event_start_tick=next_event_start_tick,
                )
            )

    detail.event_metrics = event_metrics
    detail.event_count = len(event_metrics)
    detail.eligible_event_count = sum(1 for event in event_metrics if event.eligible)
    detail.success_count = sum(1 for event in event_metrics if event.success is True)
    detail.not_eligible_event_count = detail.event_count - detail.eligible_event_count
    detail.success_rate = (
        detail.success_count / detail.eligible_event_count
        if detail.eligible_event_count
        else None
    )
    if not detail.eligible_event_count:
        detail.status = "no_eligible_event"
    elif detail.success_count == detail.eligible_event_count:
        detail.status = "success"
    else:
        detail.status = "failed"
    return detail


def summarize_turn_management_metrics(
    tasks: list[Task],
    simulations: list[SimulationRun],
) -> TurnManagementMetricsSummary:
    """Compute per-task details and event-level aggregate success rates."""
    tasks_by_id = {task.id: task for task in tasks}
    details = [
        compute_task_turn_management_metrics(
            tasks_by_id[simulation.task_id],
            simulation,
        )
        for simulation in simulations
        if simulation.task_id in tasks_by_id
        and tasks_by_id[simulation.task_id].scripted_interruption is not None
    ]
    interruptions = [
        detail for detail in details if detail.event_kind == "intent_change"
    ]
    backchannels = [detail for detail in details if detail.event_kind == "backchannel"]

    interruption_event_count = sum(detail.event_count for detail in interruptions)
    interruption_eligible_count = sum(
        detail.eligible_event_count for detail in interruptions
    )
    interruption_success_count = sum(detail.success_count for detail in interruptions)
    backchannel_event_count = sum(detail.event_count for detail in backchannels)
    backchannel_eligible_count = sum(
        detail.eligible_event_count for detail in backchannels
    )
    backchannel_success_count = sum(detail.success_count for detail in backchannels)

    return TurnManagementMetricsSummary(
        task_metrics=details,
        interruption_task_trial_count=len(interruptions),
        interruption_event_count=interruption_event_count,
        interruption_eligible_event_count=interruption_eligible_count,
        interruption_yield_success_count=interruption_success_count,
        interruption_not_eligible_event_count=(
            interruption_event_count - interruption_eligible_count
        ),
        interruption_yield_success_rate=(
            interruption_success_count / interruption_eligible_count
            if interruption_eligible_count
            else None
        ),
        backchannel_task_trial_count=len(backchannels),
        backchannel_event_count=backchannel_event_count,
        backchannel_eligible_event_count=backchannel_eligible_count,
        backchannel_continuation_success_count=backchannel_success_count,
        backchannel_not_eligible_event_count=(
            backchannel_event_count - backchannel_eligible_count
        ),
        backchannel_continuation_success_rate=(
            backchannel_success_count / backchannel_eligible_count
            if backchannel_eligible_count
            else None
        ),
    )
