"""Evaluator-only execution evidence. Never repair calls or provider input."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from typing import Any

from tau2.data_model.message import (
    Tick,
    ToolCall,
    ToolMessage,
    AssistantMessage,
    UserMessage,
    MultiToolMessage,
)
from tau2.data_model.tool_result_status import (
    ToolResultStatus,
    classify_tool_result,
    decode_tool_result,
)


class EvaluationEvidenceError(ValueError):
    """The evaluator cannot issue a valid verdict; use the outer task retry."""


class InvalidReferenceError(EvaluationEvidenceError):
    """The task's reference execution cannot establish a valid target."""


def decode_result(value: Any) -> Any:
    if isinstance(value, ToolMessage):
        value = value.content
    return decode_tool_result(value)


def result_status(result: ToolMessage, tool_name: str | None = None) -> ToolResultStatus:
    return classify_tool_result(tool_name, result.content, error=result.error)


def result_failed(result: ToolMessage, tool_name: str | None = None) -> bool:
    return result_status(result, tool_name) == ToolResultStatus.FAILURE


@dataclass(frozen=True)
class CallEvidence:
    call: ToolCall
    call_tick: int
    result_tick: int
    result: ToolMessage
    visible_tick: int | None
    delivery_status: str = "unknown"

    @property
    def successful(self) -> bool:
        return result_status(self.result, self.call.name) == ToolResultStatus.SUCCESS

    def visible_before(
        self, other: "CallEvidence", *, require_known: bool = True
    ) -> bool:
        if not self.successful or self.result_tick >= other.call_tick:
            return False
        if self.visible_tick is None:
            if self.delivery_status == "skipped" or not require_known:
                return False
            raise EvaluationEvidenceError(
                f"Tool result delivery is unobserved: {self.call.id} before {other.call.id}"
            )
        return self.visible_tick <= other.call_tick


def collect_tick_evidence(
    ticks: list[Tick], *, agent_only: bool = False
) -> list[CallEvidence]:
    """Join call/result occurrences and actual output-send observations.

    A result in an execution tick is not visible during that tick's input.
    Delivery before/after receive is taken from the recorded adapter strategy,
    not guessed from the model name. Legacy missing evidence remains unknown.
    """
    calls: list[tuple[int, ToolCall]] = []
    results = defaultdict(deque)
    deliveries = defaultdict(list)
    skipped_deliveries = defaultdict(list)
    strategy = None
    for tick in ticks:
        raw = tick.agent_chunk.raw_data if tick.agent_chunk else None
        raw = raw if isinstance(raw, dict) else {}
        config = raw.get("interaction_config") or {}
        strategy = (config.get("client_strategies") or {}).get(
            "tool_result_delivery", strategy
        )
        for event in raw.get("provider_control_events") or []:
            if event.get("action") != "tool_result":
                continue
            detail = event.get("detail") or ""
            call_id = event.get("tool_call_id")
            for prefix in ("tool_call:", "stale_tool_call:"):
                if not call_id and detail.startswith(prefix):
                    call_id = detail[len(prefix) :]
            if event.get("phase") == "skipped" and call_id:
                skipped_deliveries[call_id].append(tick.tick_id)
            if event.get("phase") != "sent":
                continue
            delivery_offsets = {
                "before_tick_receive": 0,
                "batched_before_tick_receive": 0,
                "after_tick_receive_and_response_barriers": 1,
            }
            if call_id and strategy in delivery_offsets:
                deliveries[call_id].append(tick.tick_id + delivery_offsets[strategy])
        participants = [(tick.agent_tool_calls, tick.agent_tool_results)]
        if not agent_only:
            participants.insert(0, (tick.user_tool_calls, tick.user_tool_results))
        for tick_calls, tick_results in participants:
            calls.extend((tick.tick_id, call) for call in tick_calls)
            for result in tick_results:
                results[(result.requestor, result.id)].append((tick.tick_id, result))
    evidence = []
    for call_tick, call in calls:
        queue = results[(call.requestor, call.id)]
        if not queue:
            raise EvaluationEvidenceError(
                f"Missing tool result: {call.name} ({call.id})"
            )
        result_tick, result = queue.popleft()
        if result_tick < call_tick:
            raise EvaluationEvidenceError(f"Tool result precedes call: {call.id}")
        if result_status(result, call.name) == ToolResultStatus.UNKNOWN:
            reason = (
                "Empty tool result without success evidence"
                if decode_result(result) in (None, "")
                else "Invalid or unconfirmed tool result"
            )
            raise EvaluationEvidenceError(
                f"{reason}: {call.name} ({call.id})"
            )
        visible = next((t for t in deliveries[call.id] if t > result_tick), None)
        if call.requestor == "user":
            # User tools are synchronously returned to the simulator.
            visible = result_tick + 1
        delivery_status = (
            "sent"
            if visible is not None
            else "skipped"
            if any(t > result_tick for t in skipped_deliveries[call.id])
            else "unknown"
        )
        evidence.append(
            CallEvidence(call, call_tick, result_tick, result, visible, delivery_status)
        )
    return evidence


def collect_message_evidence(messages) -> list[CallEvidence]:
    """In half duplex a ToolMessage is the agent's explicit next observation."""
    ticks = []
    for index, message in enumerate(messages):
        tick = Tick(tick_id=index, timestamp="2000-01-01T00:00:00")
        if isinstance(message, AssistantMessage):
            tick.agent_tool_calls = message.tool_calls or []
        elif isinstance(message, UserMessage):
            tick.user_tool_calls = message.tool_calls or []
        results = (
            message.tool_messages
            if isinstance(message, MultiToolMessage)
            else [message]
        )
        for result in results:
            if isinstance(result, ToolMessage):
                (
                    tick.agent_tool_results
                    if result.requestor == "assistant"
                    else tick.user_tool_results
                ).append(result)
        ticks.append(tick)
    return [
        replace(e, visible_tick=e.result_tick + 1) for e in collect_tick_evidence(ticks)
    ]


# Only vehicle-local observations with stable, explicit field semantics.
# Do not use golden/initial DB values as observations.
STATE_READ_TOOLS = frozenset(
    {
        "get_driving_context",
        "get_climate_settings",
        "get_vehicle_window_positions",
        "get_sunroof_and_sunshade_position",
        "get_exterior_lights_status",
    }
)


def observed_vehicle_fields(evidence: CallEvidence) -> dict[str, Any]:
    if not evidence.successful or evidence.call.name not in STATE_READ_TOOLS:
        return {}
    data = decode_result(evidence.result)
    payload = data.get("result") if isinstance(data, dict) else None
    if not isinstance(payload, dict):
        return {}
    return {
        f"vehicle.{key}": value
        for key, value in payload.items()
        if isinstance(value, (str, bool, int, float))
        and value != "unknown"
        and not key.endswith("_display")
    }
