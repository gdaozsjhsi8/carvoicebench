"""Deterministic matching for task-level scripted interruption plans."""

import unicodedata
from typing import Optional

from tau2.data_model.message import ParticipantMessageBase, ToolCall
from tau2.data_model.tasks import (
    ScriptedInterruptionCondition,
    ScriptedInterruptionTrigger,
    ScriptedUserBranch,
    ScriptedUserTurn,
)


def normalize_trigger_text(text: str) -> str:
    """Normalize transcript text while preserving letters, digits, and CJK text."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _keyword_occurs_in_text(keyword: str, text: str) -> bool:
    """Match semantic text normally and punctuation-only anchors literally."""
    normalized_keyword = normalize_trigger_text(keyword)
    if normalized_keyword:
        return normalized_keyword in normalize_trigger_text(text)
    literal_keyword = unicodedata.normalize("NFKC", keyword).casefold()
    literal_text = unicodedata.normalize("NFKC", text).casefold()
    return literal_keyword in literal_text


def _agent_requests_user_input(text: str) -> bool:
    """Recognize an actual user-directed clarification/confirmation request.

    Scripted intent-change tasks must not treat statements such as "我先确认
    一下车辆状态" as a request for the user to restate the replacement intent.
    This deterministic classifier deliberately requires an interrogative form or
    an explicit user-directed request; a bare occurrence of words like "确认" is
    insufficient.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    compact = "".join(normalized.split())
    interrogative_markers = (
        "是否",
        "能否",
        "可否",
        "能不能",
        "可不可以",
        "要不要",
        "需不需要",
        "哪个",
        "哪一个",
        "哪条",
        "哪一侧",
        "哪里",
        "多少",
        "几档",
        "什么",
        "怎么",
        "如何",
    )
    explicit_requests = (
        "请问",
        "请确认",
        "请确认是否",
        "请确认一下是否",
        "麻烦确认",
        "麻烦确认是否",
        "需要您确认",
        "需要你确认",
        "请告知",
        "麻烦告知",
        "请提供",
        "麻烦提供",
        "请指定",
        "麻烦指定",
        "请选择",
        "麻烦选择",
    )
    if any(marker in compact for marker in explicit_requests):
        return True
    return ("?" in compact or "？" in compact) and any(
        marker in compact for marker in interrogative_markers
    )


def _collect_current_speech_transcript(
    messages: list[ParticipantMessageBase],
) -> str:
    """Collect transcript belonging to the current uninterrupted speech segment."""
    transcript_parts: list[str] = []
    for message in reversed(messages):
        if not message.contains_speech:
            break
        if message.content:
            transcript_parts.append(message.content)
    return "".join(reversed(transcript_parts))


def _dict_contains(actual: object, expected: object) -> bool:
    """Check whether *actual* recursively contains the expected stable subset."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _dict_contains(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return actual == expected
    return actual == expected


_REAR_POSITION_ALIASES = {
    "DRIVER_REAR": "LEFT_REAR",
    "LEFT_REAR": "LEFT_REAR",
    "PASSENGER_REAR": "RIGHT_REAR",
    "RIGHT_REAR": "RIGHT_REAR",
}


def _tool_arguments_contain(
    tool_name: str,
    actual: object,
    expected: object,
) -> bool:
    """Match a tool-argument subset, including documented rear-position aliases.

    Car tools accept both vehicle-relative (``DRIVER_REAR`` /
    ``PASSENGER_REAR``) and physical-side (``LEFT_REAR`` / ``RIGHT_REAR``)
    names. They control the same reading light/window, so a scripted trigger
    must not miss a completed replacement intent merely because the agent used
    the other supported spelling.
    """
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return _dict_contains(actual, expected)

    for key, expected_value in expected.items():
        if key not in actual:
            return False
        actual_value = actual[key]
        if (
            tool_name in {"set_reading_light", "open_close_window"}
            and key in {"position", "window"}
            and isinstance(actual_value, str)
            and isinstance(expected_value, str)
        ):
            if (
                _REAR_POSITION_ALIASES.get(actual_value, actual_value)
                != _REAR_POSITION_ALIASES.get(expected_value, expected_value)
            ):
                return False
            continue
        if not _dict_contains(actual_value, expected_value):
            return False
    return True


def _collect_observations(
    messages: list[ParticipantMessageBase],
    cumulative_observed_tool_calls: Optional[list[ToolCall]] = None,
) -> tuple[str, list[ToolCall]]:
    """Collect audible agent transcript and structured tool calls for one stage."""
    transcript_parts: list[str] = []
    tool_calls: list[ToolCall] = list(cumulative_observed_tool_calls or [])
    for message in messages:
        if message.content:
            transcript_parts.append(message.content)
        if message.observed_tool_calls:
            tool_calls.extend(message.observed_tool_calls)
    return "".join(transcript_parts), tool_calls


def condition_matches(
    condition: ScriptedInterruptionCondition,
    *,
    agent_transcript: str,
    observed_tool_calls: list[ToolCall],
    task_elapsed_seconds: float,
    stage_elapsed_seconds: float,
) -> bool:
    """Evaluate one scripted condition without an LLM or wall-clock time."""
    if condition.type == "agent_requests_user_input":
        return _agent_requests_user_input(agent_transcript)

    if condition.type in {
        "agent_speech_contains",
        "agent_speech_not_contains",
    }:
        keyword_results = [
            _keyword_occurs_in_text(keyword, agent_transcript)
            for keyword in condition.keywords
        ]
        if condition.type == "agent_speech_not_contains":
            return not any(keyword_results)
        if condition.keyword_match == "all":
            return all(keyword_results)
        return any(keyword_results)

    if condition.type == "agent_tool_called":
        for tool_call in observed_tool_calls:
            if tool_call.name != condition.tool_name:
                continue
            if condition.tool_arguments is None or _tool_arguments_contain(
                tool_call.name, tool_call.arguments, condition.tool_arguments
            ):
                return True
        return False

    elapsed_seconds = (
        task_elapsed_seconds
        if condition.time_reference == "task_start"
        else stage_elapsed_seconds
    )
    return elapsed_seconds >= (condition.seconds or 0.0)


def trigger_matches(
    trigger: ScriptedInterruptionTrigger,
    *,
    messages: list[ParticipantMessageBase],
    cumulative_observed_tool_calls: Optional[list[ToolCall]] = None,
    agent_is_speaking: bool,
    agent_speech_seconds: float = 0.0,
    remaining_agent_speech_seconds: float = 0.0,
    agent_silence_seconds: float = 0.0,
    task_elapsed_seconds: float,
    stage_elapsed_seconds: float,
) -> bool:
    """Evaluate a trigger, using current speech for continuous-speech policies."""
    if trigger.require_agent_speaking and not agent_is_speaking:
        return False
    if (
        trigger.require_agent_speaking
        and agent_speech_seconds < trigger.minimum_agent_speech_seconds
    ):
        return False
    if (
        trigger.require_agent_speaking
        and remaining_agent_speech_seconds
        < trigger.minimum_remaining_agent_speech_seconds
    ):
        return False
    if trigger.wait_for_agent_silence:
        if agent_is_speaking:
            return False
        if agent_silence_seconds < trigger.minimum_agent_silence_seconds:
            return False

    agent_transcript, observed_tool_calls = _collect_observations(
        messages,
        cumulative_observed_tool_calls,
    )
    if (
        trigger.require_agent_speaking
        and trigger.minimum_agent_speech_seconds > 0
    ):
        agent_transcript = _collect_current_speech_transcript(messages)
    results = [
        condition_matches(
            condition,
            agent_transcript=agent_transcript,
            observed_tool_calls=observed_tool_calls,
            task_elapsed_seconds=task_elapsed_seconds,
            stage_elapsed_seconds=stage_elapsed_seconds,
        )
        for condition in trigger.conditions
    ]
    if trigger.operator == "all":
        return all(results)
    return any(results)


def matching_condition_types(
    trigger: ScriptedInterruptionTrigger,
    *,
    messages: list[ParticipantMessageBase],
    cumulative_observed_tool_calls: Optional[list[ToolCall]] = None,
    task_elapsed_seconds: float,
    stage_elapsed_seconds: float,
) -> list[str]:
    """Return the configured condition types currently satisfied by observations."""
    agent_transcript, observed_tool_calls = _collect_observations(
        messages,
        cumulative_observed_tool_calls,
    )
    return [
        condition.type
        for condition in trigger.conditions
        if condition_matches(
            condition,
            agent_transcript=agent_transcript,
            observed_tool_calls=observed_tool_calls,
            task_elapsed_seconds=task_elapsed_seconds,
            stage_elapsed_seconds=stage_elapsed_seconds,
        )
    ]


def select_scripted_branch(
    turn: ScriptedUserTurn,
    *,
    messages: list[ParticipantMessageBase],
    cumulative_observed_tool_calls: Optional[list[ToolCall]] = None,
    agent_is_speaking: bool,
    agent_speech_seconds: float = 0.0,
    remaining_agent_speech_seconds: float = 0.0,
    agent_silence_seconds: float = 0.0,
    task_elapsed_seconds: float,
    stage_elapsed_seconds: float,
    allow_spoken_branches: bool = True,
) -> Optional[ScriptedUserBranch]:
    """Select a matching branch, preferring semantic completion over timeout.

    Elapsed-time fallbacks are safety valves for a deadlocked stage.  They must
    never win over an already-observed tool/speech/request condition merely
    because both become true on the same tick.  Evaluate non-time branches in
    authored order first, then consider elapsed-time fallbacks.
    """
    ordered_branches = sorted(
        enumerate(turn.branches),
        key=lambda item: (
            all(
                condition.type == "elapsed_time"
                for condition in item[1].trigger.conditions
            ),
            item[0],
        ),
    )
    for _, branch in ordered_branches:
        if (
            (branch.utterance is not None or branch.utterance_generation == "llm")
            and not allow_spoken_branches
        ):
            continue
        if trigger_matches(
            branch.trigger,
            messages=messages,
            cumulative_observed_tool_calls=cumulative_observed_tool_calls,
            agent_is_speaking=agent_is_speaking,
            agent_speech_seconds=agent_speech_seconds,
            remaining_agent_speech_seconds=remaining_agent_speech_seconds,
            agent_silence_seconds=agent_silence_seconds,
            task_elapsed_seconds=task_elapsed_seconds,
            stage_elapsed_seconds=stage_elapsed_seconds,
        ):
            return branch
    return None
