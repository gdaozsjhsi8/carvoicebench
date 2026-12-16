"""Transcript distribution with explicit input-audio provenance.

Input ASR is an offline view only. Provider audio time belongs to the input
sent during a tick, not to the new user chunk generated in that same tick.
"""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional


def get_proportional_text(
    transcript: str,
    total_duration: float,
    audio_played: float,
    start_char: int = 0,
) -> tuple[str, int]:
    """Get proportional text, maintaining a monotonic character cursor."""
    if total_duration == 0 or not transcript:
        return "", start_char
    ratio = min(1.0, audio_played / total_duration)
    end_char = max(start_char, math.ceil(ratio * len(transcript)))
    return transcript[start_char:end_char], end_char


def _valid_time(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _raw_data(tick: Any) -> dict:
    raw = getattr(tick.agent_chunk, "raw_data", None) if tick.agent_chunk else None
    return raw if isinstance(raw, dict) else {}


def _collect_transcripts_from_ticks(
    ticks: list,
) -> dict[tuple[str, str], tuple[float, float, str]]:
    """Join completed ASR and explicit bounds within the same session/item.

    Completion may precede the stop event. Missing IDs or bounds remain raw
    evidence; never replace them with simulator text or event arrival time.
    """
    pending: dict[tuple[str, str], dict] = {}
    for tick in ticks:
        raw = _raw_data(tick)
        events = raw.get("input_transcript_observations")
        if events is None:
            events = raw.get("events", [])
        if not isinstance(events, list):
            continue
        session = str(raw.get("session_generation", 0))
        for event in events:
            if not isinstance(event, dict):
                continue
            item_id = event.get("item_id")
            if not isinstance(item_id, str) or not item_id:
                continue
            item = pending.setdefault((session, item_id), {})
            kind = event.get("type")
            if kind == "input_audio_buffer.speech_started":
                item["start"] = event.get("audio_start_ms")
            elif kind == "input_audio_buffer.speech_stopped":
                item["end"] = event.get("audio_end_ms")
            elif kind == "conversation.item.input_audio_transcription.completed":
                item["text"] = event.get("transcript")

    transcripts = {}
    for key, item in pending.items():
        start, end, text = item.get("start"), item.get("end"), item.get("text")
        if (
            _valid_time(start)
            and _valid_time(end)
            and end > start
            and isinstance(text, str)
            and text
        ):
            transcripts[key] = (start, end, text)
    return transcripts


@dataclass(frozen=True)
class _InputWindow:
    start: float
    end: float
    source_tick_id: Optional[int]


def _input_windows(ticks: list) -> tuple[dict, dict, int]:
    """Read saved input provenance without guessing from legacy text records.

    No guessing from matching text or ASR arrival time. A missing source in a
    new annotation means generated silence. An invalid annotation is a hole,
    not permission to fall back to a different user utterance.
    """
    by_id = {tick.tick_id: tick for tick in ticks}
    windows: dict[str, list[_InputWindow]] = defaultdict(list)
    legacy_count = 0
    if len(by_id) != len(ticks):
        return {}, {}, legacy_count
    for tick in ticks:
        raw = _raw_data(tick)
        start = raw.get("cumulative_user_audio_at_tick_start_ms")
        duration = raw.get("audio_sent_duration_ms")
        if not (_valid_time(start) and _valid_time(duration) and duration > 0):
            continue
        if "input_audio_source_tick_id" in raw:
            if raw.get("input_audio_source_mapping_version") != 1:
                continue
            source_id = raw["input_audio_source_tick_id"]
            if source_id is not None and (
                not isinstance(source_id, int)
                or isinstance(source_id, bool)
                or source_id not in by_id
            ):
                continue
        else:
            # Legacy JSON excludes PCM payloads. is_audio/content alone cannot
            # prove whether audio was sent or the agent substituted silence.
            # Preserve ASR evidence, but do not invent transport provenance.
            legacy_count += 1
            continue
        session = str(raw.get("session_generation", 0))
        windows[session].append(_InputWindow(start, start + duration, source_id))
    for items in windows.values():
        items.sort(key=lambda item: (item.start, item.end))
    return dict(windows), by_id, legacy_count


def compute_proportional_user_transcripts(ticks: list) -> dict:
    """Map provider ASR to the user audio that was actually sent.

    This is duration-proportional, NOT word-level acoustic alignment. Each ASR
    item stays within its session and overlapping source frames. Uncovered,
    conflicting or speech-free intervals remain unaligned raw observations;
    no fallback dumps them onto the next/last utterance. Only user_transcript
    changes; diagnostics are returned for SimulationRun.info.
    """
    for tick in ticks:
        tick.user_transcript = None
    transcripts = _collect_transcripts_from_ticks(ticks)
    windows, by_id, legacy_count = _input_windows(ticks)
    diagnostics = {
        "version": 1,
        "method": "source_audio_overlap_proportional_not_word_alignment",
        "legacy_unmapped_input_windows": legacy_count,
        "bounded_asr_items": len(transcripts),
        "aligned_items": 0,
        "unaligned_items": [],
    }
    parts: dict[int, list[str]] = defaultdict(list)
    for (session, item_id), (start, end, text) in sorted(
        transcripts.items(), key=lambda pair: (pair[0][0], pair[1][0], pair[0][1])
    ):
        candidates = [
            window
            for window in windows.get(session, [])
            if window.start < end and window.end > start
        ]
        cursor = start
        speech = []
        reason = None
        for window in candidates:
            left, right = max(start, window.start), min(end, window.end)
            if left > cursor + 1e-6:
                reason = "missing_input_audio_mapping"
                break
            if left < cursor - 1e-6:
                reason = "overlapping_input_audio_mappings"
                break
            cursor = right
            source = by_id.get(window.source_tick_id)
            user = source.user_chunk if source is not None else None
            # Audio without a visible script-text fragment still counts.
            if user is not None and user.contains_speech:
                speech.append((source.tick_id, right - left))
        if reason is None and cursor < end - 1e-6:
            reason = "missing_input_audio_mapping"
        if reason is None and not speech:
            reason = "no_overlapping_source_speech"
        if reason:
            diagnostics["unaligned_items"].append(
                {
                    "session_generation": session,
                    "item_id": item_id,
                    "start_ms": start,
                    "end_ms": end,
                    "reason": reason,
                }
            )
            continue
        total = sum(duration for _, duration in speech)
        elapsed, position = 0.0, 0
        for index, (source_id, duration) in enumerate(speech):
            elapsed += duration
            next_position = (
                len(text)
                if index == len(speech) - 1
                else min(len(text), math.floor(elapsed / total * len(text)))
            )
            if next_position > position:
                parts[source_id].append(text[position:next_position])
            position = next_position
        diagnostics["aligned_items"] += 1
    for source_id, text_parts in parts.items():
        by_id[source_id].user_transcript = " ".join(text_parts)
    return diagnostics
