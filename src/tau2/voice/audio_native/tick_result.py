"""Provider-agnostic tick result classes for discrete-time audio native interaction.

This module provides the core data structures for tick-based full-duplex simulation:
- UtteranceTranscript: Tracks audio/text for proportional distribution
- TickResult: Contains all events and audio for a single tick

These classes are provider-agnostic and used by DiscreteTimeAudioNativeAgent
regardless of the underlying provider (OpenAI, Gemini, etc.).
"""

from enum import Enum
from typing import Any, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from tau2.config import DEFAULT_AUDIO_SAMPLE_RATE, PCM_S16LE_SILENCE
from tau2.data_model.message import ToolCall
from tau2.voice.utils.transcript_utils import get_proportional_text


class UtteranceTranscript(BaseModel):
    """Tracks transcript for one utterance, distributing text proportionally.

    As audio streams in, we track total audio bytes and transcript text.
    When playing back, we distribute transcript proportionally across audio.

    This allows showing text at roughly the same rate as speech, even when
    audio and text arrive at different rates from the API.
    """

    model_config = ConfigDict(frozen=False)

    item_id: str
    audio_bytes_received: int = 0
    transcript_received: str = ""
    audio_bytes_played: int = 0
    transcript_chars_shown: int = 0
    # Receiving a final event stops deltas; only an accepted final text is a
    # stable character timeline for mapping audio that contains playback gaps.
    transcript_finalized: bool = False
    transcript_final_accepted: bool = False
    visible_char_limit: Optional[int] = None
    audio_complete: bool = False
    # Enabled only after queued PCM is removed from the middle of a stream.
    # Byte offsets stay in the received PCM timeline before playback cuts.
    audio_discarded_ranges: List[Tuple[int, int]] = Field(default_factory=list)
    audio_played_ranges: List[Tuple[int, int]] = Field(default_factory=list)
    text_shown_ranges: List[Tuple[int, int]] = Field(default_factory=list)
    playback_byte_cursor: int = 0

    @staticmethod
    def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        merged: List[Tuple[int, int]] = []
        for start, end in sorted(ranges):
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def discard_queued_audio(self, num_bytes: int) -> None:
        """Record a removed queue tail without compressing the source timeline."""
        if num_bytes <= 0:
            return
        if not self.audio_discarded_ranges:
            self.audio_played_ranges = (
                [(0, self.audio_bytes_played)] if self.audio_bytes_played else []
            )
            self.text_shown_ranges = (
                [(0, self.transcript_chars_shown)]
                if self.transcript_chars_shown else []
            )
            self.playback_byte_cursor = self.audio_bytes_played
        start = self.audio_bytes_received - num_bytes
        if start < self.playback_byte_cursor:
            raise ValueError("Queued audio discard overlaps already played PCM")
        self.audio_discarded_ranges = self._merge_ranges(
            self.audio_discarded_ranges + [(start, self.audio_bytes_received)]
        )

    def matches_visible_text(self, text: str) -> bool:
        """A final transcript may change unshown gaps, never heard text."""
        if not self.audio_discarded_ranges:
            return text.startswith(
                self.transcript_received[: self.transcript_chars_shown]
            )
        return all(
            text[start:end] == self.transcript_received[start:end]
            for start, end in self.text_shown_ranges
        )

    def accept_final_transcript(self, text: str) -> bool:
        """Accept a complete, consistent character timeline, retaining evidence.

        A missing/empty or conflicting final cannot authorize new gap mapping.
        Keep the previous text for audit; raw final events are recorded by the
        adapter even when rejected. A later consistent final can recover it.
        """
        self.transcript_finalized = True
        self.transcript_final_accepted = False
        if not text or not self.matches_visible_text(text):
            return False
        self.transcript_received = text
        self.transcript_final_accepted = True
        return True

    def _transcript_for_discontinuous_audio(self, num_bytes: int) -> str:
        cursor = self.playback_byte_cursor
        remaining = num_bytes
        played = []
        for start, end in self.audio_discarded_ranges:
            if not remaining:
                break
            if end <= cursor:
                continue
            size = min(remaining, max(0, start - cursor))
            if size:
                played.append((cursor, cursor + size))
                cursor += size
                remaining -= size
            if cursor >= start:
                cursor = end
        if remaining:
            played.append((cursor, cursor + remaining))
            cursor += remaining
        self.playback_byte_cursor = cursor
        self.audio_played_ranges = self._merge_ranges(self.audio_played_ranges + played)
        # Either a moving audio total or incomplete text shifts the gap's
        # character boundaries. Both completion signals must be reliable.
        if (
            not self.audio_complete
            or not self.transcript_final_accepted
            or not self.audio_bytes_received
        ):
            return ""
        parts = []
        newly_shown = []
        for left, right in self.audio_played_ranges:
            _, start = get_proportional_text(
                self.transcript_received, self.audio_bytes_received, left
            )
            _, end = get_proportional_text(
                self.transcript_received, self.audio_bytes_received, right
            )
            for shown_start, shown_end in self.text_shown_ranges:
                if shown_end <= start:
                    continue
                if shown_start >= end:
                    break
                if shown_start > start:
                    newly_shown.append((start, shown_start))
                    parts.append(self.transcript_received[start:shown_start])
                start = max(start, shown_end)
            if start < end:
                newly_shown.append((start, end))
                parts.append(self.transcript_received[start:end])
        self.text_shown_ranges = self._merge_ranges(self.text_shown_ranges + newly_shown)
        self.transcript_chars_shown += sum(end - start for start, end in newly_shown)
        return " ".join(parts)

    def freeze_visible_prefix(self, pending_played_bytes: int = 0) -> None:
        """Freeze the known heard prefix at an interruption boundary.

        A later cumulative transcript is not a word-alignment for truncated
        audio. Keep it as evidence, but never infer additional heard words
        from a denominator that excludes cancelled or not-yet-arrived PCM.
        """
        if self.audio_complete:
            return
        _, limit = get_proportional_text(
            self.transcript_received,
            self.audio_bytes_received,
            self.audio_bytes_played + pending_played_bytes,
            self.transcript_chars_shown,
        )
        if self.visible_char_limit is not None:
            limit = min(limit, self.visible_char_limit)
        self.visible_char_limit = max(self.transcript_chars_shown, limit)

    def add_audio(self, num_bytes: int) -> None:
        """Track audio bytes received for this utterance."""
        if num_bytes > 0 and self.audio_complete:
            # More PCM after audio.done contradicts the presumed stable
            # denominator. Preserve already visible text, but require another
            # completion before deriving any new late text from this stream.
            self.audio_complete = False
            self.visible_char_limit = self.transcript_chars_shown
        self.audio_bytes_received += num_bytes

    def mark_audio_complete(self) -> None:
        """A stream-specific audio.done establishes a stable denominator."""
        self.audio_complete = True
        self.visible_char_limit = None

    def add_transcript(self, text: str) -> None:
        """Track transcript text received for this utterance."""
        if not self.transcript_finalized:
            self.transcript_received += text

    def get_transcript_for_audio(self, audio_bytes_to_play: int) -> str:
        """Get proportional transcript text for this audio chunk."""
        self.audio_bytes_played += audio_bytes_to_play

        if self.audio_discarded_ranges:
            return self._transcript_for_discontinuous_audio(audio_bytes_to_play)

        if self.audio_bytes_received == 0 or not self.transcript_received:
            return ""

        start = self.transcript_chars_shown
        _, end = get_proportional_text(
            transcript=self.transcript_received,
            total_duration=self.audio_bytes_received,
            audio_played=self.audio_bytes_played,
            start_char=self.transcript_chars_shown,
        )
        if self.visible_char_limit is not None:
            end = min(end, self.visible_char_limit)
        self.transcript_chars_shown = max(start, end)
        return self.transcript_received[start : self.transcript_chars_shown]


class TickResult(BaseModel):
    """Events and audio collected during a single tick.

    This class is provider-agnostic and tracks both RAW and PADDED audio:

    RAW AUDIO (actual audio received from API):
        - agent_audio_chunks: Raw chunks with provider item IDs when exposed;
          providers that omit item IDs may use an internal audio-stream key
        - agent_audio_data: Property that joins raw chunks
        - agent_audio_bytes: Property for raw byte count

    PADDED AUDIO (for simulation playback):
        - get_played_agent_audio(): Returns exactly bytes_per_tick bytes,
          padded with silence if needed

    Use raw audio to detect if agent actually spoke (agent_audio_bytes > 0).
    Use padded audio for time-aligned simulation output.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # --- Tick identification ---
    tick_number: int = Field(description="1-indexed tick number")

    # --- User audio submitted this tick ---
    # Historical audio_sent_* fields define the logical evaluation timeline.
    # With an independent media clock they measure enqueued source PCM, not
    # remote receipt; actual local handoffs have separate frame evidence.
    input_audio_delivery_mode: str = "tick_transport"
    audio_enqueued_bytes: int | None = None
    input_media_frames: List[dict[str, Any]] = Field(default_factory=list)
    media_clock_statistics: dict[str, Any] = Field(default_factory=dict)

    audio_sent_bytes: int = Field(description="User PCM bytes submitted this tick; queued for continuous media")
    audio_sent_duration_ms: float = Field(
        description="Logical duration of submitted user PCM (ms), not remote receipt"
    )
    user_audio_data: bytes = Field(
        default=b"",
        description="Raw user audio bytes sent this tick",
        exclude=True,  # Exclude from serialization due to large size
    )

    # --- Events received this tick ---
    # Provider-agnostic: stores raw events from any provider
    events: List[Any] = Field(
        default_factory=list,
        description="All API events received during this tick (provider-specific types)",
        exclude=True,  # Exclude from serialization (may contain bytes)
    )

    # --- VAD events (provider-agnostic) ---
    # Normalized VAD event types detected this tick:
    #   - "speech_started": User started speaking (OpenAI/xAI/Nova)
    #   - "speech_stopped": User stopped speaking (OpenAI/xAI/Nova)
    #   - "interrupted": User interrupted agent (Gemini)
    vad_events: List[str] = Field(
        default_factory=list,
        description="VAD event types this tick: 'speech_started', 'speech_stopped', 'interrupted'",
    )
    provider_event_types: List[str] = Field(
        default_factory=list,
        description=(
            "Provider event type names observed in this tick. Retained in "
            "serialized tick logs for latency diagnosis even when full raw "
            "provider events are excluded."
        ),
    )
    tool_call_observations: List[dict[str, Any]] = Field(default_factory=list)
    transcript_observations: List[dict[str, Any]] = Field(default_factory=list)
    transcript_catch_up: bool = Field(
        default=False,
        description=(
            "Text released by the playback policy without current speech, "
            "including quiet PCM in a continuous stream; not new audible speech."
        ),
    )
    tool_output_errors: List[dict[str, Any]] = Field(
        default_factory=list,
        description="Completed tool outputs that cannot be executed; not repaired calls.",
    )
    interaction_config: Optional[dict[str, Any]] = None
    ignored_lifecycle_event_ids: set[int] = Field(default_factory=set, exclude=True)
    output_generation_boundary_event_ids: set[int] = Field(default_factory=set, exclude=True)
    provider_control_events: List[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Provider control-plane events recorded by the adapter. Each item "
            "contains action, phase (scheduled/sent/confirmed/failed/timeout/"
            "local_applied), and "
            "the response/item/content identifiers when known."
        ),
    )
    timing_events: List[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Deterministic simulation-time records for received, played, "
            "discarded, transcribed, and interruption audio events. Provider "
            "records may additionally include observed_at_tick_ms and "
            "text_chars."
        ),
    )
    # These identifiers are internal correlation data. They are never sent to
    # a provider and are intentionally separate from simulator annotations.
    session_generation: int = Field(default=0, ge=0)
    user_turn_id: Optional[int] = Field(default=None, ge=1)
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = Field(default=None, ge=0)
    audio_stream_id: Optional[str] = Field(
        default=None,
        description=(
            "Internal audio-stream correlation key. This is separate from "
            "provider response_id/item_id and is used when a provider omits "
            "item IDs on audio deltas."
        ),
    )
    provider_event_observed_at_tick_ms: Optional[int] = Field(
        default=None,
        description=(
            "Observed offset of the latest provider event processed within "
            "this tick. Individual timing_events may carry their own offset; "
            "this summary is local metadata and is never sent to a provider."
        ),
    )
    tool_call_ids: List[str] = Field(default_factory=list)
    simulator_event_kind: Optional[str] = Field(
        default=None,
        description=(
            "Offline simulator annotation only. This field is populated after "
            "the PCM has been sent and must never be used for provider control."
        ),
    )
    simulator_event_source: Optional[str] = Field(default=None)
    user_turn_committed: bool = Field(
        default=False,
        description=(
            "True when this tick explicitly committed the final user audio "
            "buffer to a provider that supports client-side turn finalization."
        ),
    )

    # --- Tool calls extracted this tick ---
    # Provider-agnostic: adapters populate this from their specific event types
    tool_calls: List[ToolCall] = Field(
        default_factory=list,
        description="Tool calls detected during this tick",
    )

    # --- Raw agent audio (unpadded) ---
    # These store the actual audio received from the API, without padding.
    # Use these to detect if agent actually spoke.
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]] = Field(
        default_factory=list,
        description=(
            "Raw audio chunks from agent: (data, provider item_id or an "
            "internal audio_stream_id). A provider must never substitute "
            "response_id into this field when item_id is absent."
        ),
        exclude=True,
        # Exclude from serialization due to large size
    )
    buffered_agent_audio_duration_ms: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Duration of provider audio already buffered for playback after "
            "this tick. This is a conservative lower bound on remaining agent "
            "audio, not a prediction of audio that has not arrived yet."
        ),
    )
    total_buffered_agent_audio_duration_ms: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Total duration of all provider audio buffered after this tick, "
            "including later utterance/item IDs."
        ),
    )
    agent_output_done: bool = Field(
        default=False,
        description=(
            "True when the provider signalled that the current agent audio/turn "
            "output is complete. Buffered audio may still remain to be played."
        ),
    )
    agent_output_generation: int = Field(
        default=0,
        ge=0,
        description=(
            "Monotonic provider-response generation observed by the adapter. "
            "Used to distinguish a pre-tool response from its continuation."
        ),
    )
    agent_output_done_generation: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Response generation completed during this tick, if any. The "
            "corresponding buffered PCM may still need to be played."
        ),
    )

    contains_speech_override: Optional[bool] = None
    continuous_voice_stream: bool = False
    backend_work_pending: bool = False

    # --- Transcript ---
    proportional_transcript: str = Field(
        default="",
        description="Transcript text proportional to audio played this tick",
    )

    # --- Interruption tracking ---
    was_truncated: bool = Field(
        default=False, description="True if agent was interrupted this tick"
    )
    playback_truncation_applied: bool = Field(
        default=False,
        description="Old queued PCM was already cut; do not cut successor PCM again.",
    )
    truncated_audio_bytes: int = Field(
        default=0, description="Bytes of agent audio discarded due to interruption"
    )
    truncated_audio_streams: List[dict[str, Any]] = Field(
        default_factory=list,
        description="Evaluator evidence: actual discarded PCM by local item/content stream; no playback control.",
    )
    agent_audio_received_bytes: int = Field(default=0, ge=0)
    agent_audio_played_bytes: int = Field(default=0, ge=0)
    agent_audio_discarded_bytes: int = Field(default=0, ge=0)
    skip_item_id: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Item ID to skip audio from after truncation",
    )

    # --- Tick-based interruption info (for accurate timing) ---
    interruption_audio_start_ms: Optional[int] = Field(
        default=None,
        description="Position in cumulative user audio buffer where interruption was detected",
    )
    cumulative_user_audio_at_tick_start_ms: int = Field(
        default=0,
        description="Cumulative user audio sent to API before this tick started (ms)",
    )
    bytes_per_tick: int = Field(
        default=0,
        description="Expected audio bytes per tick. Required for get_played_agent_audio()",
    )
    bytes_per_second: int = Field(
        default=DEFAULT_AUDIO_SAMPLE_RATE * 2,
        description="Audio bytes per second (sample_rate * bytes_per_sample). "
        "Used for duration calculations. Default is 32000 (16kHz PCM16).",
    )

    # --- Timing info ---
    tick_sim_duration_ms: float = Field(
        default=0.0, description="Simulated audio duration for this tick (ms)"
    )

    # --- Silence byte for padding (provider/format-specific) ---
    silence_byte: bytes = Field(
        default=PCM_S16LE_SILENCE,
        description="Silence frame used for audio padding. Default is PCM16 zero.",
        exclude=True,
    )

    # =========================================================================
    # RAW AUDIO PROPERTIES (unpadded - use for speech detection)
    # =========================================================================

    def get_input_transcript_observations(self) -> List[dict[str, Any]]:
        """Retain compact provider ASR evidence without serializing raw audio.

        Called at the agent-message recording boundary, after provider traffic
        has completed. These observations are never used for provider control
        or simulator prompts. Missing IDs/bounds stay missing (not inferred
        from the simulator's script or its interruption/backchannel labels).
        """
        event_types = {
            "input_audio_transcription",  # Gemini SDK transcription event.
            "session.input_transcript.delta",
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "conversation.item.input_audio_transcription.started",
            "conversation.item.input_audio_transcription.delta",
            "conversation.item.input_audio_transcription.completed",
            "conversation.item.input_audio_transcription.failed",
        }
        fields = (
            "type",
            "event_id",
            "item_id",
            "content_index",
            "audio_start_ms",
            "audio_end_ms",
            "start_ms",
            "end_ms",
            "transcript",
            "delta",
        )
        observations = []
        for event in self.events:
            event_type = (
                event.get("type")
                if isinstance(event, dict)
                else getattr(event, "type", None)
            )
            if event_type not in event_types:
                continue
            observation = {}
            for key in fields:
                value = (
                    event.get(key)
                    if isinstance(event, dict)
                    else getattr(event, key, None)
                )
                if isinstance(value, (str, int, float, bool)):
                    observation[key] = value
            observations.append(observation)
        return observations

    @property
    def has_provider_activity(self) -> bool:
        """True if any non-timeout events were received this tick.

        Use this to detect provider stalls - if has_provider_activity is False
        for multiple consecutive ticks, the provider may be unresponsive.

        This works across all providers by checking for events with type != "timeout".
        Timeout events are synthetic events indicating no API events arrived during
        the tick's collection window.
        """
        for event in self.events:
            # Check both 'type' and 'event_type' for cross-provider compatibility
            # (most providers use 'type', but Nova uses 'event_type')
            event_type = getattr(event, "type", None) or getattr(
                event, "event_type", None
            )
            if event_type and event_type != "timeout":
                return True
        return False

    @property
    def item_ids(self) -> List[str]:
        """Get unique item_ids that contributed audio to this tick, in order.

        Returns the item_ids (utterance IDs) in the sequence they first appeared,
        with duplicates removed. Multiple audio delta chunks from the same utterance
        will only appear once.
        """
        seen = set()
        result = []
        for _, item_id in self.agent_audio_chunks:
            if item_id and item_id not in seen:
                seen.add(item_id)
                result.append(item_id)
        return result

    @property
    def agent_audio_bytes(self) -> int:
        """Total bytes of raw (unpadded) agent audio received this tick."""
        return sum(len(data) for data, _ in self.agent_audio_chunks)

    @property
    def agent_audio_data(self) -> bytes:
        """Raw (unpadded) agent audio data. Use for speech detection."""
        return b"".join(data for data, _ in self.agent_audio_chunks)

    def record_provider_control(
        self,
        *,
        action: str,
        phase: str,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
        content_index: Optional[int] = None,
        detail: Optional[str] = None,
    ) -> None:
        """Record a provider control event without exposing simulator labels."""
        from tau2.voice.audio_native.interaction_config import control_evidence_scope

        event = {
            "action": action,
            "phase": phase,
            "evidence_scope": control_evidence_scope(phase),
            "session_generation": self.session_generation,
            "user_turn_id": self.user_turn_id,
            "response_id": response_id,
            "item_id": item_id,
            "content_index": content_index,
        }
        if detail:
            event["detail"] = detail
        self.provider_control_events.append(event)

    def record_timing_event(
        self,
        *,
        kind: str,
        sim_time_ms: Optional[int] = None,
        bytes_count: Optional[int] = None,
        text_chars: Optional[int] = None,
        item_id: Optional[str] = None,
        response_id: Optional[str] = None,
        content_index: Optional[int] = None,
        audio_stream_id: Optional[str] = None,
        observed_at_tick_ms: Optional[int] = None,
        source: str = "adapter",
        detail: Optional[str] = None,
        time_source: Optional[str] = None,
        time_precision: Optional[str] = None,
    ) -> None:
        """Record timing evidence without equating handler time with socket receipt.

        Legacy sim_time_ms values remain unchanged. Added provenance tells
        consumers which are provider offsets, tick estimates or mixed-clock
        estimates; these annotations do not change playback or scoring.
        """
        if time_source is None:
            time_source = (
                "simulation_tick_start"
                if sim_time_ms is None
                else "caller_simulation_time"
            )
        event: dict[str, Any] = {
            "kind": kind,
            "sim_time_ms": (
                self.cumulative_user_audio_at_tick_start_ms
                if sim_time_ms is None
                else max(0, int(sim_time_ms))
            ),
            "source": source,
            "sim_time_source": time_source,
            "sim_time_precision": time_precision
            or (
                "tick_approximation"
                if time_source == "simulation_tick_start"
                else "unspecified"
            ),
            "sim_time_clock": (
                "provider_input_audio"
                if time_source == "provider_audio_offset"
                else "mixed_simulation_and_monotonic"
                if time_source == "tick_start_plus_handler_offset"
                else "simulation_audio"
            ),
            "session_generation": self.session_generation,
            "user_turn_id": self.user_turn_id,
            "response_id": response_id,
            "item_id": item_id,
            "content_index": content_index,
            "audio_stream_id": audio_stream_id,
        }
        if bytes_count is not None:
            event["bytes"] = max(0, int(bytes_count))
        if text_chars is not None:
            event["text_chars"] = max(0, int(text_chars))
        if observed_at_tick_ms is not None:
            event["observed_at_tick_ms"] = max(0, int(observed_at_tick_ms))
            event["observed_time_source"] = (
                "event_handler_monotonic_offset_not_socket_receipt"
            )
        if detail:
            event["detail"] = detail
        self.timing_events.append(event)

    # =========================================================================
    # PADDED AUDIO METHOD (use for playback/stereo overlay)
    # =========================================================================

    def get_played_agent_audio(self) -> bytes:
        """Get agent audio for this tick, PADDED to exactly bytes_per_tick.

        Always returns exactly bytes_per_tick bytes with appropriate padding:
        - If agent was interrupted: audio up to interruption + silence padding at end
        - If agent started mid-tick: silence padding at beginning + audio
        - Normal case: audio (capped/padded to bytes_per_tick)

        Returns:
            Exactly bytes_per_tick bytes of audio.

        Raises:
            ValueError: If bytes_per_tick is not set (== 0).
        """
        if self.bytes_per_tick <= 0:
            raise ValueError(
                f"bytes_per_tick must be > 0, got {self.bytes_per_tick}. "
                "TickResult must be created with valid bytes_per_tick."
            )

        raw_audio = self.agent_audio_data

        def silence(num_bytes: int) -> bytes:
            if num_bytes <= 0:
                return b""
            repeats = (num_bytes + len(self.silence_byte) - 1) // len(self.silence_byte)
            return (self.silence_byte * repeats)[:num_bytes]

        if (
            self.was_truncated
            and not self.playback_truncation_applied
            and self.interruption_audio_start_ms is not None
        ):
            # Interruption case: return audio up to interruption point, pad at END
            tick_start_ms = self.cumulative_user_audio_at_tick_start_ms
            position_within_tick_ms = self.interruption_audio_start_ms - tick_start_ms

            # Clamp to valid range [0, tick_duration_ms]
            tick_duration_ms = (self.bytes_per_tick / self.bytes_per_second) * 1000
            position_within_tick_ms = max(
                0, min(position_within_tick_ms, tick_duration_ms)
            )

            # Calculate bytes played before interruption
            max_bytes = int(position_within_tick_ms * self.bytes_per_second / 1000)

            # Get audio up to interruption
            result = []
            current_total = 0
            for data, item_id in self.agent_audio_chunks:
                if current_total >= max_bytes:
                    break
                remaining = max_bytes - current_total
                result.append(data[:remaining])
                current_total += len(data[:remaining])
            played_audio = b"".join(result)

            # Pad with silence at END (agent was speaking, then stopped)
            if len(played_audio) < self.bytes_per_tick:
                padding = silence(self.bytes_per_tick - len(played_audio))
                played_audio = played_audio + padding

            return played_audio

        # Normal case (no interruption)
        if len(raw_audio) == 0:
            # No audio this tick - full silence
            return silence(self.bytes_per_tick)

        if len(raw_audio) >= self.bytes_per_tick:
            # Enough audio - return exactly bytes_per_tick
            return raw_audio[: self.bytes_per_tick]

        # Less audio than tick - need to pad
        # TODO: If we had info about when agent started speaking within tick,
        # we could pad at beginning. For now, assume agent started at tick start.
        padding = silence(self.bytes_per_tick - len(raw_audio))
        return raw_audio + padding

    def truncate_agent_audio(
        self,
        item_id: Optional[str],
        audio_start_ms: int,
        cumulative_user_audio_at_tick_start_ms: int,
        bytes_per_tick: int,
    ) -> int:
        """Mark truncation point using tick-based timing.

        Args:
            item_id: The item ID to skip future audio from.
            audio_start_ms: Cumulative position in user audio buffer where
                speech was detected.
            cumulative_user_audio_at_tick_start_ms: Cumulative user audio sent
                before this tick started.
            bytes_per_tick: Bytes per tick for calculating played audio.

        Returns:
            Bytes that were received but won't be 'played'.
        """
        self.was_truncated = True
        self.skip_item_id = item_id
        self.interruption_audio_start_ms = audio_start_ms
        self.cumulative_user_audio_at_tick_start_ms = (
            cumulative_user_audio_at_tick_start_ms
        )
        self.bytes_per_tick = bytes_per_tick

        # Keep only the real PCM before the interruption point.  The padded
        # result returned by ``get_played_agent_audio`` is deliberately not
        # used here: its silence padding is not provider audio and therefore
        # cannot count as played or retained bytes.
        tick_start_ms = cumulative_user_audio_at_tick_start_ms
        position_within_tick_ms = audio_start_ms - tick_start_ms
        tick_duration_ms = (bytes_per_tick / self.bytes_per_second) * 1000
        position_within_tick_ms = max(0, min(position_within_tick_ms, tick_duration_ms))
        max_bytes = int(position_within_tick_ms * self.bytes_per_second / 1000)

        received = self.agent_audio_bytes
        self.agent_audio_received_bytes += received
        original_chunks = self.agent_audio_chunks
        kept_chunks: list[Tuple[bytes, Optional[str]]] = []
        kept_bytes = 0
        for data, current_item_id in self.agent_audio_chunks:
            if kept_bytes >= max_bytes:
                break
            keep_len = min(len(data), max_bytes - kept_bytes)
            if keep_len > 0:
                kept_chunks.append((data[:keep_len], current_item_id))
                kept_bytes += keep_len
        # Observe exactly which segments lost PCM. skip_item_id is private
        # (not serialized) and may name only the last of several cut items.
        # This accounting does not change the original clipping algorithm.
        discarded_by_stream: dict[Optional[str], int] = {}
        for pcm, stream_id in original_chunks:
            discarded_by_stream[stream_id] = discarded_by_stream.get(
                stream_id, 0
            ) + len(pcm)
        for pcm, stream_id in kept_chunks:
            discarded_by_stream[stream_id] -= len(pcm)
        self.truncated_audio_streams.extend(
            {"stream_id": stream_id, "bytes": size}
            for stream_id, size in discarded_by_stream.items()
            if size > 0
        )
        self.agent_audio_chunks = kept_chunks
        self.playback_truncation_applied = True
        discarded = max(0, received - kept_bytes)
        self.truncated_audio_bytes += discarded
        return discarded

    def summary(self) -> str:
        """Generate a summary of this tick (timing shown separately after pause)."""
        event_counts: dict[str, int] = {}
        for event in self.events:
            event_type = type(event).__name__
            event_counts[event_type] = event_counts.get(event_type, 0) + 1

        parts = [f"Tick {self.tick_number}"]
        parts.append(
            f"  Sent: {self.audio_sent_bytes} bytes ({self.audio_sent_duration_ms:.0f}ms)"
        )
        parts.append(f"  Events: {len(self.events)}")
        for event_type, count in sorted(event_counts.items()):
            parts.append(f"    - {event_type}: {count}")
        if self.provider_event_types:
            parts.append(
                "  Provider event types: " + ", ".join(self.provider_event_types)
            )
        if self.user_turn_committed:
            parts.append("  User audio turn explicitly committed")
        if self.agent_audio_bytes > 0:
            received_ms = (self.agent_audio_bytes / self.bytes_per_second) * 1000
            played_bytes = len(self.get_played_agent_audio())
            played_ms = (played_bytes / self.bytes_per_second) * 1000
            if self.was_truncated:
                parts.append(
                    f"  Agent audio: {played_bytes} bytes ({played_ms:.0f}ms) played, "
                    f"{self.agent_audio_bytes} bytes ({received_ms:.0f}ms) received"
                )
            else:
                parts.append(
                    f"  Agent audio: {self.agent_audio_bytes} bytes ({received_ms:.0f}ms)"
                )
        if self.buffered_agent_audio_duration_ms > 0:
            parts.append(
                "  Buffered agent audio remaining: "
                f"{self.buffered_agent_audio_duration_ms:.0f}ms"
            )
        if (
            self.total_buffered_agent_audio_duration_ms
            > self.buffered_agent_audio_duration_ms
        ):
            parts.append(
                "  Total buffered agent audio remaining: "
                f"{self.total_buffered_agent_audio_duration_ms:.0f}ms"
            )
        if self.agent_output_done:
            parts.append(
                "  Agent output complete event received for generation "
                f"{self.agent_output_done_generation}"
            )
        if self.was_truncated:
            truncated_ms = (self.truncated_audio_bytes / self.bytes_per_second) * 1000
            parts.append(
                f"  ⚡ INTERRUPTED: {self.truncated_audio_bytes} bytes ({truncated_ms:.0f}ms) discarded"
            )
        # Show proportional transcript text for this tick's audio
        if self.proportional_transcript:
            transcript = self.proportional_transcript
            # Truncate long transcripts for display
            if len(transcript) > 100:
                display_text = transcript[:100] + "..."
            else:
                display_text = transcript
            # Show as a nicely formatted quote
            parts.append(f'  📝 Transcript: "{display_text}"')
        # Show tool calls if any
        if self.tool_calls:
            parts.append(f"  🔧 Tool calls: {len(self.tool_calls)}")
            for tc in self.tool_calls:
                parts.append(f"    - {tc.name}({tc.id})")
        return "\n".join(parts)


_AGENT_OUTPUT_START_EVENT_TYPES = {
    # OpenAI/Qwen/xAI response lifecycle.
    "response.created",
    # Compatibility fallback for deployments that omit response.created on a
    # tool-call-only response.
    "response.function_call_arguments.done",
    "response.output_item.added",
    "response.output_item.done",
    # Compatibility fallback for spoken responses without response.created.
    "response.output_audio.started",
    "response.output_audio.delta",
    "response.audio.delta",
    # Gemini has no dedicated response-created event in the normalized stream.
    "audio.delta",
    # Amazon Nova Sonic.
    "completionStart",
    "audioOutput",
    "tts_started",
    "tts_audio",
}

_AGENT_OUTPUT_DONE_EVENT_TYPES = {
    # OpenAI/Qwen/xAI: response-level completion is required so an audio item
    # followed by a function call cannot be mistaken for the final response.
    "response.done",
    # Gemini Live.
    "audio.done",
    # Amazon Nova Sonic.
    "completionEnd",
    "tts_completed",
}

_AGENT_OUTPUT_CANCEL_EVENT_TYPES = {
    "response.cancelled",
    "response.canceled",
    "interruption",
    "interrupted",
}


def agent_output_event_kind(event: Any) -> Optional[str]:
    """Normalize one provider event to an agent output lifecycle marker."""
    if isinstance(event, dict):
        event_type = event.get("type") or event.get("event_type")
        stop_reason = event.get("stop_reason") or event.get("stopReason")
        response_status = event.get("status")
        if response_status is None and isinstance(event.get("response"), dict):
            response_status = event["response"].get("status")
    else:
        event_type = getattr(event, "type", None) or getattr(event, "event_type", None)
        stop_reason = getattr(event, "stop_reason", None)
        response_status = getattr(event, "status", None)
        response = getattr(event, "response", None)
        if response_status is None and isinstance(response, dict):
            response_status = response.get("status")
    if isinstance(event_type, Enum):
        event_type = event_type.value
    if event_type in _AGENT_OUTPUT_START_EVENT_TYPES:
        return "start"
    if event_type == "response.done" and str(response_status or "").lower() in {
        "cancelled",
        "canceled",
        "failed",
    }:
        return "cancel"
    if event_type == "completionEnd" and str(stop_reason or "").upper() in {
        "INTERRUPTED",
        "CANCELLED",
        "CANCELED",
    }:
        return "cancel"
    if event_type in _AGENT_OUTPUT_CANCEL_EVENT_TYPES:
        return "cancel"
    if event_type in _AGENT_OUTPUT_DONE_EVENT_TYPES:
        return "done"
    return None


def has_agent_output_done_event(events: List[Any]) -> bool:
    """Return whether provider events mark the current agent output complete."""
    return any(agent_output_event_kind(event) == "done" for event in events)


# ---------------------------------------------------------------------------
# Shared helper functions used by multiple discrete-time adapters
# ---------------------------------------------------------------------------


def get_buffered_audio_duration_ms(
    buffered_chunks: List[Tuple[bytes, Optional[str]]],
    bytes_per_second: int,
    active_item_id: Optional[str],
) -> float:
    """Return buffered duration belonging to the active utterance when known."""
    if bytes_per_second <= 0:
        raise ValueError("bytes_per_second must be positive")
    buffered_bytes = 0
    for chunk_data, item_id in buffered_chunks:
        if active_item_id is not None and item_id != active_item_id:
            break
        buffered_bytes += len(chunk_data)
    return buffered_bytes / bytes_per_second * 1000


def buffer_excess_audio(
    result: TickResult,
    bytes_per_tick: int,
) -> List[Tuple[bytes, Optional[str]]]:
    """Cap *result.agent_audio_chunks* to *bytes_per_tick* bytes.

    Splits the chunk list into a "keep" portion (written back to
    ``result.agent_audio_chunks``) and an "excess" portion that is returned
    for the caller to buffer until the next tick.

    When ``result.was_truncated`` is True the excess is discarded instead
    (byte count added to ``result.truncated_audio_bytes``) and an empty list
    is returned.
    """
    if result.was_truncated and not result.playback_truncation_applied:
        total_bytes = 0
        keep_chunks: List[Tuple[bytes, Optional[str]]] = []
        discarded_bytes = 0

        for chunk_data, item_id in result.agent_audio_chunks:
            if total_bytes + len(chunk_data) <= bytes_per_tick:
                keep_chunks.append((chunk_data, item_id))
                total_bytes += len(chunk_data)
            else:
                space_left = bytes_per_tick - total_bytes
                if space_left > 0:
                    keep_chunks.append((chunk_data[:space_left], item_id))
                    discarded_bytes += len(chunk_data) - space_left
                else:
                    discarded_bytes += len(chunk_data)
                total_bytes = bytes_per_tick

        result.agent_audio_chunks = keep_chunks
        result.truncated_audio_bytes += discarded_bytes
        return []

    # Normal (non-truncated) case: buffer excess for next tick.
    total_bytes = 0
    keep_chunks: List[Tuple[bytes, Optional[str]]] = []
    buffer_chunks: List[Tuple[bytes, Optional[str]]] = []

    for chunk_data, item_id in result.agent_audio_chunks:
        if total_bytes + len(chunk_data) <= bytes_per_tick:
            keep_chunks.append((chunk_data, item_id))
            total_bytes += len(chunk_data)
        else:
            space_left = bytes_per_tick - total_bytes
            if space_left > 0:
                keep_chunks.append((chunk_data[:space_left], item_id))
                buffer_chunks.append((chunk_data[space_left:], item_id))
            else:
                buffer_chunks.append((chunk_data, item_id))
            total_bytes = bytes_per_tick

    result.agent_audio_chunks = keep_chunks
    return buffer_chunks


def get_proportional_transcript(
    agent_audio_chunks: List[Tuple[bytes, Optional[str]]],
    utterance_transcripts: dict[str, UtteranceTranscript],
    item_id_map: Optional[dict[str, str]] = None,
) -> str:
    """Compute proportional transcript for the audio chunks played this tick.

    Args:
        agent_audio_chunks: The ``(data, item_id)`` pairs kept for this tick.
        utterance_transcripts: Mapping of item/content IDs to their
            ``UtteranceTranscript`` trackers.
        item_id_map: Optional mapping from the ID carried on audio chunks to
            the ID used as key in *utterance_transcripts*.  Nova needs this
            because it sends text and audio under different content IDs.
    """
    audio_by_item: dict[str, int] = {}
    for chunk_data, item_id in agent_audio_chunks:
        if item_id:
            lookup_id = item_id_map.get(item_id, item_id) if item_id_map else item_id
            audio_by_item[lookup_id] = audio_by_item.get(lookup_id, 0) + len(chunk_data)

    transcript_parts: list[str] = []
    # Reconcile delayed text against cumulative played audio, even on a
    # silent tick. Text for streams never heard must not become visible.
    for item_id, ut in utterance_transcripts.items():
        audio_bytes = audio_by_item.get(item_id, 0)
        if ut.audio_bytes_played or audio_bytes:
            text = ut.get_transcript_for_audio(audio_bytes)
            if text:
                transcript_parts.append(text)

    return " ".join(transcript_parts)
