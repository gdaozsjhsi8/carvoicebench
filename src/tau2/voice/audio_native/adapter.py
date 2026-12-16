"""Abstract base classes and factory for audio native adapters.
DiscreteTimeAdapter: Tick-based pattern for discrete-time simulation.
   - run_tick() as the primary method
   - Audio time is the primary clock
   - Used by DiscreteTimeAudioNativeAgent

create_adapter(): Factory function that validates parameters and constructs
   the appropriate adapter subclass for a given provider.
"""

import asyncio
import json
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, List, Optional, Tuple

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_REASONING_EFFORT,
    DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS,
    DEFAULT_SEND_AUDIO_INSTANT,
    PCM_S16LE_SILENCE,
)
from tau2.data_model.audio import PCM_AUDIO_FORMAT, AudioFormat
from tau2.environment.tool import Tool
from tau2.voice.audio_native.errors import (
    RetryableProviderError as RetryableProviderError,
)
from tau2.voice.audio_native.interaction_config import control_evidence_scope
from tau2.voice.audio_native.response_state import ResponseStateMachine
from tau2.voice.audio_native.tick_result import (
    TickResult,
    UtteranceTranscript,
    agent_output_event_kind,
    buffer_excess_audio,
    get_buffered_audio_duration_ms,
    get_proportional_transcript,
)


class DiscreteTimeAdapter(ABC):
    """Abstract base class for discrete-time audio native adapters.

    This adapter pattern is designed for discrete-time simulation where:
    - Audio time is the primary clock (not wall-clock time)
    - Interaction happens in fixed-duration "ticks"
    - Each tick: send user audio, receive agent audio (capped to tick duration)

    The primary method is run_tick(), which handles one tick of the simulation.

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        audio_format: Audio format for the external interface (user audio in,
            agent audio out). Defaults to PCM_S16LE mono at 16 kHz.
        bytes_per_tick: Maximum agent audio bytes per tick, derived from
            tick_duration_ms and audio_format.

    Usage:
        adapter = SomeAdapter(tick_duration_ms=200)
        adapter.connect(system_prompt, tools, vad_config)

        for tick in range(max_ticks):
            result = adapter.run_tick(user_audio_bytes, tick_number=tick)
            # result.get_played_agent_audio() - padded to exactly bytes_per_tick
            # result.agent_audio_data - raw audio (for speech detection)
            # result.proportional_transcript - text for this tick
            # result.events - all API events received

        adapter.disconnect()
    """

    # Opt-in for providers whose media already has an independent clock.
    # Other providers keep their existing tick pacing and send evidence.
    continuous_media_clock = False

    def __init__(
        self,
        tick_duration_ms: int,
        audio_format: Optional[AudioFormat] = None,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    ):
        """Initialize the adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            audio_format: Audio format for the external interface. It is fixed
                to PCM_S16LE mono at 16 kHz.
            send_audio_instant: If True, send all audio in one call per tick.
                If False, send in VoIP-style 20ms chunks with sleeps.

        Raises:
            ValueError: If tick_duration_ms is <= 0.
        """
        if tick_duration_ms <= 0:
            raise ValueError(f"tick_duration_ms must be > 0, got {tick_duration_ms}")

        self.tick_duration_ms = tick_duration_ms
        self.audio_format = audio_format or PCM_AUDIO_FORMAT
        if (
            not self.audio_format.is_pcm16
            or self.audio_format.sample_rate != PCM_AUDIO_FORMAT.sample_rate
            or self.audio_format.channels != PCM_AUDIO_FORMAT.channels
        ):
            raise ValueError(
                "Full-duplex adapters require mono PCM_S16LE at "
                f"{PCM_AUDIO_FORMAT.sample_rate}Hz, got {self.audio_format}"
            )
        self.bytes_per_tick = int(
            self.audio_format.bytes_per_second * tick_duration_ms / 1000
        )
        self.send_audio_instant = send_audio_instant
        self._next_tick_start = None
        self._voip_interval_ms = DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS

        # Shared tick state (managed by _async_run_tick template)
        self._tick_count: int = 0
        self._cumulative_user_audio_ms: int = 0
        self._buffered_agent_audio: List[Tuple[bytes, Optional[str]]] = []
        self._utterance_transcripts: dict[str, UtteranceTranscript] = {}
        self._current_item_id: Optional[str] = None
        self._skip_item_id: Optional[str] = None
        self._pending_tool_results: List[Tuple] = []
        self._agent_output_generation = 0
        self._agent_output_active = False
        self._response_state = ResponseStateMachine()
        self._active_tick_result: Optional[TickResult] = None
        self._deferred_provider_control_events: List[dict[str, Any]] = []
        # Diagnostics that must survive a failed final tick or provider
        # invalidation.  A timeout raised before ``TickResult`` is created
        # cannot be represented by that tick, so shutdown/reporting keeps a
        # small adapter-owned audit trail as well.
        self._runtime_diagnostics: List[dict[str, Any]] = []
        self._shutdown_drain_active = False
        self._playback_context: dict[str, tuple[Optional[str], Optional[str], int]] = {}
        self._played_bytes_by_stream: dict[str, int] = {}
        self._received_terminal_response_ids: set[str] = set()
        self._observed_tool_error_keys: set[str] = set()
        self._observed_tool_error_events: set[str] = set()
        self._tool_error_identity_scopes: dict[str, set[str]] = {}
        self._tool_observation_sequence = 0

        # Optional item-ID mapping (used by Nova where audio and text have
        # different content IDs). Subclasses that need it should populate this
        # dict; get_proportional_transcript will forward it automatically.
        self._item_id_map: Optional[dict[str, str]] = None

    @abstractmethod
    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any,
    ) -> None:
        """Connect to the API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration (e.g., OpenAIVADConfig).
        """
        raise NotImplementedError

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        raise NotImplementedError

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Check if the adapter is connected to the API."""
        raise NotImplementedError

    @abstractmethod
    def run_tick(
        self,
        user_audio: bytes,
        tick_number: Optional[int] = None,
    ) -> TickResult:
        """Run one tick of the simulation.

        Subclasses implement this to bridge sync/async (e.g., via BackgroundAsyncLoop).
        The async work should delegate to _async_run_tick() which provides the
        shared tick lifecycle (buffering, transcript, etc.).

        Args:
            user_audio: User audio bytes for this tick (in audio_format encoding).
            tick_number: Optional tick number for logging/tracking.

        Returns:
            TickResult with capped audio, proportional transcript, events.
        """
        raise NotImplementedError

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        """Queue a tool result to be sent in the next tick."""
        self._pending_tool_results.append((call_id, result, request_response, is_error))
        logger.debug(f"Queued tool result for call_id={call_id}")

    @property
    def session_generation(self) -> int:
        return self._response_state.session_generation

    def begin_provider_session(self) -> int:
        """Reset correlation state for a new provider session."""
        self.clear_buffers()
        self._response_state.start_session()
        self._active_tick_result = None
        self._deferred_provider_control_events.clear()
        self._runtime_diagnostics.clear()
        return self._response_state.session_generation

    def invalidate_provider_session(self) -> int:
        """Invalidate callbacks and identifiers after provider shutdown."""
        self._active_tick_result = None
        self._deferred_provider_control_events.clear()
        return self._response_state.invalidate_session()

    @property
    def runtime_diagnostics(self) -> list[dict[str, Any]]:
        """Return a copy of diagnostics not attached to a normal tick.

        This is intentionally read-only from callers' perspective.  The
        diagnostics are included in the final shutdown status before the
        provider session is invalidated, so a timeout cannot disappear merely
        because the socket is closed immediately afterwards.
        """

        return [dict(item) for item in self._runtime_diagnostics]

    def record_runtime_diagnostic(
        self,
        *,
        kind: str,
        detail: Optional[str] = None,
        action: Optional[str] = None,
        phase: Optional[str] = None,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
        content_index: Optional[int] = None,
    ) -> None:
        """Persist an adapter diagnostic outside the current TickResult."""

        event: dict[str, Any] = {
            "kind": kind,
            "session_generation": self.session_generation,
            "user_turn_id": self._response_state.active_user_turn_id,
            "response_id": response_id,
            "item_id": item_id,
            "content_index": content_index,
        }
        if action is not None:
            event["action"] = action
        if phase is not None:
            event["phase"] = phase
        if detail:
            event["detail"] = detail
        self._runtime_diagnostics.append(event)

    def has_pending_provider_state(self) -> bool:
        """Whether shutdown still has provider-owned state to drain.

        Subclasses extend this with provider-specific response/ack markers.
        The shared state machine is included here so an active response cannot
        be silently discarded by a provider that exposes no explicit property.
        """

        return bool(
            self._pending_tool_results
            or self._buffered_agent_audio
            or self._deferred_provider_control_events
            or self._response_state.response_state == "active"
        )

    def check_provider_timeouts(self) -> None:
        """Check provider control-plane timeouts before a shutdown tick.

        Providers with acknowledgement timers override this hook.  It is
        deliberately synchronous because the timer state is local monotonic
        time and the shutdown drain already runs on the adapter's event loop.
        """

        return None

    def start_user_turn(self) -> int:
        return self._response_state.start_user_turn()

    def finish_user_turn(self) -> None:
        self._response_state.finish_user_turn()

    def start_response(self, response_id: Optional[str]) -> None:
        previous = self._response_state.active_response_id
        if previous is not None and response_id is not None and previous != response_id:
            self.freeze_response_transcripts(previous)
        self._response_state.start_response(response_id)

    def set_response_item(
        self,
        item_id: Optional[str],
        content_index: Optional[int] = None,
    ) -> None:
        self._response_state.set_item(item_id, content_index)

    def finish_response(self, response_id: Optional[str], status: str) -> bool:
        if status.lower() in {
            "cancelled",
            "canceled",
            "superseded",
            "failed",
            "error",
            "incomplete",
        }:
            self.freeze_response_transcripts(
                response_id or self._response_state.active_response_id
            )
        return self._response_state.finish_response(response_id, status)

    def supersede_response(self, response_id: Optional[str]) -> bool:
        self.freeze_response_transcripts(
            response_id or self._response_state.active_response_id
        )
        return self._response_state.supersede_response(response_id)

    def freeze_response_transcripts(self, response_id: Optional[str]) -> None:
        keys = {
            key
            for key, context in self._playback_context.items()
            if context[0] == response_id
        }
        self.freeze_stream_transcripts(keys, self._active_tick_result)

    def freeze_stream_transcripts(
        self, keys: set[str], result: Optional[TickResult]
    ) -> None:
        pending: dict[str, int] = {}
        remaining = self.bytes_per_tick
        for pcm, key in result.agent_audio_chunks if result is not None else []:
            size = min(len(pcm), remaining)
            if key is not None:
                pending[key] = pending.get(key, 0) + size
            remaining -= size
        for key in keys:
            tracker = self._utterance_transcripts.get(key)
            if tracker is not None:
                tracker.freeze_visible_prefix(pending.get(key, 0))

    def observe_discarded_audio(self, stream_id: Optional[str], size: int) -> None:
        """Account for received-but-unplayed PCM without exposing its text."""
        tracker = self._utterance_transcripts.get(stream_id)
        if tracker is not None:
            self.freeze_stream_transcripts({stream_id}, self._active_tick_result)
            tracker.add_audio(size)

    def tool_owner_is_admissible(
        self, result: TickResult, response_id: Optional[str], call_id: Optional[str]
    ) -> bool:
        """Do not invent a successor from an unowned post-terminal tool event.

        Already completed calls/results are untouched. Raw observations were
        recorded before this check. A new response start (even without an ID)
        re-establishes the active generation; a merely pending create does not
        prove whether an unowned delta is old or new.
        """
        if response_id is None and self._response_state.response_state not in {
            "idle",
            "active",
        }:
            result.record_provider_control(
                action="tool_call_owner",
                phase="unattributed",
                detail=f"post_terminal_tool_call:{call_id}; retained as evidence, not executed",
            )
            return False
        return True

    def register_tool_call(
        self,
        call_id: str,
        *,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
    ) -> None:
        self._response_state.register_tool_call(
            call_id, response_id=response_id, item_id=item_id
        )

    def tool_call_is_current(self, call_id: str) -> bool:
        return self._response_state.tool_call_is_current(call_id)

    def tool_result_is_deliverable(self, call_id: str) -> bool:
        return self._response_state.tool_result_is_deliverable(call_id)

    def mark_tool_result_delivered(self, call_id: str) -> None:
        self._response_state.mark_tool_result_delivered(call_id)

    def tool_response_id(self, call_id: str) -> Optional[str]:
        context = self._response_state.tool_call_context.get(call_id)
        return context[1] if context else None

    def observe_tool_event(self, result: TickResult, event: Any) -> None:
        """Keep raw tool payload evidence even when unexecutable/incomplete."""
        kind = getattr(event, "type", "")
        if "function_call_arguments" in kind or (
            kind == "response.output_item.done"
            and (getattr(event, "item", None) or {}).get("type") == "function_call"
        ):
            self._tool_observation_sequence += 1
            result.tool_call_observations.append(
                {
                    "session_generation": self.session_generation,
                    "event": event.model_dump(mode="json"),
                }
            )

            payload = event.model_dump(mode="json")
            if kind == "response.function_call_arguments.done":
                items = payload.get("items", [payload])
            elif kind == "response.output_item.done":
                items = [payload.get("item")]
            else:
                return  # Argument deltas are not completed submissions.
            for item_index, item in enumerate(items):
                if not isinstance(item, dict):
                    reasons = ["invalid_tool_item"]
                    item = {"raw_item": item}
                else:
                    reasons = [
                        "missing_" + field
                        for field in ("call_id", "name")
                        if not item.get(field)
                    ]
                if not reasons:
                    continue  # Executable errors use normal environment validation.
                if payload.get("event_id"):
                    # A replay is the same provider event, even after its
                    # response ended. Include the payload and batch position:
                    # reusing an event ID with different output must not hide
                    # that evidence, and two items in one event stay distinct.
                    event_key = json.dumps(
                        [self.session_generation, payload, item_index], sort_keys=True
                    )
                    if event_key in self._observed_tool_error_events:
                        continue
                    self._observed_tool_error_events.add(event_key)
                rid = item.get("response_id") or payload.get("response_id")
                active = self._response_state.active_response_id
                # Equal malformed payloads are not an identity. Scope stable
                # call/item IDs to a session and response, and use event/item
                # positions for otherwise anonymous submissions. An unknown
                # submission is retained as an observation, not silently
                # merged with all equal errors in this session.
                response_scope = (
                    ["response_id", rid or active]
                    if rid or active
                    else [
                        "local_generation",
                        self._response_state.next_response_generation,
                    ]
                )
                call_id = item.get("call_id")
                item_id = item.get("id") or item.get("item_id")
                if item_id is None and len(items) == 1:
                    item_id = payload.get("item_id")
                output_index = item.get("output_index")
                if output_index is None and len(items) == 1:
                    output_index = payload.get("output_index")
                if call_id:
                    identity = ["call_id", call_id]
                elif item_id:
                    identity = ["item_id", item_id]
                elif output_index is not None:
                    identity = ["output_index", output_index]
                elif payload.get("event_id"):
                    identity = ["event_id", payload["event_id"], item_index]
                else:
                    identity = [
                        "observation",
                        self._tool_observation_sequence,
                        item_index,
                    ]
                if identity[0] in {"call_id", "item_id"} and isinstance(
                    identity[1], str
                ):
                    identity_key = json.dumps([self.session_generation, identity])
                    known_scopes = self._tool_error_identity_scopes.setdefault(
                        identity_key, set()
                    )
                    # A later completion/replay may omit response_id or carry
                    # a different event_id. Keep the first unambiguous owner
                    # instead of assigning the call/item to the current reply.
                    # Explicit conflicting owners are retained separately;
                    # once ambiguous, do not guess which one a missing ID means.
                    if rid is None and len(known_scopes) == 1:
                        response_scope = json.loads(next(iter(known_scopes)))
                    known_scopes.add(json.dumps(response_scope))
                owner_id = (
                    response_scope[1] if response_scope[0] == "response_id" else None
                )
                stale = bool(
                    owner_id
                    and (
                        owner_id in self._response_state.invalid_response_ids
                        or owner_id in self._response_state.superseded_response_ids
                        or owner_id in getattr(self, "_retired_response_ids", set())
                        or (active is not None and owner_id != active)
                    )
                )
                key = json.dumps(
                    [self.session_generation, response_scope, identity, reasons],
                    sort_keys=True,
                )
                if key in self._observed_tool_error_keys:
                    continue
                self._observed_tool_error_keys.add(key)
                result.tool_output_errors.append(
                    {
                        "session_generation": self.session_generation,
                        "response_id": rid,
                        "response_scope": response_scope,
                        "deduplication_identity": identity,
                        "call_id": item.get("call_id"),
                        "reasons": reasons,
                        "payload": item,
                        "execution_status": "not_executable",
                        "eligible_for_scoring": not stale,
                    }
                )

    def observe_audio_complete(self, event: Any) -> None:
        if getattr(event, "type", "") not in {
            "response.audio.done",
            "response.output_audio.done",
        }:
            return
        rid = getattr(event, "response_id", None)
        item = getattr(event, "item_id", None)
        content = getattr(event, "content_index", None)
        if rid is None and item is None:
            return  # A completion with no ownership cannot finalize every stream.
        keys = [
            key
            for key, ctx in self._playback_context.items()
            if (rid is None or ctx[0] == rid)
            and (item is None or ctx[1] == item)
            and (content is None or ctx[2] == content)
        ]
        if len(keys) == 1:
            tracker = self._utterance_transcripts.get(keys[0])
            if tracker is not None:
                tracker.mark_audio_complete()

    def retain_late_transcript(self, result: TickResult, event: Any) -> bool:
        """Retain text for known retired audio without reviving its response.

        Only the proportional played-audio prefix can become visible. Text
        for discarded/unplayed audio remains evidence, not simulated speech.
        """
        event_type = getattr(event, "type", "")
        final_text = event_type in {
            "response.output_audio_transcript.done",
            "response.audio_transcript.done",
            "response.output_text.done",
        }
        if not final_text and event_type not in {
            "response.output_audio_transcript.delta",
            "response.audio_transcript.delta",
            "response.output_text.delta",
        }:
            return False
        rid = getattr(event, "response_id", None)
        item_id = getattr(event, "item_id", None)
        stale = bool(
            (
                rid
                and (
                    rid in self._response_state.superseded_response_ids
                    or rid in self._response_state.invalid_response_ids
                    or rid in getattr(self, "_retired_response_ids", set())
                )
            )
            or item_id in getattr(self, "_retired_item_ids", set())
        )
        if not stale and not final_text:
            return False
        content_index = getattr(event, "content_index", None) or 0
        key = item_id if content_index == 0 else f"{item_id}::content:{content_index}"
        if item_id is None:
            matches = [
                key for key, ctx in self._playback_context.items() if ctx[0] == rid
            ]
            key = matches[0] if len(matches) == 1 else None
        tracker = self._utterance_transcripts.get(key)
        text = (
            getattr(event, "transcript", None) or getattr(event, "text", "")
            if final_text
            else getattr(event, "delta", "")
        )
        if tracker is None and final_text and item_id and not stale:
            tracker = self._utterance_transcripts.setdefault(
                key, UtteranceTranscript(item_id=key)
            )
        context = self._playback_context.get(key)
        if (
            final_text
            and context is not None
            and rid is not None
            and context[0] is not None
            and rid != context[0]
        ):
            result.record_timing_event(
                kind="transcript_owner_conflict",
                response_id=rid,
                item_id=item_id,
                content_index=content_index,
                source="provider_event",
                detail=f"final text does not own audio stream; stored_response_id={context[0]}",
            )
            result.ignored_lifecycle_event_ids.add(id(event))
            return True
        conflict = False
        if tracker is not None:
            if final_text:
                # Receiving a final event is not proof that its text can be
                # used: it must agree with every already-visible interval.
                accepted = tracker.accept_final_transcript(text)
                conflict = bool(text) and not accepted
            elif text:
                tracker.add_transcript(text)
            if (
                tracker.visible_char_limit is not None
                and len(tracker.transcript_received) > tracker.visible_char_limit
            ):
                result.record_timing_event(
                    kind="transcript_alignment_uncertain",
                    response_id=rid,
                    item_id=item_id,
                    content_index=content_index,
                    source="provider_event",
                    detail="cancelled stream has no audio.done boundary; only pre-cut known text is visible",
                )
        result.record_timing_event(
            kind=(
                "transcript_conflict" if conflict
                else "empty_transcript_completion" if final_text and not text
                else "late_transcript_received"
            ),
            response_id=rid,
            item_id=item_id,
            content_index=content_index,
            text_chars=len(text),
            source="provider_event",
            detail="completion_or_late_text; no response ownership change",
        )
        result.ignored_lifecycle_event_ids.add(id(event))
        return True

    def audio_stream_key(
        self, response_id: Optional[str], item_id: str, content_index: int
    ) -> str:
        # Preserve the usual item key for content 0; item IDs are session scoped.
        key = item_id if content_index == 0 else f"{item_id}::content:{content_index}"
        self._playback_context[key] = (response_id, item_id, content_index)
        return key

    def event_has_stale_owner(self, event: Any) -> bool:
        rid = getattr(event, "response_id", None)
        active = self._response_state.active_response_id
        kind = getattr(event, "type", "")
        terminal = kind in {"response.done", "response.cancelled", "response.canceled"}
        if terminal:
            if rid is not None:
                if rid in self._received_terminal_response_ids:
                    return True
                self._received_terminal_response_ids.add(rid)
            return bool(rid is not None and active is not None and rid != active)
        return bool(
            rid is not None
            and (
                rid in self._response_state.invalid_response_ids
                or rid in self._response_state.superseded_response_ids
                or rid in getattr(self, "_retired_response_ids", set())
            )
        )

    def record_provider_control(
        self,
        *,
        action: str,
        phase: str,
        result: Optional[TickResult] = None,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
        content_index: Optional[int] = None,
        detail: Optional[str] = None,
    ) -> None:
        """Record send/confirmation events on the current or next TickResult."""
        target = result if result is not None else self._active_tick_result
        if target is None:
            self._deferred_provider_control_events.append(
                {
                    "action": action,
                    "phase": phase,
                    "evidence_scope": control_evidence_scope(phase),
                    "session_generation": self.session_generation,
                    "user_turn_id": self._response_state.active_user_turn_id,
                    "response_id": response_id,
                    "item_id": item_id,
                    "content_index": content_index,
                    **({"detail": detail} if detail else {}),
                }
            )
            return
        target.record_provider_control(
            action=action,
            phase=phase,
            response_id=response_id,
            item_id=item_id,
            content_index=content_index,
            detail=detail,
        )

    def clear_buffers(self) -> None:
        """Reset all internal tick state."""
        self._next_tick_start = None
        self._buffered_agent_audio.clear()
        self._utterance_transcripts.clear()
        self._playback_context.clear()
        self._played_bytes_by_stream.clear()
        self._received_terminal_response_ids.clear()
        self._observed_tool_error_keys.clear()
        self._observed_tool_error_events.clear()
        self._tool_error_identity_scopes.clear()
        self._tool_observation_sequence = 0
        self._pending_tool_results.clear()
        self._skip_item_id = None
        self._agent_output_active = False
        self._response_state.clear_runtime()

    def drain_for_shutdown(self, max_ticks: int = 2) -> dict[str, Any]:
        """Make a bounded final provider pass before disconnecting.

        Full-duplex runs can finish while tool output, buffered PCM, or a
        terminal provider event is still queued.  A final silent tick gives
        adapters one deterministic opportunity to flush those messages and
        observe confirmations.  The method is deliberately bounded: shutdown
        must never turn into an unbounded provider wait.
        """
        pending_before = self.has_pending_provider_state()
        if not self.is_connected:
            return {
                "status": "already_disconnected",
                "pending_before": pending_before,
                "ticks": 0,
                "diagnostics": self.runtime_diagnostics,
                "deferred_provider_control_events": [
                    dict(item) for item in self._deferred_provider_control_events
                ],
            }
        ticks = 0
        post_cutoff_ticks: list[dict[str, Any]] = []
        errors: list[str] = []
        self._shutdown_drain_active = True
        try:
            for _ in range(max(0, max_ticks)):
                try:
                    self.check_provider_timeouts()
                except Exception as error:
                    errors.append(str(error))
                    break
                if not self.has_pending_provider_state():
                    break
                try:
                    drain_result = self.run_tick(b"", tick_number=self._tick_count)
                    # The task has ended: keep all output as unscored evidence,
                    # without executing tools or delivering text/audio to the
                    # simulator. No extra scoring opportunity is introduced.
                    post_cutoff_ticks.append(
                        {
                            "phase": "after_task_cutoff",
                            "delivered_to_simulator": False,
                            "tools_executed": False,
                            "included_in_score": False,
                            "tick": drain_result.model_dump(mode="json"),
                            "audio_chunks": [
                                {"stream_id": sid, "bytes": len(pcm)}
                                for pcm, sid in drain_result.agent_audio_chunks
                            ],
                        }
                    )
                    # Drain ticks are not appended to the simulation
                    # trajectory. Preserve their control-plane observations
                    # in the final shutdown diagnostics instead.
                    for event in drain_result.provider_control_events:
                        self.record_runtime_diagnostic(
                            kind="shutdown_provider_control",
                            action=event.get("action"),
                            phase=event.get("phase"),
                            response_id=event.get("response_id"),
                            item_id=event.get("item_id"),
                            content_index=event.get("content_index"),
                            detail=event.get("detail"),
                        )
                    ticks += 1
                except Exception as error:
                    errors.append(str(error))
                    break
            if not errors:
                try:
                    self.check_provider_timeouts()
                except Exception as error:
                    errors.append(str(error))
        finally:
            self._shutdown_drain_active = False
        pending_after = self.has_pending_provider_state()
        if errors:
            status = "provider_error"
        elif pending_after:
            status = "provider_confirmation_missing"
        elif pending_before:
            status = "drained"
        else:
            status = "no_pending_state"
        return {
            "status": status,
            "pending_before": pending_before,
            "pending_after": pending_after,
            "ticks": ticks,
            "post_cutoff_ticks": post_cutoff_ticks,
            **({"errors": errors} if errors else {}),
            "diagnostics": self.runtime_diagnostics,
            "deferred_provider_control_events": [
                dict(item) for item in self._deferred_provider_control_events
            ],
        }

    def mark_user_turn_complete(self) -> None:
        """Notify the adapter that the current user audio utterance ends here.

        The default implementation deliberately does nothing.  Most realtime
        providers already receive server-VAD configuration and must keep their
        normal full-duplex turn-taking behavior.  Providers that support an
        explicit audio-buffer commit can override this hook and commit only
        after the final PCM bytes of this tick have been sent.

        This is a notification rather than a ``run_tick`` parameter so the
        provider-neutral adapter interface remains backward compatible.
        """

        return None

    # -----------------------------------------------------------------------
    # Tick lifecycle template
    # -----------------------------------------------------------------------

    async def _async_run_tick(self, user_audio: bytes, tick_number: int) -> TickResult:
        """Template method for the tick lifecycle.

        Handles shared pre/post processing around _execute_tick():
        - Flush pending tool results
        - Create TickResult with timing info
        - Prepend buffered audio from previous tick
        - Call _execute_tick() for provider-specific work
        - Cap audio to bytes_per_tick, buffer excess
        - Compute proportional transcript
        - Update cumulative state

        Subclasses implement _execute_tick() and _flush_pending_tool_results().
        """
        tick_start = asyncio.get_running_loop().time()
        if self.continuous_media_clock:
            # Absorb small scheduling/processing overhead, but do not flood
            # the FIFO with overdue ticks after a long simulator/tool stall.
            period = self.tick_duration_ms / 1000
            if (self._next_tick_start is not None
                    and tick_start - self._next_tick_start < period):
                tick_start = self._next_tick_start
            self._next_tick_start = tick_start + period

        # 1. Flush pending tool results.  Providers with server-side VAD may
        # need to observe this tick's VAD events before deciding whether a
        # tool-result continuation is safe to request.
        if self.flush_tool_results_before_execute:
            await self._flush_pending_tool_results()

        # 2. Create tick result
        result = TickResult(
            tick_number=tick_number,
            audio_sent_bytes=len(user_audio),
            audio_sent_duration_ms=(
                len(user_audio) / self.audio_format.bytes_per_second
            )
            * 1000,
            user_audio_data=user_audio,
            cumulative_user_audio_at_tick_start_ms=self._cumulative_user_audio_ms,
            bytes_per_tick=self.bytes_per_tick,
            bytes_per_second=self.audio_format.bytes_per_second,
            silence_byte=PCM_S16LE_SILENCE,
            session_generation=self.session_generation,
            user_turn_id=self._response_state.active_user_turn_id,
            response_id=self._response_state.active_response_id,
            item_id=self._response_state.active_item_id,
            content_index=self._response_state.active_content_index,
        )
        evidence = getattr(getattr(self, "_provider", None), "interaction_config", None)
        if isinstance(evidence, dict):
            result.interaction_config = evidence
        if self._deferred_provider_control_events:
            result.provider_control_events.extend(
                self._deferred_provider_control_events
            )
            self._deferred_provider_control_events.clear()

        # 3. Prepend buffered audio from previous tick
        carried_audio_bytes = sum(len(chunk) for chunk, _ in self._buffered_agent_audio)
        for chunk_data, item_id in self._buffered_agent_audio:
            result.agent_audio_chunks.append((chunk_data, item_id))
        self._buffered_agent_audio.clear()

        # 4. Carry over skip state
        result.skip_item_id = self._skip_item_id

        # 5. Provider-specific: send audio, receive events, process events
        self._active_tick_result = result
        result.record_timing_event(
            kind=("user_audio_enqueued" if self.continuous_media_clock else "user_audio_sent"),
            sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
            time_source="simulation_tick_start",
            time_precision="tick_approximation",
            bytes_count=len(user_audio),
            source=("local_media_queue" if self.continuous_media_clock else "simulator_transport"),
        )
        try:
            await self._execute_tick(user_audio, tick_number, result, tick_start)
            if not self.flush_tool_results_before_execute:
                await self._flush_pending_tool_results()
        finally:
            self._active_tick_result = None
        self._annotate_agent_output_lifecycle(result)
        # Received text is evidence, separate from the played prefix delivered
        # to the simulator. Preserve it even if audio was discarded or late.
        result.transcript_observations.extend(
            event.model_dump(mode="json")
            for event in result.events
            if getattr(event, "type", "")
            in {
                "response.output_audio_transcript.delta",
                "response.output_audio_transcript.done",
                "response.audio_transcript.delta",
                "response.audio_transcript.done",
                "response.output_text.delta",
                "response.output_text.done",
            }
        )

        # Capture the amount received before capping/buffering.  This is
        # intentionally distinct from bytes retained for this tick and bytes
        # actually discarded by a barge-in.
        received_before_capping = result.agent_audio_bytes

        # 6. Record simulation timing
        result.tick_sim_duration_ms = result.audio_sent_duration_ms

        # 7. Cap audio to bytes_per_tick, buffer excess for next tick
        self._buffered_agent_audio = buffer_excess_audio(result, self.bytes_per_tick)
        active_item_id = (
            result.agent_audio_chunks[-1][1] if result.agent_audio_chunks else None
        )
        result.buffered_agent_audio_duration_ms = get_buffered_audio_duration_ms(
            self._buffered_agent_audio,
            self.audio_format.bytes_per_second,
            active_item_id,
        )
        result.total_buffered_agent_audio_duration_ms = get_buffered_audio_duration_ms(
            self._buffered_agent_audio,
            self.audio_format.bytes_per_second,
            None,
        )

        # 8. Compute proportional transcript
        for chunk, stream_id in result.agent_audio_chunks:
            if stream_id:
                self._played_bytes_by_stream[stream_id] = (
                    self._played_bytes_by_stream.get(stream_id, 0) + len(chunk)
                )
        shown_before = {
            key: transcript.transcript_chars_shown
            for key, transcript in self._utterance_transcripts.items()
        }
        for stream_id, transcript in self._utterance_transcripts.items():
            if (
                transcript.audio_discarded_ranges
                and (
                    not transcript.audio_complete
                    or not transcript.transcript_final_accepted
                )
                and any(key == stream_id for _, key in result.agent_audio_chunks)
            ):
                result.record_timing_event(
                    kind="transcript_alignment_uncertain",
                    source="played_audio_transcript_alignment",
                    detail=(
                        f"stream={stream_id}; discontinuous playback; "
                        "awaiting stream-owned audio.done and accepted final text; "
                        f"audio_complete={transcript.audio_complete}; "
                        f"final_received={transcript.transcript_finalized}; "
                        f"final_accepted={transcript.transcript_final_accepted}"
                    ),
                )
        result.proportional_transcript = self._get_playback_transcript(result)
        # Continuous RTP transports carry quiet PCM too. Text already released
        # by the playback policy must reach history/evaluation on those ticks,
        # just like delayed text arriving without a new audio packet. Reuse the
        # non-speech transcript path; never promote quiet PCM to speech or make
        # raw provider transcripts visible before the playback gate permits it.
        result.transcript_catch_up = bool(
            result.proportional_transcript
            and (
                not result.agent_audio_bytes
                or (
                    result.continuous_voice_stream
                    and result.contains_speech_override is False
                )
            )
        )

        # PCM is either retained/queued or explicitly discarded. Buffered PCM
        # was already received in an earlier tick, not received again now.
        result.agent_audio_received_bytes = max(
            0,
            received_before_capping
            + result.truncated_audio_bytes
            - carried_audio_bytes,
        )
        if result.agent_audio_received_bytes:
            provider_observed_ms = result.provider_event_observed_at_tick_ms
            result.record_timing_event(
                kind="provider_audio_received",
                time_source=(
                    "tick_start_plus_handler_offset"
                    if provider_observed_ms is not None else "simulation_tick_end"
                ),
                time_precision="approximate_not_receive_latency",
                sim_time_ms=(
                    result.cumulative_user_audio_at_tick_start_ms
                    + (
                        provider_observed_ms
                        if provider_observed_ms is not None
                        else int(result.audio_sent_duration_ms)
                    )
                ),
                bytes_count=result.agent_audio_received_bytes,
                response_id=result.response_id,
                item_id=result.item_id,
                content_index=result.content_index,
                observed_at_tick_ms=provider_observed_ms,
                source="provider_event",
            )
        # ``agent_audio_data`` contains only real PCM retained for playback;
        # ``get_played_agent_audio`` additionally pads silence to the tick
        # width and must not be used for this metric.
        result.agent_audio_played_bytes = len(result.agent_audio_data)
        result.agent_audio_discarded_bytes = result.truncated_audio_bytes
        # A tick may play buffered old audio while receiving a new response.
        # Attribute each played stream to its own immutable correlation data.
        played_by_stream: dict[Optional[str], int] = {}
        for pcm, stream_id in result.agent_audio_chunks:
            played_by_stream[stream_id] = played_by_stream.get(stream_id, 0) + len(pcm)
        for stream_id, num_bytes in played_by_stream.items():
            response_id, item_id, content_index = self._playback_context.get(
                stream_id, (None, stream_id, None)
            )
            result.record_timing_event(
                kind="agent_audio_played",
                time_source="simulation_tick_end",
                time_precision="tick_aggregate",
                sim_time_ms=(
                    result.cumulative_user_audio_at_tick_start_ms
                    + int(result.audio_sent_duration_ms)
                ),
                bytes_count=num_bytes,
                response_id=response_id,
                item_id=item_id,
                content_index=content_index,
                source="simulation_playback",
            )
        if result.agent_audio_discarded_bytes:
            result.record_timing_event(
                kind="agent_audio_discarded",
                time_source="simulation_tick_end",
                time_precision="tick_aggregate",
                sim_time_ms=(
                    result.cumulative_user_audio_at_tick_start_ms
                    + int(result.audio_sent_duration_ms)
                ),
                bytes_count=result.agent_audio_discarded_bytes,
                response_id=result.response_id,
                item_id=result.item_id,
                content_index=result.content_index,
                source="barge_in_or_buffer_policy",
            )
        for stream_id, transcript in self._utterance_transcripts.items():
            shown_chars = transcript.transcript_chars_shown - shown_before[stream_id]
            if shown_chars <= 0:
                continue
            response_id, item_id, content_index = self._playback_context.get(
                stream_id, (None, stream_id, None)
            )
            result.record_timing_event(
                kind="transcript_shown",
                time_source="simulation_tick_end",
                time_precision="proportional_alignment_estimate",
                sim_time_ms=(
                    result.cumulative_user_audio_at_tick_start_ms
                    + int(result.audio_sent_duration_ms)
                ),
                text_chars=shown_chars,
                response_id=response_id,
                item_id=item_id,
                content_index=content_index,
                source="played_audio_transcript_alignment",
            )
        result.session_generation = self.session_generation
        # Provider events may have closed the response/turn during this tick.
        # Preserve the IDs already attached by the event processor instead of
        # overwriting them with the post-terminal active state (usually None).
        if result.user_turn_id is None:
            result.user_turn_id = self._response_state.active_user_turn_id
        if result.response_id is None:
            result.response_id = self._response_state.active_response_id
        if result.item_id is None:
            result.item_id = self._response_state.active_item_id
        if result.content_index is None:
            result.content_index = self._response_state.active_content_index

        # 9. Update skip state for next tick
        self._skip_item_id = result.skip_item_id

        # 10. Update cumulative user audio tracking
        self._cumulative_user_audio_ms += int(result.audio_sent_duration_ms)

        # 11. Enforce minimum tick duration (safety net)
        elapsed = asyncio.get_running_loop().time() - tick_start
        remaining = (self.tick_duration_ms / 1000) - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)

        logger.info(f"Tick {tick_number} completed:\n{result.summary()}")
        return result

    def _get_playback_transcript(self, result: TickResult) -> str:
        """Resolve played text before logging; default per-item policy is unchanged."""
        return get_proportional_transcript(
            result.agent_audio_chunks,
            self._utterance_transcripts,
            item_id_map=self._item_id_map,
        )

    def _annotate_agent_output_lifecycle(self, result: TickResult) -> None:
        """Attach a provider-agnostic response generation to one tick result."""
        last_done_generation: Optional[int] = None
        for event in result.events:
            if id(event) in result.ignored_lifecycle_event_ids:
                continue
            if id(event) in getattr(result, "output_generation_boundary_event_ids", ()):
                self._agent_output_active = False
            if isinstance(
                event, getattr(self, "_local_output_retirement_event_types", ())
            ):
                # A provider-specific native turn transition may already
                # retire playback before its terminal acknowledgement arrives.
                # This does not fabricate a provider cancel/interrupt metric.
                self._agent_output_active = False
                continue
            event_kind = agent_output_event_kind(event)
            if event_kind == "start":
                if not self._agent_output_active:
                    self._agent_output_generation += 1
                    self._agent_output_active = True
                continue
            if event_kind == "cancel":
                self._agent_output_active = False
                continue
            if event_kind != "done":
                continue
            if not self._agent_output_active:
                # Some compatible providers omit the explicit start event. A
                # duplicate completion marker in the same tick belongs to the
                # same response generation.
                if last_done_generation == self._agent_output_generation:
                    continue
                self._agent_output_generation += 1
            last_done_generation = self._agent_output_generation
            self._agent_output_active = False

        result.agent_output_generation = self._agent_output_generation
        result.agent_output_done_generation = last_done_generation
        result.agent_output_done = last_done_generation is not None

    @abstractmethod
    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """Provider-specific tick execution. Mutate result in place.

        Args:
            user_audio: User audio bytes (in external format).
            tick_number: Current tick number.
            result: TickResult to populate with events, audio, etc.
            tick_start: asyncio loop time when the tick started. Use this
                to compute remaining time for receive_events_for_duration().

        Responsibilities:
        - Convert audio format if needed
        - Send audio to provider API
        - Receive events for the remaining tick duration
        - Process events (append to result.agent_audio_chunks,
          result.tool_calls, result.vad_events, result.events)
        - Track utterance transcripts via self._utterance_transcripts
        - Set result.was_truncated and result.skip_item_id on barge-in
        """
        raise NotImplementedError

    @property
    def flush_tool_results_before_execute(self) -> bool:
        """Whether queued tool outputs are sent before provider events.

        Most providers can send tool outputs at the beginning of a tick.  A
        provider may override this to defer flushing until after it has
        observed server-side VAD events for the current tick.
        """
        return True

    @abstractmethod
    async def _flush_pending_tool_results(self) -> None:
        """Send all pending tool results to the provider.

        Called once per tick before or after provider event processing,
        depending on ``flush_tool_results_before_execute``. Provider-specific
        because each API has different batching semantics (e.g., Gemini
        batches all results in one call, others send individually).

        After sending, clear self._pending_tool_results.
        """
        raise NotImplementedError

    # -----------------------------------------------------------------------
    # Shared helpers
    # -----------------------------------------------------------------------

    async def _send_audio_chunked(
        self,
        audio: bytes,
        send_fn: Callable[[bytes], Awaitable[None]],
        chunk_size: int,
    ) -> None:
        """Send audio either instantly or in VoIP-style chunks.

        Args:
            audio: Audio bytes to send (in provider's format).
            send_fn: Async callable that sends a chunk to the provider.
            chunk_size: Bytes per chunk when using VoIP-style sending.
        """
        if len(audio) == 0:
            return
        if self.send_audio_instant:
            await send_fn(audio)
        else:
            offset = 0
            while offset < len(audio):
                chunk = audio[offset : offset + chunk_size]
                await send_fn(chunk)
                offset += len(chunk)
                await asyncio.sleep(self._voip_interval_ms / 1000)


# ---------------------------------------------------------------------------
# Adapter factory
# ---------------------------------------------------------------------------

# Providers where the model is determined by the endpoint, not a parameter
_PROVIDERS_WITH_ENDPOINT_DETERMINED_MODEL = ("xai",)


def create_adapter(
    provider: str,
    tick_duration_ms: int,
    send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    audio_format: Optional[AudioFormat] = None,
    backend_model: Optional[str] = None,
) -> Tuple[DiscreteTimeAdapter, str]:
    """Create a discrete-time adapter for the given provider.

    Validates parameter/provider compatibility, resolves the model default,
    constructs the appropriate adapter subclass, and returns both the adapter
    and the resolved model name.

    Args:
        provider: Provider identifier (openai, gemini, xai, nova, qwen,
            doubao).
        tick_duration_ms: Duration of each tick in milliseconds.
        send_audio_instant: If True, send audio in one call per tick.
        model: Model identifier. If None, uses the provider's default.
        audio_format: Audio format for external communication. Defaults to
            PCM_S16LE mono at 16kHz.

    Returns:
        Tuple of (adapter, resolved_model).

    Raises:
        ValueError: If the provider is unknown.
    """
    if backend_model is not None and provider != "gpt-live":
        raise ValueError("backend_model is only supported by gpt-live")

    # --- Resolve reasoning_effort default ---
    if reasoning_effort is None:
        reasoning_effort = DEFAULT_AUDIO_NATIVE_REASONING_EFFORT.get(provider)

    # --- Resolve model default ---
    if model is None:
        model = DEFAULT_AUDIO_NATIVE_MODELS[provider]
        logger.debug(
            f"No model provided, using default model for provider {provider}: {model}"
        )
    elif provider in _PROVIDERS_WITH_ENDPOINT_DETERMINED_MODEL:
        logger.warning(
            f"model='{model}' was provided but the '{provider}' provider's model "
            f"is determined by its endpoint — the provided model will be ignored."
        )

    # --- Construct adapter ---
    adapter: DiscreteTimeAdapter
    if provider == "gpt-live":
        from tau2.voice.audio_native.gpt_live.discrete_time_adapter import (
            DiscreteTimeGPTLiveAdapter,
        )
        adapter = DiscreteTimeGPTLiveAdapter(
            tick_duration_ms=tick_duration_ms, model=model,
            backend_model=backend_model, reasoning_effort=reasoning_effort,
            send_audio_instant=send_audio_instant,
            audio_format=audio_format,
        )
    elif provider == "openai":
        from tau2.voice.audio_native.openai.discrete_time_adapter import (
            DiscreteTimeOpenAIAdapter,
        )

        adapter = DiscreteTimeOpenAIAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
            audio_format=audio_format,
        )
    elif provider == "gemini":
        from tau2.voice.audio_native.gemini.discrete_time_adapter import (
            DiscreteTimeGeminiAdapter,
        )

        adapter = DiscreteTimeGeminiAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "xai":
        from tau2.voice.audio_native.xai.discrete_time_adapter import (
            DiscreteTimeXAIAdapter,
        )

        adapter = DiscreteTimeXAIAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "nova":
        from tau2.voice.audio_native.nova.discrete_time_adapter import (
            DiscreteTimeNovaAdapter,
        )

        adapter = DiscreteTimeNovaAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "qwen":
        from tau2.voice.audio_native.qwen.discrete_time_adapter import (
            DiscreteTimeQwenAdapter,
        )

        adapter = DiscreteTimeQwenAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    elif provider == "doubao":
        from tau2.voice.audio_native.doubao.discrete_time_adapter import (
            DiscreteTimeDoubaoAdapter,
        )

        adapter = DiscreteTimeDoubaoAdapter(
            tick_duration_ms=tick_duration_ms,
            send_audio_instant=send_audio_instant,
            model=model,
            reasoning_effort=reasoning_effort,
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return adapter, model
