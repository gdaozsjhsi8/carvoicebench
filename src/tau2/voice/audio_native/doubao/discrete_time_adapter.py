"""Discrete-time adapter for ByteDance Doubao Realtime Duplex."""

import asyncio
import base64
import json
import time
from typing import Any, Optional

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
)
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.voice.audio_native.adapter import (
    DiscreteTimeAdapter,
    RetryableProviderError,
)
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingPCMConverter
from tau2.voice.audio_native.doubao.events import (
    DoubaoAudioDeltaEvent,
    DoubaoAudioDoneEvent,
    DoubaoAudioStartedEvent,
    DoubaoErrorEvent,
    DoubaoFunctionCallArgumentsDoneEvent,
    DoubaoResponseCancelledEvent,
    DoubaoResponseDoneEvent,
    DoubaoSessionClosedEvent,
    DoubaoTextDeltaEvent,
    DoubaoTranscriptionCompletedEvent,
    DoubaoTranscriptionFailedEvent,
    DoubaoTranscriptionStartedEvent,
    DoubaoUnknownEvent,
)
from tau2.voice.audio_native.doubao.provider import (
    DOUBAO_INPUT_BYTES_PER_SECOND,
    DoubaoRealtimeProvider,
    DoubaoVADConfig,
)
from tau2.voice.audio_native.errors import (
    NonRetryableProviderError,
    is_retryable_provider_transport_error,
    provider_application_error,
)
from tau2.voice.audio_native.tick_result import TickResult, UtteranceTranscript

DOUBAO_COMMIT_CONFIRMATION_TIMEOUT_SECONDS = 30.0


class DiscreteTimeDoubaoAdapter(DiscreteTimeAdapter):
    """Bridge Doubao's asynchronous duplex protocol to simulation ticks."""

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[DoubaoRealtimeProvider] = None,
    ) -> None:
        if reasoning_effort is not None:
            raise ValueError(
                "Doubao provider does not support reasoning_effort "
                f"(got {reasoning_effort!r})"
            )
        super().__init__(tick_duration_ms, send_audio_instant=send_audio_instant)
        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.model = model
        self._provider = provider
        self._owns_provider = provider is None
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._chunk_size = int(
            DOUBAO_INPUT_BYTES_PER_SECOND * self._voip_interval_ms / 1000
        )
        self._audio_converter = StreamingPCMConverter(
            input_sample_rate=16000,
            output_sample_rate=24000,
        )
        self._current_response_id: Optional[str] = None
        self._current_item_id: Optional[str] = None
        self._current_content_index: Optional[int] = None
        self._skip_response_id: Optional[str] = None
        self._retired_response_ids: set[str] = set()
        self._retired_item_ids: set[str] = set()
        self._retired_response_generations: set[int] = set()
        # A new explicit provider response can precede its predecessor's ack.
        self._superseded_awaiting_terminal: dict[Optional[str], Optional[int]] = {}
        self._unowned_tool_boundary: Optional[str] = None
        self._boundary_tool_call_id: Optional[str] = None
        self._completed_user_audio_ids: set[tuple[str, str]] = set()
        self._started_user_audio_ids: set[tuple[str, str]] = set()
        self._response_generation_by_id: dict[str, int] = {}
        self._confirmed_cancel_response_ids: set[str] = set()
        self._confirmed_cancel_generations: set[int] = set()
        self._received_terminal_event_ids: set[str] = set()
        self._discard_unattributed_audio = False
        self._audio_stream_id: Optional[str] = None
        self._audio_stream_response_id: Optional[str] = None
        self._audio_stream_response_generation: Optional[int] = None
        self._audio_stream_counter = 0
        self._audio_stream_map: dict[tuple, str] = {}
        self._stream_response_generations: dict[str, int] = {}
        self._emitted_tool_call_ids: set[str] = set()
        # Server VAD is the sole default turn-boundary authority.  Explicit
        # commit remains opt-in through DoubaoVADConfig and is never selected
        # from simulator interruption/backchannel labels.
        self._commit_user_turns = False
        self._user_turn_end_pending = False
        self._commit_pending_since: Optional[float] = None

    @property
    def provider(self) -> DoubaoRealtimeProvider:
        """Lazily create the authenticated provider."""

        if self._provider is None:
            self._provider = DoubaoRealtimeProvider(model=self.model)
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    def connect(
        self, system_prompt: str, tools: list[Tool], vad_config: Any = None
    ) -> None:
        vad_config = DoubaoVADConfig.model_validate(
            vad_config.model_dump()
            if hasattr(vad_config, "model_dump")
            else (vad_config or {})
        )
        if self._connected:
            self.disconnect()
        if self._owns_provider and getattr(
            self._provider, "has_unclosed_connection", False
        ):
            raise AttemptIsolationError(
                "Doubao previous socket is not confirmed CLOSED"
            )
        self.begin_provider_session()
        self._emitted_tool_call_ids.clear()
        self._current_response_id = None
        self._current_item_id = None
        self._current_content_index = None
        self._skip_response_id = None
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._retired_response_generations.clear()
        self._superseded_awaiting_terminal.clear()
        self._unowned_tool_boundary = None
        self._boundary_tool_call_id = None
        self._completed_user_audio_ids.clear()
        self._started_user_audio_ids.clear()
        self._response_generation_by_id.clear()
        self._confirmed_cancel_response_ids.clear()
        self._confirmed_cancel_generations.clear()
        self._received_terminal_event_ids.clear()
        self._discard_unattributed_audio = False
        self._audio_stream_id = None
        self._audio_stream_response_id = None
        self._audio_stream_response_generation = None
        self._audio_stream_counter = 0
        self._audio_stream_map.clear()
        self._stream_response_generations.clear()
        self._user_turn_end_pending = False
        self._commit_pending_since = None
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                self._async_connect(
                    system_prompt, tools, vad_config or DoubaoVADConfig()
                ),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
        except Exception as error:
            self._bg_loop.stop()
            self._connected = False
            self._tick_count = 0
            self._cumulative_user_audio_ms = 0
            self._current_response_id = None
            self._current_item_id = None
            self._current_content_index = None
            self._skip_response_id = None
            self._audio_stream_id = None
            self._audio_stream_response_id = None
            self._audio_stream_response_generation = None
            self._emitted_tool_call_ids.clear()
            self._user_turn_end_pending = False
            self._commit_pending_since = None
            self._audio_converter.reset()
            self.clear_buffers()
            detail = str(error) or repr(error)
            if isinstance(error, NonRetryableProviderError):
                raise
            if is_retryable_provider_transport_error(error):
                if isinstance(error, RetryableProviderError):
                    raise
                raise RetryableProviderError(
                    f"Failed to connect to Doubao API: {detail}"
                ) from error
            raise

    async def _async_connect(
        self, system_prompt: str, tools: list[Tool], vad_config: DoubaoVADConfig
    ) -> None:
        vad_config = DoubaoVADConfig.model_validate(vad_config.model_dump())
        setup_complete = False
        try:
            self._commit_user_turns = vad_config.commit_on_user_turn_end
            await self.provider.connect()
            await self.provider.configure_session(system_prompt, tools, vad_config)
            setup_complete = True
        finally:
            if (
                not setup_complete
                and self._owns_provider
                and self._provider is not None
            ):
                try:
                    await asyncio.wait_for(
                        self.provider.disconnect(),
                        timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
                    )
                except Exception as cleanup_error:
                    logger.warning(
                        "Failed to disconnect Doubao provider after connection "
                        "setup error: {}",
                        cleanup_error,
                    )

    def disconnect(self) -> None:
        disconnect_error = None
        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
                )
            except Exception as error:
                disconnect_error = error
                logger.warning("Doubao disconnect failed: {}", error)
        self._bg_loop.stop()
        self._connected = False
        self.invalidate_provider_session()
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self._current_response_id = None
        self._current_item_id = None
        self._current_content_index = None
        self._skip_response_id = None
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._retired_response_generations.clear()
        self._superseded_awaiting_terminal.clear()
        self._unowned_tool_boundary = None
        self._boundary_tool_call_id = None
        self._completed_user_audio_ids.clear()
        self._started_user_audio_ids.clear()
        self._response_generation_by_id.clear()
        self._confirmed_cancel_response_ids.clear()
        self._confirmed_cancel_generations.clear()
        self._received_terminal_event_ids.clear()
        self._discard_unattributed_audio = False
        self._audio_stream_id = None
        self._audio_stream_response_id = None
        self._audio_stream_response_generation = None
        self._audio_stream_counter = 0
        self._audio_stream_map.clear()
        self._stream_response_generations.clear()
        self._emitted_tool_call_ids.clear()
        self._user_turn_end_pending = False
        self._commit_pending_since = None
        self._commit_user_turns = False
        self._audio_converter.reset()
        self.clear_buffers()
        if disconnect_error is not None or (
            self._owns_provider
            and getattr(self._provider, "has_unclosed_connection", False)
        ):
            raise AttemptIsolationError(
                f"Doubao disconnect was not confirmed: {disconnect_error}"
            ) from disconnect_error

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def has_pending_provider_state(self) -> bool:
        """Include Doubao response, commit and tool-output state in drain."""

        return bool(
            super().has_pending_provider_state()
            or self._current_response_id is not None
            or self._commit_pending_since is not None
            or self._user_turn_end_pending
            or self._superseded_awaiting_terminal
        )

    def _clear_current_audio_owner(self) -> None:
        """Drop only active audio ownership, retaining retired-ID barriers."""
        self._current_response_id = None
        self._current_item_id = None
        self._current_content_index = None
        self._audio_stream_id = None
        self._audio_stream_response_id = None
        self._audio_stream_response_generation = None

    def _observe_superseded_terminal(self, result: TickResult, event: Any) -> bool:
        """Record a retired response's acknowledgement without closing its successor."""
        if not isinstance(
            event, (DoubaoResponseDoneEvent, DoubaoResponseCancelledEvent)
        ):
            return False
        rid = event.response_id
        if rid not in self._superseded_awaiting_terminal:
            return False
        if rid is None and self._response_state.response_state == "active":
            # An ID-less terminal cannot be assigned to the old generation
            # once a successor is active. Leave normal current-event handling
            # alone; never claim that this confirmed an old cancellation.
            return False
        self._superseded_awaiting_terminal.pop(rid)
        if rid is not None:
            self._received_terminal_response_ids.add(rid)
        status = (
            "cancelled"
            if isinstance(event, DoubaoResponseCancelledEvent)
            else (event.status or "completed").lower()
        )
        if status not in {"cancelled", "canceled"}:
            result.record_provider_control(
                action="response.done",
                phase="confirmed",
                response_id=rid,
                detail=f"terminal_after_local_supersession; status={status}",
            )
        # Playback retirement was already applied at the explicit successor.
        # A late acknowledgement must not close a successor or create an
        # extra completion generation for the locally retired output.
        result.ignored_lifecycle_event_ids.add(id(event))
        return True

    def event_has_stale_owner(self, event: Any) -> bool:
        """Keep a known old terminal from closing an anonymous successor."""
        if isinstance(event, (DoubaoResponseDoneEvent, DoubaoResponseCancelledEvent)):
            response_id = event.response_id
            generation = self._response_generation_by_id.get(response_id)
            if response_id is not None and (
                response_id in self._retired_response_ids
                or (
                    generation is not None
                    and generation != self._response_state.active_response_generation
                )
            ):
                # Cancellation playback/invalidation is handled before this
                # filter; completion must not retire the current generation.
                self._received_terminal_response_ids.add(response_id)
                return True
        return super().event_has_stale_owner(event)

    def check_provider_timeouts(self) -> None:
        """Fail an explicit commit that never receives a provider ack."""

        if self._commit_pending_since is None:
            return
        elapsed = time.monotonic() - self._commit_pending_since
        if elapsed < DOUBAO_COMMIT_CONFIRMATION_TIMEOUT_SECONDS:
            return
        detail = (
            "Doubao input_audio_buffer.commit was not confirmed within "
            f"{DOUBAO_COMMIT_CONFIRMATION_TIMEOUT_SECONDS:.0f} seconds "
            f"(elapsed={elapsed:.1f}s)"
        )
        self._commit_pending_since = None
        self.record_provider_control(
            action="input_audio_buffer.commit",
            phase="timeout",
            response_id=self._current_response_id,
            detail=detail,
        )
        self.record_runtime_diagnostic(
            kind="provider_timeout",
            action="input_audio_buffer.commit",
            phase="timeout",
            response_id=self._current_response_id,
            detail=detail,
        )
        raise RetryableProviderError(detail)

    def _audio_correlation_id(
        self,
        *,
        response_id: Optional[str],
        item_id: Optional[str],
        content_index: Optional[int] = None,
    ) -> Optional[str]:
        """Return a stable transcript/audio key without faking an item ID."""
        response_generation = self._response_state.active_response_generation
        if item_id is not None:
            self._audio_stream_id = None
            self._audio_stream_response_id = response_id
            self._audio_stream_response_generation = (
                self._response_state.active_response_generation
            )
            key = self.audio_stream_key(response_id, item_id, content_index or 0)
            if response_generation is not None:
                self._stream_response_generations[key] = response_generation
            return key
        stream_key = (
            self.session_generation,
            response_id,
            response_generation,
            content_index or 0,
        )
        if stream_key not in self._audio_stream_map:
            self._audio_stream_counter += 1
            self._audio_stream_map[stream_key] = (
                f"doubao-audio-stream:{self.session_generation}:"
                f"{self._audio_stream_counter}"
            )
        self._audio_stream_id = self._audio_stream_map[stream_key]
        self._audio_stream_response_id = response_id
        self._audio_stream_response_generation = response_generation
        self._playback_context[self._audio_stream_id] = (
            response_id,
            None,
            content_index or 0,
        )
        if response_generation is not None:
            self._stream_response_generations[self._audio_stream_id] = (
                response_generation
            )
        return self._audio_stream_id

    def _bind_response_identity(
        self,
        response_id: Optional[str],
        *,
        item_id: Optional[str] = None,
        call_id: Optional[str] = None,
    ) -> None:
        """Resolve known item/call ownership before binding a late provider ID.

        Keep existing PCM/transcript keys so the first identified event does
        not detach earlier anonymous audio. An old item's or call's first ID
        belongs to that old generation, even if an anonymous successor is
        active. Raw provider events remain untouched.
        """
        state = self._response_state
        if (
            response_id is None
            or response_id in self._response_generation_by_id
            or response_id in self._retired_response_ids
            or response_id in state.invalid_response_ids
            or response_id in state.superseded_response_ids
        ):
            return

        context = state.tool_call_context.get(call_id)
        generation = (
            context[3]
            if context is not None and context[0] == self.session_generation
            else None
        )
        if generation is None and item_id is not None:
            owners = {
                owner_generation
                for key, owner_generation in self._stream_response_generations.items()
                if self._playback_context.get(key, (None, None, None))[1] == item_id
            }
            owners.update(
                owner[3]
                for owner in state.tool_call_context.values()
                if owner[0] == self.session_generation
                and owner[2] == item_id
                and owner[3] is not None
            )
            if len(owners) == 1:
                generation = next(iter(owners))
        if generation is None and item_id in self._retired_item_ids:
            # A start-only item can retire without ever creating a PCM/tool
            # mapping. Its late ID is still old, not the active successor's.
            self._retired_response_ids.add(response_id)
            return
        if generation is None:
            if state.response_state != "active" or state.active_response_id is not None:
                return
            generation = state.active_response_generation
        if generation is None:
            return
        if generation == state.active_response_generation:
            if state.active_response_id is not None:
                return
            super().start_response(response_id)
            self._current_response_id = response_id
        if generation in self._retired_response_generations:
            self._retired_response_ids.add(response_id)
        if generation in state.invalid_response_generations:
            state.invalid_response_ids.add(response_id)
        self._response_generation_by_id[response_id] = generation
        for key, owner_generation in self._stream_response_generations.items():
            context = self._playback_context.get(key)
            if (
                owner_generation == generation
                and context is not None
                and context[0] is None
            ):
                self._playback_context[key] = (response_id, context[1], context[2])
        for owner, key in list(self._audio_stream_map.items()):
            if owner[1] is None and owner[2] == generation:
                self._audio_stream_map[
                    (owner[0], response_id, generation, owner[3])
                ] = key
        for call_id, context in list(state.tool_call_context.items()):
            if (
                context[0] == self.session_generation
                and context[1] is None
                and context[3] == generation
            ):
                state.tool_call_context[call_id] = (
                    context[0],
                    response_id,
                    context[2],
                    generation,
                )
        if self._audio_stream_response_generation == generation:
            self._audio_stream_response_id = response_id

    def _retire_response_audio(
        self,
        response_id: Optional[str],
        response_generation: Optional[int] = None,
        item_id: Optional[str] = None,
    ) -> None:
        if response_id:
            self._retired_response_ids.add(response_id)
        if item_id:
            self._retired_item_ids.add(item_id)
        generation = (
            response_generation
            if response_generation is not None
            else self._response_state.active_response_generation
        )
        if generation is not None:
            self._retired_response_generations.add(generation)
            if response_id is not None:
                self._response_generation_by_id[response_id] = generation
            for key, owner_generation in self._stream_response_generations.items():
                context = self._playback_context.get(key)
                if (
                    owner_generation == generation
                    and context is not None
                    and context[1] is not None
                ):
                    self._retired_item_ids.add(context[1])
        self._discard_unattributed_audio = True

    def _discard_response_playback(
        self,
        result: TickResult,
        response_id: Optional[str],
        *,
        reason: str,
        generation: Optional[int] = None,
    ) -> None:
        """Cut only the affected response, at a provider-confirmed boundary.

        Speech detection alone does not establish cancellation. A late cancel
        may arrive after a successor, so never clear the whole playback queue.
        """
        if generation is not None:
            keys = {
                key
                for key, owner in self._stream_response_generations.items()
                if owner == generation
            }
        elif response_id is not None:
            keys = {
                key
                for key, context in self._playback_context.items()
                if context[0] == response_id
            }
            # Older/local callers may use the response ID as a stream key.
            # An explicit mapping to another response always takes precedence.
            if response_id not in self._playback_context:
                keys.add(response_id)
        else:
            generation = self._response_state.active_response_generation
            keys = {
                key
                for key, owner_generation in self._stream_response_generations.items()
                if generation is not None and owner_generation == generation
            }
            if self._audio_stream_id is not None:
                keys.add(self._audio_stream_id)
            if self._current_item_id is not None:
                keys.add(
                    self.audio_stream_key(
                        None, self._current_item_id, self._current_content_index or 0
                    )
                )

        discarded: dict[Optional[str], int] = {}

        def retain(chunks):
            kept = []
            for pcm, key in chunks:
                if key in keys or (key is None and response_id is None):
                    discarded[key] = discarded.get(key, 0) + len(pcm)
                else:
                    kept.append((pcm, key))
            return kept

        result.agent_audio_chunks = retain(result.agent_audio_chunks)
        self._buffered_agent_audio = retain(self._buffered_agent_audio)
        self.freeze_stream_transcripts(keys, result)
        size = sum(discarded.values())
        if size:
            result.truncated_audio_bytes += size
            result.truncated_audio_streams.extend(
                {"stream_id": key, "bytes": count} for key, count in discarded.items()
            )
            result.was_truncated = True
            result.playback_truncation_applied = True
            result.interruption_audio_start_ms = (
                result.cumulative_user_audio_at_tick_start_ms
            )
            result.record_provider_control(
                action="local_audio_truncate",
                phase="local_applied",
                response_id=response_id,
                detail=reason,
            )
        # A late cancellation of an older response must not reset the active
        # successor's streaming resampler.
        if self._response_state.response_state != "active" or (
            self._response_state.active_response_generation == generation
            if generation is not None
            else self._response_state.active_response_id == response_id
        ):
            self._audio_converter.reset()

    def _clear_playback_on_provider_asr_start(self, result: TickResult) -> None:
        """Apply the native duplex demo's ASR-start playback boundary.

        Clear PCM already queued, including completed responses, without
        claiming a response.cancel acknowledgement or invalidating tools.
        Later audio is still accepted according to the provider protocol.
        """
        discarded: dict[Optional[str], int] = {}
        for pcm, key in result.agent_audio_chunks + self._buffered_agent_audio:
            discarded[key] = discarded.get(key, 0) + len(pcm)
        result.agent_audio_chunks.clear()
        self._buffered_agent_audio.clear()
        size = sum(discarded.values())
        if not size:
            return
        self.freeze_stream_transcripts(
            {key for key in discarded if key is not None}, result
        )
        for key, count in discarded.items():
            tracker = self._utterance_transcripts.get(key)
            if tracker is not None:
                tracker.discard_queued_audio(count)
                result.record_timing_event(
                    kind="playback_gap_recorded",
                    bytes_count=count,
                    source="simulation_playback",
                    detail=json.dumps(
                        {
                            "stream_id": key,
                            "discarded_byte_ranges": tracker.audio_discarded_ranges,
                        }
                    ),
                )
        self._audio_converter.reset()
        result.truncated_audio_bytes += size
        result.truncated_audio_streams.extend(
            {"stream_id": key, "bytes": count} for key, count in discarded.items()
        )
        result.was_truncated = True
        result.playback_truncation_applied = True
        result.interruption_audio_start_ms = result.cumulative_user_audio_at_tick_start_ms
        result.record_provider_control(
            action="local_audio_truncate",
            phase="local_applied",
            detail="provider_transcription_started; queued playback cleared",
        )

    def _handle_unowned_cancel(self, result: TickResult, event: Any) -> bool:
        """Resolve an ID-less cancellation without guessing between generations.

        A completed response may still own queued PCM. Include that playback
        and the latest/active response as candidates; ambiguity is diagnostic,
        not permission to cancel whichever response happens to be active.
        """
        state = self._response_state
        generations = set()
        unmapped_audio = False
        for pcm, key in [*result.agent_audio_chunks, *self._buffered_agent_audio]:
            if not pcm:
                continue
            generation = self._stream_response_generations.get(key)
            if generation is None:
                unmapped_audio = True
            else:
                generations.add(generation)
        if state.active_response_generation is not None:
            generations.add(state.active_response_generation)
        elif state.next_response_generation in self._retired_response_generations:
            generations.add(state.next_response_generation)
        generations.update(
            g for g in self._superseded_awaiting_terminal.values() if g is not None
        )
        if unmapped_audio or len(generations) != 1:
            result.record_provider_control(
                action="response.cancel",
                phase="unattributed",
                detail=(
                    f"{event.type}; response_id absent; "
                    f"candidate_generations={sorted(generations)}; "
                    f"unmapped_audio={unmapped_audio}; playback preserved"
                ),
            )
            result.ignored_lifecycle_event_ids.add(id(event))
            return True
        generation = next(iter(generations))
        if state.response_state == "active":
            return False  # The normal cancellation path owns this generation.
        result.ignored_lifecycle_event_ids.add(id(event))
        if generation in self._confirmed_cancel_generations:
            return True
        self._discard_response_playback(
            result,
            None,
            generation=generation,
            reason="provider_cancel_of_unique_completed_generation",
        )
        state.invalid_response_generations.add(generation)
        owners = {
            rid
            for rid, owner in self._response_generation_by_id.items()
            if owner == generation
        }
        state.invalid_response_ids.update(owners)
        self._confirmed_cancel_response_ids.update(owners)
        self._confirmed_cancel_generations.add(generation)
        boundary = state.tool_call_context.get(self._boundary_tool_call_id)
        if (
            self._unowned_tool_boundary == "current_tool_result_sent"
            and boundary is not None
            and boundary[3] == generation
        ):
            self._unowned_tool_boundary = None
            self._boundary_tool_call_id = None
        # Playback was frozen selectively above; do not revive a generation or
        # call the shared all-anonymous-stream transcript freeze here.
        if generation == state.next_response_generation:
            state.finish_response(None, "cancelled")
        result.record_provider_control(
            action="response.cancel",
            phase="confirmed",
            detail=(
                f"confirmed_by_{event.type}; response_id absent; "
                f"owner inferred from unique generation={generation}"
            ),
        )
        return True

    def start_response(
        self, response_id: Optional[str], *, result: Optional[TickResult] = None
    ) -> None:
        """Retire a predecessor only when the provider identifies a successor."""
        self._bind_response_identity(response_id)
        previous = self._response_state.active_response_id
        new_generation = self._response_state.response_state != "active" or (
            previous is not None and response_id is not None and previous != response_id
        )
        if previous is not None and response_id is not None and previous != response_id:
            target = result if result is not None else self._active_tick_result
            if target is not None:
                self._discard_response_playback(
                    target, previous, reason="provider_started_successor_response"
                )
                if target.events:
                    target.output_generation_boundary_event_ids.add(
                        id(target.events[-1])
                    )
            self._superseded_awaiting_terminal[previous] = (
                self._response_state.active_response_generation
            )
            self._retire_response_audio(
                previous,
                self._response_state.active_response_generation,
                self._current_item_id,
            )
        super().start_response(response_id)
        if response_id is not None:
            self._response_generation_by_id[response_id] = (
                self._response_state.active_response_generation
            )
        if new_generation:
            self._unowned_tool_boundary = None
            self._boundary_tool_call_id = None

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RetryableProviderError(
                "Not connected to Doubao API. Call connect() first."
            )
        self.check_provider_timeouts()
        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1
        return self._bg_loop.run_coroutine(
            self._async_run_tick(user_audio, tick_number),
            timeout=(self.tick_duration_ms / 1000)
            + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
        )

    async def _flush_pending_tool_results(self) -> None:
        if not self._pending_tool_results:
            return
        results = []
        queued_call_ids = set()
        for call_id, result, _request_response, _is_error in self._pending_tool_results:
            if call_id in queued_call_ids or not self.tool_result_is_deliverable(
                call_id
            ):
                self.record_provider_control(
                    action="tool_result",
                    phase="skipped",
                    response_id=self._current_response_id,
                    detail=f"stale_tool_call:{call_id}",
                )
                continue
            results.append((call_id, result))
            queued_call_ids.add(call_id)
        if not results:
            self._pending_tool_results.clear()
            return
        await self.provider.send_tool_results(results)
        continuation_calls = [
            call_id
            for call_id, _result in results
            if (
                self.tool_call_is_current(call_id)
                and self._response_state.tool_call_context[call_id][3]
                == self._response_state.next_response_generation
            )
        ]
        if (
            continuation_calls
            and self._unowned_tool_boundary != "provider_user_audio_completed"
        ):
            # Doubao can answer tool results with another tool call, without
            # emitting response.created or a spoken response in between.
            self._unowned_tool_boundary = "current_tool_result_sent"
            self._boundary_tool_call_id = continuation_calls[-1]
        for call_id, _result in results:
            self.mark_tool_result_delivered(call_id)
            self.record_provider_control(
                action="tool_result",
                phase="sent",
                response_id=self.tool_response_id(call_id),
                detail=f"tool_call:{call_id}",
            )
        self._pending_tool_results.clear()

    def mark_user_turn_complete(self) -> None:
        """Commit the final user-audio chunk after it has been transmitted."""

        if self._commit_user_turns:
            self._user_turn_end_pending = True

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        del tick_number

        async def receive_events() -> list[Any]:
            elapsed = asyncio.get_running_loop().time() - tick_start
            return await self.provider.receive_events_for_duration(
                max(0.01, self.tick_duration_ms / 1000 - elapsed)
            )

        doubao_audio = self._audio_converter.convert_input(user_audio)
        commit_after_audio = self._user_turn_end_pending
        self._user_turn_end_pending = False

        async def send_audio_and_maybe_commit() -> None:
            await self._send_audio_chunked(
                doubao_audio, self.provider.send_audio, self._chunk_size
            )
            if commit_after_audio:
                try:
                    await self.provider.commit_audio()
                except Exception as error:
                    result.record_provider_control(
                        action="input_audio_buffer.commit",
                        phase="failed",
                        response_id=self._current_response_id,
                        detail=str(error),
                    )
                    raise
                result.user_turn_committed = True
                result.record_provider_control(
                    action="input_audio_buffer.commit",
                    phase="sent",
                    response_id=self._current_response_id,
                )
                self._commit_pending_since = time.monotonic()

        _, events = await asyncio.gather(
            send_audio_and_maybe_commit(),
            receive_events(),
        )
        for event in events:
            event_observed_at_tick_ms = int(
                max(0.0, (asyncio.get_running_loop().time() - tick_start) * 1000)
            )
            result.provider_event_observed_at_tick_ms = max(
                result.provider_event_observed_at_tick_ms or 0,
                event_observed_at_tick_ms,
            )
            self._process_event(
                result,
                event,
                observed_at_tick_ms=event_observed_at_tick_ms,
            )

    def _process_event(
        self,
        result: TickResult,
        event: Any,
        *,
        observed_at_tick_ms: Optional[int] = None,
    ) -> None:
        """Normalize one Doubao event into the provider-neutral tick result."""

        result.events.append(event)
        result.provider_event_types.append(str(getattr(event, "type", "unknown")))
        if isinstance(event, (DoubaoAudioStartedEvent, DoubaoAudioDoneEvent)):
            # Retain native lifecycle hints for protocol audits. These values
            # are evidence only: an undocumented status/tts_type is not a
            # cancellation decision and must never clear playback by itself.
            result.record_provider_control(
                action=event.type,
                phase="confirmed",
                response_id=event.response_id,
                item_id=event.item_id,
                content_index=event.content_index,
                detail=json.dumps(
                    {"tts_type": event.tts_type}
                    if isinstance(event, DoubaoAudioStartedEvent)
                    else {"status_code": event.status_code},
                    ensure_ascii=False,
                ),
            )
        if isinstance(event, (DoubaoResponseDoneEvent, DoubaoResponseCancelledEvent)):
            # Preserve the raw event, but deduplicate before binding IDs or
            # changing playback. Re-inferring ownership of a replayed ID-less
            # event could otherwise assign the old terminal to a successor.
            if event.event_id:
                if event.event_id in self._received_terminal_event_ids:
                    result.ignored_lifecycle_event_ids.add(id(event))
                    return
                self._received_terminal_event_ids.add(event.event_id)
        self.observe_tool_event(result, event)
        if not isinstance(event, DoubaoFunctionCallArgumentsDoneEvent):
            self._bind_response_identity(
                getattr(event, "response_id", None),
                item_id=getattr(event, "item_id", None),
            )
        self.observe_audio_complete(event)
        if self.retain_late_transcript(result, event):
            return
        cancelled = isinstance(event, DoubaoResponseCancelledEvent) or (
            isinstance(event, DoubaoResponseDoneEvent)
            and (event.status or "").lower() in {"cancelled", "canceled"}
        )
        if cancelled:
            if event.response_id is None and self._handle_unowned_cancel(result, event):
                return
            response_id = event.response_id or self._response_state.active_response_id
            cancel_generation = self._response_generation_by_id.get(
                response_id,
                self._response_state.active_response_generation
                if response_id == self._response_state.active_response_id
                else None,
            )
            if (
                response_id is not None
                or self._response_state.response_state == "active"
            ):
                # A cancellation can follow response.done while completed PCM
                # is still queued. Handle its playback before the terminal
                # deduplication barrier, without touching successor streams.
                self._discard_response_playback(
                    result, response_id, reason="provider_confirmed_response_cancel"
                )
                if response_id is not None and (
                    self._response_state.response_state != "active"
                    or self._response_state.active_response_id != response_id
                ):
                    self._response_state.invalid_response_ids.add(response_id)
                    generation = self._response_generation_by_id.get(response_id)
                    if generation is not None:
                        self._response_state.invalid_response_generations.add(
                            generation
                        )
                if (
                    response_id is None
                    or response_id not in self._confirmed_cancel_response_ids
                ) and cancel_generation not in self._confirmed_cancel_generations:
                    result.record_provider_control(
                        action="response.cancel",
                        phase="confirmed",
                        response_id=response_id,
                        detail=f"confirmed_by_{event.type}",
                    )
                    if response_id is not None:
                        self._confirmed_cancel_response_ids.add(response_id)
                    if cancel_generation is not None:
                        self._confirmed_cancel_generations.add(cancel_generation)
                if (
                    self._unowned_tool_boundary == "current_tool_result_sent"
                    and response_id == self._response_state.active_response_id
                ):
                    self._unowned_tool_boundary = None
        if self._observe_superseded_terminal(result, event):
            return
        if not isinstance(event, DoubaoAudioDeltaEvent) and self.event_has_stale_owner(
            event
        ):
            result.ignored_lifecycle_event_ids.add(id(event))
            return
        if isinstance(event, DoubaoAudioStartedEvent):
            if event.item_id is not None and event.item_id in self._retired_item_ids:
                result.ignored_lifecycle_event_ids.add(id(event))
                return
            previous_response_id = self._current_response_id
            if self._response_state.response_state != "active":
                self._clear_current_audio_owner()
                self._skip_response_id = None
                result.skip_item_id = None
            if (
                event.response_id is None
                and self._response_state.response_state != "active"
            ):
                self.start_response(None, result=result)
                self._discard_unattributed_audio = False
            if event.response_id:
                self._current_response_id = event.response_id
                self.start_response(event.response_id, result=result)
                self._discard_unattributed_audio = False
                result.response_id = event.response_id
                if event.response_id != previous_response_id:
                    self._current_item_id = None
                    self._current_content_index = None
                    self._audio_stream_id = None
                    self._audio_stream_response_id = None
                    self._audio_stream_response_generation = None
            if event.item_id is not None:
                self._current_item_id = event.item_id
                self.set_response_item(event.item_id, event.content_index)
                result.item_id = event.item_id
                result.content_index = event.content_index
                self._audio_stream_id = None
                self._audio_stream_response_generation = None
            return
        if isinstance(event, DoubaoAudioDeltaEvent):
            previous_response_id = self._current_response_id
            response_id = (
                event.response_id
                or self._current_response_id
                or self._response_state.active_response_id
            )
            if (
                event.response_id in self._retired_response_ids
                or event.response_id in self._response_state.superseded_response_ids
                or event.response_id in self._response_state.invalid_response_ids
                or event.item_id in self._retired_item_ids
                or (
                    response_id is None
                    and event.item_id is None
                    and self._discard_unattributed_audio
                )
            ):
                # Retain the old event and discard accounting, but do not let
                # it create a new output generation (even for an empty delta).
                result.ignored_lifecycle_event_ids.add(id(event))
                if event.delta:
                    discarded_bytes = (
                        self._audio_converter.count_discarded_output_bytes(
                            base64.b64decode(event.delta),
                            stream_key=(
                                event.response_id,
                                event.item_id,
                                event.content_index or 0,
                            ),
                        )
                    )
                    key = (
                        event.item_id
                        if not event.content_index
                        else f"{event.item_id}::content:{event.content_index}"
                    )
                    if key is None:
                        matches = [
                            k
                            for k, ctx in self._playback_context.items()
                            if ctx[0] == event.response_id
                        ]
                        key = matches[0] if len(matches) == 1 else None
                    self.observe_discarded_audio(key, discarded_bytes)
                    result.truncated_audio_bytes += discarded_bytes
                    result.record_timing_event(
                        kind="late_audio_discarded",
                        bytes_count=discarded_bytes,
                        response_id=event.response_id,
                        item_id=event.item_id,
                        observed_at_tick_ms=observed_at_tick_ms,
                        source="provider_event",
                        detail="audio belonged to retired response generation",
                    )
                return
            if response_id:
                self._current_response_id = response_id
                self.start_response(response_id, result=result)
                if response_id not in self._retired_response_ids:
                    self._discard_unattributed_audio = False
                result.response_id = response_id
                if response_id != previous_response_id:
                    self._current_item_id = None
                    self._current_content_index = None
                    self._audio_stream_id = None
                    self._audio_stream_response_id = None
                    self._audio_stream_response_generation = None
            if event.item_id is not None:
                self._current_item_id = event.item_id
                self.set_response_item(event.item_id, event.content_index)
                self._audio_stream_id = None
            if event.content_index is not None:
                self._current_content_index = event.content_index
            audio_item_id = event.item_id or self._current_item_id
            if not event.delta:
                return
            if self._response_state.response_state == "idle" and response_id is None:
                self.start_response(None, result=result)
            if (
                self._skip_response_id is not None
                and response_id == self._skip_response_id
            ) or (
                result.skip_item_id is not None and audio_item_id == result.skip_item_id
            ):
                result.truncated_audio_bytes += (
                    self._audio_converter.count_discarded_output_bytes(
                        base64.b64decode(event.delta),
                        stream_key=(
                            response_id,
                            audio_item_id,
                            self._current_content_index or 0,
                        ),
                    )
                )
                return
            audio = self._audio_converter.convert_output(base64.b64decode(event.delta))
            if (
                response_id is None
                and audio_item_id is None
                and self._current_response_id is None
            ):
                # Keep the audio available through an internal stream key, but
                # make the loss of provider ownership explicit.  This is not
                # the same as late audio from a retired response, which is
                # discarded above.
                result.record_timing_event(
                    kind="unattributed_audio",
                    bytes_count=len(audio),
                    response_id=None,
                    item_id=None,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_event",
                    detail="Doubao audio delta omitted response_id and item_id",
                )
            audio_stream_id = self._audio_correlation_id(
                response_id=response_id,
                item_id=audio_item_id,
                content_index=self._current_content_index,
            )
            # Doubao deployments often omit item_id.  Keep that absence
            # explicit instead of using response_id as a fake item ID.
            result.agent_audio_chunks.append((audio, audio_stream_id))
            result.response_id = response_id
            result.item_id = audio_item_id
            result.content_index = self._current_content_index
            result.audio_stream_id = audio_stream_id if audio_item_id is None else None
            if audio_stream_id:
                transcript = self._utterance_transcripts.setdefault(
                    audio_stream_id, UtteranceTranscript(item_id=audio_stream_id)
                )
                transcript.add_audio(len(audio))
            return

        if isinstance(event, DoubaoTextDeltaEvent):
            previous_response_id = self._current_response_id
            response_id = (
                event.response_id
                or self._current_response_id
                or self._response_state.active_response_id
            )
            # An active anonymous response already owns a local generation
            # and audio stream; its text does not require a provider ID.
            if event.delta and (
                response_id or self._response_state.response_state == "active"
            ):
                self._current_response_id = response_id
                self.start_response(response_id, result=result)
                if response_id not in self._retired_response_ids:
                    self._discard_unattributed_audio = False
                result.response_id = response_id
                if response_id != previous_response_id:
                    self._current_item_id = None
                    self._current_content_index = None
                    self._audio_stream_id = None
                    self._audio_stream_response_generation = None
                    self._audio_stream_response_id = None
                if event.item_id is not None:
                    self._current_item_id = event.item_id
                    self.set_response_item(event.item_id, event.content_index)
                    self._audio_stream_id = None
                if event.content_index is not None:
                    self._current_content_index = event.content_index
                transcript_id = self._audio_correlation_id(
                    response_id=response_id,
                    item_id=self._current_item_id,
                    content_index=self._current_content_index,
                )
                transcript = self._utterance_transcripts.setdefault(
                    transcript_id,
                    UtteranceTranscript(item_id=transcript_id),
                )
                transcript.add_transcript(event.delta)
                result.record_timing_event(
                    kind="transcript_received",
                    time_source="simulation_tick_start",
                    time_precision="tick_approximation",
                    sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
                    text_chars=len(event.delta),
                    response_id=response_id,
                    item_id=self._current_item_id,
                    content_index=self._current_content_index,
                    audio_stream_id=(
                        transcript_id if self._current_item_id is None else None
                    ),
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_event",
                )
            return

        if isinstance(event, DoubaoTranscriptionStartedEvent):
            identity = (
                ("item", event.item_id)
                if event.item_id
                else (("event", event.event_id) if event.event_id else None)
            )
            if identity is not None:
                if (
                    identity in self._started_user_audio_ids
                    or identity in self._completed_user_audio_ids
                ):
                    result.ignored_lifecycle_event_ids.add(id(event))
                    return
                self._started_user_audio_ids.add(identity)
            result.vad_events.append("speech_started")
            result.record_timing_event(
                kind="provider_speech_started",
                time_source="simulation_tick_start",
                time_precision="tick_approximation",
                sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
                item_id=event.item_id,
                observed_at_tick_ms=observed_at_tick_ms,
                source="provider_vad",
                detail="Doubao protocol did not provide an audio offset",
            )
            result.user_turn_id = self.start_user_turn()
            if result.agent_audio_chunks or self._buffered_agent_audio:
                result.record_timing_event(
                    kind="barge_in_candidate",
                    time_source="simulation_tick_start",
                    time_precision="tick_approximation",
                    sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
                    response_id=self._current_response_id,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_vad",
                    detail="native ASR-start playback boundary while audio queued",
                )
            # The official 1.2.6.1 duplex Python demo clears its audio queue
            # on this server event. response.canceled is a client-cancel ACK,
            # not a prerequisite for clearing playback. No simulator label
            # or locally interpreted transcript participates in this decision.
            self._clear_playback_on_provider_asr_start(result)
            return

        if isinstance(event, DoubaoTranscriptionCompletedEvent):
            result.vad_events.append("speech_stopped")
            identity = (
                ("item", event.item_id)
                if event.item_id
                else (("event", event.event_id) if event.event_id else None)
            )
            if identity is None or identity not in self._completed_user_audio_ids:
                self._unowned_tool_boundary = "provider_user_audio_completed"
                if identity is not None:
                    self._completed_user_audio_ids.add(identity)
            self.finish_user_turn()
            return

        if getattr(event, "type", "") == "input_audio_buffer.committed":
            self._commit_pending_since = None
            result.record_provider_control(
                action="input_audio_buffer.commit",
                phase="confirmed",
                item_id=getattr(event, "item_id", None),
            )
            return

        if isinstance(event, DoubaoTranscriptionFailedEvent):
            logger.error("Doubao input transcription failed: {}", event.error)
            return

        if isinstance(event, DoubaoFunctionCallArgumentsDoneEvent):
            before = len(result.tool_calls)
            for item in event.items:
                self._append_tool_call(
                    result, item, response_id=event.response_id, item_id=event.item_id
                )
            if len(result.tool_calls) == before:
                result.ignored_lifecycle_event_ids.add(id(event))
            return

        if isinstance(event, DoubaoResponseDoneEvent):
            # ``response.done`` is terminal for the completed response.  Do
            # not retain its ID as an active utterance: a later normal user
            # speech-start must not be reported as a barge-in against it.
            response_id = (
                event.response_id
                or self._current_response_id
                or self._response_state.active_response_id
            )
            status = (event.status or "completed").lower()
            if response_id is None and self._response_state.response_state != "active":
                result.ignored_lifecycle_event_ids.add(id(event))
                logger.debug("Ignoring Doubao response.done without active response")
                return
            retired_generation = self._response_state.active_response_generation
            retired_item_id = self._current_item_id
            accepted = self.finish_response(response_id, status)
            if not accepted:
                result.ignored_lifecycle_event_ids.add(id(event))
                logger.debug(
                    f"Ignoring stale Doubao response.done (response_id={response_id})"
                )
                return
            result.response_id = response_id
            self._retire_response_audio(
                response_id,
                retired_generation,
                retired_item_id,
            )
            if status not in {"cancelled", "canceled"}:
                result.record_provider_control(
                    action="response.done",
                    phase="confirmed",
                    response_id=response_id,
                    detail=f"confirmed_by_response.done; status={status}",
                )
            self._current_response_id = None
            self._current_item_id = None
            self._current_content_index = None
            self._audio_stream_id = None
            self._audio_stream_response_id = None
            self._audio_stream_response_generation = None
            if status in {"failed", "error"}:
                details = event.status_details
                details = details if isinstance(details, dict) else {"raw": details}
                error = details.get("error") or {}
                error = error if isinstance(error, dict) else {"message": str(error)}
                raise provider_application_error(
                    "Doubao",
                    code=error.get("code") or "response_failed",
                    message=error.get("message") or "Realtime response failed",
                    details=details,
                )
            if (
                status not in {"cancelled", "canceled"}
                and self._skip_response_id == response_id
            ):
                self._skip_response_id = None
            return
        if isinstance(event, DoubaoResponseCancelledEvent):
            response_id = (
                event.response_id
                or self._current_response_id
                or self._response_state.active_response_id
            )
            if response_id is None and self._response_state.response_state != "active":
                logger.debug(
                    "Ignoring Doubao response.cancelled without active response"
                )
                return
            retired_generation = self._response_state.active_response_generation
            accepted = self.supersede_response(response_id)
            if not accepted:
                logger.debug(
                    "Ignoring stale Doubao response.cancelled "
                    f"(response_id={response_id})"
                )
                return
            self._retire_response_audio(
                response_id,
                retired_generation,
                self._current_item_id,
            )
            self._current_response_id = None
            self._current_item_id = None
            self._current_content_index = None
            self._audio_stream_id = None
            self._audio_stream_response_id = None
            self._audio_stream_response_generation = None
            # Keep skip/retired-generation filtering until the next explicit
            # response boundary; cancellation confirmation does not prove that
            # all old audio deltas have drained from the socket.
            return
        if isinstance(event, DoubaoSessionClosedEvent):
            self._current_response_id = None
            raise RetryableProviderError(
                "Doubao realtime session was closed by the server"
            )
        if isinstance(event, DoubaoErrorEvent):
            self._current_response_id = None
            raise provider_application_error(
                "Doubao",
                code=event.error.get("code"),
                message=event.error.get("message"),
                details=event.error,
            )
        if (
            isinstance(event, DoubaoUnknownEvent)
            and getattr(event, "type", "") == "error"
        ):
            self._current_response_id = None
            raise RetryableProviderError(
                f"Doubao realtime receive error: {getattr(event, 'raw', {})}"
            )

    def _append_tool_call(
        self,
        result: TickResult,
        item: dict[str, Any],
        *,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
    ) -> None:
        # The Duplex API's ``response.function_call_arguments.done`` event
        # identifies calls by ``call_id``, ``name``, and ``arguments``.  Its
        # reference client does not require an item-level ``type`` field, and
        # production events may omit that optional field.  Do not discard a
        # valid call solely because ``type`` is absent; validate the actual
        # function-call fields instead.
        if not isinstance(item, dict):
            logger.warning("Ignoring malformed Doubao tool-call item: {!r}", item)
            return
        response_id = item.get("response_id") or response_id
        item_id = item.get("item_id") or item.get("id") or item_id
        self._bind_response_identity(
            response_id, item_id=item_id, call_id=item.get("call_id")
        )
        active = self._response_state.active_response_id
        if response_id is not None and (
            response_id in self._retired_response_ids
            or response_id in self._response_state.superseded_response_ids
            or response_id in self._response_state.invalid_response_ids
        ):
            return
        if item_id is not None and item_id in self._retired_item_ids:
            return
        call_id = item.get("call_id")
        name = item.get("name")
        if not call_id or not name or call_id in self._emitted_tool_call_ids:
            return
        if self._unowned_tool_boundary == "current_tool_result_sent" and (
            not self.tool_call_is_current(self._boundary_tool_call_id)
        ):
            self._unowned_tool_boundary = None
            self._boundary_tool_call_id = None
        if (
            response_id is None
            and self._response_state.response_state not in {"idle", "active"}
            and self._unowned_tool_boundary is not None
        ):
            result.record_provider_control(
                action="tool_call_owner",
                phase="inferred",
                detail=(
                    f"{self._unowned_tool_boundary}; call_id={call_id}; "
                    "provider_response_id_absent"
                ),
            )
            self._clear_current_audio_owner()
            self.start_response(None, result=result)
            self._discard_unattributed_audio = False
        elif not self.tool_owner_is_admissible(result, response_id, call_id):
            return
        if self._response_state.response_state != "active" or (
            response_id is not None and response_id != active
        ):
            self.start_response(response_id, result=result)
            self._clear_current_audio_owner()
            self._current_response_id = response_id
            self._discard_unattributed_audio = False
        raw_arguments = item.get("arguments")
        try:
            arguments = (
                raw_arguments
                if isinstance(raw_arguments, dict)
                else json.loads(raw_arguments)
            )
        except (TypeError, json.JSONDecodeError):
            logger.warning("Recording Doubao tool call with invalid JSON: {}", call_id)
            reason = "missing_arguments" if raw_arguments is None else "invalid_json"
            arguments = {"__tau2_invalid_tool_arguments__": reason}
        if not isinstance(arguments, dict):
            logger.warning(
                "Recording Doubao tool call with non-object arguments: {}", call_id
            )
            arguments = {"__tau2_invalid_tool_arguments__": "non_object_json"}
        self._emitted_tool_call_ids.add(call_id)
        result.tool_call_ids.append(call_id)
        self.register_tool_call(
            call_id,
            response_id=response_id or self._current_response_id,
            item_id=item_id or self._current_item_id,
        )
        result.tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
