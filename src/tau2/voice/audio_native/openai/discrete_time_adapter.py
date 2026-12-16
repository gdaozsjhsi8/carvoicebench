"""Discrete-time adapter for OpenAI Realtime API.

Provides a tick-based interface for the OpenAI Realtime API using the
shared DiscreteTimeAdapter template method for tick lifecycle management.

OpenAI-specific behavior includes truncating interrupted output and ordering
client-created responses after VAD turn completion and pending tool outputs.

Usage:
    adapter = DiscreteTimeOpenAIAdapter(
        tick_duration_ms=200,
        send_audio_instant=False,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)

    adapter.disconnect()
"""

import asyncio
import base64
import json
import time
from typing import Any, List, Optional

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
)
from tau2.data_model.audio import AudioEncoding, AudioFormat
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.voice.audio_native.adapter import (
    DiscreteTimeAdapter,
    RetryableProviderError,
)
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingPCMConverter
from tau2.voice.audio_native.errors import (
    NonRetryableProviderError,
    is_retryable_provider_transport_error,
    provider_application_error,
)
from tau2.voice.audio_native.openai.events import (
    AudioDeltaEvent,
    AudioDoneEvent,
    AudioTranscriptDeltaEvent,
    AudioTranscriptDoneEvent,
    ConversationItemAddedEvent,
    ConversationItemCreatedEvent,
    ConversationItemTruncatedEvent,
    ErrorEvent,
    FunctionCallArgumentsDoneEvent,
    InputAudioBufferCommittedEvent,
    OutputItemAddedEvent,
    OutputItemDoneEvent,
    ResponseCancelledEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    SpeechStartedEvent,
    SpeechStoppedEvent,
    UnknownEvent,
)
from tau2.voice.audio_native.openai.provider import (
    OpenAIRealtimeProvider,
    OpenAIVADConfig,
    OpenAIVADMode,
)
from tau2.voice.audio_native.tick_result import TickResult, UtteranceTranscript

OPENAI_VAD_ITEM_CREATION_TIMEOUT_SECONDS = 30.0
OPENAI_TRUNCATE_ACK_TIMEOUT_SECONDS = 30.0
OPENAI_COMMIT_ACK_TIMEOUT_SECONDS = 30.0


class DiscreteTimeOpenAIAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time simulation with OpenAI Realtime API.

    Uses the shared DiscreteTimeAdapter template for tick lifecycle. It keeps
    server-side VAD and interruption enabled while creating responses on the
    client so tool outputs and response.create have deterministic ordering.
    """

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = False,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[OpenAIRealtimeProvider] = None,
        audio_format: Optional[AudioFormat] = None,
    ):
        super().__init__(
            tick_duration_ms,
            audio_format=audio_format,
            send_audio_instant=send_audio_instant,
        )

        self._chunk_size = int(
            DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE * 2 * self._voip_interval_ms / 1000
        )
        self._provider_audio_format = AudioFormat(
            encoding=AudioEncoding.PCM_S16LE,
            sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
            channels=1,
        )
        self._audio_converter = StreamingPCMConverter(
            input_sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
            output_sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
        )

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.model = model
        self.reasoning_effort = reasoning_effort
        self._provider = provider
        self._owns_provider = provider is None

        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._user_speech_active = False
        self._client_controls_vad_response = False
        self._vad_turn_waiting_for_response = False
        self._vad_response_request_sent = False
        self._vad_turn_item_id: Optional[str] = None
        self._vad_turn_item_created = False
        self._vad_turn_stopped_at: Optional[float] = None
        self._manual_vad_enabled = False
        self._manual_user_turn_end_pending = False
        self._commit_pending_since: Optional[float] = None
        self._pending_truncate_items: dict[tuple[str, int], float] = {}
        # OpenAI can emit the same completed function-call event more than
        # once (for example when an output-item completion and the direct
        # arguments.done notification both reach the adapter).  Keep this
        # session-scoped set separate from response-state ownership so a
        # duplicate can never enqueue a second tool execution.
        self._emitted_tool_call_ids: set[str] = set()
        self._response_tool_call_ids: set[str] = set()
        self._retired_response_ids: set[str] = set()
        self._retired_item_ids: set[str] = set()
        self._discard_unattributed_audio = False

    @property
    def provider(self) -> OpenAIRealtimeProvider:
        if self._provider is None:
            self._provider = OpenAIRealtimeProvider(
                model=self.model,
                reasoning_effort=self.reasoning_effort,
            )
        return self._provider

    @property
    def is_connected(self) -> bool:
        return self._connected and self._bg_loop.is_running

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
    ) -> None:
        if vad_config is not None:
            vad_config = OpenAIVADConfig.model_validate(
                vad_config.model_dump()
                if hasattr(vad_config, "model_dump")
                else vad_config
            )
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()

        self.begin_provider_session()

        self._reset_server_vad_state()
        self._pending_truncate_items.clear()
        self._commit_pending_since = None
        self._emitted_tool_call_ids.clear()
        self._response_tool_call_ids.clear()
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._discard_unattributed_audio = False

        if vad_config is None:
            vad_config = OpenAIVADConfig.for_model(
                self.model or getattr(self._provider, "model", None)
            )

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect(system_prompt, tools, vad_config),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeOpenAIAdapter connected to OpenAI Realtime API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"Failed to connect to OpenAI Realtime API: {e}")
            self._bg_loop.stop()
            self._reset_server_vad_state()
            self._commit_pending_since = None
            self._emitted_tool_call_ids.clear()
            self._response_tool_call_ids.clear()
            self._retired_response_ids.clear()
            self._retired_item_ids.clear()
            self._discard_unattributed_audio = False
            if isinstance(e, NonRetryableProviderError):
                raise
            if is_retryable_provider_transport_error(e):
                if isinstance(e, RetryableProviderError):
                    raise
                raise RetryableProviderError(
                    f"Failed to connect to OpenAI Realtime API: {e}"
                ) from e
            raise

    async def _async_connect(self, system_prompt, tools, vad_config) -> None:
        if vad_config is None:
            vad_config = OpenAIVADConfig.for_model(
                self.model or getattr(self._provider, "model", None)
            )
        vad_config = OpenAIVADConfig.model_validate(
            vad_config.model_dump() if hasattr(vad_config, "model_dump") else vad_config
        )
        setup_complete = False
        try:
            await self.provider.connect()
            self._client_controls_vad_response = vad_config.mode in {
                OpenAIVADMode.SERVER_VAD,
                OpenAIVADMode.SEMANTIC_VAD,
            }
            self._manual_vad_enabled = vad_config.mode == OpenAIVADMode.MANUAL
            await self.provider.configure_session(
                system_prompt=system_prompt,
                tools=tools,
                vad_config=vad_config,
                audio_format=self._provider_audio_format,
            )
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
                        "Failed to disconnect OpenAI provider after connection "
                        f"setup error: {cleanup_error}"
                    )

    def disconnect(self) -> None:
        from tau2.utils.attempts import AttemptIsolationError

        if not self._connected:
            if self._owns_provider and getattr(
                self._provider, "has_unclosed_connection", False
            ):
                raise AttemptIsolationError("OpenAI setup left an unclosed connection")
            return

        disconnect_error = None
        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
                )
            except Exception as e:
                logger.warning(f"Error during disconnect: {e}")
                disconnect_error = e

        self._bg_loop.stop()
        self._connected = False
        self.invalidate_provider_session()
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self.clear_buffers()
        self._reset_server_vad_state()
        self._manual_vad_enabled = False
        self._manual_user_turn_end_pending = False
        self._pending_truncate_items.clear()
        self._commit_pending_since = None
        self._emitted_tool_call_ids.clear()
        self._response_tool_call_ids.clear()
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._discard_unattributed_audio = False
        if disconnect_error is not None or (
            self._owns_provider
            and getattr(self._provider, "has_unclosed_connection", False)
        ):
            raise AttemptIsolationError(
                f"OpenAI disconnect was not confirmed: {disconnect_error}"
            ) from disconnect_error
        logger.info("DiscreteTimeOpenAIAdapter disconnected")

    def _reset_server_vad_state(self) -> None:
        """Forget user-turn state that belongs to the current API session."""

        self._user_speech_active = False
        self._client_controls_vad_response = False
        self._vad_turn_waiting_for_response = False
        self._vad_response_request_sent = False
        self._vad_turn_item_id = None
        self._vad_turn_item_created = False
        self._vad_turn_stopped_at = None
        self._manual_vad_enabled = False
        self._manual_user_turn_end_pending = False

    async def _async_disconnect(self) -> None:
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def has_pending_provider_state(self) -> bool:
        """Include OpenAI response/create/VAD/truncate state in shutdown."""

        provider = self._provider
        return bool(
            super().has_pending_provider_state()
            or (
                provider is not None
                and (
                    provider.response_active
                    or provider.response_create_pending
                    or provider.response_create_deferred
                )
            )
            or self._vad_turn_waiting_for_response
            or self._manual_user_turn_end_pending
            or self._commit_pending_since is not None
            or self._pending_truncate_items
        )

    def check_provider_timeouts(self) -> None:
        """Persist OpenAI control-plane timeouts before propagating them."""

        try:
            self.provider.raise_if_response_create_stalled()
        except RetryableProviderError as error:
            detail = str(error)
            # The provider has already retired its pending response.create.
            # Clear the adapter-side send marker as well; otherwise a pending
            # Server-VAD turn can remain permanently blocked from retrying
            # during shutdown drain or the next normal tick.
            self._vad_response_request_sent = False
            self.record_provider_control(
                action="response.create",
                phase="timeout",
                response_id=self._response_state.active_response_id,
                detail=detail,
            )
            self.record_runtime_diagnostic(
                kind="provider_timeout",
                action="response.create",
                phase="timeout",
                response_id=self._response_state.active_response_id,
                detail=detail,
            )
            raise

        now = time.monotonic()
        expired_item_id = next(
            (
                item_id
                for item_id, sent_at in self._pending_truncate_items.items()
                if now - sent_at >= OPENAI_TRUNCATE_ACK_TIMEOUT_SECONDS
            ),
            None,
        )
        if expired_item_id is not None:
            sent_at = self._pending_truncate_items.pop(expired_item_id)
            item_id, content_index = expired_item_id
            detail = (
                "OpenAI conversation.item.truncate was not confirmed within "
                f"{OPENAI_TRUNCATE_ACK_TIMEOUT_SECONDS:.0f} seconds "
                f"(elapsed={now - sent_at:.1f}s)"
            )
            stream_key = (
                item_id if content_index == 0 else f"{item_id}::content:{content_index}"
            )
            response_id = self._playback_context.get(stream_key, (None, None, 0))[0]
            self.record_provider_control(
                action="conversation.item.truncate",
                phase="timeout",
                response_id=response_id,
                item_id=item_id,
                content_index=content_index,
                detail=detail,
            )
            self.record_runtime_diagnostic(
                kind="provider_timeout",
                action="conversation.item.truncate",
                phase="timeout",
                response_id=response_id,
                item_id=item_id,
                content_index=content_index,
                detail=detail,
            )
            raise RetryableProviderError(detail)

        if self._commit_pending_since is not None:
            elapsed = now - self._commit_pending_since
            if elapsed >= OPENAI_COMMIT_ACK_TIMEOUT_SECONDS:
                detail = (
                    "OpenAI input_audio_buffer.commit was not confirmed within "
                    f"{OPENAI_COMMIT_ACK_TIMEOUT_SECONDS:.0f} seconds "
                    f"(elapsed={elapsed:.1f}s)"
                )
                self._commit_pending_since = None
                self.record_provider_control(
                    action="input_audio_buffer.commit",
                    phase="timeout",
                    response_id=self._response_state.active_response_id,
                    detail=detail,
                )
                self.record_runtime_diagnostic(
                    kind="provider_timeout",
                    action="input_audio_buffer.commit",
                    phase="timeout",
                    response_id=self._response_state.active_response_id,
                    detail=detail,
                )
                raise RetryableProviderError(detail)

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        if not self.is_connected:
            raise RetryableProviderError(
                "Not connected to OpenAI Realtime API. Call connect() first."
            )

        try:
            self.check_provider_timeouts()
        except RetryableProviderError:
            raise

        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1

        try:
            return self._bg_loop.run_coroutine(
                self._async_run_tick(user_audio, tick_number),
                timeout=self.tick_duration_ms / 1000
                + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
            )
        except Exception as e:
            logger.error(f"Error in run_tick (tick={tick_number}): {e}")
            raise

    async def _flush_pending_tool_results(self) -> None:
        request_continuation = False
        sent_tool_result = False
        for (
            call_id,
            result_str,
            _request_response,
            _is_error,
        ) in self._pending_tool_results:
            if not self.tool_result_is_deliverable(call_id):
                self.record_provider_control(
                    action="tool_result",
                    phase="skipped",
                    detail=f"stale_tool_call:{call_id}",
                )
                continue
            # Submit every output before requesting one continuation. This is
            # required for responses containing multiple function calls and
            # also closes the response.create race between individual outputs.
            await self.provider.send_tool_result(
                call_id,
                result_str,
                request_response=False,
            )
            self.mark_tool_result_delivered(call_id)
            request_continuation |= bool(
                _request_response and self.tool_call_is_current(call_id)
            )
            self.record_provider_control(
                action="tool_result",
                phase="sent",
                response_id=self.tool_response_id(call_id),
                detail=f"tool_call:{call_id}",
            )
            sent_tool_result = True
        self._pending_tool_results.clear()
        # Do not create a response when every queued output belonged to an
        # invalidated response/session and was skipped above.
        if (
            request_continuation
            and sent_tool_result
            and not self._user_speech_active
            and not self._shutdown_drain_active
        ):
            if (
                self._client_controls_vad_response
                and self._vad_turn_waiting_for_response
                and not self._vad_response_request_sent
            ):
                # The client-controlled VAD response has not been requested
                # yet. The function outputs above will therefore precede the
                # eventual response.create on this same WebSocket.
                logger.debug(
                    "OpenAI tool continuation merged into the pending VAD turn"
                )
            else:
                sent = await self.provider.request_response()
                if sent:
                    self.record_provider_control(
                        action="response.create",
                        phase="sent",
                        response_id=self._response_state.active_response_id,
                        detail="tool_continuation",
                    )

    async def _request_vad_response_if_ready(self) -> None:
        """Create one response after a client-controlled VAD turn ends."""

        if self._shutdown_drain_active or not self._client_controls_vad_response:
            return
        if not self._vad_turn_waiting_for_response or self._user_speech_active:
            return
        if self._vad_response_request_sent:
            return
        # ``speech_stopped`` is the authoritative Server-VAD boundary.  Do
        # not wait for a matching conversation.item.created event: item
        # notifications may be reordered or arrive in a later simulation tick,
        # and waiting for them can suppress the only response.create forever.
        # The item-created flag remains diagnostic only.
        if self.provider.response_active or self.provider.response_create_pending:
            return

        sent = await self.provider.request_response()
        if sent:
            self._vad_response_request_sent = True
            self.record_provider_control(
                action="response.create",
                phase="sent",
                response_id=self._response_state.active_response_id,
            )

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """OpenAI-specific: send audio, receive events, process events."""

        async def receive_events():
            elapsed_so_far = asyncio.get_running_loop().time() - tick_start
            remaining = max(0.01, (self.tick_duration_ms / 1000) - elapsed_so_far)
            return await self.provider.receive_events_for_duration(remaining)

        provider_audio = self._audio_converter.convert_input(user_audio)
        _, events = await asyncio.gather(
            self._send_audio_chunked(
                provider_audio, self.provider.send_audio, self._chunk_size
            ),
            receive_events(),
        )

        if self._manual_vad_enabled and self._manual_user_turn_end_pending:
            self._manual_user_turn_end_pending = False
            await self.provider.commit_audio()
            self._commit_pending_since = time.monotonic()
            result.user_turn_committed = True
            result.record_provider_control(
                action="input_audio_buffer.commit",
                phase="sent",
                response_id=self._response_state.active_response_id,
            )
            if not self._shutdown_drain_active:
                sent = await self.provider.request_response()
                result.record_provider_control(
                    action="response.create",
                    phase="sent" if sent else "skipped",
                    response_id=self._response_state.active_response_id,
                    detail="manual_vad_turn",
                )

        for event in events:
            event_observed_at_tick_ms = int(
                max(0.0, (asyncio.get_running_loop().time() - tick_start) * 1000)
            )
            result.provider_event_observed_at_tick_ms = max(
                result.provider_event_observed_at_tick_ms or 0,
                event_observed_at_tick_ms,
            )
            await self._process_event(
                result,
                event,
                observed_at_tick_ms=event_observed_at_tick_ms,
            )

        # Process all response terminal/cancellation events before requesting
        # the response for a completed VAD turn. Any tool outputs flushed at
        # the beginning of this tick are already ordered ahead of this create.
        await self._request_vad_response_if_ready()

        # A separate tool result that arrived after a response.create remains
        # deferred until that response reaches a terminal boundary.
        if not self._shutdown_drain_active:
            await self.provider.flush_deferred_response()

    def mark_user_turn_complete(self) -> None:
        """Commit the final PCM chunk in MANUAL VAD mode."""
        if self._manual_vad_enabled:
            self._manual_user_turn_end_pending = True

    async def _process_event(
        self,
        result: TickResult,
        event: Any,
        *,
        observed_at_tick_ms: Optional[int] = None,
    ) -> None:
        """Process an OpenAI Realtime event."""
        result.events.append(event)
        result.provider_event_types.append(str(getattr(event, "type", "unknown")))
        self.observe_tool_event(result, event)
        self.observe_audio_complete(event)
        if self.retain_late_transcript(result, event):
            return
        if not isinstance(event, AudioDeltaEvent) and self.event_has_stale_owner(event):
            result.ignored_lifecycle_event_ids.add(id(event))
            return

        if isinstance(event, AudioDeltaEvent):
            item_id = getattr(event, "item_id", None)
            event_response_id = getattr(event, "response_id", None)
            if (
                event_response_id in self._retired_response_ids
                or event_response_id in self._response_state.superseded_response_ids
                or event_response_id in self._response_state.invalid_response_ids
                or item_id in self._retired_item_ids
                or (
                    event_response_id is None
                    and item_id is None
                    and self._discard_unattributed_audio
                )
            ):
                discarded_bytes = self._audio_converter.count_discarded_output_bytes(
                    base64.b64decode(event.delta),
                    stream_key=(event_response_id, item_id, event.content_index or 0),
                )
                content_index = getattr(event, "content_index", None) or 0
                stream_key = (
                    item_id
                    if not content_index
                    else f"{item_id}::content:{content_index}"
                )
                self.observe_discarded_audio(stream_key, discarded_bytes)
                result.truncated_audio_bytes += discarded_bytes
                result.record_timing_event(
                    kind="late_audio_discarded",
                    bytes_count=discarded_bytes,
                    response_id=event_response_id,
                    item_id=item_id,
                    content_index=getattr(event, "content_index", None),
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_event",
                    detail="audio belonged to retired OpenAI response/item",
                )
                return
            response_id = event_response_id or (self._response_state.active_response_id)
            content_index = getattr(event, "content_index", None)
            if response_id:
                self.start_response(response_id)
                result.response_id = response_id
            if item_id:
                self.set_response_item(item_id, content_index or 0)
                result.item_id = item_id
                result.content_index = content_index or 0

            stream_key = (
                self.audio_stream_key(response_id, item_id, content_index or 0)
                if item_id
                else None
            )
            if result.skip_item_id is not None:
                if stream_key == result.skip_item_id:
                    provider_audio = base64.b64decode(event.delta)
                    discarded_bytes = (
                        self._audio_converter.count_discarded_output_bytes(
                            provider_audio,
                            stream_key=(response_id, item_id, content_index or 0),
                        )
                    )
                    result.truncated_audio_bytes += discarded_bytes
                    return
                else:
                    result.skip_item_id = None

            provider_audio = base64.b64decode(event.delta)
            framework_audio = self._audio_converter.convert_output(provider_audio)
            item_id = stream_key
            result.agent_audio_chunks.append((framework_audio, item_id))

            if item_id:
                if item_id not in self._utterance_transcripts:
                    self._utterance_transcripts[item_id] = UtteranceTranscript(
                        item_id=item_id
                    )
                self._utterance_transcripts[item_id].add_audio(len(framework_audio))

        elif isinstance(event, AudioTranscriptDeltaEvent):
            item_id = getattr(event, "item_id", None)
            event_response_id = getattr(event, "response_id", None)
            if (
                event_response_id in self._retired_response_ids
                or item_id in self._retired_item_ids
                or (
                    event_response_id is None
                    and item_id is None
                    and self._discard_unattributed_audio
                )
            ):
                return
            response_id = event_response_id or (self._response_state.active_response_id)
            content_index = getattr(event, "content_index", None)
            if response_id:
                self.start_response(response_id)
                result.response_id = response_id
            if item_id:
                self.set_response_item(item_id, content_index or 0)
                result.item_id = item_id
                result.content_index = content_index or 0
            if item_id and event.delta:
                provider_item_id = item_id
                item_id = self.audio_stream_key(
                    response_id, item_id, content_index or 0
                )
                if item_id not in self._utterance_transcripts:
                    self._utterance_transcripts[item_id] = UtteranceTranscript(
                        item_id=item_id
                    )
                self._utterance_transcripts[item_id].add_transcript(event.delta)
                result.record_timing_event(
                    kind="transcript_received",
                    time_source="simulation_tick_start",
                    time_precision="tick_approximation",
                    sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
                    text_chars=len(event.delta),
                    response_id=response_id,
                    item_id=provider_item_id,
                    content_index=content_index or 0,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_event",
                )

        elif isinstance(event, SpeechStartedEvent):
            logger.debug(f"Speech started detected at {event.audio_start_ms}ms")
            result.vad_events.append("speech_started")
            result.record_timing_event(
                kind="provider_speech_started",
                time_source=("provider_audio_offset" if event.audio_start_ms is not None else "simulation_tick_start"),
                time_precision=("provider_reported" if event.audio_start_ms is not None else "tick_approximation"),
                sim_time_ms=(
                    event.audio_start_ms
                    if event.audio_start_ms is not None
                    else result.cumulative_user_audio_at_tick_start_ms
                ),
                item_id=event.item_id,
                observed_at_tick_ms=observed_at_tick_ms,
                source="provider_vad",
            )
            self._user_speech_active = True
            result.user_turn_id = self.start_user_turn()
            interrupted_response_id = self._response_state.active_response_id
            interrupted_item_id = self._response_state.active_item_id
            if self._response_state.response_state == "active":
                if interrupted_response_id:
                    self._retired_response_ids.add(interrupted_response_id)
                if interrupted_item_id:
                    self._retired_item_ids.add(interrupted_item_id)
                self._discard_unattributed_audio = True
                self.supersede_response(interrupted_response_id)
                result.record_provider_control(
                    action="response.cancel",
                    phase="expected",
                    response_id=interrupted_response_id,
                    detail="provider automatic VAD cancellation; no client cancel was sent",
                )
            # Supersession suppresses old continuation, never result delivery.
            if self._client_controls_vad_response:
                self._vad_turn_waiting_for_response = True
                self._vad_response_request_sent = False
                self._vad_turn_item_id = None
                self._vad_turn_item_created = False
                self._vad_turn_stopped_at = None
                # A continuation queued for the interrupted response is stale;
                # the new user turn will receive its own client-created reply.
                self.provider.discard_deferred_response()

            has_agent_audio = result.agent_audio_chunks or self._buffered_agent_audio
            if has_agent_audio:
                interrupted_streams = {
                    key
                    for _, key in result.agent_audio_chunks + self._buffered_agent_audio
                    if key is not None
                }
                last_item_id = None
                if result.agent_audio_chunks:
                    last_item_id = result.agent_audio_chunks[-1][1]
                elif self._buffered_agent_audio:
                    last_item_id = self._buffered_agent_audio[-1][1]
                if last_item_id:
                    _, provider_item_id, content_index = self._playback_context.get(
                        last_item_id, (interrupted_response_id, last_item_id, 0)
                    )
                    self._retired_item_ids.add(provider_item_id)
                else:
                    provider_item_id, content_index = None, None

                if self._buffered_agent_audio:
                    buffered_bytes = sum(len(c[0]) for c in self._buffered_agent_audio)
                    result.agent_audio_received_bytes += buffered_bytes
                    result.truncated_audio_bytes += buffered_bytes
                    self._buffered_agent_audio.clear()

                audio_start_ms = (
                    event.audio_start_ms if event.audio_start_ms is not None else 0
                )
                result.truncate_agent_audio(
                    item_id=last_item_id,
                    audio_start_ms=audio_start_ms,
                    cumulative_user_audio_at_tick_start_ms=result.cumulative_user_audio_at_tick_start_ms,
                    bytes_per_tick=result.bytes_per_tick,
                )
                self.freeze_stream_transcripts(interrupted_streams, result)
                result.record_provider_control(
                    action="local_audio_truncate",
                    phase="local_applied",
                    response_id=interrupted_response_id,
                    item_id=provider_item_id,
                    content_index=content_index,
                    detail="local playback queue truncated before provider truncate",
                )
                result.record_timing_event(
                    kind="barge_in_candidate",
                    time_source=("provider_audio_offset" if event.audio_start_ms is not None else "legacy_zero_fallback"),
                    time_precision=("provider_reported" if event.audio_start_ms is not None else "unknown"),
                    sim_time_ms=audio_start_ms,
                    response_id=interrupted_response_id,
                    item_id=provider_item_id,
                    content_index=content_index,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_vad",
                    detail="active agent audio existed at speech start",
                )

                # Align server conversation history; automatic VAD cancels generation.
                for stream_key in sorted(interrupted_streams):
                    stream_response_id, provider_item_id, content_index = (
                        self._playback_context.get(
                            stream_key, (interrupted_response_id, stream_key, 0)
                        )
                    )
                    # ``get_played_agent_audio`` includes silence padding to a
                    # full tick.  The provider truncate command also needs the
                    # duration for this item only: one Tick may contain the
                    # tail of an earlier item followed by the current item.
                    # ``truncate_agent_audio`` has already removed audio after
                    # the local interruption point.
                    played_bytes = self._played_bytes_by_stream.get(
                        stream_key, 0
                    ) + sum(
                        len(chunk)
                        for chunk, item_id in result.agent_audio_chunks
                        if item_id == stream_key
                    )
                    audio_end_ms = int(
                        played_bytes / self.audio_format.bytes_per_second * 1000
                    )
                    try:
                        await self.provider.truncate_item(
                            item_id=provider_item_id,
                            content_index=content_index,
                            audio_end_ms=audio_end_ms,
                        )
                    except Exception as error:
                        result.record_provider_control(
                            action="conversation.item.truncate",
                            phase="failed",
                            response_id=stream_response_id,
                            item_id=provider_item_id,
                            content_index=content_index,
                            detail=str(error),
                        )
                        raise
                    result.record_provider_control(
                        action="conversation.item.truncate",
                        phase="sent",
                        response_id=stream_response_id,
                        item_id=provider_item_id,
                        content_index=content_index,
                    )
                    self._pending_truncate_items[(provider_item_id, content_index)] = (
                        time.monotonic()
                    )

        elif isinstance(event, SpeechStoppedEvent):
            logger.debug(f"Speech stopped detected at {event.audio_end_ms}ms")
            result.vad_events.append("speech_stopped")
            self._user_speech_active = False
            self.finish_user_turn()
            if self._client_controls_vad_response:
                self._vad_turn_item_id = event.item_id
                self._vad_turn_item_created = False
                self._vad_turn_stopped_at = time.monotonic()

        elif isinstance(event, InputAudioBufferCommittedEvent):
            self._commit_pending_since = None
            result.record_provider_control(
                action="input_audio_buffer.commit",
                phase="confirmed",
                response_id=self._response_state.active_response_id,
                item_id=getattr(event, "item_id", None),
            )

        elif isinstance(
            event,
            (ConversationItemAddedEvent, ConversationItemCreatedEvent),
        ):
            item = event.item if isinstance(event.item, dict) else {}
            is_user_message = (
                item.get("type") == "message" and item.get("role") == "user"
            )
            if (
                self._client_controls_vad_response
                and self._vad_turn_waiting_for_response
                and not self._user_speech_active
                and self._vad_turn_item_id is not None
                and event.item_id == self._vad_turn_item_id
                and is_user_message
            ):
                self._vad_turn_item_created = True

        elif isinstance(event, FunctionCallArgumentsDoneEvent):
            if event.call_id and event.name:
                response_id = getattr(event, "response_id", None)
                item_id = getattr(event, "item_id", None)
                if not self.tool_owner_is_admissible(
                    result, response_id, event.call_id
                ):
                    return

                # Prefer the provider's explicit response ownership whenever
                # it is present.  A terminal response may still have delayed
                # function-call events in the receive queue; those events
                # must not supersede/reopen the next response.
                if response_id and response_id in self._retired_response_ids:
                    logger.debug(
                        "Ignoring stale OpenAI tool call for retired response "
                        f"(call_id={event.call_id}, response_id={response_id})"
                    )
                    return
                active_response_id = self._response_state.active_response_id
                if (
                    response_id
                    and active_response_id is not None
                    and response_id != active_response_id
                ):
                    logger.debug(
                        "Ignoring OpenAI tool call for non-active response "
                        f"(call_id={event.call_id}, response_id={response_id}, "
                        f"active={active_response_id})"
                    )
                    return

                # A call_id is globally unique within a provider session.  Do
                # this check before any local response creation so duplicates
                # cannot resurrect a completed/cancelled response.
                if event.call_id in self._emitted_tool_call_ids:
                    logger.debug(
                        f"Ignoring duplicate OpenAI tool call (call_id={event.call_id})"
                    )
                    return

                # Without a response_id, accept a call only while there is
                # evidence of a live/pending provider response, or while the
                # local state is still idle.  Terminal local state plus no
                # provider pending marker is the signature of a late event.
                if response_id is None:
                    if (
                        self._user_speech_active
                        and self._response_state.response_state
                        not in {"idle", "active"}
                    ):
                        # Keep raw evidence above, but do not invent a new
                        # response owner while the cancelled one is draining.
                        return
                    provider_has_response = bool(
                        getattr(self.provider, "response_active", False)
                        or getattr(self.provider, "response_create_pending", False)
                    )
                    if (
                        self._response_state.response_state not in {"idle", "active"}
                        and not provider_has_response
                    ):
                        logger.debug(
                            "Ignoring unowned late OpenAI tool call "
                            f"(call_id={event.call_id}, "
                            f"state={self._response_state.response_state})"
                        )
                        return

                if self._response_state.response_state != "active":
                    self.start_response(response_id)
                elif response_id:
                    self.start_response(response_id)
                if item_id:
                    # output_index locates an item in response.output; it is
                    # not the content_index of an audio part in that item.
                    self.set_response_item(item_id)
                try:
                    arguments = json.loads(event.arguments)
                except (TypeError, json.JSONDecodeError):
                    reason = (
                        "missing_arguments"
                        if event.arguments is None
                        else "invalid_json"
                    )
                    arguments = {"__tau2_invalid_tool_arguments__": reason}
                if not isinstance(arguments, dict):
                    arguments = {"__tau2_invalid_tool_arguments__": "non_object_json"}

                # This is a completed submission, not an arguments delta.
                # Preserve an invalid first submission as an environment
                # error; a repeated call_id cannot silently repair it.

                tool_call = ToolCall(
                    id=event.call_id,
                    name=event.name,
                    arguments=arguments,
                )
                self._emitted_tool_call_ids.add(event.call_id)
                self._response_tool_call_ids.add(event.call_id)
                result.tool_calls.append(tool_call)
                result.tool_call_ids.append(event.call_id)
                self.register_tool_call(
                    event.call_id,
                    response_id=response_id or self._response_state.active_response_id,
                    item_id=item_id or self._response_state.active_item_id,
                )
                logger.debug(f"Tool call detected: {event.name}({event.call_id})")

        elif isinstance(event, (OutputItemAddedEvent, OutputItemDoneEvent)):
            item_id = getattr(event, "item_id", None)
            if item_id in self._retired_item_ids:
                logger.debug(
                    "Ignoring delayed OpenAI output item for retired item "
                    f"(item_id={item_id})"
                )
                return
            if item_id:
                self.set_response_item(item_id, 0)
                result.item_id = item_id
                result.content_index = 0

        elif isinstance(event, AudioDoneEvent):
            logger.debug(f"Audio done for item {event.item_id}")

        elif isinstance(event, AudioTranscriptDoneEvent):
            logger.debug(f"Transcript done for item {event.item_id}")

        elif isinstance(event, ResponseCreatedEvent):
            if (
                event.response_id is not None
                and event.response_id in self._retired_response_ids
            ):
                logger.debug(
                    "Ignoring delayed OpenAI response.created for retired "
                    f"response (response_id={event.response_id})"
                )
                return
            previous_response_id = self._response_state.active_response_id
            locally_requested = self.provider.response_create_pending
            accepted = self.provider.note_response_created(event.response_id)
            # The provider validates response ownership first.  Updating the
            # shared state machine before that check would let a delayed
            # response.created overwrite the live successor response.
            if not accepted:
                logger.debug(
                    "Ignoring stale/duplicate OpenAI response.created "
                    f"(response_id={event.response_id})"
                )
                return
            self.start_response(event.response_id)
            self._discard_unattributed_audio = False
            if (
                previous_response_id is not None
                and previous_response_id != event.response_id
            ):
                self._retired_response_ids.add(previous_response_id)
                self._response_tool_call_ids.clear()
            result.response_id = event.response_id
            if (
                accepted
                and self._vad_turn_waiting_for_response
                and not self._user_speech_active
                and (self._vad_response_request_sent or not locally_requested)
            ):
                # Either this acknowledges our VAD-turn response.create or it
                # is an unexpected automatic response that already owns the
                # completed user turn.
                self._vad_turn_waiting_for_response = False
                self._vad_response_request_sent = False
                self._vad_turn_item_id = None
                self._vad_turn_item_created = False
                self._vad_turn_stopped_at = None
            logger.debug("Response created")

        elif isinstance(event, ResponseCancelledEvent):
            retired_response_id = (
                event.response_id or self._response_state.active_response_id
            )
            retired_item_id = self._response_state.active_item_id
            accepted = self.provider.note_response_cancelled(event.response_id)
            if not accepted:
                logger.debug(
                    "Ignoring stale OpenAI response.cancelled "
                    f"(response_id={event.response_id})"
                )
                return
            self.supersede_response(event.response_id)
            if retired_response_id:
                self._retired_response_ids.add(retired_response_id)
            if retired_item_id:
                self._retired_item_ids.add(retired_item_id)
            self._discard_unattributed_audio = True
            self._response_tool_call_ids.clear()
            result.record_provider_control(
                action="response.cancel",
                phase="confirmed",
                response_id=event.response_id,
            )
            logger.debug(
                "Response cancelled "
                f"(response_id={event.response_id}, accepted={accepted})"
            )

        elif isinstance(event, ResponseDoneEvent):
            status = (event.status or "").lower()
            if status in {"cancelled", "canceled"}:
                retired_response_id = (
                    event.response_id or self._response_state.active_response_id
                )
                retired_item_id = self._response_state.active_item_id
                accepted = self.provider.note_response_cancelled(event.response_id)
                if not accepted:
                    logger.debug(
                        "Ignoring stale OpenAI cancelled response.done "
                        f"(response_id={event.response_id})"
                    )
                    return
                self.supersede_response(event.response_id)
                if retired_response_id:
                    self._retired_response_ids.add(retired_response_id)
                if retired_item_id:
                    self._retired_item_ids.add(retired_item_id)
                self._discard_unattributed_audio = True
                self._response_tool_call_ids.clear()
                result.record_provider_control(
                    action="response.cancel",
                    phase="confirmed",
                    response_id=event.response_id,
                    detail="confirmed_by_response.done",
                )
            elif status == "failed":
                retired_response_id = (
                    event.response_id or self._response_state.active_response_id
                )
                retired_item_id = self._response_state.active_item_id
                accepted = self.provider.note_response_failed(event.response_id)
                if not accepted:
                    logger.debug(
                        "Ignoring stale failed OpenAI response "
                        f"(response_id={event.response_id})"
                    )
                    return
                self.finish_response(event.response_id, "failed")
                if retired_response_id:
                    self._retired_response_ids.add(retired_response_id)
                if retired_item_id:
                    self._retired_item_ids.add(retired_item_id)
                self._discard_unattributed_audio = True
                self._response_tool_call_ids.clear()
                details = (
                    event.status_details
                    if isinstance(event.status_details, dict)
                    else {"raw_status_details": event.status_details}
                )
                error = details.get("error") or {}
                if not isinstance(error, dict):
                    error = {"raw_error": error}
                raise provider_application_error(
                    "OpenAI",
                    code=error.get("code") or details.get("type") or "response_failed",
                    message=error.get("message") or "Realtime response failed",
                    details=details,
                )
            else:
                # An incomplete response still owns its executed tool outputs,
                # but cannot revive a continuation queued before the terminal
                # event. This must not depend on which tick the output arrived in.
                retired_response_id = (
                    event.response_id or self._response_state.active_response_id
                )
                retired_item_id = self._response_state.active_item_id
                accepted = self.provider.note_response_done(event.response_id)
                if not accepted:
                    logger.debug(
                        "Ignoring stale OpenAI response.done "
                        f"(response_id={event.response_id})"
                    )
                    return
                self.finish_response(event.response_id, status or "completed")
                if status == "incomplete":
                    self.provider.discard_deferred_response()
                if retired_response_id:
                    self._retired_response_ids.add(retired_response_id)
                if retired_item_id:
                    self._retired_item_ids.add(retired_item_id)
                self._discard_unattributed_audio = True
                self._response_tool_call_ids.clear()
            logger.debug(f"Response done (status={event.status or 'unknown'})")

        elif isinstance(event, ConversationItemTruncatedEvent):
            self._pending_truncate_items.pop(
                (event.item_id, event.content_index or 0), None
            )
            result.record_provider_control(
                action="conversation.item.truncate",
                phase="confirmed",
                item_id=event.item_id,
                content_index=event.content_index,
            )

        elif isinstance(event, ErrorEvent):
            raise provider_application_error(
                "OpenAI",
                code=event.code,
                message=event.message,
            )

        elif isinstance(event, UnknownEvent) and getattr(event, "type", "") == "error":
            raise RetryableProviderError(
                f"OpenAI realtime receive error: {getattr(event, 'raw', {})}"
            )

        else:
            logger.debug(f"Event {event.type} received")
