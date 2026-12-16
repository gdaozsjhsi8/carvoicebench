"""Discrete-time audio native adapter for Qwen Audio Realtime API.

This adapter provides a tick-based interface for Qwen Realtime API, designed
for discrete-time simulation where audio time is the primary clock.

Key features:
- Tick-based interface via run_tick()
- PCM sample-rate conversion (framework ↔ Qwen PCM16)
- Audio capping: max bytes_per_tick of agent audio per tick
- Audio buffering: excess agent audio carries to next tick
- Proportional transcript: text distributed based on audio played
- Interruption handling via VAD speech_started events

Audio format notes:
- Framework: 16kHz PCM16 (32000 bytes/sec)
- Qwen input: 16kHz PCM16 (32000 bytes/sec)
- Qwen output: 24kHz PCM16 (48000 bytes/sec)

Usage:
    adapter = DiscreteTimeQwenAdapter(
        tick_duration_ms=1000,
        send_audio_instant=True,
    )
    adapter.connect(system_prompt, tools, vad_config)

    for tick in range(max_ticks):
        result = adapter.run_tick(user_audio_bytes, tick_number=tick)
        # result.get_played_agent_audio() - capped agent PCM audio
        # result.proportional_transcript - text for this tick
        # result.tool_calls - function calls

    adapter.disconnect()

Reference: https://www.alibabacloud.com/help/en/model-studio/realtime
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
from tau2.voice.audio_native.errors import (
    NonRetryableProviderError,
    is_retryable_provider_transport_error,
    provider_application_error,
)
from tau2.voice.audio_native.qwen.events import (
    QwenAudioDeltaEvent,
    QwenAudioDoneEvent,
    QwenAudioTranscriptDeltaEvent,
    QwenErrorEvent,
    QwenFunctionCallArgumentsDoneEvent,
    QwenInputAudioBufferCommittedEvent,
    QwenInputAudioTranscriptionCompletedEvent,
    QwenOutputItemAddedEvent,
    QwenOutputItemDoneEvent,
    QwenResponseCanceledEvent,
    QwenResponseCancelledEvent,
    QwenResponseCreatedEvent,
    QwenResponseDoneEvent,
    QwenSessionClosedEvent,
    QwenSpeechStartedEvent,
    QwenSpeechStoppedEvent,
    QwenTimeoutEvent,
    QwenUnknownEvent,
)
from tau2.voice.audio_native.qwen.provider import (
    QWEN_INPUT_BYTES_PER_SECOND,
    QWEN_RESPONSE_CONFIRMATION_TIMEOUT_SECONDS,
    QwenRealtimeProvider,
    QwenVADConfig,
    QwenVADMode,
)
from tau2.voice.audio_native.tick_result import (
    TickResult,
    UtteranceTranscript,
)


class DiscreteTimeQwenAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time full-duplex simulation with Qwen Realtime API.

    Implements DiscreteTimeAdapter for Qwen Audio Realtime API.

    This adapter runs an async event loop in a background thread to communicate
    with the Qwen API, while exposing a synchronous interface for the agent
    and orchestrator.

    Audio conversion is handled automatically:
    - Input: framework PCM16 16kHz → Qwen PCM16 16kHz
    - Output: Qwen PCM16 24kHz → framework PCM16 16kHz

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        bytes_per_tick: Audio bytes per tick in framework PCM format.
        send_audio_instant: If True, send audio in one call per tick.
            If False, send in 20ms chunks with sleeps (VoIP-style streaming).
        provider: Optional provider instance. Created lazily if not provided.
    """

    COMMIT_CONFIRMATION_TIMEOUT_SECONDS = 30.0

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = True,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[QwenRealtimeProvider] = None,
        voice: str = "longanqian",
    ):
        """Initialize the discrete-time Qwen adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            send_audio_instant: If True, send audio in one call (discrete-time mode).
            model: Model to use. Defaults to None (provider default).
                If provider is also provided, this is ignored.
            reasoning_effort: Not supported by Qwen. Must be None.
            provider: Optional provider instance. Created lazily if not provided.
            voice: Voice to use. Default: longanqian.
        """
        if reasoning_effort is not None:
            raise ValueError(
                f"Qwen provider does not support reasoning_effort (got '{reasoning_effort}')"
            )
        super().__init__(tick_duration_ms, send_audio_instant=send_audio_instant)

        self._chunk_size = int(
            QWEN_INPUT_BYTES_PER_SECOND * self._voip_interval_ms / 1000
        )
        self.voice = voice

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.model = model

        # PCM converter between framework and Qwen sample rates.
        self._audio_converter = StreamingPCMConverter(
            input_sample_rate=16000,
            output_sample_rate=24000,
        )

        # Provider - created lazily if not provided
        self._provider = provider
        self._owns_provider = provider is None

        # Async event loop management
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False
        self._emitted_tool_call_ids: set[str] = set()
        self._response_has_valid_tool_calls = False
        self._response_in_progress = False
        self._response_tool_call_ids: set[str] = set()
        self._cancelled_tool_call_ids: set[str] = set()
        self._server_vad_enabled = False
        self._manual_vad_enabled = False
        self._manual_user_turn_end_pending = False
        self._manual_turn_waiting_id: Optional[int] = None
        self._commit_pending_since: Optional[float] = None
        self._user_speech_active = False
        self._manual_response_requested = False
        self._interrupted_unconfirmed_manual_response = False
        self._response_cancel_requested = False
        self._response_cancel_generation = 0
        self._response_cancel_response_generation: Optional[int] = None
        self._response_cancel_sent_at: Optional[float] = None
        self._response_cancel_scheduled_at: Optional[float] = None
        self._response_cancel_send_task: Optional[asyncio.Task] = None
        self._response_cancel_event_id: Optional[str] = None
        self._cancel_send_error = None
        self._response_cancel_timeout_seconds = (
            QWEN_RESPONSE_CONFIRMATION_TIMEOUT_SECONDS
        )
        self._response_cancel_send_timeout_seconds = (
            QWEN_RESPONSE_CONFIRMATION_TIMEOUT_SECONDS
        )
        self._session_generation = 0
        self._current_item_id: Optional[str] = None
        self._server_vad_turn_waiting = False
        self._server_vad_waiting_user_turn_id: Optional[int] = None
        self._response_request_generation = 0
        # (session generation, local request generation, requested user turn).
        # None as the turn denotes a tool continuation, not a newer VAD turn.
        self._pending_response_request: Optional[tuple[int, int, Optional[int]]] = None
        # Local correlation key for audio that arrives after a barge-in. It is
        # separate from provider item_id because Qwen can omit item IDs on
        # late audio deltas.
        self._skip_response_id: Optional[str] = None
        self._retired_response_ids: set[str] = set()
        self._retired_item_ids: set[str] = set()
        self._retired_response_generations: set[int] = set()
        self._discard_unattributed_audio = False
        # Only explicit provider declarations can fill a missing audio item ID.
        # Scope by session and response generation; never borrow the last item
        # (which may be a tool, another message, or a cancelled response).
        self._declared_message_items: dict[tuple, set[str]] = {}

    def clear_buffers(self) -> None:
        super().clear_buffers()
        self._declared_message_items.clear()
        self._current_item_id = None

    def _message_scope(self, response_id: Optional[str]) -> Optional[tuple]:
        state = self._response_state
        if (
            response_id is None
            or response_id != state.active_response_id
            or state.response_state != "active"
            or response_id in self._retired_response_ids
            or response_id in state.invalid_response_ids
            or response_id in state.superseded_response_ids
        ):
            return None
        return (self.session_generation, state.active_response_generation, response_id)

    def _declare_message_item(self, event: Any) -> None:
        item = getattr(event, "item", None) or {}
        kind = getattr(event, "item_type", None) or item.get("type")
        role = getattr(event, "role", None) or item.get("role")
        scope = self._message_scope(event.response_id)
        if scope is not None and event.item_id and kind == "message" and role == "assistant":
            self._declared_message_items.setdefault(scope, set()).add(event.item_id)

    def _correlate_output_item(self, result: TickResult, event: Any) -> Any:
        """Return a local view; the original event remains untouched in the log."""
        if event.type not in {
            "response.audio.delta", "response.audio.done",
            "response.audio_transcript.delta", "response.audio_transcript.done",
        } or event.item_id is not None:
            return event
        scope = self._message_scope(event.response_id)
        candidates = self._declared_message_items.get(scope, set())
        item_id = next(iter(candidates)) if len(candidates) == 1 else None
        if item_id in self._retired_item_ids:
            item_id = None
        result.record_timing_event(
            kind="output_item_correlated" if item_id else "output_item_unresolved",
            response_id=event.response_id,
            item_id=item_id,
            content_index=getattr(event, "content_index", None),
            source="provider_item_correlation",
            detail=(
                "unique declared assistant message in the same active response; raw event unchanged"
                if item_id else "no unique declared owner; no item ID was inferred"
            ),
        )
        return event.model_copy(update={"item_id": item_id}) if item_id else event

    @property
    def provider(self) -> QwenRealtimeProvider:
        """Get the provider, creating it if needed."""
        if self._provider is None:
            self._provider = QwenRealtimeProvider(model=self.model, voice=self.voice)
        return self._provider

    @property
    def is_connected(self) -> bool:
        """Check if connected to the API."""
        return self._connected and self._bg_loop.is_running

    @property
    def flush_tool_results_before_execute(self) -> bool:
        """Observe VAD events/manual commits before selecting a continuation.

        Manual commits can queue a new user turn in this tick. Flushing after
        that boundary avoids an extra old-tool reply and a one-tick delay for
        an otherwise idle committed turn.
        """
        return False

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
    ) -> None:
        """Connect to the Qwen API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration. Defaults to server VAD.
        """
        vad_config = QwenVADConfig.model_validate(
            vad_config.model_dump()
            if hasattr(vad_config, "model_dump")
            else (vad_config or {})
        )
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()
        if self._owns_provider and getattr(
            self._provider, "has_unclosed_connection", False
        ):
            raise AttemptIsolationError("Qwen previous socket is not confirmed CLOSED")

        # Invalidate cancellation tasks left over from a previous session
        # before starting a new provider session.
        self._session_generation = self.begin_provider_session()

        self._emitted_tool_call_ids.clear()
        self._response_has_valid_tool_calls = False
        self._response_in_progress = False
        self._response_tool_call_ids.clear()
        self._cancelled_tool_call_ids.clear()
        self._user_speech_active = False
        self._manual_response_requested = False
        self._interrupted_unconfirmed_manual_response = False
        self._clear_response_cancellation_request()
        self._response_cancel_response_generation = None
        self._response_cancel_sent_at = None
        self._server_vad_turn_waiting = False
        self._server_vad_waiting_user_turn_id = None
        self._pending_response_request = None
        self._manual_user_turn_end_pending = False
        self._manual_turn_waiting_id = None
        self._commit_pending_since = None
        self._current_item_id = None
        self._skip_response_id = None
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._retired_response_generations.clear()
        self._discard_unattributed_audio = False

        # Default VAD config
        if vad_config is None:
            vad_config = QwenVADConfig()
        vad_config = QwenVADConfig.model_validate(
            vad_config.model_dump() if hasattr(vad_config, "model_dump") else vad_config
        )
        self._cancel_send_error = None
        self._server_vad_enabled = vad_config.mode == QwenVADMode.SERVER_VAD
        self._manual_vad_enabled = vad_config.mode == QwenVADMode.MANUAL

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect_with_timeout(
                    system_prompt,
                    tools,
                    vad_config,
                ),
                timeout=(
                    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT
                    + DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT
                    + 1.0
                ),
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeQwenAdapter connected to Qwen API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(f"DiscreteTimeQwenAdapter failed to connect: {e}")
            self._bg_loop.stop()
            self._connected = False
            self._tick_count = 0
            self._cumulative_user_audio_ms = 0
            self.clear_buffers()
            self._audio_converter.reset()
            self._emitted_tool_call_ids.clear()
            self._response_has_valid_tool_calls = False
            self._response_in_progress = False
            self._response_tool_call_ids.clear()
            self._cancelled_tool_call_ids.clear()
            self._server_vad_enabled = False
            self._user_speech_active = False
            self._manual_response_requested = False
            self._interrupted_unconfirmed_manual_response = False
            self._pending_response_request = None
            self._clear_response_cancellation_request()
            self._response_cancel_response_generation = None
            self._response_cancel_sent_at = None
            if isinstance(e, NonRetryableProviderError):
                raise
            if is_retryable_provider_transport_error(e):
                if isinstance(e, RetryableProviderError):
                    raise
                raise RetryableProviderError(
                    f"Failed to connect to Qwen API: {e}"
                ) from e
            raise

    async def _async_connect_with_timeout(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: QwenVADConfig,
    ) -> None:
        """Bound setup inside the provider event loop so cancellation can clean up."""
        await asyncio.wait_for(
            self._async_connect(system_prompt, tools, vad_config),
            timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
        )

    async def _async_connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: QwenVADConfig,
    ) -> None:
        """Async connection and configuration."""
        vad_config = QwenVADConfig.model_validate(vad_config.model_dump())
        setup_complete = False
        try:
            await self.provider.connect()
            await self.provider.configure_session(
                system_prompt=system_prompt,
                tools=tools,
                vad_config=vad_config,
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
                        "Failed to disconnect Qwen provider after connection "
                        f"setup error: {cleanup_error}"
                    )

    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        self._session_generation = self.invalidate_provider_session()
        disconnect_error = None
        if self._bg_loop.is_running:
            try:
                self._bg_loop.run_coroutine(
                    self._async_disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
                )
            except Exception as e:
                disconnect_error = e
                logger.warning(f"Error during disconnect: {e}")

        self._bg_loop.stop()
        self._connected = False
        self._tick_count = 0
        self._cumulative_user_audio_ms = 0
        self.clear_buffers()
        self._audio_converter.reset()
        self._emitted_tool_call_ids.clear()
        self._response_has_valid_tool_calls = False
        self._response_in_progress = False
        self._response_tool_call_ids.clear()
        self._cancelled_tool_call_ids.clear()
        self._server_vad_enabled = False
        self._manual_vad_enabled = False
        self._manual_user_turn_end_pending = False
        self._manual_turn_waiting_id = None
        self._commit_pending_since = None
        self._user_speech_active = False
        self._current_item_id = None
        self._manual_response_requested = False
        self._interrupted_unconfirmed_manual_response = False
        self._clear_response_cancellation_request()
        self._response_cancel_response_generation = None
        self._response_cancel_sent_at = None
        self._server_vad_turn_waiting = False
        self._server_vad_waiting_user_turn_id = None
        self._pending_response_request = None
        self._skip_response_id = None
        self._retired_response_ids.clear()
        self._retired_item_ids.clear()
        self._retired_response_generations.clear()
        self._discard_unattributed_audio = False
        if disconnect_error is not None or (
            self._owns_provider
            and getattr(self._provider, "has_unclosed_connection", False)
        ):
            raise AttemptIsolationError(
                f"Qwen disconnect was not confirmed: {disconnect_error}"
            ) from disconnect_error
        logger.info("DiscreteTimeQwenAdapter disconnected")

    async def _async_disconnect(self) -> None:
        """Async disconnection."""
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def has_pending_provider_state(self) -> bool:
        """Include Qwen response/create/cancel/VAD barriers in shutdown."""

        provider = self._provider
        return bool(
            super().has_pending_provider_state()
            or (
                provider is not None
                and (provider.response_active or provider.response_create_pending)
            )
            or self._response_cancel_requested
            or self._response_cancel_sent_at is not None
            or self._manual_response_requested
            or self._manual_user_turn_end_pending
            or self._manual_turn_waiting_id is not None
            or self._commit_pending_since is not None
            or self._server_vad_turn_waiting
        )

    def check_provider_timeouts(self) -> None:
        """Check response, cancellation, and commit acknowledgements."""

        if self._cancel_send_error is not None:
            generation, error = self._cancel_send_error
            self._cancel_send_error = None
            if generation == self.session_generation:
                raise error

        try:
            self.provider.raise_if_response_create_stalled()
            self._raise_if_response_cancel_stalled()
            if self._commit_pending_since is not None:
                elapsed = time.monotonic() - self._commit_pending_since
                if elapsed >= self.COMMIT_CONFIRMATION_TIMEOUT_SECONDS:
                    detail = (
                        "Qwen input_audio_buffer.commit was not confirmed within "
                        f"{self.COMMIT_CONFIRMATION_TIMEOUT_SECONDS:.0f} seconds "
                        f"(elapsed={elapsed:.1f}s)"
                    )
                    self._commit_pending_since = None
                    raise RetryableProviderError(detail)
        except RetryableProviderError as error:
            detail = str(error)
            action = (
                "response.cancel"
                if "response.cancel" in detail
                else (
                    "input_audio_buffer.commit"
                    if "input_audio_buffer.commit" in detail
                    else "response.create"
                )
            )
            if action == "response.create":
                self._record_response_create_error(error)
            else:
                self.record_provider_control(
                    action=action,
                    phase="timeout",
                    response_id=self._response_state.active_response_id,
                    detail=detail,
                )
                self.record_runtime_diagnostic(
                    kind="provider_timeout",
                    action=action,
                    phase="timeout",
                    response_id=self._response_state.active_response_id,
                    detail=detail,
                )
            raise

    def run_tick(
        self, user_audio: bytes, tick_number: Optional[int] = None
    ) -> TickResult:
        """Run one tick of the simulation.

        Args:
            user_audio: User audio bytes in 16kHz PCM_S16LE format.
            tick_number: Optional tick number for logging.

        Returns:
            TickResult with audio in 16kHz PCM_S16LE format.
        """
        if not self.is_connected:
            raise RetryableProviderError(
                "Not connected to Qwen API. Call connect() first."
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

    def _raise_if_response_cancel_stalled(self) -> None:
        """Bound both sending and acknowledgement of a current cancellation."""
        if not self._response_cancel_requested:
            return
        if self._response_cancel_response_generation is not None and (
            (
                self._response_state.active_response_generation is not None
                and self._response_state.active_response_generation
                != self._response_cancel_response_generation
            )
            or (
                self._response_state.active_response_generation is None
                and not self._response_in_progress
            )
        ):
            self.record_runtime_diagnostic(
                kind="stale_cancel_timeout_suppressed",
                action="response.cancel",
                phase="stale",
                response_id=self._response_state.active_response_id,
                detail="active response generation changed before cancel confirmation",
            )
            self._clear_response_cancellation_request()
            return
        if self._response_cancel_sent_at is None:
            if (
                self._response_cancel_scheduled_at is not None
                and time.monotonic() - self._response_cancel_scheduled_at
                >= self._response_cancel_send_timeout_seconds
            ):
                task = self._response_cancel_send_task
                self._clear_response_cancellation_request()
                if task is not None and not task.done():
                    # Timeout checks can run on the synchronous tick caller,
                    # while this task belongs to the provider background loop.
                    loop = task.get_loop()
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(task.cancel)
                raise RetryableProviderError(
                    "Qwen response.cancel send timed out before completion"
                )
            return
        if (
            time.monotonic() - self._response_cancel_sent_at
            < self._response_cancel_timeout_seconds
        ):
            return
        response_id = self._response_state.active_response_id
        self._clear_response_cancellation_request()
        raise RetryableProviderError(
            "Qwen response.cancel was sent but not confirmed before timeout "
            f"(response_id={response_id or 'unknown'})"
        )

    def mark_user_turn_complete(self) -> None:
        """Commit the final PCM chunk in MANUAL VAD mode."""
        if self._manual_vad_enabled:
            self._manual_user_turn_end_pending = True

    def _record_response_create_error(self, error: RetryableProviderError) -> None:
        """Persist a response.create failure raised inside an async path."""

        detail = str(error)
        self._manual_response_requested = False
        if (
            self._server_vad_enabled
            and self._server_vad_waiting_user_turn_id is not None
            and "response.create" in detail
        ):
            self._server_vad_turn_waiting = True
        phase = "timeout" if "response.create" in detail else "failed"
        self.record_provider_control(
            action="response.create",
            phase=phase,
            response_id=self._response_state.active_response_id,
            detail=detail,
        )
        self.record_runtime_diagnostic(
            kind="provider_timeout" if phase == "timeout" else "provider_error",
            action="response.create",
            phase=phase,
            response_id=self._response_state.active_response_id,
            detail=detail,
        )

    async def _request_response_with_diagnostics(
        self, *, user_turn_id: Optional[int] = None
    ) -> bool:
        """Bind a create to its user turn before sending, never to a later turn."""
        request = None
        if (
            not self.provider.response_active
            and not self.provider.response_create_pending
        ):
            self._response_request_generation += 1
            request = (
                self.session_generation,
                self._response_request_generation,
                user_turn_id,
            )
            self._pending_response_request = request
        try:
            sent = await self.provider.request_response()
        except Exception as error:
            if request is not None and self._pending_response_request == request:
                self._pending_response_request = None
            if isinstance(error, RetryableProviderError):
                self._record_response_create_error(error)
            raise
        if (
            not sent
            and request is not None
            and self._pending_response_request == request
        ):
            self._pending_response_request = None
        return sent

    async def _flush_pending_tool_results(self) -> None:
        """Send valid tool results, then request at most one safe continuation."""
        if (
            self._response_in_progress
            or self._manual_response_requested
            or (
                self._server_vad_enabled
                and (self._user_speech_active or self._response_cancel_requested)
            )
        ):
            return

        if not self._pending_tool_results:
            await self._request_manual_response_if_ready()
            return

        # A response may emit tool-call completion before response.done, with
        # the two events landing in different simulation ticks. Wait until the
        # response is complete, then send every output before requesting one
        # continuation. This also keeps valid and malformed calls in one batch.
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
                    response_id=self._response_state.active_response_id,
                    detail=f"stale_tool_call:{call_id}",
                )
                continue
            await self.provider.send_tool_result(
                call_id,
                result_str,
                # The adapter owns continuation scheduling.  Sending tool
                # output and requesting response.create as one provider call
                # leaves a race window where Server VAD can commit a new user
                # turn between the two operations.
                request_response=False,
            )
            self.mark_tool_result_delivered(call_id)
            request_continuation |= bool(
                _request_response
                and self.tool_call_is_current(call_id)
                and call_id not in self._cancelled_tool_call_ids
            )
            self.record_provider_control(
                action="tool_result",
                phase="sent",
                response_id=self.tool_response_id(call_id),
                detail=f"tool_call:{call_id}",
            )
            sent_tool_result = True
            self._cancelled_tool_call_ids.discard(call_id)
        self._pending_tool_results.clear()
        if self._manual_vad_enabled and self._manual_turn_waiting_id is not None:
            # A reply to the committed user turn also sees all tool outputs
            # above. Do not request a second old-tool continuation.
            await self._request_manual_response_if_ready()
            return
        # If every queued output belonged to an invalidated response/session,
        # do not create an unrelated continuation response.
        if (
            request_continuation
            and sent_tool_result
            and not self._shutdown_drain_active
            and not (self._server_vad_enabled and self._server_vad_turn_waiting)
        ):
            # Server VAD owns any pending user-turn reply. Its response will
            # see the tool outputs sent above; do not race it with a create.
            # Request one continuation only after every tool output is on the
            # conversation, and only if the user has not started a new turn
            # while the outputs were being flushed.
            if self._server_vad_enabled and (
                self._user_speech_active or self._response_cancel_requested
            ):
                self._manual_response_requested = False
                return
            sent = await self._request_response_with_diagnostics()
            self._manual_response_requested = (
                sent and self._pending_response_request is not None
            )
            self.record_provider_control(
                action="response.create",
                phase="sent" if sent else "skipped",
                response_id=self._response_state.active_response_id,
                detail=(
                    "tool_continuation"
                    if sent
                    else "provider_response_already_pending_or_active"
                ),
            )
        else:
            self._manual_response_requested = False

    async def _request_manual_response_if_ready(self) -> None:
        """Retain a committed user turn until one response.create is sent.

        Multiple commits while a response is busy are already in conversation
        history; one subsequent reply can see all of them. Only coalesce commits
        that precede this create, never a newer turn committed during the await.
        """
        waiting_id = self._manual_turn_waiting_id
        if (
            self._shutdown_drain_active
            or not self._manual_vad_enabled
            or waiting_id is None
            or self._response_in_progress
            or self._manual_response_requested
            or self._response_cancel_requested
            or self.provider.response_active
            or self.provider.response_create_pending
        ):
            return
        sent = await self._request_response_with_diagnostics(user_turn_id=waiting_id)
        self._manual_response_requested = (
            sent and self._pending_response_request is not None
        )
        if sent and self._manual_turn_waiting_id == waiting_id:
            self._manual_turn_waiting_id = None
        self.record_provider_control(
            action="response.create",
            phase="sent" if sent else "skipped",
            detail=f"manual_vad_turn; user_turn_id={waiting_id}",
        )

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        """Queue a result, suppressing continuation for a cancelled response."""
        if call_id in self._cancelled_tool_call_ids or (
            self._server_vad_enabled
            and (self._user_speech_active or self._response_cancel_requested)
        ):
            request_response = False
            self._cancelled_tool_call_ids.discard(call_id)
        super().send_tool_result(
            call_id,
            result,
            request_response=request_response,
            is_error=is_error,
        )

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """Qwen-specific: convert audio, send, receive events, process."""
        # Convert framework PCM to Qwen PCM.
        qwen_audio = self._audio_converter.convert_input(user_audio)

        async def receive_events():
            elapsed_so_far = asyncio.get_running_loop().time() - tick_start
            remaining = max(0.01, (self.tick_duration_ms / 1000) - elapsed_so_far)
            return await self.provider.receive_events_for_duration(remaining)

        _, events = await asyncio.gather(
            self._send_audio_chunked(
                qwen_audio, self.provider.send_audio, self._chunk_size
            ),
            receive_events(),
        )

        if self._manual_vad_enabled and self._manual_user_turn_end_pending:
            self._manual_user_turn_end_pending = False
            self._commit_pending_since = time.monotonic()
            try:
                await self.provider.commit_audio(request_response=False)
            except RetryableProviderError as error:
                detail = str(error)
                if "response.create" in detail:
                    self._record_response_create_error(error)
                else:
                    self.record_provider_control(
                        action="input_audio_buffer.commit",
                        phase="failed",
                        response_id=self._response_state.active_response_id,
                        detail=detail,
                    )
                    self.record_runtime_diagnostic(
                        kind="provider_error",
                        action="input_audio_buffer.commit",
                        phase="failed",
                        response_id=self._response_state.active_response_id,
                        detail=detail,
                    )
                raise
            result.user_turn_committed = True
            result.user_turn_id = self.start_user_turn()
            self._manual_turn_waiting_id = result.user_turn_id
            self.finish_user_turn()
            result.record_provider_control(
                action="input_audio_buffer.commit",
                phase="sent",
                response_id=self._response_state.active_response_id,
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
        """Process a Qwen event."""
        result.events.append(event)
        result.provider_event_types.append(str(getattr(event, "type", "unknown")))
        self.observe_tool_event(result, event)
        raw_event = event
        event = self._correlate_output_item(result, event)
        # Shared late-text/audio.done fallbacks can match the only *received*
        # stream. That is not unique ownership if the provider has declared a
        # second message whose audio has not arrived yet.
        if (
            event.type in {"response.audio.done", "response.audio_transcript.done"}
            and event.item_id is None
            and len(self._declared_message_items.get(self._message_scope(event.response_id), set())) > 1
        ):
            result.ignored_lifecycle_event_ids.add(id(raw_event))
            return
        self.observe_audio_complete(event)
        if self.retain_late_transcript(result, event):
            result.ignored_lifecycle_event_ids.discard(id(event))
            result.ignored_lifecycle_event_ids.add(id(raw_event))
            return
        if not isinstance(event, QwenAudioDeltaEvent) and self.event_has_stale_owner(
            event
        ):
            result.ignored_lifecycle_event_ids.add(id(event))
            return

        if isinstance(event, QwenAudioDeltaEvent):
            item_id = event.item_id
            response_id = getattr(event, "response_id", None) or (
                self._response_state.active_response_id
            )
            content_index = getattr(event, "content_index", None)
            if (
                response_id in self._retired_response_ids
                or response_id in self._response_state.superseded_response_ids
                or response_id in self._response_state.invalid_response_ids
                or item_id in self._retired_item_ids
                or (
                    response_id is None
                    and item_id is None
                    and self._discard_unattributed_audio
                )
            ):
                if event.delta:
                    discarded_bytes = (
                        self._audio_converter.count_discarded_output_bytes(
                            base64.b64decode(event.delta),
                            stream_key=(response_id, item_id, content_index or 0),
                        )
                    )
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
                        response_id=response_id,
                        item_id=item_id,
                        observed_at_tick_ms=observed_at_tick_ms,
                        source="provider_event",
                        detail="audio belonged to retired response generation",
                    )
                return
            if response_id:
                previous_response_id = self._response_state.active_response_id
                self.start_response(response_id)
                result.response_id = response_id
                if (
                    previous_response_id is not None
                    and response_id != previous_response_id
                ):
                    self._current_item_id = None
                    item_id = event.item_id

            # A skip marker is scoped to one response generation and item. It
            # must not survive a new response/item, otherwise a late duplicate
            # item ID can suppress valid future audio indefinitely.
            if self._skip_response_id is not None and response_id is not None:
                if response_id != self._skip_response_id:
                    self._skip_response_id = None
                    result.skip_item_id = None
            if result.skip_item_id is not None and item_id is not None:
                if item_id != result.skip_item_id:
                    result.skip_item_id = None
                    self._skip_response_id = None

            # Skip audio from truncated item
            if (
                result.skip_item_id is not None
                and item_id == result.skip_item_id
                and (
                    self._skip_response_id is None
                    or response_id is None
                    or response_id == self._skip_response_id
                )
            ):
                if event.delta:
                    qwen_audio = base64.b64decode(event.delta)
                    result.truncated_audio_bytes += (
                        self._audio_converter.count_discarded_output_bytes(
                            qwen_audio,
                            stream_key=(response_id, item_id, content_index or 0),
                        )
                    )
                return

            # Decode and resample Qwen's 24kHz PCM16 to framework PCM16.
            if event.delta:
                qwen_audio = base64.b64decode(event.delta)
                framework_audio = self._audio_converter.convert_output(qwen_audio)

                if response_id is None and item_id is None:
                    result.record_timing_event(
                        kind="unattributed_audio",
                        bytes_count=len(framework_audio),
                        response_id=None,
                        item_id=None,
                        observed_at_tick_ms=observed_at_tick_ms,
                        source="provider_event",
                        detail="Qwen audio delta omitted response_id and item_id",
                    )

                stream_id = (
                    self.audio_stream_key(response_id, item_id, content_index or 0)
                    if item_id
                    else None
                )
                if framework_audio:
                    result.agent_audio_chunks.append((framework_audio, stream_id))

                # Track for transcript distribution using framework PCM bytes.
                if item_id:
                    self._current_item_id = item_id
                    self.set_response_item(item_id, content_index or 0)
                    result.item_id = item_id
                    result.content_index = content_index or 0
                    if stream_id not in self._utterance_transcripts:
                        self._utterance_transcripts[stream_id] = UtteranceTranscript(
                            item_id=stream_id
                        )
                    self._utterance_transcripts[stream_id].add_audio(
                        len(framework_audio)
                    )

        elif isinstance(event, QwenAudioTranscriptDeltaEvent):
            item_id = event.item_id
            response_id = getattr(event, "response_id", None) or (
                self._response_state.active_response_id
            )
            content_index = getattr(event, "content_index", None)
            if response_id:
                previous_response_id = self._response_state.active_response_id
                self.start_response(response_id)
                result.response_id = response_id
                if (
                    previous_response_id is not None
                    and response_id != previous_response_id
                ):
                    self._current_item_id = None
                    item_id = event.item_id
            if item_id and event.delta:
                stream_id = self.audio_stream_key(
                    response_id, item_id, content_index or 0
                )
                if stream_id not in self._utterance_transcripts:
                    self._utterance_transcripts[stream_id] = UtteranceTranscript(
                        item_id=stream_id
                    )
                self._utterance_transcripts[stream_id].add_transcript(event.delta)
                result.record_timing_event(
                    kind="transcript_received",
                    time_source="simulation_tick_start",
                    time_precision="tick_approximation",
                    sim_time_ms=result.cumulative_user_audio_at_tick_start_ms,
                    text_chars=len(event.delta),
                    response_id=response_id,
                    item_id=item_id,
                    content_index=content_index or 0,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_event",
                )

        elif isinstance(event, QwenSpeechStartedEvent):
            logger.debug("Speech started detected")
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
            if self._server_vad_enabled:
                self._server_vad_turn_waiting = True
                self._server_vad_waiting_user_turn_id = result.user_turn_id
            if self._server_vad_enabled:
                self._suppress_pending_tool_result_continuations()
                # ``response.create`` can have been written to the socket
                # without the service having created a response yet.  There
                # is nothing cancellable in that state, and Qwen rejects a
                # speculative ``response.cancel`` with "no active response".
                # Server VAD owns the new user turn, so retire the local
                # continuation marker and only cancel a response the adapter
                # has actually observed as active.
                if self._manual_response_requested and not self._response_in_progress:
                    self._manual_response_requested = False
                    self._interrupted_unconfirmed_manual_response = True
                self._request_response_cancellation_for_user_speech(result)
            # Clear buffered audio
            had_pending_agent_audio = bool(
                result.agent_audio_chunks or self._buffered_agent_audio
            )
            interrupted_streams = {
                key
                for _, key in result.agent_audio_chunks + self._buffered_agent_audio
                if key is not None
            }
            if self._buffered_agent_audio:
                buffered_bytes = sum(len(c[0]) for c in self._buffered_agent_audio)
                result.agent_audio_received_bytes += buffered_bytes
                result.truncated_audio_bytes += buffered_bytes
                self._buffered_agent_audio.clear()

            # Reset audio converter state on interruption
            self._audio_converter.reset()

            # Mark local truncation only when there is an active/pending agent
            # output.  A normal new user turn after a completed response is
            # speech detection, not an interruption.
            result.was_truncated = had_pending_agent_audio
            result.skip_item_id = (
                self._current_item_id if had_pending_agent_audio else None
            )
            self._skip_response_id = (
                self._response_state.active_response_id
                if had_pending_agent_audio
                else None
            )
            if had_pending_agent_audio:
                result.record_timing_event(
                    kind="barge_in_candidate",
                    time_source=("provider_audio_offset" if event.audio_start_ms is not None else "simulation_tick_start"),
                    time_precision=("provider_reported" if event.audio_start_ms is not None else "tick_approximation"),
                    sim_time_ms=(
                        event.audio_start_ms
                        if event.audio_start_ms is not None
                        else result.cumulative_user_audio_at_tick_start_ms
                    ),
                    item_id=self._current_item_id,
                    response_id=self._response_state.active_response_id,
                    observed_at_tick_ms=observed_at_tick_ms,
                    source="provider_vad",
                    detail="active agent audio existed at speech start",
                )
                result.truncate_agent_audio(
                    item_id=self._current_item_id,
                    audio_start_ms=(
                        event.audio_start_ms
                        if event.audio_start_ms is not None
                        else result.cumulative_user_audio_at_tick_start_ms
                    ),
                    cumulative_user_audio_at_tick_start_ms=(
                        result.cumulative_user_audio_at_tick_start_ms
                    ),
                    bytes_per_tick=result.bytes_per_tick,
                )
                self.freeze_stream_transcripts(interrupted_streams, result)
                result.record_provider_control(
                    action="local_audio_truncate",
                    phase="local_applied",
                    response_id=self._response_state.active_response_id,
                    item_id=self._current_item_id,
                    detail="Qwen protocol path only confirms response.cancel; local PCM is truncated separately",
                )

        elif isinstance(event, QwenSpeechStoppedEvent):
            self._user_speech_active = False
            self.finish_user_turn()
            # This marker is only meaningful while the interrupted user turn
            # is still in progress. Once Server VAD has ended that utterance,
            # the next response.created may legitimately belong to the new
            # user turn and must not be cancelled speculatively.
            self._interrupted_unconfirmed_manual_response = False
            result.vad_events.append("speech_stopped")

        elif isinstance(event, QwenFunctionCallArgumentsDoneEvent):
            self._append_tool_call(
                result,
                call_id=event.call_id,
                name=event.name,
                arguments_json=event.arguments,
                response_id=event.response_id,
                item_id=event.item_id,
            )

        elif isinstance(event, QwenOutputItemDoneEvent):
            item = event.item or {}
            self._declare_message_item(event)
            if event.item_id:
                self.set_response_item(event.item_id, 0)
                result.item_id = event.item_id
                result.content_index = 0
            if item.get("type") == "function_call":
                self._append_tool_call(
                    result,
                    call_id=item.get("call_id"),
                    name=item.get("name"),
                    arguments_json=item.get("arguments"),
                    response_id=event.response_id,
                    item_id=event.item_id,
                )

        elif isinstance(event, QwenInputAudioTranscriptionCompletedEvent):
            logger.debug(f"Input transcription: {event.transcript}")

        elif isinstance(event, QwenInputAudioBufferCommittedEvent):
            self._commit_pending_since = None
            result.record_provider_control(
                action="input_audio_buffer.commit",
                phase="confirmed",
                item_id=getattr(event, "item_id", None),
            )

        elif isinstance(event, QwenOutputItemAddedEvent):
            self._declare_message_item(event)
            if event.item_id:
                self.set_response_item(event.item_id, 0)
                result.item_id = event.item_id
                result.content_index = 0

        elif isinstance(event, QwenResponseCreatedEvent):
            response_id = getattr(event, "response_id", None)
            if (
                response_id is not None
                and self._response_in_progress
                and response_id == self._response_state.active_response_id
            ):
                result.ignored_lifecycle_event_ids.add(id(event))
                return
            if response_id is not None and response_id in self._retired_response_ids:
                logger.debug(
                    "Ignoring delayed Qwen response.created for retired "
                    f"response (response_id={response_id})"
                )
                return
            previous_response_id = self._response_state.active_response_id
            if (
                self._response_in_progress
                and response_id is not None
                and previous_response_id is not None
                and response_id != previous_response_id
            ):
                previous_generation = self._response_state.active_response_generation
                previous_item_id = self._current_item_id
                logger.warning(
                    "Qwen started a new response before the previous response "
                    "completed; invalidating unfinished response state"
                )
                self.supersede_response(previous_response_id)
                self._retire_response_audio(
                    previous_response_id,
                    previous_generation,
                    previous_item_id,
                )
            self.start_response(response_id)
            self._current_item_id = None
            result.response_id = response_id
            request = self._pending_response_request
            locally_requested = request is not None or self._manual_response_requested
            self._pending_response_request = None
            if (
                self._server_vad_waiting_user_turn_id is not None
                and not self._user_speech_active
                and (
                    (
                        request is not None
                        and request[0] == self.session_generation
                        and request[2] == self._server_vad_waiting_user_turn_id
                    )
                    or not locally_requested
                )
            ):
                # Only this turn's create (or an unsolicited provider start)
                # consumes its barrier. A delayed ack of create(A) must never
                # consume B, even if B has already stopped speaking.
                self._server_vad_turn_waiting = False
                self._server_vad_waiting_user_turn_id = None
            self._discard_unattributed_audio = False
            if not self._user_speech_active:
                # Qwen deployments may omit response IDs from audio deltas;
                # response.created is still a reliable generation boundary.
                self._skip_response_id = None
                result.skip_item_id = None
            # A response can span multiple simulation ticks. Reset response-local
            # bookkeeping here instead of relying on a single TickResult.
            if self._response_in_progress:
                self._cancel_current_response_tool_state()
            self._response_has_valid_tool_calls = False
            self._response_tool_call_ids.clear()
            self._response_in_progress = True
            self._manual_response_requested = False
            if (
                self._interrupted_unconfirmed_manual_response
                and self._user_speech_active
            ):
                # A manual response was sent before the user interrupted but
                # was not active at speech_started. It has now materialized
                # during that same utterance, so cancel it before it can race
                # Server VAD's response for the new turn.
                self._interrupted_unconfirmed_manual_response = False
                self._request_response_cancellation_for_user_speech(result)

        elif isinstance(event, (QwenResponseCancelledEvent, QwenResponseCanceledEvent)):
            # Cancellation affects continuation, not already completed calls.
            if event.response_id is None and not self._response_in_progress:
                logger.debug("Ignoring Qwen response.cancelled without active response")
                return
            retired_generation = self._response_state.active_response_generation
            accepted = self.supersede_response(event.response_id)
            if not accepted:
                logger.debug(
                    "Ignoring stale Qwen response cancellation "
                    f"(response_id={event.response_id})"
                )
                return
            self._retire_response_audio(
                event.response_id,
                retired_generation,
                self._current_item_id,
            )
            self._cancel_current_response_tool_state()
            result.record_provider_control(
                action="response.cancel",
                phase="confirmed",
                response_id=event.response_id,
            )
            self._manual_response_requested = False
            self._interrupted_unconfirmed_manual_response = False
            self._clear_response_cancellation_request()
            self._response_cancel_sent_at = None
            # Keep the retired-generation barrier until a new
            # response.created event establishes successor ownership.
            self._skip_response_id = event.response_id
            logger.debug("Response cancelled; suppressed old tool continuation")

        elif isinstance(event, QwenResponseDoneEvent):
            self._manual_response_requested = False
            self._interrupted_unconfirmed_manual_response = False
            self._clear_response_cancellation_request()
            status = (event.status or "").lower()
            if status in {"cancelled", "canceled"}:
                if event.response_id is None and not self._response_in_progress:
                    logger.debug(
                        "Ignoring Qwen response.done cancellation without active response"
                    )
                    return
                retired_generation = self._response_state.active_response_generation
                accepted = self.supersede_response(event.response_id)
                if not accepted:
                    logger.debug(
                        "Ignoring stale Qwen cancelled response.done "
                        f"(response_id={event.response_id})"
                    )
                    return
                self._retire_response_audio(
                    event.response_id,
                    retired_generation,
                    self._current_item_id,
                )
                self._cancel_current_response_tool_state()
                result.record_provider_control(
                    action="response.cancel",
                    phase="confirmed",
                    response_id=event.response_id,
                    detail="confirmed_by_response.done",
                )
                self._skip_response_id = event.response_id
            elif status in {"failed", "incomplete", "error"}:
                # A failed/incomplete response is terminal, but it is not a
                # successful continuation boundary.  Do not expose its tool
                # results as if the response completed normally.
                if event.response_id is None and not self._response_in_progress:
                    logger.debug("Ignoring Qwen terminal event without active response")
                    return
                retired_generation = self._response_state.active_response_generation
                accepted = self.finish_response(event.response_id, status)
                if not accepted:
                    logger.debug(
                        "Ignoring stale Qwen failed response.done "
                        f"(response_id={event.response_id})"
                    )
                    return
                self._retire_response_audio(
                    event.response_id,
                    retired_generation,
                    self._current_item_id,
                )
                self._cancel_current_response_tool_state()
                self._skip_response_id = event.response_id
                if status in {"failed", "error"}:
                    details = event.status_details
                    details = details if isinstance(details, dict) else {"raw": details}
                    error = details.get("error") or {}
                    error = (
                        error if isinstance(error, dict) else {"message": str(error)}
                    )
                    raise provider_application_error(
                        "Qwen",
                        code=error.get("code") or "response_failed",
                        message=error.get("message") or "Realtime response failed",
                        details=details,
                    )
            else:
                if event.response_id is None and not self._response_in_progress:
                    logger.debug("Ignoring Qwen response.done without active response")
                    return
                retired_generation = self._response_state.active_response_generation
                retired_item_id = self._current_item_id
                retired_response_id = (
                    event.response_id or self._response_state.active_response_id
                )
                accepted = self.finish_response(
                    event.response_id, status or "completed"
                )
                if not accepted:
                    logger.debug(
                        "Ignoring stale Qwen response.done "
                        f"(response_id={event.response_id})"
                    )
                    return
                self._retire_response_audio(
                    retired_response_id,
                    retired_generation,
                    retired_item_id,
                )
                self._response_has_valid_tool_calls = False
                self._response_tool_call_ids.clear()
                self._response_in_progress = False
                self._skip_response_id = None
                result.skip_item_id = None
            logger.debug("Response done (turn complete)")

        elif isinstance(event, QwenSessionClosedEvent):
            self._cancel_current_response_tool_state()
            self._manual_response_requested = False
            self._interrupted_unconfirmed_manual_response = False
            self._clear_response_cancellation_request()
            raise RetryableProviderError(
                "Qwen realtime session was closed by the server"
            )

        elif isinstance(event, QwenAudioDoneEvent):
            logger.debug(f"Audio done for item {event.item_id}")

        elif isinstance(event, QwenErrorEvent):
            message = event.message or ""
            if self._is_no_active_response_error(message):
                # A late control error must not clear a successor response.
                # Without ownership evidence retain the error and let an
                # outstanding cancellation's ordinary timeout handle it.
                correlated = bool(
                    self._response_cancel_requested
                    and self._response_cancel_response_generation
                    == self._response_state.active_response_generation
                    and (
                        (
                            event.request_event_id is not None
                            and event.request_event_id
                            == getattr(self, "_response_cancel_event_id", None)
                        )
                        or (
                            event.request_event_id is None
                            and event.response_id is not None
                            and event.response_id
                            == self._response_state.active_response_id
                        )
                    )
                )
                if not correlated:
                    result.record_provider_control(
                        action="response.cancel",
                        phase="uncorrelated",
                        response_id=event.response_id,
                        detail=f"{message}; request_event_id={event.request_event_id}",
                    )
                    return
                rid = self._response_state.active_response_id
                generation = self._response_state.active_response_generation
                self.supersede_response(rid)
                self._retire_response_audio(rid, generation, self._current_item_id)
                self.provider.note_response_cancelled(rid)
                self._cancel_current_response_tool_state()
                self._manual_response_requested = False
                self._interrupted_unconfirmed_manual_response = False
                self._clear_response_cancellation_request()
                result.record_provider_control(
                    action="response.cancel",
                    phase="confirmed",
                    response_id=rid,
                    detail="correlated_no_active_response_error",
                )
                logger.debug(
                    "Qwen reported no active response while cancelling; "
                    "cleared stale local response state"
                )
            elif self._is_server_vad_manual_response_conflict(message):
                # Qwen reports this race when a manual continuation reaches
                # the service at the same time as Server VAD commits a new
                # user turn.  The error means a response already exists on
                # the server; do not create another one or leave the local
                # continuation marker blocking the new turn.
                self._manual_response_requested = False
                self._response_in_progress = True
                logger.warning(
                    "Qwen Server VAD/manual response race; keeping the "
                    "existing response active"
                )
            elif self._is_fatal_session_error(message):
                self._cancel_current_response_tool_state()
                self._manual_response_requested = False
                self._interrupted_unconfirmed_manual_response = False
                self._clear_response_cancellation_request()
                raise RetryableProviderError(f"Qwen realtime session error: {message}")
            else:
                self._cancel_current_response_tool_state()
                self._manual_response_requested = False
                self._interrupted_unconfirmed_manual_response = False
                self._clear_response_cancellation_request()
                raise provider_application_error(
                    "Qwen",
                    code=event.code,
                    message=message,
                )

        elif (
            isinstance(event, QwenUnknownEvent)
            and getattr(event, "type", "") == "error"
        ):
            self._cancel_current_response_tool_state()
            self._manual_response_requested = False
            self._interrupted_unconfirmed_manual_response = False
            self._clear_response_cancellation_request()
            raise RetryableProviderError(
                f"Qwen realtime receive error: {getattr(event, 'raw', {})}"
            )

        elif isinstance(event, QwenTimeoutEvent):
            pass

        else:
            logger.debug(f"Event {type(event).__name__} received")

    def _append_tool_call(
        self,
        result: TickResult,
        *,
        call_id: Optional[str],
        name: Optional[str],
        arguments_json: Any,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
    ) -> None:
        """Append one complete Qwen function call exactly once."""
        active = self._response_state.active_response_id
        if response_id is not None and (
            response_id in self._retired_response_ids
            or (active is not None and response_id != active)
        ):
            return
        if not call_id or not name:
            logger.warning(
                "Ignoring incomplete Qwen tool call event: "
                f"call_id={call_id!r}, name={name!r}"
            )
            return
        if call_id in self._emitted_tool_call_ids:
            return
        if not self.tool_owner_is_admissible(result, response_id, call_id):
            return
        # Some Qwen-compatible deployments omit response.created, so a complete
        # function-call event also establishes that a response is active. Do this
        # only for a new call: a delayed duplicate after response.done must not
        # reopen an already completed response.
        if self._response_state.response_state != "active":
            self.start_response(response_id)
        self._response_in_progress = True
        if isinstance(arguments_json, dict):
            arguments = arguments_json
        elif isinstance(arguments_json, str):
            try:
                arguments = json.loads(arguments_json)
            except json.JSONDecodeError:
                logger.warning(
                    f"Recording Qwen tool call {name}({call_id}): invalid JSON "
                    "arguments"
                )
                arguments = {"__tau2_invalid_tool_arguments__": "invalid_json"}
        else:
            logger.warning(
                f"Recording Qwen tool call {name}({call_id}): missing JSON arguments"
            )
            arguments = {"__tau2_invalid_tool_arguments__": "missing_arguments"}
        if not isinstance(arguments, dict):
            logger.warning(
                f"Recording Qwen tool call {name}({call_id}): arguments must "
                "be a JSON object"
            )
            arguments = {"__tau2_invalid_tool_arguments__": "non_object_json"}

        # Both callers handle completed events. Do not replace a completed
        # malformed output with a later same-ID payload, or erase it on cancel.
        self._emitted_tool_call_ids.add(call_id)
        self._response_has_valid_tool_calls = True
        self._response_tool_call_ids.add(call_id)
        result.tool_call_ids.append(call_id)
        self.register_tool_call(
            call_id,
            response_id=response_id or self._response_state.active_response_id,
            item_id=item_id or self._response_state.active_item_id,
        )
        result.tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
        logger.debug(f"Tool call detected: {name}({call_id})")

    def _cancel_current_response_tool_state(self) -> None:
        """Suppress cancelled continuations, preserving completed calls/results."""
        cancelled_ids = set(self._response_tool_call_ids)
        if cancelled_ids:
            self._cancelled_tool_call_ids.update(cancelled_ids)
            self._pending_tool_results = [
                (
                    call_id,
                    result,
                    False if call_id in cancelled_ids else request_response,
                    is_error,
                )
                for call_id, result, request_response, is_error in (
                    self._pending_tool_results
                )
            ]
        self._response_has_valid_tool_calls = False
        self._response_tool_call_ids.clear()
        self._response_in_progress = False

    def _suppress_pending_tool_result_continuations(self) -> None:
        """Keep old tool outputs from starting a response during user speech."""
        self._pending_tool_results = [
            (call_id, result, False, is_error)
            for call_id, result, _request_response, is_error in (
                self._pending_tool_results
            )
        ]

    def _retire_response_audio(
        self,
        response_id: Optional[str],
        response_generation: Optional[int] = None,
        item_id: Optional[str] = None,
    ) -> None:
        """Keep a conservative discard barrier for cancelled/failed output."""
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
        # Without both provider IDs there is no safe way to attribute a late
        # delta to a successor.  Keep discarding until response.created marks a
        # new response boundary.
        self._discard_unattributed_audio = True

    def _request_response_cancellation_for_user_speech(
        self, result: Optional[TickResult] = None
    ) -> None:
        """Cancel an active manual response so server VAD owns the new turn."""
        if not self._response_in_progress or self._response_cancel_requested:
            return
        self._response_cancel_generation += 1
        generation = self._response_cancel_generation
        session_generation = self._session_generation
        response_id = self._response_state.active_response_id
        response_generation = self._response_state.active_response_generation
        self._response_cancel_requested = True
        self._response_cancel_scheduled_at = time.monotonic()
        self._response_cancel_response_generation = response_generation
        self._response_cancel_event_id = f"cancel-{session_generation}-{generation}"
        self.record_provider_control(
            action="response.cancel",
            phase="scheduled",
            result=result,
            response_id=self._response_state.active_response_id,
            detail=f"request_event_id={self._response_cancel_event_id}",
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Direct unit calls to ``_process_event`` have no async loop.  A
            # real adapter tick always runs in one, so no network operation is
            # needed in this offline path.
            self.record_runtime_diagnostic(
                kind="cancel_not_scheduled",
                action="response.cancel",
                phase="failed",
                response_id=response_id,
                detail="no provider event loop was running",
            )
            self._clear_response_cancellation_request(generation=generation)
            return
        self._response_cancel_send_task = loop.create_task(
            self._cancel_response_after_user_speech(
                generation,
                session_generation,
                response_id,
                response_generation,
            )
        )

    async def _cancel_response_after_user_speech(
        self,
        generation: int,
        session_generation: int,
        response_id: Optional[str],
        response_generation: Optional[int],
    ) -> None:
        """Send one still-current Qwen cancellation without blocking events."""
        if not self._is_current_response_cancellation(
            generation, session_generation, response_id, response_generation
        ):
            self.record_runtime_diagnostic(
                kind="stale_cancel_request",
                action="response.cancel",
                phase="stale",
                response_id=response_id,
                detail="cancel task no longer owns the active response generation",
            )
            self._clear_response_cancellation_request(generation=generation)
            return
        try:
            await asyncio.wait_for(
                self.provider.cancel_response(event_id=self._response_cancel_event_id),
                timeout=self._response_cancel_send_timeout_seconds,
            )
            if session_generation != self.session_generation:
                return
            # The provider may deliver response.cancelled while the send
            # coroutine is still unwinding.  Re-check generation ownership
            # after the await so a confirmation cannot be followed by a
            # spurious ``sent_at`` marker that would later time out a new
            # response.
            if not self._is_current_response_cancellation(
                generation, session_generation, response_id, response_generation
            ):
                self.record_runtime_diagnostic(
                    kind="stale_cancel_send_completion",
                    action="response.cancel",
                    phase="stale",
                    response_id=response_id,
                    detail="cancel was confirmed or superseded while send completed",
                )
                self._clear_response_cancellation_request(generation=generation)
                return
            self._response_cancel_sent_at = time.monotonic()
            self.record_provider_control(
                action="response.cancel",
                phase="sent",
                response_id=self._response_state.active_response_id,
            )
        except Exception as error:
            if not self._is_current_response_cancellation(
                generation, session_generation, response_id, response_generation
            ):
                # A previous connection's callback cannot mutate a new attempt.
                return
            # The send itself may fail after a connection transition.  Do not
            # leave the adapter in a perpetual "cancellation pending" state.
            phase = "timeout" if isinstance(error, TimeoutError) else "failed"
            detail = (
                "Qwen response.cancel send timed out before completion"
                if phase == "timeout"
                else f"Qwen response.cancel send failed: {error}"
            )
            self.record_provider_control(
                action="response.cancel",
                phase=phase,
                response_id=response_id,
                detail=detail,
            )
            self.record_runtime_diagnostic(
                kind="provider_timeout" if phase == "timeout" else "provider_error",
                action="response.cancel",
                phase=phase,
                response_id=response_id,
                detail=detail,
            )
            self._clear_response_cancellation_request(generation=generation)
            self._response_cancel_response_generation = None
            self._response_cancel_sent_at = None
            logger.warning(
                "Qwen response cancellation after user speech failed: {}", error
            )
            if session_generation == self.session_generation:
                self._cancel_send_error = (
                    session_generation,
                    RetryableProviderError(detail),
                )

    def _is_current_response_cancellation(
        self,
        generation: int,
        session_generation: int,
        response_id: Optional[str],
        response_generation: Optional[int],
    ) -> bool:
        """Whether one queued cancellation still belongs to an active response."""
        return (
            session_generation == self._session_generation
            and generation == self._response_cancel_generation
            and self._response_cancel_requested
            and self._response_in_progress
            and self._response_state.active_response_generation == response_generation
            and (
                response_id is None
                or self._response_state.active_response_id is None
                or self._response_state.active_response_id == response_id
            )
        )

    def _clear_response_cancellation_request(
        self, *, generation: Optional[int] = None
    ) -> None:
        """Invalidate the current cancellation request, if it matches *generation*."""
        if generation is not None and generation != self._response_cancel_generation:
            return
        self._response_cancel_requested = False
        self._response_cancel_generation += 1
        self._response_cancel_response_generation = None
        self._response_cancel_sent_at = None
        self._response_cancel_event_id = None
        self._response_cancel_scheduled_at = None
        self._response_cancel_send_task = None

    @staticmethod
    def _is_no_active_response_error(message: Optional[str]) -> bool:
        """Whether a Qwen error confirms a stale ``response.cancel`` request."""
        return "no active response" in (message or "").casefold()

    @staticmethod
    def _is_server_vad_manual_response_conflict(message: Optional[str]) -> bool:
        """Whether Qwen rejected a duplicate manual response during Server VAD."""
        normalized = (message or "").casefold()
        return (
            "server vad turn committed" in normalized
            and "manual response is already in progress" in normalized
        )

    @staticmethod
    def _is_fatal_session_error(message: Optional[str]) -> bool:
        """Whether an error makes the current Qwen session unusable."""
        normalized = (message or "").casefold()
        return any(
            marker in normalized
            for marker in (
                "session was closed",
                "session is closed",
                "not connected",
                "internal server error",
                "stream err",
                "reconnectdisabled",
            )
        )
