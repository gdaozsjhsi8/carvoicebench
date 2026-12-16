"""Discrete-time audio native adapter for Gemini Live API.

This adapter provides a tick-based interface for Gemini Live API, designed
for discrete-time simulation where audio time is the primary clock.

Key features:
- Tick-based interface via run_tick()
- PCM sample-rate conversion (framework ↔ Gemini formats)
- Audio capping: max bytes_per_tick of agent audio per tick
- Audio buffering: excess agent audio carries to next tick
- Proportional transcript: text distributed based on audio played
- Interruption handling via server_content.interrupted

Usage:
    adapter = DiscreteTimeGeminiAdapter(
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
"""

import asyncio
import uuid
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
    DEFAULT_GEMINI_INPUT_SAMPLE_RATE,
    DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE,
)
from tau2.data_model.message import ToolCall
from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.audio_converter import StreamingPCMConverter
from tau2.voice.audio_native.gemini.events import (
    GeminiAudioDeltaEvent,
    GeminiAudioDoneEvent,
    GeminiFunctionCallDoneEvent,
    GeminiGoAwayEvent,
    GeminiInputTranscriptionEvent,
    GeminiInterruptionEvent,
    GeminiSessionResumptionEvent,
    GeminiTextDeltaEvent,
    GeminiTimeoutEvent,
    GeminiToolCallCancellationEvent,
    GeminiTurnCompleteEvent,
)
from tau2.voice.audio_native.gemini.provider import GeminiLiveProvider, GeminiVADConfig
from tau2.voice.audio_native.tick_result import (
    TickResult,
    UtteranceTranscript,
)

# Derived constant (PCM16 = 2 bytes per sample)
GEMINI_OUTPUT_BYTES_PER_SECOND = DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE * 2


class DiscreteTimeGeminiAdapter(DiscreteTimeAdapter):
    """Adapter for discrete-time full-duplex simulation with Gemini Live API.

    Implements DiscreteTimeAdapter for Gemini Live.

    This adapter runs an async event loop in a background thread to communicate
    with the Gemini Live API, while exposing a synchronous interface for
    the agent and orchestrator.

    Audio format handling:
    - Input: Receives 16kHz PCM16 and sends 16kHz PCM16 to Gemini
    - Output: Receives 24kHz PCM16 and resamples to 16kHz PCM16

    Attributes:
        tick_duration_ms: Duration of each tick in milliseconds.
        bytes_per_tick: Audio bytes per tick in framework PCM format.
        send_audio_instant: If True, send audio in one call per tick.
            If False, send in 20ms chunks with sleeps (VoIP-style streaming).
        model: Model to use. Defaults to None. If provider is also provided, this is ignored.
        provider: Optional provider instance. Created lazily if not provided.
            If not provided, uses Vertex AI and Google Cloud credentials.
            Set GOOGLE_GENAI_USE_VERTEXAI=false to opt into API key auth.
    """

    def __init__(
        self,
        tick_duration_ms: int,
        send_audio_instant: bool = True,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        provider: Optional[GeminiLiveProvider] = None,
        max_resumptions: int = 0,
        resume_only_on_timeout: bool = True,
    ):
        """Initialize the discrete-time Gemini adapter.

        Args:
            tick_duration_ms: Duration of each tick in milliseconds. Must be > 0.
            send_audio_instant: If True, send audio in one call (discrete-time mode).
            model: Optional model to use. Defaults to None. If provider is also provided, this is ignored.
            provider: Optional provider instance. Created lazily if not provided.
                If not provided, uses Vertex AI and Google Cloud credentials.
                Set GOOGLE_GENAI_USE_VERTEXAI=false to opt into API key auth.
            max_resumptions: Maximum number of session resumptions to attempt
                when the WebSocket connection is closed. Set to 0 to disable
                session resumption. Defaults to 0, matching test_vertex_live.py.
            resume_only_on_timeout: If True (default), only attempt resumption
                when the connection closes due to the planned ~10 minute timeout
                (indicated by a GoAway message). If False, attempt resumption
                on any connection close.
        """
        super().__init__(tick_duration_ms, send_audio_instant=send_audio_instant)

        self._chunk_size = int(
            DEFAULT_GEMINI_INPUT_SAMPLE_RATE * 2 * self._voip_interval_ms / 1000
        )

        # Gemini output format (24kHz PCM16) - for internal processing
        self._gemini_output_bytes_per_tick = int(
            GEMINI_OUTPUT_BYTES_PER_SECOND * tick_duration_ms / 1000
        )

        if model is not None and provider is not None:
            raise ValueError("model and provider cannot be provided together")

        self.model = model
        self.reasoning_effort = reasoning_effort
        self._max_resumptions = max_resumptions
        self._resume_only_on_timeout = resume_only_on_timeout

        # Provider - created lazily if not provided (Vertex AI by default)
        self._provider = provider
        self._owns_provider = provider is None

        # Audio format converter (preserves state for streaming)
        self._audio_converter = StreamingPCMConverter(
            input_sample_rate=DEFAULT_GEMINI_INPUT_SAMPLE_RATE,
            output_sample_rate=DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE,
        )
        # Retired streams need independent sample accounting. Measuring them
        # must not change live playback state or reset on another interruption.
        self._discarded_audio_converter = StreamingPCMConverter(
            input_sample_rate=DEFAULT_GEMINI_INPUT_SAMPLE_RATE,
            output_sample_rate=DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE,
        )

        # Async event loop management
        self._bg_loop = BackgroundAsyncLoop()
        self._connected = False

        # Gemini-specific: maps synthetic call_id -> (original_gemini_id, function_name)
        self._tool_call_info: Dict[str, Tuple[str, str]] = {}
        self._cancelled_tool_call_ids: set[str] = set()
        self._interrupted_item_ids: set[str] = set()

    @property
    def provider(self) -> GeminiLiveProvider:
        """Get the provider, creating it if needed."""
        if self._provider is None:
            self._provider = GeminiLiveProvider(
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                max_resumptions=self._max_resumptions,
                resume_only_on_timeout=self._resume_only_on_timeout,
            )
        return self._provider

    @property
    def is_connected(self) -> bool:
        """Check if connected to the API."""
        return self._connected and self._bg_loop.is_running

    def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Any = None,
    ) -> None:
        """Connect to the Gemini Live API and configure the session.

        Args:
            system_prompt: System prompt for the agent.
            tools: List of tools the agent can use.
            vad_config: VAD configuration. Defaults to automatic VAD.
        """
        if self._connected:
            logger.warning("Already connected, disconnecting first")
            self.disconnect()
        if self._owns_provider and getattr(
            self._provider, "has_unclosed_connection", False
        ):
            raise AttemptIsolationError("Gemini previous resources were not closed")

        # Default VAD config
        if vad_config is None:
            vad_config = GeminiVADConfig()
        vad_config = GeminiVADConfig.model_validate(
            vad_config.model_dump() if hasattr(vad_config, "model_dump") else vad_config
        )

        self._bg_loop.start()

        try:
            self._bg_loop.run_coroutine(
                self._async_connect_with_timeout(system_prompt, tools, vad_config),
                timeout=(DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT
                         + DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT + 1),
            )
            self._connected = True
            logger.info(
                f"DiscreteTimeGeminiAdapter connected to Gemini Live API "
                f"(tick={self.tick_duration_ms}ms, bytes_per_tick={self.bytes_per_tick})"
            )
        except Exception as e:
            logger.error(
                f"DiscreteTimeGeminiAdapter failed to connect to Gemini Live API: "
                f"{type(e).__name__}: {e}"
            )
            self.invalidate_provider_session()
            self._bg_loop.stop()
            self._connected = False
            raise RuntimeError(f"Failed to connect to Gemini Live API: {e}") from e

    async def _async_connect_with_timeout(self, system_prompt, tools, vad_config):
        await asyncio.wait_for(
            self._async_connect(system_prompt, tools, vad_config),
            DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
        )

    async def _async_connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: GeminiVADConfig,
    ) -> None:
        """Async connection and configuration."""
        await self.provider.connect(
            system_prompt=system_prompt,
            tools=tools,
            vad_config=vad_config,
        )
        self.begin_provider_session()
        self._audio_converter.reset()
        self._tool_call_info.clear()
        self._cancelled_tool_call_ids.clear()
        self._interrupted_item_ids.clear()
        self._discarded_audio_converter.reset()

    def disconnect(self) -> None:
        """Disconnect from the API and clean up resources."""
        self.invalidate_provider_session()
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
        self._tool_call_info.clear()
        self._cancelled_tool_call_ids.clear()
        self._interrupted_item_ids.clear()
        self._audio_converter.reset()
        self._discarded_audio_converter.reset()
        if disconnect_error is not None or (
            self._owns_provider
            and getattr(self._provider, "has_unclosed_connection", False)
        ):
            raise AttemptIsolationError(
                f"Gemini disconnect was not confirmed: {disconnect_error}"
            ) from disconnect_error
        logger.info("DiscreteTimeGeminiAdapter disconnected")

    async def _async_disconnect(self) -> None:
        """Async disconnection."""
        if self._owns_provider and self._provider is not None:
            await self.provider.disconnect()

    def has_pending_provider_state(self) -> bool:
        """Gemini has no response.created ID; use observed output lifecycle."""
        provider = self._provider
        queue = getattr(provider, "_event_queue", None)
        return bool(
            super().has_pending_provider_state()
            or self._agent_output_active
            or getattr(provider, "_pending_reconnection", False)
            or (queue is not None and not queue.empty())
        )

    def check_provider_timeouts(self) -> None:
        if self._provider is not None:
            self._provider._raise_if_receive_failed()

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
            raise RuntimeError(
                "Not connected to Gemini Live API. Call connect() first."
            )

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

    def send_tool_result(
        self,
        call_id: str,
        result: str,
        request_response: bool = True,
        is_error: bool = False,
    ) -> None:
        """Queue a tool result, resolving the Gemini ID mapping first.

        Gemini often sends null/empty tool call IDs, so we use synthetic IDs
        internally. This method looks up the original Gemini ID and function
        name before queuing.
        """
        info = self._tool_call_info.get(call_id)
        if info is None:
            logger.warning(
                f"Unknown or already delivered Gemini tool call ID: {call_id}"
            )
            self.record_provider_control(
                action="tool_result",
                phase="skipped",
                detail=f"stale_tool_call:{call_id}",
            )
            return
        original_id, name = info

        # Keep the internal ID for evaluator evidence and the original ID for
        # the wire payload. They differ when Gemini omits a call ID.
        self._pending_tool_results.append(
            (call_id, original_id, name, result, request_response, is_error)
        )
        logger.debug(
            f"Queued tool result for {name}(gemini_id={original_id!r}, is_error={is_error})"
        )

    async def _flush_pending_tool_results(self) -> None:
        """Send pending tool results to Gemini in a single batch call.

        Gemini may respond after each individual send_tool_response,
        so batching prevents the model from re-calling tools it hasn't
        seen results for yet.
        """
        # The shared tick flushes results before _execute_tick(). Resume here
        # too, so pending outputs cannot be sent to the old GoAway session.
        await self._resume_session_if_needed()
        if not self._pending_tool_results:
            return

        from google.genai import types

        function_responses = []
        delivered_call_ids = []
        queued_call_ids = set()
        for (
            call_id,
            original_id,
            name,
            result_str,
            _request_response,
            is_error,
        ) in self._pending_tool_results:
            if (
                call_id in queued_call_ids
                or original_id in self._cancelled_tool_call_ids
                or self.provider.is_tool_call_cancelled(original_id)
                or call_id not in self._tool_call_info
                or not self.tool_result_is_deliverable(call_id)
            ):
                self.record_provider_control(
                    action="tool_result",
                    phase="skipped",
                    detail=f"stale_tool_call:{call_id}",
                )
                continue
            payload = {"error": result_str} if is_error else {"output": result_str}
            function_responses.append(
                types.FunctionResponse(id=original_id, name=name, response=payload)
            )
            delivered_call_ids.append(call_id)
            queued_call_ids.add(call_id)
        if not function_responses:
            self._pending_tool_results.clear()
            return
        await self.provider._session.send_tool_response(
            function_responses=function_responses
        )
        # A successful local send is evidence of delivery at this tick's input
        # boundary. Never emit it on failure/cancellation or substitute Gemini's
        # possibly empty wire ID for the benchmark's tool-call ID.
        for call_id in delivered_call_ids:
            self.mark_tool_result_delivered(call_id)
            self._tool_call_info.pop(call_id, None)
            self.record_provider_control(
                action="tool_result",
                phase="sent",
                response_id=self.tool_response_id(call_id),
                detail=f"tool_call:{call_id}",
            )
        logger.debug(
            f"Sent {len(function_responses)} tool results to Gemini in one batch"
        )
        self._pending_tool_results.clear()

    async def _resume_session_if_needed(self) -> None:
        """Resume a pending GoAway session before further session I/O."""
        if not self.provider.needs_reconnection:
            return
        logger.info("Performing pending GoAway reconnection before Gemini session I/O")
        if not await self.provider.perform_pending_reconnection():
            raise RuntimeError("GoAway reconnection failed at tick boundary")

    async def _execute_tick(
        self,
        user_audio: bytes,
        tick_number: int,
        result: TickResult,
        tick_start: float,
    ) -> None:
        """Gemini-specific: GoAway check, convert audio, send, receive, process."""
        # A GoAway may also arrive while a tool-result send is awaiting I/O.
        await self._resume_session_if_needed()

        # Convert framework PCM to Gemini's input PCM rate.
        gemini_audio = self._audio_converter.convert_input(user_audio)

        framework_audio_received: List[Tuple[bytes, Optional[str]]] = []

        async def receive_events():
            elapsed_so_far = asyncio.get_running_loop().time() - tick_start
            remaining = max(0.01, (self.tick_duration_ms / 1000) - elapsed_so_far)
            return await self.provider.receive_events_for_duration(remaining)

        send_task = asyncio.create_task(
            self._send_audio_chunked(
                gemini_audio, self.provider.send_audio, self._chunk_size
            )
        )
        receive_task = asyncio.create_task(receive_events())
        try:
            _, events = await asyncio.gather(send_task, receive_task)
        except BaseException:
            # gather propagates one child's error without cancelling its
            # sibling. Finish both before returning this failed/cancelled tick
            # so no orphan can send PCM or consume the next tick's events.
            send_task.cancel()
            receive_task.cancel()
            await asyncio.gather(send_task, receive_task, return_exceptions=True)
            raise

        for event in events:
            self._process_event(result, event, framework_audio_received)

        result.agent_audio_chunks.extend(framework_audio_received)

    def _process_event(
        self,
        result: TickResult,
        event: Any,
        framework_audio_received: List[Tuple[bytes, Optional[str]]],
    ) -> None:
        """Process a Gemini event."""
        result.events.append(event)
        result.provider_event_types.append(event.type)

        if isinstance(event, GeminiAudioDeltaEvent):
            item_id = event.item_id or self._current_item_id

            # Skip audio from truncated item
            if item_id in self._interrupted_item_ids or (
                result.skip_item_id is not None and item_id == result.skip_item_id
            ):
                result.ignored_lifecycle_event_ids.add(id(event))
                discarded_bytes = self._discarded_audio_converter.count_discarded_output_bytes(
                    event.data, stream_key=(self.session_generation, item_id)
                )
                result.truncated_audio_bytes += discarded_bytes
                return

            # Convert in event order so both the transcript denominator and
            # interruption accounting use real PCM samples, not rounded ratios.
            framework_bytes = self._audio_converter.convert_output(event.data)
            if framework_bytes:
                framework_audio_received.append((framework_bytes, item_id))

            # Track for transcript distribution
            if item_id:
                self._current_item_id = item_id
                if item_id not in self._utterance_transcripts:
                    self._utterance_transcripts[item_id] = UtteranceTranscript(
                        item_id=item_id
                    )
                self._utterance_transcripts[item_id].add_audio(
                    len(framework_bytes)
                )

        elif isinstance(event, GeminiTextDeltaEvent):
            result.transcript_observations.append(event.model_dump(mode="json"))
            item_id = event.item_id or self._current_item_id
            if item_id:
                if item_id not in self._utterance_transcripts:
                    self._utterance_transcripts[item_id] = UtteranceTranscript(
                        item_id=item_id
                    )
                self._utterance_transcripts[item_id].add_transcript(event.text)

        elif isinstance(event, GeminiInterruptionEvent):
            logger.debug("Interruption detected from Gemini")
            result.vad_events.append("interrupted")
            interrupted_id = event.item_id or self._current_item_id
            discarded_items = {
                item_id for _, item_id in (
                    result.agent_audio_chunks + self._buffered_agent_audio
                    + framework_audio_received
                ) if item_id
            }
            if interrupted_id:
                discarded_items.add(interrupted_id)
            # Shared tick handling already moved carry-over PCM into result.
            # None of this tick's PCM has played yet, including packets
            # converted before this interruption in the same batch.
            result.truncated_audio_bytes += sum(
                len(data) for data, _ in result.agent_audio_chunks + self._buffered_agent_audio
            )
            result.truncated_audio_bytes += sum(
                len(data) for data, _ in framework_audio_received
            )
            result.agent_audio_chunks.clear()
            self._buffered_agent_audio.clear()
            framework_audio_received.clear()
            for item_id in discarded_items:
                tracker = self._utterance_transcripts.get(item_id)
                if tracker is not None:
                    tracker.freeze_visible_prefix()
            self._interrupted_item_ids.update(discarded_items)

            # Old PCM was removed above. A successor in this same batch must
            # retain its overflow for playback in later ticks.
            result.was_truncated = True
            result.playback_truncation_applied = True
            result.skip_item_id = interrupted_id

            # Reset audio converter state after interruption
            self._audio_converter.reset()

        elif isinstance(event, GeminiFunctionCallDoneEvent):
            # TickResult.events is intentionally excluded from persisted JSON.
            # Keep original arguments even when a malformed call needs the
            # environment's invalid-arguments sentinel, or a call is cancelled.
            result.tool_call_observations.append({
                "session_generation": self.session_generation,
                "event": event.model_dump(mode="json"),
            })
            original_gemini_id = event.call_id or ""
            if original_gemini_id and (
                original_gemini_id in self._cancelled_tool_call_ids
                or original_gemini_id in self._response_state.tool_call_context
            ):
                self.record_provider_control(
                    action="tool_call", phase="skipped",
                    detail=f"duplicate_or_cancelled_tool_call:{original_gemini_id}",
                )
                return

            # Generate synthetic ID for internal tracking (Gemini often sends null IDs)
            synthetic_id = (
                event.call_id if event.call_id else f"gemini_{uuid.uuid4().hex[:8]}"
            )

            # Store both original ID and name for when we send the result back
            self._tool_call_info[synthetic_id] = (original_gemini_id, event.name)
            self.register_tool_call(synthetic_id)

            tool_call = ToolCall(
                id=synthetic_id,
                name=event.name,
                arguments=(event.arguments if isinstance(event.arguments, dict) else {
                    "__tau2_invalid_tool_arguments__": "non_object_json"
                }),
            )
            result.tool_calls.append(tool_call)
            logger.debug(f"Tool call detected: {event.name}({synthetic_id})")

        elif isinstance(event, GeminiToolCallCancellationEvent):
            cancelled = {call_id for call_id in event.call_ids if call_id}
            self._cancelled_tool_call_ids.update(cancelled)
            for call_id, (wire_id, _name) in list(self._tool_call_info.items()):
                if wire_id not in cancelled:
                    continue
                self._response_state.retired_tool_call_ids.add(call_id)
                self._tool_call_info.pop(call_id, None)
                result.tool_calls[:] = [call for call in result.tool_calls if call.id != call_id]
                self.record_provider_control(
                    action="tool_call", phase="cancelled",
                    detail=f"tool_call:{call_id}",
                )

        elif isinstance(event, GeminiInputTranscriptionEvent):
            logger.debug(f"Input transcription: {event.transcript}")

        elif isinstance(event, GeminiTurnCompleteEvent):
            logger.debug("Turn complete")

        elif isinstance(event, GeminiAudioDoneEvent):
            logger.debug(f"Audio done for item {event.item_id}")
            if event.item_id in self._interrupted_item_ids:
                result.ignored_lifecycle_event_ids.add(id(event))
            else:
                tracker = self._utterance_transcripts.get(event.item_id)
                if tracker is not None:
                    tracker.mark_audio_complete()

        elif isinstance(event, GeminiTimeoutEvent):
            pass

        elif isinstance(event, GeminiGoAwayEvent):
            logger.warning(
                f"GoAway received, server will disconnect in {event.time_left_seconds}s"
            )

        elif isinstance(event, GeminiSessionResumptionEvent):
            logger.debug(f"Session resumption update: resumable={event.resumable}")

        else:
            logger.debug(f"Event {type(event).__name__} received")
