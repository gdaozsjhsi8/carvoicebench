"""
OpenAI Realtime API provider for end-to-end voice/text processing.
"""

import asyncio
import base64
import json
import os
import time
from enum import Enum
from typing import AsyncGenerator, Dict, List, Optional

import websockets
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, ConfigDict, model_validator

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_OPENAI_NOISE_REDUCTION,
    DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
    DEFAULT_OPENAI_REALTIME_BASE_URL,
    DEFAULT_OPENAI_REALTIME_MODEL,
    DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    DEFAULT_OPENAI_VAD_THRESHOLD,
    DEFAULT_OPENAI_VOICE,
)
from tau2.data_model.audio import AudioEncoding, AudioFormat
from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.utils.retry import websocket_retry
from tau2.voice.audio_native.errors import (
    RetryableProviderError,
    is_retryable_provider_transport_error,
    provider_application_error,
)
from tau2.voice.audio_native.interaction_config import (
    config_evidence,
    session_settings_evidence,
    validate_vad_options,
)
from tau2.voice.audio_native.openai.events import (
    BaseRealtimeEvent,
    TimeoutEvent,
    parse_realtime_event,
)
from tau2.voice.utils.openai_utils import audio_format_to_openai

load_dotenv()

OPENAI_PCM_AUDIO_FORMAT = AudioFormat(
    encoding=AudioEncoding.PCM_S16LE,
    sample_rate=DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE,
    channels=1,
)

OPENAI_RESPONSE_CREATE_ACK_TIMEOUT_SECONDS = 30.0


class OpenAIVADMode(str, Enum):
    """Voice Activity Detection modes supported by OpenAI's Realtime API.

    Attributes:
        SERVER_VAD: Server-side VAD using audio level thresholds and silence detection.
        SEMANTIC_VAD: Semantic-aware VAD that understands speech patterns and pauses.
        MANUAL: Manual turn detection where the client explicitly commits audio turns.
    """

    SERVER_VAD = "server_vad"
    SEMANTIC_VAD = "semantic_vad"
    MANUAL = "manual"


class OpenAIVADConfig(BaseModel):
    """Configuration for OpenAI's Voice Activity Detection.

    Configures how the API detects when the user has finished speaking.
    Different parameters apply depending on the selected mode.

    Attributes:
        mode: The VAD mode to use. Defaults to SERVER_VAD.
        threshold: Audio level threshold for SERVER_VAD (0.0-1.0).
            Higher values require louder speech to trigger. Default: 0.5.
        prefix_padding_ms: Milliseconds of audio to include before detected
            speech start (SERVER_VAD only). Default: 300.
        silence_duration_ms: Milliseconds of silence required to end a turn
            (SERVER_VAD only). Default: 800.
        eagerness: How eagerly to end turns for SEMANTIC_VAD mode.
            One of "low", "medium", "high". Default: "medium".
        create_response: Whether VAD automatically creates a model response.
        interrupt_response: Whether new speech automatically interrupts the
            current response.
    """

    mode: OpenAIVADMode = OpenAIVADMode.SERVER_VAD
    threshold: float = DEFAULT_OPENAI_VAD_THRESHOLD
    prefix_padding_ms: int = 300
    silence_duration_ms: int = 800
    eagerness: str = "medium"  # For semantic_vad mode
    model_config = ConfigDict(extra="forbid")
    create_response: bool = False
    interrupt_response: bool = True

    @classmethod
    def for_model(cls, model: Optional[str] = None) -> "OpenAIVADConfig":
        """Default to server VAD for every model; explicit configs take precedence."""
        return cls()

    @model_validator(mode="after")
    def validate_interaction_contract(self):
        validate_vad_options("openai", self.model_dump())
        return self


class OpenAIRealtimeProvider:
    """OpenAI Realtime API provider with WebSocket-based communication.

    This provider manages a persistent WebSocket connection to OpenAI's Realtime API,
    enabling real-time bidirectional communication for voice and text processing.
    It supports configurable Voice Activity Detection (VAD), tool/function calling,
    and both audio and text modalities.

    Attributes:
        BASE_URL: The WebSocket endpoint for OpenAI's Realtime API.
        DEFAULT_MODEL: The default model to use for realtime sessions.
        api_key: The OpenAI API key for authentication.
        model: The model identifier to use for the session.
        ws: The active WebSocket connection, or None if disconnected.

    Example:
        ```python
        provider = OpenAIRealtimeProvider()
        await provider.connect()
        await provider.configure_session(
            system_prompt="You are a helpful assistant.",
            tools=[],
            vad_config=OpenAIVADConfig(),
        )
        async for event in provider.receive_events():
            print(event)
        await provider.disconnect()
        ```
    """

    BASE_URL = DEFAULT_OPENAI_REALTIME_BASE_URL
    DEFAULT_MODEL = DEFAULT_OPENAI_REALTIME_MODEL

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
    ):
        """Initialize the OpenAI Realtime provider.

        Args:
            api_key: OpenAI API key. If not provided, reads from OPENAI_API_KEY
                environment variable.
            model: Model identifier to use. Defaults to DEFAULT_MODEL.
            reasoning_effort: Reasoning effort for thinking models ("minimal",
                "low", "medium", "high"). If None, not sent to the API.

        Raises:
            ValueError: If no API key is provided or found in environment.
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY env var.")

        self.model = model or self.DEFAULT_MODEL
        self.reasoning_effort = reasoning_effort
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self._current_vad_config: Optional[OpenAIVADConfig] = None
        self._audio_format: AudioFormat = OPENAI_PCM_AUDIO_FORMAT
        self.session_id: Optional[str] = None
        self._reset_response_state()

    def _reset_response_state(self) -> None:
        """Forget response lifecycle state for the current WebSocket session."""

        self._response_active = False
        self._active_response_id: Optional[str] = None
        self._response_create_pending = False
        self._response_create_pending_since: Optional[float] = None
        self._deferred_response_create = False

    @property
    def response_active(self) -> bool:
        """Whether the service has confirmed an active response."""

        return bool(getattr(self, "_response_active", False))

    @property
    def active_response_id(self) -> Optional[str]:
        """ID of the server-confirmed active response, when available."""

        return getattr(self, "_active_response_id", None)

    @property
    def response_create_pending(self) -> bool:
        """Whether ``response.create`` was sent but not yet acknowledged."""

        return bool(getattr(self, "_response_create_pending", False))

    @property
    def response_create_deferred(self) -> bool:
        """Whether a tool-result continuation is waiting for a safe boundary."""

        return bool(getattr(self, "_deferred_response_create", False))

    @property
    def is_connected(self) -> bool:
        """Check if the WebSocket connection is active.

        Returns:
            True if connected and the WebSocket is in OPEN state, False otherwise.
        """
        if self.ws is None:
            return False
        from websockets.protocol import State

        return self.ws.state == State.OPEN

    @property
    def audio_format(self) -> AudioFormat:
        """Get the configured audio format.

        Returns:
            The AudioFormat configured for this session.
        """
        return self._audio_format

    @websocket_retry
    async def connect(self) -> None:
        """Establish a WebSocket connection to the OpenAI Realtime API.

        Opens a new WebSocket connection and waits for the session.created event
        to confirm successful connection. If already connected, this is a no-op.

        Raises:
            RuntimeError: If the initial handshake fails or receives unexpected response.
        """
        if self.is_connected and self.session_id is not None:
            return

        # A prior attempt may have opened a socket but failed before receiving
        # ``session.created``.  Such a socket is not a usable Provider session
        # and must never make a retry return early.
        if self.ws is not None:
            await self._discard_failed_connection()

        self._reset_response_state()

        url = f"{self.BASE_URL}?model={self.model}"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        setup_complete = False
        try:
            self.ws = await websockets.connect(url, additional_headers=headers)

            response = await self.ws.recv()
            data = json.loads(response)
            if data.get("type") != "session.created":
                raise RuntimeError(f"Expected session.created, got {data.get('type')}")

            session_data = data.get("session", {})
            session_id = session_data.get("id")
            if not session_id:
                raise RuntimeError("session.created did not include a session ID")
            self.session_id = session_id
            setup_complete = True
            logger.info(
                f"OpenAI Realtime API: session created (session_id={self.session_id})"
            )
        finally:
            if not setup_complete:
                await self._discard_failed_connection()

    async def _discard_failed_connection(self) -> None:
        """Close and forget a socket that never completed the handshake."""
        await self.disconnect()

    @property
    def has_unclosed_connection(self) -> bool:
        """Unlike is_connected, CLOSING/CONNECTING are not safe for retry."""
        from websockets.protocol import State

        return self.ws is not None and self.ws.state != State.CLOSED

    async def disconnect(self) -> None:
        """Close the WebSocket connection.

        Gracefully closes the WebSocket connection if one exists.
        Safe to call even if not connected.
        """
        websocket = self.ws
        if websocket is not None:
            try:
                await asyncio.wait_for(
                    websocket.close(), timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT
                )
            except Exception as error:
                # Best-effort transport abort is not itself proof of closure.
                abort = getattr(getattr(websocket, "transport", None), "abort", None)
                if callable(abort):
                    try:
                        abort()
                        await asyncio.sleep(0)  # let connection_lost run
                    except Exception as abort_error:
                        logger.warning("OpenAI transport abort failed: {}", abort_error)
                if self.has_unclosed_connection:
                    raise AttemptIsolationError(
                        f"OpenAI socket closure was not confirmed: {error}"
                    ) from error
                logger.warning(
                    "OpenAI close failed but socket is now closed: {}", error
                )
            if self.has_unclosed_connection:
                raise AttemptIsolationError(
                    "OpenAI close returned before socket CLOSED"
                )
        # Retain the reference on cancellation/failure so teardown cannot pass
        # merely because the old socket has become unreachable from the provider.
        self.ws = None
        self.session_id = None
        self._reset_response_state()

    def _build_turn_detection_config(
        self, vad_config: OpenAIVADConfig
    ) -> Optional[Dict]:
        """Build the turn detection configuration for the API.

        Converts the internal VAD configuration to the format expected by
        OpenAI's Realtime API.

        Args:
            vad_config: The VAD configuration to convert.

        Returns:
            A dictionary with turn detection settings, or None for manual mode.

        Raises:
            ValueError: If the VAD mode is unknown.
        """
        if vad_config.mode == OpenAIVADMode.MANUAL:
            return None
        elif vad_config.mode == OpenAIVADMode.SERVER_VAD:
            return {
                "type": "server_vad",
                "threshold": vad_config.threshold,
                "prefix_padding_ms": vad_config.prefix_padding_ms,
                "silence_duration_ms": vad_config.silence_duration_ms,
                "create_response": vad_config.create_response,
                "interrupt_response": vad_config.interrupt_response,
            }
        elif vad_config.mode == OpenAIVADMode.SEMANTIC_VAD:
            return {
                "type": "semantic_vad",
                "eagerness": vad_config.eagerness,
                "create_response": vad_config.create_response,
                "interrupt_response": vad_config.interrupt_response,
            }
        else:
            raise ValueError(f"Unknown VAD mode: {vad_config.mode}")

    def _format_tools_for_api(self, tools: List[Tool]) -> List[Dict]:
        """Format tools for the OpenAI Realtime API.

        Converts internal Tool objects to the format expected by the API,
        extracting the function name, description, and parameters from
        each tool's OpenAI schema.

        Args:
            tools: List of Tool objects to format.

        Returns:
            List of dictionaries in OpenAI's tool format.
        """
        formatted_tools = []
        for tool in tools:
            schema = tool.openai_schema
            formatted_tools.append(
                {
                    "type": "function",
                    "name": schema["function"]["name"],
                    "description": schema["function"]["description"],
                    "parameters": schema["function"]["parameters"],
                }
            )
        return formatted_tools

    async def configure_session(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: OpenAIVADConfig,
        audio_format: Optional[AudioFormat] = None,
    ) -> None:
        """Configure the realtime session with instructions, tools, and settings.

        Sets up the session with the provided system prompt, available tools,
        VAD configuration, and PCM audio settings. Waits for confirmation from
        the API before returning.

        Args:
            system_prompt: The system instructions for the assistant.
            tools: List of tools available for the assistant to use.
            vad_config: Voice Activity Detection configuration.
            audio_format: Audio format for input/output. Defaults to PCM_S16LE
                at 24kHz, as required by the OpenAI Realtime API.

        Raises:
            RuntimeError: If not connected or if session configuration fails.
            ValueError: If the audio format is unsupported.
        """
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API. Call connect() first.")

        # OpenAI Realtime PCM is fixed at 24kHz.
        if audio_format is None:
            audio_format = OPENAI_PCM_AUDIO_FORMAT
        if not audio_format.is_pcm16:
            raise ValueError("OpenAI provider is restricted to PCM_S16LE audio")

        # Store audio format for reference
        self._audio_format = audio_format

        audio_fmt = audio_format_to_openai(audio_format)

        session = {
            "type": "realtime",
            "instructions": system_prompt,
            "output_modalities": ["audio"],
            "tools": self._format_tools_for_api(tools),
            "tool_choice": "auto",
        }

        if self.reasoning_effort is not None:
            session["reasoning"] = {"effort": self.reasoning_effort}

        session["audio"] = {
            "input": {
                "format": audio_fmt,
                "transcription": {
                    "model": DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
                },
                "noise_reduction": {"type": DEFAULT_OPENAI_NOISE_REDUCTION},
                "turn_detection": self._build_turn_detection_config(vad_config),
            },
            "output": {
                "format": audio_fmt,
                "voice": DEFAULT_OPENAI_VOICE,
            },
        }

        await self._send_json({"type": "session.update", "session": session})

        while True:
            response = await self.ws.recv()
            data = json.loads(response)
            event_type = data.get("type", "")

            if event_type == "session.updated":
                confirmed = (
                    data.get("session", {})
                    .get("audio", {})
                    .get("input", {})
                    .get("turn_detection")
                )
                effective = self._build_turn_detection_config(vad_config)
                self.interaction_config = config_evidence(
                    vad_config.model_dump(mode="json"), effective or {}, confirmed
                )
                self.interaction_config["session_settings"] = session_settings_evidence(
                    provider="openai", model=self.model, sent=session,
                    confirmed=data.get("session"),
                    input_sample_rate=24000, output_sample_rate=24000,
                )
                self.interaction_config["client_strategies"] = {
                    "turn_end": "manual_commit" if effective is None else "provider_vad_commit",
                    "response_create": "client_owned",
                    "cancel": "provider_vad" if effective is not None else "no_vad_cancel",
                    "history_truncate": "client_request_with_provider_ack_tracking",
                    "tool_result_delivery": "before_tick_receive",
                    "tool_continuation": "client_create_after_active_response",
                }
                if isinstance(confirmed, dict) and effective:
                    for key in ("type", "interrupt_response", "create_response"):
                        if key in confirmed and confirmed[key] != effective[key]:
                            raise ValueError(f"OpenAI did not apply requested {key}")
                self._current_vad_config = vad_config
                break
            elif event_type == "error":
                error = data.get("error", {})
                raise provider_application_error(
                    "OpenAI",
                    code=error.get("code"),
                    message=error.get("message"),
                    details=error,
                )

    async def send_audio(self, audio_data: bytes) -> None:
        """Append audio data to the input audio buffer.

        Sends raw audio bytes to the API's input buffer. The audio is
        base64-encoded before transmission. With server VAD, the API commits
        turns automatically from buffered audio.

        Args:
            audio_data: Raw PCM_S16LE bytes in the configured input format.

        Raises:
            RuntimeError: If not connected to the API.
        """
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")

        audio_b64 = base64.b64encode(audio_data).decode("utf-8")
        message = {"type": "input_audio_buffer.append", "audio": audio_b64}
        await self._send_json(message)

    async def commit_audio(self) -> None:
        """Commit manually buffered input audio before response.create."""
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")
        await self._send_json({"type": "input_audio_buffer.commit"})

    async def send_tool_result(
        self, call_id: str, result: str, request_response: bool = True
    ) -> None:
        """Send a tool result and optionally request a continuation response."""
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")

        item_create = {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": result,
            },
        }
        await self._send_json(item_create)

        if request_response:
            await self.request_response()

    async def request_response(self) -> bool:
        """Request one continuation, or defer it until no response is active.

        OpenAI rejects ``response.create`` while a previous response is active.
        Function-call completion can reach the client before the matching
        ``response.done`` event, so tool outputs may be submitted immediately
        while the continuation request waits for a confirmed response boundary.

        Returns:
            True when ``response.create`` was sent, otherwise False when the
            request was coalesced into one deferred continuation.
        """

        if self.response_active or self.response_create_pending:
            self._deferred_response_create = True
            logger.debug(
                "OpenAI response.create deferred: response already pending/active"
            )
            return False

        self._response_create_pending = True
        self._response_create_pending_since = time.monotonic()
        try:
            await self._send_json({"type": "response.create"})
        except Exception:
            self._response_create_pending = False
            self._response_create_pending_since = None
            raise
        return True

    def raise_if_response_create_stalled(self) -> None:
        """Fail retryably if a sent response.create is never acknowledged."""

        pending_since = self._response_create_pending_since
        if not self.response_create_pending or pending_since is None:
            return
        elapsed = time.monotonic() - pending_since
        if elapsed < OPENAI_RESPONSE_CREATE_ACK_TIMEOUT_SECONDS:
            return

        self._reset_response_state()
        raise RetryableProviderError(
            "OpenAI response.create was not acknowledged within "
            f"{OPENAI_RESPONSE_CREATE_ACK_TIMEOUT_SECONDS:.0f} seconds"
        )

    def note_response_created(self, response_id: Optional[str] = None) -> bool:
        """Record a server-confirmed response start.

        An unexpected response created without a locally pending request
        supersedes a deferred continuation because it already owns the default
        conversation's active response slot.

        Returns:
            True when the event established the active response. Duplicate or
            stale starts received while another response is already active are
            ignored and return False.
        """

        active_response_id = self.active_response_id
        if self.response_active:
            if active_response_id == response_id or response_id is None:
                logger.debug(
                    "Ignoring duplicate OpenAI response.created "
                    f"(response_id={response_id or active_response_id})"
                )
            else:
                logger.warning(
                    "Ignoring OpenAI response.created for a different response "
                    f"while {active_response_id} is active: {response_id}"
                )
            return False

        locally_requested = self.response_create_pending
        self._response_create_pending = False
        self._response_create_pending_since = None
        self._response_active = True
        self._active_response_id = response_id
        if self.response_create_deferred and not locally_requested:
            self._deferred_response_create = False
            logger.debug(
                "OpenAI deferred response.create retired: Server VAD already "
                "created a response"
            )
        return True

    def _terminal_event_matches_active_response(
        self,
        response_id: Optional[str],
        event_name: str,
    ) -> bool:
        """Return whether a terminal event belongs to the active response."""

        if not self.response_active:
            # A duplicate/late terminal event for the previous response must
            # not clear a response.create already pending for its successor.
            logger.debug(
                f"Ignoring OpenAI {event_name} with no active response "
                f"(response_id={response_id})"
            )
            return False

        active_response_id = self.active_response_id
        if (
            active_response_id is not None
            and response_id is not None
            and response_id != active_response_id
        ):
            logger.debug(
                f"Ignoring stale OpenAI {event_name} for response {response_id}; "
                f"active response is {active_response_id}"
            )
            return False
        return True

    def _clear_active_response(self) -> None:
        """Clear only the server-confirmed active response state."""

        self._response_active = False
        self._active_response_id = None
        self._response_create_pending = False
        self._response_create_pending_since = None

    def note_response_done(self, response_id: Optional[str] = None) -> bool:
        """Record a matching terminal boundary without creating a new one yet."""

        if not self._terminal_event_matches_active_response(
            response_id,
            "response.done",
        ):
            return False
        self._clear_active_response()
        return True

    def note_response_cancelled(self, response_id: Optional[str] = None) -> bool:
        """Clear response state after interruption or server cancellation.

        A cancelled response must not trigger a stale tool continuation: the
        adapter schedules the interrupting user turn independently.
        """

        if not self._terminal_event_matches_active_response(
            response_id,
            "response.cancelled",
        ):
            return False
        self._clear_active_response()
        self._deferred_response_create = False
        return True

    def note_response_failed(self, response_id: Optional[str] = None) -> bool:
        """Clear response state before propagating a terminal failure."""

        if not self._terminal_event_matches_active_response(
            response_id,
            "response.failed",
        ):
            return False
        self._clear_active_response()
        self._deferred_response_create = False
        return True

    def discard_deferred_response(self) -> None:
        """Retire only a queued manual continuation.

        A new user turn supersedes the old continuation, while any currently
        active response remains active until its terminal event.
        """

        self._deferred_response_create = False

    async def flush_deferred_response(self) -> bool:
        """Send a deferred continuation once the complete event batch is safe."""

        if not self.response_create_deferred:
            return False
        if self.response_active or self.response_create_pending:
            return False

        self._deferred_response_create = False
        return await self.request_response()

    async def truncate_item(
        self,
        item_id: str,
        content_index: int,
        audio_end_ms: int,
    ) -> None:
        """Tell the server how much audio was played before interruption."""
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")

        truncate_event = {
            "type": "conversation.item.truncate",
            "item_id": item_id,
            "content_index": content_index,
            "audio_end_ms": audio_end_ms,
        }
        await self._send_json(truncate_event)
        logger.debug(
            f"Truncate sent: item_id={item_id}, content_index={content_index}, "
            f"audio_end_ms={audio_end_ms}"
        )

    async def receive_events(self) -> AsyncGenerator[BaseRealtimeEvent, None]:
        """Async generator yielding parsed events from the WebSocket.

        Yields TimeoutEvent when no message arrives within 10ms.
        Raises RuntimeError if the connection closes unexpectedly.
        """
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")

        while self.is_connected:
            try:
                raw_message = await asyncio.wait_for(self.ws.recv(), timeout=0.01)
                data = json.loads(raw_message)
                event = parse_realtime_event(data)
                yield event

            except asyncio.TimeoutError:
                yield TimeoutEvent(type="timeout")
            except websockets.ConnectionClosed as e:
                logger.error(
                    f"OpenAI Realtime API: WebSocket connection closed "
                    f"(code={e.code}, reason='{e.reason or 'no reason provided'}')"
                )
                raise RetryableProviderError(
                    f"WebSocket connection closed unexpectedly "
                    f"(code={e.code}, reason='{e.reason or 'no reason provided'}')"
                ) from e
            except Exception as e:
                logger.error(
                    f"OpenAI Realtime API: Error receiving event: {type(e).__name__}: {e}"
                )
                if is_retryable_provider_transport_error(e):
                    if isinstance(e, RetryableProviderError):
                        raise
                    raise RetryableProviderError(
                        f"OpenAI Realtime API receive failed: {e}"
                    ) from e
                raise

    async def _send_json(self, payload: dict) -> None:
        """Send one event and classify WebSocket write failures uniformly."""
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")
        assert self.ws is not None
        serialized = json.dumps(payload)
        try:
            await self.ws.send(serialized)
        except Exception as error:
            if not is_retryable_provider_transport_error(error):
                raise
            raise RetryableProviderError(
                f"OpenAI Realtime API send failed: {error}"
            ) from error

    async def receive_events_for_duration(
        self, duration_seconds: float
    ) -> List[BaseRealtimeEvent]:
        """Receive events for a specified duration.

        Collects all non-timeout events within the time window.

        Args:
            duration_seconds: How long to collect events.

        Returns:
            List of events received during the duration.
        """
        events = []
        end_time = asyncio.get_event_loop().time() + duration_seconds

        async for event in self.receive_events():
            if not isinstance(event, TimeoutEvent):
                events.append(event)

            if asyncio.get_event_loop().time() >= end_time:
                break

        return events
