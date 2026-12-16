"""
Qwen Audio Realtime API provider for real-time voice processing.

Uses WebSocket for bidirectional audio streaming with Alibaba Cloud's DashScope API.
The protocol is OpenAI-compatible with minor differences.

Key features:
- Input: PCM16 16kHz audio
- Output: PCM16 24kHz audio
- Server-side VAD for barge-in
- Bidirectional audio conversation
- Tool/function calling with OpenAI-compatible schemas

Reference: https://www.alibabacloud.com/help/en/model-studio/realtime
"""

import asyncio
import base64
import json
import os
import time
from enum import Enum
from typing import AsyncGenerator, Dict, List, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import websockets
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, ConfigDict, model_validator

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_QWEN_INPUT_SAMPLE_RATE,
    DEFAULT_QWEN_MODEL,
    DEFAULT_QWEN_OUTPUT_SAMPLE_RATE,
    DEFAULT_QWEN_REALTIME_BASE_URL,
    DEFAULT_QWEN_VOICE,
)
from tau2.config import (
    DEFAULT_QWEN_REALTIME_URL as DEFAULT_QWEN_REALTIME_URL,
)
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
from tau2.voice.audio_native.qwen.events import (
    BaseQwenEvent,
    QwenTimeoutEvent,
    parse_qwen_event,
)

load_dotenv()

# Audio format constants (from config)
QWEN_INPUT_SAMPLE_RATE = DEFAULT_QWEN_INPUT_SAMPLE_RATE
QWEN_INPUT_BYTES_PER_SECOND = QWEN_INPUT_SAMPLE_RATE * 2  # 16-bit = 2 bytes

QWEN_OUTPUT_SAMPLE_RATE = DEFAULT_QWEN_OUTPUT_SAMPLE_RATE
QWEN_OUTPUT_BYTES_PER_SECOND = QWEN_OUTPUT_SAMPLE_RATE * 2  # 16-bit samples
QWEN_RESPONSE_CONFIRMATION_TIMEOUT_SECONDS = 8.0


class QwenVADMode(str, Enum):
    """Voice Activity Detection modes for Qwen Realtime API."""

    SERVER_VAD = "server_vad"  # Server handles VAD automatically
    MANUAL = "manual"  # Client controls turns explicitly


class QwenVADConfig(BaseModel):
    """Configuration for Qwen's Voice Activity Detection.

    Attributes:
        mode: VAD mode. Defaults to SERVER_VAD.
        threshold: Speech detection sensitivity (0.0-1.0). Default: 0.5.
        prefix_padding_ms: Optional explicit prefix padding; omitted by default
            to use the service's behavior, as in the supplied audio example.
        silence_duration_ms: Silence before turn end. Default: 800.
    """

    mode: QwenVADMode = QwenVADMode.SERVER_VAD
    threshold: float = 0.5
    prefix_padding_ms: Optional[int] = None
    silence_duration_ms: int = 800
    # Qwen Server VAD creates user-turn responses. Retained as an explicit
    # local contract; this OpenAI-style option is not sent on the Qwen wire.
    create_response: bool = True
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_interaction_contract(self):
        validate_vad_options("qwen", self.model_dump())
        return self


class QwenRealtimeProvider:
    """Qwen Audio Realtime API provider with WebSocket-based communication.

    This provider manages a persistent WebSocket connection to Alibaba Cloud's
    DashScope Realtime API, enabling real-time bidirectional voice processing.

    The protocol is OpenAI-compatible, using the same event types:
    - session.created / session.updated
    - conversation.item.create
    - response.create / response.done
    - response.audio.delta / response.audio_transcript.delta
    - input_audio_buffer.append / speech_started / speech_stopped

    Attributes:
        BASE_URL: WebSocket endpoint for DashScope Realtime API.
        DEFAULT_MODEL: Default Qwen realtime model.
        api_key: DashScope API key for authentication.
        model: Model identifier.
        voice: Voice to use (e.g., longanqian).
        ws: Active WebSocket connection.

    Example:
        ```python
        provider = QwenRealtimeProvider()
        await provider.connect()
        await provider.configure_session(
            system_prompt="You are a helpful assistant.",
            tools=tools,
            vad_config=QwenVADConfig(),
        )
        await provider.send_text("Hello!")
        async for event in provider.receive_events():
            print(event)
        await provider.disconnect()
        ```
    """

    BASE_URL = DEFAULT_QWEN_REALTIME_BASE_URL
    DEFAULT_MODEL = DEFAULT_QWEN_MODEL
    DEFAULT_VOICE = DEFAULT_QWEN_VOICE

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ):
        """Initialize the Qwen Realtime provider.

        Args:
            api_key: DashScope API key. If not provided, reads from the
                QWEN_API_KEY environment variable.
            model: Model identifier. Defaults to qwen-audio-3.0-realtime-plus.
            voice: Voice to use. Defaults to longanqian.

        Raises:
            ValueError: If no API key is provided or found in environment.
        """
        self.api_key = api_key or os.environ.get("QWEN_API_KEY")
        if not self.api_key:
            raise ValueError("Qwen API key not provided. Set QWEN_API_KEY env var.")

        self.model = model or self.DEFAULT_MODEL
        self.voice = voice or self.DEFAULT_VOICE
        # Resolve the endpoint when the provider is instantiated, after
        # load_dotenv() above has populated environment variables.  Reading
        # the class constant alone would freeze the default before a .env
        # endpoint could be loaded by this module.
        self.base_url = os.environ.get("QWEN_REALTIME_BASE_URL", self.BASE_URL)
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self._current_vad_config: Optional[QwenVADConfig] = None
        self._session_id: Optional[str] = None
        self._session_active = False
        self._response_request_pending = False
        self._response_request_pending_since: Optional[float] = None
        self._response_active = False
        self._active_response_id = None
        self._retired_response_ids: set[str] = set()

    @property
    def is_connected(self) -> bool:
        """Check if the WebSocket connection is active."""
        if self.ws is None:
            return False
        from websockets.protocol import State

        return self.ws.state == State.OPEN

    @property
    def has_unclosed_connection(self) -> bool:
        """A socket must reach CLOSED, not merely stop being OPEN."""
        from websockets.protocol import State

        return self.ws is not None and self.ws.state != State.CLOSED

    @property
    def session_active(self) -> bool:
        """Whether Qwen has confirmed an active configured session."""

        return bool(getattr(self, "_session_active", False))

    @property
    def response_active(self) -> bool:
        """Whether Qwen has acknowledged an active response."""

        return bool(getattr(self, "_response_active", False))

    @property
    def response_create_pending(self) -> bool:
        """Whether response.create is awaiting response.created."""

        return bool(getattr(self, "_response_request_pending", False))

    @websocket_retry
    async def connect(self) -> None:
        """Establish a WebSocket connection to the Qwen Realtime API.

        Opens a new WebSocket connection. Qwen Audio endpoints accept
        ``session.update`` immediately after the WebSocket handshake; some
        deployments emit ``session.created`` first and others do not.

        Raises:
            RuntimeError: If the initial handshake fails.
        """
        if self.is_connected:
            return

        if self.ws is not None:
            await self.disconnect()

        self._session_active = False
        self._session_id = None
        self._response_request_pending = False
        self._response_request_pending_since = None
        self._response_active = False

        self._active_response_id = None
        self._retired_response_ids.clear()

        # Workspace endpoints are commonly supplied as a complete URL copied
        # from Model Studio, sometimes already with a ``model`` query
        # parameter. Replace it deterministically instead of appending a
        # second ambiguous ``model`` value.
        url_parts = urlsplit(self.base_url)
        query = [
            (key, value) for key, value in parse_qsl(url_parts.query) if key != "model"
        ]
        query.append(("model", self.model))
        url = urlunsplit(
            (
                url_parts.scheme,
                url_parts.netloc,
                url_parts.path,
                urlencode(query),
                url_parts.fragment,
            )
        )
        headers = {"Authorization": f"Bearer {self.api_key}"}

        logger.info(f"Qwen Realtime API: Connecting to {url}")
        self.ws = await websockets.connect(url, additional_headers=headers)

        logger.info("Qwen Realtime API: WebSocket connected")

    async def disconnect(self) -> None:
        """Confirm socket closure; retain unclosed resources for cleanup checks."""
        websocket = self.ws
        if websocket is not None:
            logger.info("Qwen Realtime API: Disconnecting")
            try:
                await asyncio.wait_for(
                    websocket.close(), timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT
                )
            except Exception as error:
                abort = getattr(getattr(websocket, "transport", None), "abort", None)
                if callable(abort):
                    try:
                        abort()
                        await asyncio.sleep(0)
                    except Exception as abort_error:
                        logger.warning("Qwen transport abort failed: {}", abort_error)
                if self.has_unclosed_connection:
                    raise AttemptIsolationError(
                        f"Qwen socket closure was not confirmed: {error}"
                    ) from error
                logger.warning("Qwen close failed but socket is closed: {}", error)
            if self.has_unclosed_connection:
                raise AttemptIsolationError("Qwen close returned before socket CLOSED")
        self.ws = None
        self._session_id = None
        self._session_active = False
        self._response_request_pending = False
        self._response_request_pending_since = None
        self._response_active = False
        self._active_response_id = None
        self._retired_response_ids.clear()
        logger.info("Qwen Realtime API: Disconnected")

    def _build_turn_detection_config(self, vad_config: QwenVADConfig) -> Optional[Dict]:
        """Build the turn detection configuration for the API."""
        if vad_config.mode == QwenVADMode.MANUAL:
            return None
        config = {
            "type": "server_vad",
            "threshold": vad_config.threshold,
            "silence_duration_ms": vad_config.silence_duration_ms,
        }
        # Do not send optional OpenAI-style fields to the custom Qwen endpoint
        # unless requested explicitly. Keep old experiment overrides usable.
        if vad_config.prefix_padding_ms is not None:
            config["prefix_padding_ms"] = vad_config.prefix_padding_ms
        return config

    def _format_tools_for_api(self, tools: List[Tool]) -> List[Dict]:
        """Format tools for the Qwen API (OpenAI-compatible format)."""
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
        vad_config: QwenVADConfig,
    ) -> None:
        """Configure the session with instructions, tools, and settings.

        Args:
            system_prompt: System instructions for the assistant.
            tools: Tools exposed to Qwen using the OpenAI-compatible function schema.
            vad_config: Voice Activity Detection configuration.

        Raises:
            RuntimeError: If not connected or configuration fails.
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to API. Call connect() first.")

        self._session_active = False
        self._response_request_pending = False
        self._response_request_pending_since = None
        self._response_active = False
        self._current_vad_config = vad_config

        self._active_response_id = None
        self._retired_response_ids = set()

        session_config = {
            "type": "session.update",
            "session": {
                "instructions": system_prompt,
                # Qwen requires the transcript alongside its PCM audio output.
                "modalities": ["text", "audio"],
                "voice": self.voice,
                "tools": self._format_tools_for_api(tools),
                "tool_choice": "auto",
                "turn_detection": self._build_turn_detection_config(vad_config),
            },
        }

        logger.debug(f"Qwen session config: {json.dumps(session_config, indent=2)}")
        await self._send_json(session_config)

        # Wait for session.updated confirmation
        while True:
            response = await self.ws.recv()
            data = json.loads(response)
            event_type = data.get("type", "")

            if event_type == "session.created":
                self._session_id = data.get("session", {}).get("id")
            elif event_type == "session.updated":
                confirmed = data.get("session", {}).get("turn_detection")
                effective = self._build_turn_detection_config(vad_config)
                self.interaction_config = config_evidence(
                    vad_config.model_dump(mode="json"), effective or {}, confirmed
                )
                self.interaction_config["session_settings"] = session_settings_evidence(
                    provider="qwen", model=self.model, sent=session_config["session"],
                    confirmed=data.get("session"),
                    input_sample_rate=16000, output_sample_rate=24000,
                )
                self.interaction_config["client_strategies"] = {
                    "turn_end": "manual_commit" if effective is None else "provider_vad_commit",
                    "response_create": (
                        "client_owned" if effective is None else "provider_vad_owned"
                    ),
                    "cancel": "client_on_provider_vad" if effective is not None else "no_vad_cancel",
                    "history_truncate": "not_implemented_protocol_unverified",
                    "tool_result_delivery": "after_tick_receive_and_response_barriers",
                    "tool_continuation": "client_create_after_active_response",
                }
                self.interaction_config["cancellation_strategy"] = (
                    "client_cancel_on_provider_vad"
                )
                if isinstance(confirmed, dict) and effective:
                    if (
                        "create_response" in confirmed
                        and confirmed["create_response"] is not True
                    ):
                        raise ValueError("Qwen Server VAD did not enable automatic responses")
                self._session_active = True
                logger.info("Qwen Realtime API: Session configured")
                break
            elif event_type == "error":
                self._session_active = False
                error = data.get("error", {})
                raise provider_application_error(
                    "Qwen",
                    code=error.get("code"),
                    message=error.get("message"),
                    details=error or data,
                )
            elif event_type == "session.closed":
                self._session_active = False
                self._session_id = None
                raise RuntimeError(
                    "Qwen session closed before session configuration completed"
                )

    async def send_text(self, text: str, commit: bool = True) -> None:
        """Send a text message from the user.

        Args:
            text: Text content of the user's message.
            commit: If True, immediately request a response.
        """
        self._ensure_session_active("conversation.item.create")

        item_create = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }
        await self._send_json(item_create)

        if commit:
            await self.request_response()

    async def send_audio(self, audio_data: bytes) -> None:
        """Append audio data to the input audio buffer.

        Audio should be PCM16 at 16kHz.

        Args:
            audio_data: Raw audio bytes.
        """
        self._ensure_session_active("input_audio_buffer.append")

        audio_b64 = base64.b64encode(audio_data).decode("utf-8")
        message = {"type": "input_audio_buffer.append", "audio": audio_b64}
        await self._send_json(message)

    async def commit_audio(self, *, request_response: bool = True) -> bool:
        """Commit audio; adapters may schedule the response at a safe boundary."""
        self._ensure_session_active("input_audio_buffer.commit")

        await self._send_json({"type": "input_audio_buffer.commit"})
        return await self.request_response() if request_response else False

    async def clear_audio_buffer(self) -> None:
        """Clear the input audio buffer."""
        self._ensure_session_active("input_audio_buffer.clear")

        await self._send_json({"type": "input_audio_buffer.clear"})

    async def send_tool_result(
        self, call_id: str, result: str, request_response: bool = True
    ) -> None:
        """Send the result of a tool/function call back to the API.

        Args:
            call_id: The unique identifier of the function call.
            result: The string result of the function execution.
            request_response: If True, request the assistant to continue.
        """
        self._ensure_session_active("conversation.item.create")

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

    async def cancel_response(self, *, event_id: Optional[str] = None) -> None:
        """Cancel an in-progress model response."""
        self._ensure_session_active("response.cancel")

        payload = {"type": "response.cancel"}
        if event_id is not None:
            payload["event_id"] = event_id
        await self._send_json(payload)
        logger.debug("Response cancel sent")

    def note_response_cancelled(self, response_id: Optional[str]) -> None:
        """Retire provider bookkeeping after a correlated control error."""
        active = self._active_response_id
        if active is not None and response_id != active:
            return
        if response_id is not None:
            self._retired_response_ids.add(response_id)
        self._active_response_id = None
        self._response_active = False
        self._response_request_pending = False
        self._response_request_pending_since = None

    async def request_response(self) -> bool:
        """Request exactly one assistant continuation on the active session.

        Return whether a ``response.create`` event was actually written.  A
        caller must not mark a local response as pending when the provider
        coalesces the request because another response is already active.
        """
        self._ensure_session_active("response.create")
        self.raise_if_response_create_stalled()
        if getattr(self, "_response_request_pending", False) or getattr(
            self, "_response_active", False
        ):
            logger.debug(
                "Qwen response.create suppressed: response already pending/active"
            )
            return False
        self._response_request_pending = True
        self._response_request_pending_since = time.monotonic()
        try:
            await self._send_json({"type": "response.create"})
        except Exception:
            # A failed write must not leave the provider permanently claiming
            # that response.create is pending.  This is especially important
            # for adapter shutdown, which uses this marker to decide whether
            # a silent drain is still required.
            self._response_request_pending = False
            self._response_request_pending_since = None
            raise
        return True

    def raise_if_response_create_stalled(
        self, timeout_seconds: float = QWEN_RESPONSE_CONFIRMATION_TIMEOUT_SECONDS
    ) -> None:
        """Fail loudly when response.create has no provider acknowledgement."""
        if not self._response_request_pending:
            return
        pending_since = self._response_request_pending_since
        if pending_since is None:
            return
        if time.monotonic() - pending_since >= timeout_seconds:
            self._response_request_pending = False
            self._response_request_pending_since = None
            raise RetryableProviderError(
                "Qwen response.create was sent but no response.created "
                f"arrived within {timeout_seconds:.1f}s"
            )

    def _ensure_session_active(self, event_type: str) -> None:
        """Reject realtime events until session.updated confirms the session."""
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")
        if not self.session_active:
            raise RetryableProviderError(
                "Qwen session is not active; wait for session.updated before "
                f"sending {event_type}."
            )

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
            self._session_active = False
            self._response_request_pending = False
            self._response_request_pending_since = None
            self._response_active = False
            raise RetryableProviderError(
                f"Qwen Realtime API send failed: {error}"
            ) from error

    async def receive_events(self) -> AsyncGenerator[BaseQwenEvent, None]:
        """Receive and yield events from the WebSocket connection.

        Yields:
            BaseQwenEvent: Parsed event objects.

        Raises:
            RuntimeError: If connection closes unexpectedly.
        """
        if not self.is_connected:
            raise RetryableProviderError("Not connected to API")

        while self.is_connected:
            try:
                raw_message = await asyncio.wait_for(self.ws.recv(), timeout=0.01)
                data = json.loads(raw_message)
                event = parse_qwen_event(data)
                event_type = getattr(event, "type", "")
                if event_type == "session.updated":
                    self._session_active = True
                elif event_type == "session.closed":
                    self._session_active = False
                    self._session_id = None
                elif event_type == "response.created":
                    rid = getattr(event, "response_id", None)
                    if rid in getattr(self, "_retired_response_ids", set()):
                        yield event
                        continue
                    self._active_response_id = rid
                    self._response_active = True
                    self._response_request_pending = False
                    self._response_request_pending_since = None
                elif event_type in {
                    "response.done",
                    "response.cancelled",
                    "response.canceled",
                }:
                    rid = getattr(event, "response_id", None)
                    active = getattr(self, "_active_response_id", None)
                    if rid is not None and (
                        (active is not None and rid != active)
                        or (active is None and rid in self._retired_response_ids)
                    ):
                        yield event
                        continue
                    if rid is not None:
                        if not hasattr(self, "_retired_response_ids"):
                            self._retired_response_ids = set()
                        self._retired_response_ids.add(rid)
                    self._active_response_id = None
                    self._response_active = False
                    self._response_request_pending = False
                    self._response_request_pending_since = None
                yield event

            except asyncio.TimeoutError:
                yield QwenTimeoutEvent(type="timeout")
            except websockets.ConnectionClosed as e:
                logger.error(
                    f"Qwen Realtime API: Connection closed "
                    f"(code={e.code}, reason='{e.reason or 'no reason'}')"
                )
                self._session_active = False
                self._session_id = None
                self._response_request_pending = False
                self._response_request_pending_since = None
                self._response_active = False
                raise RetryableProviderError(
                    f"WebSocket connection closed unexpectedly "
                    f"(code={e.code}, reason='{e.reason or 'no reason'}')"
                ) from e
            except Exception as e:
                logger.error(f"Qwen Realtime API: Error receiving event: {e}")
                self._session_active = False
                self._session_id = None
                self._response_request_pending = False
                self._response_request_pending_since = None
                self._response_active = False
                if is_retryable_provider_transport_error(e):
                    if isinstance(e, RetryableProviderError):
                        raise
                    raise RetryableProviderError(
                        f"Qwen Realtime API receive failed: {e}"
                    ) from e
                raise

    async def receive_events_for_duration(
        self, duration_seconds: float
    ) -> List[BaseQwenEvent]:
        """Receive events for a specified duration.

        Args:
            duration_seconds: How long to collect events.

        Returns:
            List of events received during the duration.
        """
        events = []
        end_time = asyncio.get_event_loop().time() + duration_seconds

        async for event in self.receive_events():
            if not isinstance(event, QwenTimeoutEvent):
                events.append(event)

            if asyncio.get_event_loop().time() >= end_time:
                break

        return events
