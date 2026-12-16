"""ByteDance Doubao Realtime Duplex API provider.

This implementation follows the protocol supplied in
``python3.7_duplex_demo``: authentication uses ``X-Api-Key``, sessions are
created with ``session.create``, audio is PCM16 (16 kHz input / 24 kHz output),
and function-call outputs are returned through a batched ``items`` payload.
"""

import asyncio
import base64
import json
import os
import uuid
from enum import Enum
from typing import AsyncGenerator, Optional

import websockets
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, ConfigDict, model_validator

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_DOUBAO_INPUT_SAMPLE_RATE,
    DEFAULT_DOUBAO_MODEL,
    DEFAULT_DOUBAO_OUTPUT_SAMPLE_RATE,
    DEFAULT_DOUBAO_REALTIME_BASE_URL,
    DEFAULT_DOUBAO_SESSION_CLOSE_TIMEOUT,
    DEFAULT_DOUBAO_VOICE,
)
from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.utils.retry import websocket_retry
from tau2.voice.audio_native.doubao.events import (
    BaseDoubaoEvent,
    DoubaoTimeoutEvent,
    parse_doubao_event,
)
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

load_dotenv()

DOUBAO_INPUT_SAMPLE_RATE = DEFAULT_DOUBAO_INPUT_SAMPLE_RATE
DOUBAO_INPUT_BYTES_PER_SECOND = DOUBAO_INPUT_SAMPLE_RATE * 2
DOUBAO_OUTPUT_SAMPLE_RATE = DEFAULT_DOUBAO_OUTPUT_SAMPLE_RATE
DOUBAO_OUTPUT_BYTES_PER_SECOND = DOUBAO_OUTPUT_SAMPLE_RATE * 2


class DoubaoVADMode(str, Enum):
    """The demo protocol currently uses server-side ASR/VAD only."""

    SERVER_VAD = "server_vad"


class DoubaoVADConfig(BaseModel):
    """Doubao turn-finalization settings for the provider-neutral interface.

    The documented Duplex session shape does not expose threshold or silence
    duration fields comparable to OpenAI/Qwen.  Its service-side ASR/VAD is
    therefore retained, while the framework can explicitly commit a known
    final user audio chunk to avoid waiting for an additional server endpoint
    timeout in discrete-time evaluation.
    """

    mode: DoubaoVADMode = DoubaoVADMode.SERVER_VAD
    # Server VAD is the only authoritative turn boundary by default.  An
    # explicit commit is available for controlled integrations, but must not
    # be driven by simulator backchannel/interruption labels.
    commit_on_user_turn_end: bool = False
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_interaction_contract(self):
        validate_vad_options("doubao", self.model_dump())
        return self


class DoubaoRealtimeProvider:
    """Persistent client for the Doubao Realtime Duplex WebSocket API."""

    BASE_URL = DEFAULT_DOUBAO_REALTIME_BASE_URL
    DEFAULT_MODEL = DEFAULT_DOUBAO_MODEL
    DEFAULT_VOICE = DEFAULT_DOUBAO_VOICE

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        voice: Optional[str] = None,
    ) -> None:
        """Create a provider using environment-based credentials by default."""

        self.api_key = api_key or os.environ.get("DOUBAO_API_KEY")
        if not self.api_key:
            raise ValueError("Doubao API key not provided. Set DOUBAO_API_KEY env var.")
        self.model = model or self.DEFAULT_MODEL
        self.voice = voice or self.DEFAULT_VOICE
        # Resolve after load_dotenv() so a URL supplied in .env is honored,
        # while leaving the class-level default available for programmatic
        # callers and tests.
        self.base_url = os.environ.get("DOUBAO_REALTIME_BASE_URL", self.BASE_URL)
        self.ws: Optional[websockets.WebSocketClientProtocol] = None
        self.session_id = str(uuid.uuid4())
        self.dialog_id: Optional[str] = None
        # A WebSocket being open does not imply that the Doubao application
        # session is usable.  The server only accepts audio/tool events after
        # ``session.created`` and may invalidate the session while leaving the
        # socket open, so track the application-level lifecycle explicitly.
        self._session_active = False
        self._event_counter = 0

    @property
    def is_connected(self) -> bool:
        """Return whether the underlying WebSocket is open."""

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
        """Whether the server has confirmed an active Doubao session."""

        return bool(getattr(self, "_session_active", False))

    def _event_id(self) -> str:
        self._event_counter += 1
        return f"tau2_event_{self._event_counter}"

    @websocket_retry
    async def connect(self) -> None:
        """Open the WebSocket; session creation occurs in configure_session."""

        if self.is_connected:
            return
        if self.ws is not None:
            await self.disconnect()
        self._session_active = False
        self.dialog_id = None
        logger.info("Doubao Realtime API: connecting to {}", self.base_url)
        self.ws = await websockets.connect(
            self.base_url,
            additional_headers={"X-Api-Key": self.api_key},
            ping_interval=None,
        )

    async def disconnect(self) -> None:
        """Close the realtime session and its WebSocket if present."""

        websocket = self.ws
        if websocket is None:
            return
        cancellation = None
        try:
            if self.is_connected and self.session_active:
                await asyncio.wait_for(
                    self._send_event(
                        {"type": "session.close", "event_id": self._event_id()},
                        require_active_session=False,
                    ),
                    timeout=DEFAULT_DOUBAO_SESSION_CLOSE_TIMEOUT,
                )
        except asyncio.CancelledError as error:
            # Cancellation must still close this attempt's transport, then
            # propagate to the caller. Do not silently turn it into success.
            cancellation = error
        except Exception as error:
            # Session-close acknowledgement is not necessary once transport
            # closure is confirmed, but retain the original failure in logs.
            logger.warning("Doubao session close failed: {}", error)
        try:
            if cancellation is not None:
                raise cancellation
            await asyncio.wait_for(
                websocket.close(), timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT
            )
        except (Exception, asyncio.CancelledError) as error:
            if isinstance(error, asyncio.CancelledError):
                cancellation = error
            abort = getattr(getattr(websocket, "transport", None), "abort", None)
            if callable(abort):
                try:
                    abort()
                except Exception as abort_error:
                    logger.warning("Doubao transport abort failed: {}", abort_error)
                try:
                    await asyncio.sleep(0)
                except asyncio.CancelledError as repeated_cancellation:
                    cancellation = repeated_cancellation
            if self.has_unclosed_connection:
                raise AttemptIsolationError(
                    f"Doubao socket closure was not confirmed: {error!r}"
                ) from error
            logger.warning("Doubao close interrupted but socket is closed: {!r}", error)
        if self.has_unclosed_connection:
            raise AttemptIsolationError(
                "Doubao close returned before socket CLOSED"
            )
        self.ws = None
        self.dialog_id = None
        self._session_active = False
        self.session_id = str(uuid.uuid4())
        self._event_counter = 0
        if cancellation is not None:
            raise cancellation

    @staticmethod
    def _normalize_schema_for_api(schema: object) -> object:
        """Make OpenAI JSON Schema compatible with Doubao's schema decoder.

        Doubao's Go ``JSONSchema`` type accepts ``additionalProperties`` only
        as a boolean.  Pydantic emits a nested schema object for mappings such
        as ``dict[str, dict[str, bool]]``; sending that object causes
        ``session.create`` to fail before the conversation starts.  Preserve
        the rest of the schema and normalize only this unsupported form to
        ``true``.  The local Pydantic tool model still validates actual tool
        arguments after the model makes a call.
        """

        if isinstance(schema, list):
            return [
                DoubaoRealtimeProvider._normalize_schema_for_api(item)
                for item in schema
            ]
        if not isinstance(schema, dict):
            return schema

        normalized: dict[object, object] = {}
        for key, value in schema.items():
            if key == "additionalProperties" and isinstance(value, dict):
                normalized[key] = True
            else:
                normalized[key] = DoubaoRealtimeProvider._normalize_schema_for_api(
                    value
                )
        return normalized

    def _format_tools_for_api(self, tools: list[Tool]) -> list[dict]:
        """Convert toolkit schemas to the direct function schema in the demo."""

        return [
            {
                "type": "function",
                "name": tool.openai_schema["function"]["name"],
                "description": tool.openai_schema["function"]["description"],
                "parameters": self._normalize_schema_for_api(
                    tool.openai_schema["function"]["parameters"]
                ),
            }
            for tool in tools
        ]

    async def configure_session(
        self,
        system_prompt: str,
        tools: list[Tool],
        vad_config: DoubaoVADConfig,
    ) -> None:
        """Create a PCM audio session and wait for ``session.created``."""

        # The documented Duplex session schema configures ASR/VAD server-side.
        # ``commit_on_user_turn_end`` is consumed by the adapter, not sent as
        # an undocumented session field.
        requested_vad = vad_config.model_dump(mode="json")
        if not self.is_connected:
            raise RetryableProviderError(
                "Not connected to Doubao API. Call connect() first."
            )

        self._session_active = False
        self.dialog_id = None

        session = {
            "id": self.session_id,
            "model": self.model,
            "instructions": system_prompt,
            "audio": {
                "input": {"format": {"type": "pcm", "rate": DOUBAO_INPUT_SAMPLE_RATE}},
                "output": {
                    "format": {
                        "type": "pcm_s16le",
                        "rate": DOUBAO_OUTPUT_SAMPLE_RATE,
                    },
                    "voice": self.voice,
                },
            },
            "tools": self._format_tools_for_api(tools),
        }
        await self._send_event(
            {
                "type": "session.create",
                "event_id": self._event_id(),
                "session": session,
                "extension": {"asr": {"extra": {}}, "tts": {"extra": {}}},
            },
            require_active_session=False,
        )

        while True:
            event = await self._receive_event()
            if event.type == "session.created":
                self.interaction_config = config_evidence(
                    requested_vad,
                    {
                        "mode": "server_vad",
                        "commit_on_user_turn_end": vad_config.commit_on_user_turn_end,
                    },
                    getattr(event, "session", {}).get("turn_detection"),
                )
                self.interaction_config.update(
                    cancellation_strategy="provider_native_no_client_cancel",
                    truncate_confirmation="not_implemented_protocol_unverified",
                    tool_continuation="provider_automatic_no_client_control_implemented",
                )
                self.interaction_config["session_settings"] = session_settings_evidence(
                    provider="doubao", model=self.model, sent=session,
                    confirmed=getattr(event, "session", None),
                    input_sample_rate=DOUBAO_INPUT_SAMPLE_RATE,
                    output_sample_rate=DOUBAO_OUTPUT_SAMPLE_RATE,
                )
                self.interaction_config["client_strategies"] = {
                    "turn_end": (
                        "client_commit_on_turn_end" if vad_config.commit_on_user_turn_end
                        else "provider_vad_no_client_commit"
                    ),
                    "response_create": "provider_owned",
                    "cancel": "provider_native_no_client_request",
                    "history_truncate": "not_implemented_protocol_unverified",
                    "tool_result_delivery": "batched_before_tick_receive",
                    "tool_continuation": "provider_automatic_no_client_control_implemented",
                }
                self.dialog_id = getattr(event, "session", {}).get("id")
                self._session_active = True
                logger.info("Doubao Realtime API: session created ({})", self.dialog_id)
                return
            if event.type == "error":
                self._session_active = False
                error = getattr(event, "error", {})
                raise provider_application_error(
                    "Doubao",
                    code=error.get("code"),
                    message=error.get("message"),
                    details=error,
                )
            if event.type == "session.closed":
                self._session_active = False
                self.dialog_id = None
                raise RuntimeError(
                    "Doubao session closed before session creation completed"
                )

    async def send_audio(self, audio_data: bytes) -> None:
        """Append 16 kHz PCM16 user audio to the duplex audio buffer."""

        await self._send_event(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(audio_data).decode("ascii"),
            }
        )

    async def commit_audio(self) -> None:
        """Explicitly finalize the current input-audio buffer.

        Unlike OpenAI/Qwen, Doubao Duplex continues the dialogue itself after
        the commit; a separate ``response.create`` event is neither required
        nor part of the reference demo's audio path.
        """

        await self._send_event(
            {
                "type": "input_audio_buffer.commit",
                "event_id": self._event_id(),
            }
        )

    async def send_tool_results(self, results: list[tuple[str, str]]) -> None:
        """Return all completed tool outputs in the protocol's batched format."""

        if not results:
            return
        await self._send_event(
            {
                "type": "conversation.item.create",
                "event_id": self._event_id(),
                "items": [
                    {
                        "type": "message",
                        "role": "tool",
                        "call_id": call_id,
                        "content": [{"type": "input_text", "text": result}],
                    }
                    for call_id, result in results
                ],
            }
        )

    async def send_tool_result(
        self, call_id: str, result: str, request_response: bool = True
    ) -> None:
        """Compatibility wrapper for one tool result.

        Doubao continues automatically after tool outputs, so
        ``request_response`` is intentionally not sent as a separate event.
        """

        del request_response
        await self.send_tool_results([(call_id, result)])

    async def _send_event(
        self, payload: dict, *, require_active_session: bool = True
    ) -> None:
        if not self.is_connected:
            raise RetryableProviderError("Not connected to Doubao API.")
        if require_active_session and not self.session_active:
            raise RetryableProviderError(
                "Doubao session is not active; wait for session.created before "
                f"sending {payload.get('type', 'event')}."
            )
        assert self.ws is not None
        serialized = json.dumps(payload, ensure_ascii=False)
        try:
            await self.ws.send(serialized)
        except Exception as error:
            if not is_retryable_provider_transport_error(error):
                raise
            self._session_active = False
            self.dialog_id = None
            raise RetryableProviderError(
                f"Doubao Realtime API send failed: {error}"
            ) from error

    async def _receive_event(self) -> BaseDoubaoEvent:
        if not self.is_connected:
            raise RetryableProviderError("Not connected to Doubao API.")
        assert self.ws is not None
        raw = await self.ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        event = parse_doubao_event(json.loads(raw))
        event_type = getattr(event, "type", "")
        if event_type == "session.created":
            self._session_active = True
            self.dialog_id = getattr(event, "session", {}).get("id")
        elif event_type in {"session.closed", "error"}:
            self._session_active = False
            if event_type == "session.closed":
                self.dialog_id = None
        return event

    async def receive_events(self) -> AsyncGenerator[BaseDoubaoEvent, None]:
        """Yield provider events, using a synthetic timeout for idle polling."""

        while self.is_connected:
            try:
                event = await asyncio.wait_for(self._receive_event(), timeout=0.01)
                yield event
                # An application-level error or close makes the current
                # session unusable even when the underlying socket remains
                # open.  Stop polling so the adapter can fail fast and let the
                # task-level retry path create a fresh session.
                if getattr(event, "type", "") in {"error", "session.closed"}:
                    return
            except asyncio.TimeoutError:
                yield DoubaoTimeoutEvent(type="timeout")
            except websockets.ConnectionClosed as error:
                self._session_active = False
                self.dialog_id = None
                raise RetryableProviderError(
                    "Doubao WebSocket closed unexpectedly "
                    f"(code={error.code}, reason={error.reason!r})"
                ) from error
            except Exception as error:
                logger.error("Doubao Realtime API receive error: {}", error)
                self._session_active = False
                self.dialog_id = None
                if is_retryable_provider_transport_error(error):
                    if isinstance(error, RetryableProviderError):
                        raise
                    raise RetryableProviderError(
                        f"Doubao Realtime API receive failed: {error}"
                    ) from error
                raise

    async def receive_events_for_duration(
        self, duration_seconds: float
    ) -> list[BaseDoubaoEvent]:
        """Collect all non-timeout events available within one simulation tick."""

        events: list[BaseDoubaoEvent] = []
        deadline = asyncio.get_running_loop().time() + duration_seconds
        async for event in self.receive_events():
            if not isinstance(event, DoubaoTimeoutEvent):
                events.append(event)
            if asyncio.get_running_loop().time() >= deadline:
                return events
        return events
