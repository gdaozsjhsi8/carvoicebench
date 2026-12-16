"""
Gemini Live API provider for end-to-end voice/text processing.

Uses the google-genai library for real-time bidirectional audio communication.
"""

import asyncio
import json
import os
from enum import Enum
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT,
    DEFAULT_GEMINI_INPUT_SAMPLE_RATE,
    DEFAULT_GEMINI_LOCATION,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE,
    DEFAULT_GEMINI_PROACTIVE_AUDIO,
    DEFAULT_GEMINI_VOICE,
)
from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.utils.retry import websocket_retry
from tau2.voice.audio_native.gemini.events import (
    BaseGeminiEvent,
    GeminiAudioDeltaEvent,
    GeminiAudioDoneEvent,
    GeminiFunctionCallDoneEvent,
    GeminiGoAwayEvent,
    GeminiInputTranscriptionEvent,
    GeminiInterruptionEvent,
    GeminiSessionResumptionEvent,
    GeminiTextDeltaEvent,
    GeminiToolCallCancellationEvent,
    GeminiTurnCompleteEvent,
    GeminiUnknownEvent,
)
from tau2.voice.audio_native.interaction_config import session_settings_evidence

load_dotenv()

# Audio format constants for Gemini Live (from config)
GEMINI_INPUT_SAMPLE_RATE = DEFAULT_GEMINI_INPUT_SAMPLE_RATE
GEMINI_OUTPUT_SAMPLE_RATE = DEFAULT_GEMINI_OUTPUT_SAMPLE_RATE
GEMINI_INPUT_BYTES_PER_SECOND = GEMINI_INPUT_SAMPLE_RATE * 2  # 16-bit = 2 bytes
GEMINI_OUTPUT_BYTES_PER_SECOND = GEMINI_OUTPUT_SAMPLE_RATE * 2


class GeminiVADMode(str, Enum):
    """Voice Activity Detection modes for Gemini Live.

    Gemini Live has built-in VAD that automatically detects speech.
    """

    AUTOMATIC = "automatic"  # Server handles VAD automatically
    MANUAL = "manual"  # Reserved; the provider rejects unimplemented manual mode.


class GeminiVADConfig(BaseModel):
    """Configuration for Gemini's Voice Activity Detection.

    Gemini Live handles VAD automatically with built-in interruption support.
    This config allows customization of behavior.

    Attributes:
        mode: VAD mode. Defaults to AUTOMATIC.
        enable_input_transcription: Whether to request input transcription.
        silence_duration_ms: Detected silence before the server ends user activity.
    """

    model_config = ConfigDict(extra="forbid")
    mode: GeminiVADMode = GeminiVADMode.AUTOMATIC
    enable_input_transcription: bool = True
    silence_duration_ms: int = Field(default=800, ge=0, strict=True)


class GeminiLiveProvider:
    """Gemini Live API provider with session-based communication.

    This provider manages a persistent session with Gemini's Live API,
    enabling real-time bidirectional communication for voice and text processing.

    Uses Vertex AI with Application Default Credentials by default, matching
    test_vertex_live.py. Set GOOGLE_CLOUD_PROJECT and optionally
    GOOGLE_APPLICATION_CREDENTIALS / GOOGLE_CLOUD_LOCATION. A leftover API key
    does not switch the endpoint. To use the Gemini Developer API explicitly,
    set GOOGLE_GENAI_USE_VERTEXAI=false or pass use_vertex_ai=False.

    Attributes:
        DEFAULT_MODEL: The default Gemini Live model.
        api_key: The Gemini API key (if using API key auth).
        use_vertex_ai: Whether using Vertex AI with Google Cloud credentials.
        model: The model identifier for the session.
        client: The google-genai client.
        session: The active live session, or None if disconnected.

    Example:
        ```python
        # Uses Vertex AI and Google Cloud credentials from the environment
        provider = GeminiLiveProvider()

        await provider.connect(system_prompt="You are helpful.", tools=[])

        # Send audio
        await provider.send_audio(audio_bytes)

        # Receive events for a tick duration
        events = await provider.receive_events_for_duration(0.2)
        for event in events:
            if isinstance(event, GeminiAudioDeltaEvent):
                play_audio(event.data)
            elif isinstance(event, GeminiTextDeltaEvent):
                print(event.text)

        await provider.disconnect()
        ```
    """

    DEFAULT_MODEL = DEFAULT_GEMINI_MODEL
    DEFAULT_VOICE = DEFAULT_GEMINI_VOICE
    DEFAULT_LOCATION = DEFAULT_GEMINI_LOCATION

    @staticmethod
    def _is_gemini_31(model: str) -> bool:
        """Return whether this is a Gemini 3.1 model."""
        return "gemini-3.1" in model.lower()

    @staticmethod
    def _supports_proactive_audio(model: str) -> bool:
        """Return whether the given Gemini model supports proactive audio."""
        return not GeminiLiveProvider._is_gemini_31(model)

    @staticmethod
    def _supports_input_audio_transcription(model: str) -> bool:
        """Return whether the given Gemini model supports input transcription."""
        return not GeminiLiveProvider._is_gemini_31(model)

    @staticmethod
    def _uses_eap_input_path(model: str) -> bool:
        """Return whether the model should use the Gemini 3.1 input path."""
        return GeminiLiveProvider._is_gemini_31(model)

    @staticmethod
    def _supports_thinking_config(model: str) -> bool:
        """Ordinary 3.8 Live does not accept configurable thinking levels."""
        model_id = model.rstrip("/").rsplit("/", 1)[-1].lower()
        return model_id != "gemini-3.8-live"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
        use_raw_json_schema: bool = True,
        max_resumptions: int = 0,
        resume_only_on_timeout: bool = True,
        use_vertex_ai: Optional[bool] = None,
        enable_context_compression: bool = False,
    ):
        """Initialize the Gemini Live provider.

        Vertex AI is the default even when GEMINI_API_KEY is present. Credentials
        come from GOOGLE_SERVICE_ACCOUNT_KEY (JSON content) or the normal Google
        Application Default Credentials lookup, including a file specified by
        GOOGLE_APPLICATION_CREDENTIALS.

        Args:
            api_key: Gemini Developer API key; used only when use_vertex_ai=False.
                Falls back to GEMINI_API_KEY or GOOGLE_API_KEY.
            model: Model identifier to use. Defaults to gemini-3.8-live.
            project_id: Google Cloud project ID for Vertex AI. Reads from
                GOOGLE_CLOUD_PROJECT env var if not provided.
            location: Google Cloud region for Vertex AI. Defaults to us-central1.
            use_raw_json_schema: If True (default), pass tool schemas directly
                using parametersJsonSchema (lets SDK handle $ref/$defs).
                If False, manually resolve $ref/$defs before passing.
            max_resumptions: Maximum number of session resumptions to attempt
                when the WebSocket connection is closed. Set to 0 to disable
                session resumption (the default, matching test_vertex_live.py).
            resume_only_on_timeout: If True (default), only attempt resumption
                when the connection closes due to the planned ~10 minute timeout
                (indicated by a GoAway message). If False, attempt resumption
                on any connection close.
            use_vertex_ai: Select the backend explicitly. If None, reads
                GOOGLE_GENAI_USE_VERTEXAI; defaults to True when it is unset.
            enable_context_compression: Opt into context compression for long
                sessions. Disabled by default, matching test_vertex_live.py.

        Raises:
            ValueError: If the selected backend's configuration is invalid.
        """
        self._use_raw_json_schema = use_raw_json_schema
        self._enable_context_compression = enable_context_compression
        if use_vertex_ai is None:
            backend = (
                os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "true").strip().lower()
            )
            if backend not in {"true", "false", "1", "0"}:
                raise ValueError("GOOGLE_GENAI_USE_VERTEXAI must be true or false.")
            use_vertex_ai = backend in {"true", "1"}
        self.use_vertex_ai = use_vertex_ai
        self.model = model or self.DEFAULT_MODEL
        self._service_account_info = None

        if self.use_vertex_ai:
            self.api_key = None
            self.project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
            self.location = (
                location
                or os.environ.get("GOOGLE_CLOUD_LOCATION")
                or self.DEFAULT_LOCATION
            )
            service_account_json = os.environ.get("GOOGLE_SERVICE_ACCOUNT_KEY")
            creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if service_account_json:
                try:
                    self._service_account_info = json.loads(service_account_json)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        "GOOGLE_SERVICE_ACCOUNT_KEY contains invalid JSON."
                    ) from e
                if not isinstance(self._service_account_info, dict):
                    raise ValueError(
                        "GOOGLE_SERVICE_ACCOUNT_KEY must be a JSON object."
                    )
                self.project_id = self.project_id or self._service_account_info.get(
                    "project_id"
                )
            elif creds_path:
                if not os.path.isfile(creds_path):
                    raise ValueError(
                        "GOOGLE_APPLICATION_CREDENTIALS must point to an existing "
                        "credentials JSON file."
                    )
                if not self.project_id:
                    try:
                        with open(creds_path) as f:
                            credential_info = json.load(f)
                        self.project_id = credential_info.get("project_id")
                    except (OSError, ValueError, AttributeError) as e:
                        raise ValueError(
                            "Could not read project ID from GOOGLE_APPLICATION_CREDENTIALS. "
                            "Set GOOGLE_CLOUD_PROJECT explicitly."
                        ) from e
            if not self.project_id:
                raise ValueError(
                    "Vertex AI requires a project ID. Set GOOGLE_CLOUD_PROJECT "
                    "and configure Application Default Credentials, for example "
                    "GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json. "
                    "To use a Gemini Developer API key instead, explicitly set "
                    "GOOGLE_GENAI_USE_VERTEXAI=false."
                )
            logger.info(
                "Using Vertex AI (project={}, location={})",
                self.project_id,
                self.location,
            )
        else:
            self.api_key = (
                api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            self.project_id = None
            self.location = None
            if not self.api_key:
                raise ValueError(
                    "Gemini Developer API requires GEMINI_API_KEY or GOOGLE_API_KEY."
                )
            logger.info("Using Gemini Developer API with API key (explicit opt-in)")

        self.reasoning_effort = reasoning_effort

        # Local adapter strategy, not an extra Live API setup field or a
        # server acknowledgement. Results are batched before the tick receives
        # subsequent model output.
        self.interaction_config: Dict[str, Any] = {
            "client_strategies": {
                "tool_result_delivery": "batched_before_tick_receive",
            }
        }

        self._client = None
        self._cleanup_failed = False
        self._session_close_failed = False
        self._session = None
        self._session_context_manager = None  # Keep reference to close properly
        self._turn_iterator = None
        self._current_item_id: Optional[str] = None
        self._item_counter = 0

        # Background receive loop state
        self._event_queue: Optional[asyncio.Queue] = None
        self._receive_task: Optional[asyncio.Task] = None
        self._stop_receive: bool = False
        self._preserved_events: List[BaseGeminiEvent] = []
        # Record cancellations at receive time, before the adapter's next
        # collection window, so a queued result cannot overtake them.
        self._cancelled_tool_call_ids: set[str] = set()

        # Session resumption state
        self._max_resumptions = max_resumptions
        self._resume_only_on_timeout = resume_only_on_timeout
        self._resumption_count = 0
        self._resumption_handle: Optional[str] = None
        self._connect_config: Optional[Dict[str, Any]] = None  # For reconnection

        # Keep an absent SDK session ID absent; never derive one from credentials.
        self.session_id: Optional[str] = None
        self._go_away_received: bool = False
        self._reconnect_at_turn_boundary: bool = False
        self._reconnect_deadline: Optional[float] = None
        self._pending_reconnection: bool = False

    @property
    def client(self):
        """Get the genai client, creating it lazily."""
        if self._client is None:
            try:
                from google import genai

                if self.use_vertex_ai:
                    # Vertex AI mode - uses ADC (Application Default Credentials)
                    client_kwargs = {}
                    if self._service_account_info is not None:
                        from google.oauth2 import service_account

                        client_kwargs["credentials"] = (
                            service_account.Credentials.from_service_account_info(
                                self._service_account_info,
                                scopes=[
                                    "https://www.googleapis.com/auth/cloud-platform"
                                ],
                            )
                        )
                    self._client = genai.Client(
                        vertexai=True,
                        project=self.project_id,
                        location=self.location,
                        **client_kwargs,
                    )
                    logger.debug(
                        f"Created Vertex AI client for project {self.project_id}"
                    )
                else:
                    # API key mode
                    self._client = genai.Client(
                        vertexai=False,
                        http_options={"api_version": "v1beta"},
                        api_key=self.api_key,
                    )
                    logger.debug("Created Gemini AI Studio client with API key")
            except ImportError:
                raise ImportError(
                    "google-genai package not installed. "
                    "Install with: pip install google-genai"
                )
        return self._client

    @property
    def is_connected(self) -> bool:
        """Check if the session is active.

        Returns:
            True if connected and session is active, False otherwise.
        """
        return self._session is not None and not self._cleanup_failed

    @property
    def has_unclosed_connection(self) -> bool:
        """Retain ownership until SDK session and client cleanup both succeed."""
        return bool(
            self._session_context_manager is not None
            or self._client is not None
            or (self._receive_task is not None and not self._receive_task.done())
        )

    @websocket_retry
    async def connect(
        self,
        system_prompt: str,
        tools: List[Tool],
        vad_config: Optional[GeminiVADConfig] = None,
        voice: Optional[str] = None,
        _resumption_handle: Optional[str] = None,
    ) -> None:
        """Connect to the Gemini Live API and configure the session.

        Args:
            system_prompt: The system instructions for the assistant.
            tools: List of tools available for the assistant to use.
            vad_config: Voice Activity Detection configuration.
            voice: Voice name for audio output. Defaults to DEFAULT_VOICE.
            _resumption_handle: Internal parameter for session resumption.
                Pass the handle from a previous session to resume it.

        Raises:
            RuntimeError: If connection fails.
        """
        if self.has_unclosed_connection:
            logger.warning("Already connected, disconnecting first")
            await self.disconnect()
        # A cancelled cleanup can still have closed every resource. Its
        # historical error must not make a fully fresh connection unusable.
        self._cleanup_failed = False

        if vad_config is None:
            vad_config = GeminiVADConfig()

        if vad_config.mode != GeminiVADMode.AUTOMATIC:
            raise ValueError(
                "Manual Gemini VAD is not implemented; use automatic VAD."
            )

        if self.reasoning_effort and not self._supports_thinking_config(self.model):
            raise ValueError(
                f"{self.model} does not support reasoning_effort/thinkingLevel; "
                "omit this option instead of silently ignoring it."
            )

        voice = voice or self.DEFAULT_VOICE

        # Store connection config for potential reconnection
        self._connect_config = {
            "system_prompt": system_prompt,
            "tools": tools,
            "vad_config": vad_config,
            "voice": voice,
        }

        # Reset resumption count on fresh connect (not a resumption)
        if _resumption_handle is None:
            self._resumption_count = 0
            self._resumption_handle = None
            # Discard stale preserved events from a prior failed reconnection;
            # on resumption connects the caller just populated them intentionally.
            self._preserved_events.clear()
            self._cancelled_tool_call_ids.clear()

        # Reset all GoAway-related state on any connect
        self._go_away_received = False
        self._reconnect_at_turn_boundary = False
        self._reconnect_deadline = None
        self._pending_reconnection = False

        try:
            from google.genai import types

            # Build tools configuration
            tool_declarations = self._format_tools_for_api(tools)

            # Build the live config
            config_kwargs: Dict[str, Any] = {
                "response_modalities": ["AUDIO"],
                "system_instruction": system_prompt,
                "realtime_input_config": types.RealtimeInputConfig(
                    automatic_activity_detection=types.AutomaticActivityDetection(
                        disabled=False,
                        silence_duration_ms=vad_config.silence_duration_ms,
                    ),
                ),
            }
            # `interrupted` is a server output, never a setup field. Playback
            # cancellation remains driven by GeminiInterruptionEvent below.

            config_kwargs["speech_config"] = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            )

            # Add tools if any
            if tool_declarations:
                config_kwargs["tools"] = [
                    types.Tool(function_declarations=tool_declarations)
                ]
                logger.info(
                    f"Gemini session configured with {len(tool_declarations)} tools: "
                    f"{[t.name for t in tool_declarations]}"
                )

            # Gemini 3.1 audio EAP does not support context window compression.
            if self._enable_context_compression and not self._uses_eap_input_path(
                self.model
            ):
                # Enable context window compression for long sessions.
                # Leave parameters unset so the API uses model-dependent defaults.
                config_kwargs["context_window_compression"] = (
                    types.ContextWindowCompressionConfig()
                )

            # Add session resumption config (enables receiving resumption handles)
            if self._max_resumptions > 0:
                config_kwargs["session_resumption"] = types.SessionResumptionConfig(
                    handle=_resumption_handle,  # None for fresh session, handle for resume
                )
                if _resumption_handle:
                    logger.info(
                        f"Attempting session resumption "
                        f"({self._resumption_count}/{self._max_resumptions})"
                    )

            # Gemini 3.1 audio EAP currently supports output transcription only.
            if vad_config.enable_input_transcription and (
                self._supports_input_audio_transcription(self.model)
            ):
                config_kwargs["input_audio_transcription"] = (
                    types.AudioTranscriptionConfig()
                )

            # Always enable output audio transcription to get text of what Gemini says
            config_kwargs["output_audio_transcription"] = (
                types.AudioTranscriptionConfig()
            )

            # Gemini 3.1 audio EAP does not yet support proactive audio.
            if DEFAULT_GEMINI_PROACTIVE_AUDIO and self._supports_proactive_audio(
                self.model
            ):
                config_kwargs["proactivity"] = types.ProactivityConfig(
                    proactive_audio=True,
                )

            if self.reasoning_effort and self._supports_thinking_config(self.model):
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=self.reasoning_effort.upper(),
                )
            config = types.LiveConnectConfig(**config_kwargs)
            # Local configuration evidence only. The SDK handshake does not
            # echo every requested value, so it is not a field confirmation.
            self.interaction_config.update({
                "requested": vad_config.model_dump(mode="json"),
                "effective": {
                    "mode": vad_config.mode.value,
                    "enable_input_transcription": "input_audio_transcription" in config_kwargs,
                    "silence_duration_ms": vad_config.silence_duration_ms,
                },
                "server_confirmed": None,
                "confirmation": "not_reported",
                "session_settings": session_settings_evidence(
                    provider="gemini", model=self.model,
                    sent={"model": self.model, "voice": voice, "modalities": ["audio"]},
                    confirmed=None,
                    input_sample_rate=GEMINI_INPUT_SAMPLE_RATE,
                    output_sample_rate=GEMINI_OUTPUT_SAMPLE_RATE,
                ),
            })

            # Connect to the API - IMPORTANT: keep reference to context manager
            # The context manager holds the lifecycle, session is just the inner object
            self._session_context_manager = self.client.aio.live.connect(
                model=self.model, config=config
            )
            self._session = await self._session_context_manager.__aenter__()
            self.session_id = getattr(self._session, "session_id", None)

            # NOTE: We don't start the receive loop here. It starts lazily
            # when the first audio is sent, to avoid the session closing
            # due to inactivity before the first tick.

            if _resumption_handle:
                logger.info(
                    f"GeminiLiveProvider resumed session on {self.model} "
                    f"(audio voice={voice})"
                )
            else:
                logger.info(
                    f"GeminiLiveProvider connected to {self.model} "
                    f"(audio voice={voice})"
                )

        except asyncio.CancelledError:
            await self.disconnect()
            raise
        except Exception as e:
            logger.error(
                "Failed to connect to Gemini Live API "
                "(model={}, use_vertex_ai={}, details={})",
                self.model,
                self.use_vertex_ai,
                self._serialize_exception_for_logging(e),
            )
            await self.disconnect()
            raise RuntimeError(f"Failed to connect to Gemini Live API: {e}") from e

    async def disconnect(self) -> None:
        """Close the session.

        Gracefully closes the session if one exists.
        Safe to call even if not connected.
        """
        self._cleanup_failed = True  # Stop further sends while closing.
        errors: list[BaseException] = []
        # Leave room in the adapter's outer deadline for all three phases.
        phase_timeout = DEFAULT_AUDIO_NATIVE_DISCONNECT_TIMEOUT / 3
        try:
            await asyncio.wait_for(
                self._stop_receive_loop(owner_task=asyncio.current_task()),
                phase_timeout,
            )
        except (Exception, asyncio.CancelledError) as error:
            errors.append(error)
        if self._session_context_manager is not None and self._session_close_failed:
            # An exhausted async context manager can return successfully on a
            # second __aexit__ without retrying WebSocket close. Never treat
            # that no-op as new closure evidence or reconnect this instance.
            errors.append(AttemptIsolationError("Gemini previous session close failed"))
        elif self._session_context_manager is not None:
            try:
                await asyncio.wait_for(
                    self._session_context_manager.__aexit__(None, None, None),
                    phase_timeout,
                )
            except (Exception, asyncio.CancelledError) as error:
                self._session_close_failed = True
                errors.append(error)
            else:
                # SDK context exit awaits WebSocket close. A failed exit is
                # not evidence of closure, even if HTTP-client cleanup succeeds.
                self._session = None
                self._session_context_manager = None
                self._turn_iterator = None
        if self._client is not None:
            try:
                await asyncio.wait_for(self._close_client_resources(), phase_timeout)
            except (Exception, asyncio.CancelledError) as error:
                errors.append(error)
            else:
                self._client = None
        self._go_away_received = False
        self._reconnect_at_turn_boundary = False
        self._reconnect_deadline = None
        self._pending_reconnection = False
        self._cleanup_failed = bool(errors) or self.has_unclosed_connection
        for error in errors:
            if isinstance(error, asyncio.CancelledError):
                raise error
        if self._cleanup_failed:
            raise AttemptIsolationError(
                f"Gemini resource cleanup was not confirmed: {errors!r}"
            ) from (errors[0] if errors else None)

    async def _close_client_resources(self) -> None:
        """The SDK constructs both HTTP clients even when only Live is used."""
        try:
            await self._client.aio.aclose()
        finally:
            # google-genai 1.63.0 AsyncClient.aclose only closes async pools;
            # Client.close owns the separate, unused synchronous HTTP pool.
            self._client.close()

    async def _reconnect_with_resumption(self) -> bool:
        """Attempt to reconnect using session resumption.

        Returns:
            True if reconnection was successful, False otherwise.

        Raises:
            RuntimeError: If max resumptions exceeded or no handle available.
        """
        if self._resumption_handle is None:
            logger.error("Cannot resume: no resumption handle available")
            return False

        if self._resumption_count >= self._max_resumptions:
            logger.error(
                f"Cannot resume: max resumptions ({self._max_resumptions}) exceeded"
            )
            return False

        if self._connect_config is None:
            logger.error("Cannot resume: no connection config stored")
            return False

        self._resumption_count += 1
        logger.warning(
            f"Attempting session resumption "
            f"({self._resumption_count}/{self._max_resumptions}) "
            f"with handle: {self._resumption_handle[:20]}..."
        )

        # Never overlap the replacement session with an unconfirmed old close.
        # Resumption state and the explicitly preserved queue survive cleanup.
        await self.disconnect()

        # Reconnect with the stored handle
        # connect() resets all GoAway-related state internally
        try:
            await self.connect(
                **self._connect_config,
                _resumption_handle=self._resumption_handle,
            )
            logger.info("Session resumption successful")
            return True
        except Exception as e:
            logger.error(f"Session resumption failed: {e}")
            return False

    @property
    def needs_reconnection(self) -> bool:
        """Whether recovery is pending or a GoAway deadline has arrived.

        The adapter should check this at the start of each tick and call
        perform_pending_reconnection() before any session I/O.
        """
        if self._pending_reconnection:
            return True
        if self._reconnect_at_turn_boundary and self._reconnect_deadline is not None:
            # No more messages may arrive after GoAway. A tick boundary must
            # still enforce the deadline while receive() is waiting for I/O.
            return asyncio.get_running_loop().time() >= self._reconnect_deadline
        return False

    async def perform_pending_reconnection(self) -> bool:
        """Perform a pending GoAway reconnection.

        Called by the adapter at the start of a tick, BEFORE any session I/O
        (send_tool_response, send_audio). This ensures no concurrent operations
        race with the session teardown.

        Returns:
            True if reconnection succeeded, False otherwise.
        """
        if not self.needs_reconnection:
            return True

        self._pending_reconnection = False

        # Clean up the completed receive task (it exited cleanly after
        # setting _pending_reconnection)
        if self._receive_task is not None:
            if self._receive_task.done():
                try:
                    self._receive_task.result()
                except Exception as ex:
                    logger.debug(f"Receive task exited with {type(ex).__name__}: {ex}")
            else:
                self._receive_task.cancel()
                try:
                    await self._receive_task
                except (asyncio.CancelledError, Exception):
                    pass
            self._receive_task = None

        # Drain remaining events before discarding the queue so that
        # turn_complete / audio.done events queued between the last tick's
        # receive window and the reconnection are not silently lost.
        if self._event_queue is not None:
            while not self._event_queue.empty():
                try:
                    self._preserved_events.append(self._event_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if self._preserved_events:
                logger.debug(
                    f"Preserved {len(self._preserved_events)} events from "
                    "pre-reconnection queue"
                )
        self._event_queue = None

        try:
            success = await self._reconnect_with_resumption()
            if success:
                logger.info("Adapter-driven GoAway reconnection successful")
                return True
            logger.error("Adapter-driven GoAway reconnection failed")
            return False
        except Exception as e:
            logger.error(f"Adapter-driven GoAway reconnection failed: {e}")
            return False

    # Fields not supported by Gemini FunctionDeclaration when using `parameters`
    _UNSUPPORTED_SCHEMA_FIELDS = {
        "$defs",
        "$ref",
        "additionalProperties",
        "additional_properties",
    }

    def _resolve_refs(
        self, schema: Dict[str, Any], defs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Recursively resolve $ref references and remove unsupported fields.

        Used when use_raw_json_schema=False. Gemini's FunctionDeclaration
        `parameters` field doesn't support $ref, $defs, or additionalProperties,
        so we inline references and remove unsupported fields.

        Args:
            schema: The schema or sub-schema to process.
            defs: The $defs dictionary containing type definitions.

        Returns:
            Schema with all $ref references inlined and unsupported fields removed.
        """
        if not isinstance(schema, dict):
            return schema

        # If this is a $ref, resolve it
        if "$ref" in schema:
            ref_path = schema["$ref"]
            # Parse reference like "#/$defs/FlightInfo"
            if ref_path.startswith("#/$defs/"):
                def_name = ref_path.split("/")[-1]
                if def_name in defs:
                    # Return a copy of the referenced definition, resolved
                    return self._resolve_refs(defs[def_name].copy(), defs)
            # If we can't resolve, return schema without $ref
            return {
                k: v
                for k, v in schema.items()
                if k not in self._UNSUPPORTED_SCHEMA_FIELDS
            }

        # Process all values recursively, skipping unsupported fields
        result = {}
        for key, value in schema.items():
            if key in self._UNSUPPORTED_SCHEMA_FIELDS:
                continue
            elif isinstance(value, dict):
                result[key] = self._resolve_refs(value, defs)
            elif isinstance(value, list):
                result[key] = [
                    self._resolve_refs(item, defs) if isinstance(item, dict) else item
                    for item in value
                ]
            else:
                result[key] = value

        return result

    def _format_tools_for_api(self, tools: List[Tool]) -> List[Any]:
        """Format tools for the Gemini Live API.

        Converts internal Tool objects to the format expected by the API.

        If use_raw_json_schema is True (default), passes schemas directly via
        parametersJsonSchema (letting the SDK handle $ref/$defs).
        If False, manually resolves $ref/$defs before passing via parameters.

        Args:
            tools: List of Tool objects to format.

        Returns:
            List of FunctionDeclaration objects.
        """
        from google.genai import types

        formatted_tools = []
        for tool in tools:
            schema = tool.openai_schema
            parameters = schema["function"]["parameters"]

            if self._use_raw_json_schema:
                # Let the SDK handle the raw JSON schema (including $ref/$defs)
                formatted_tools.append(
                    types.FunctionDeclaration(
                        name=schema["function"]["name"],
                        description=schema["function"]["description"],
                        parametersJsonSchema=parameters,
                    )
                )
            else:
                # Manually resolve $ref references if $defs exists
                if "$defs" in parameters:
                    defs = parameters.get("$defs", {})
                    parameters = self._resolve_refs(parameters, defs)

                formatted_tools.append(
                    types.FunctionDeclaration(
                        name=schema["function"]["name"],
                        description=schema["function"]["description"],
                        parameters=parameters,
                    )
                )
        return formatted_tools

    def _generate_item_id(self) -> str:
        """Generate a unique item ID for tracking utterances."""
        self._item_counter += 1
        return f"gemini_item_{self._item_counter}"

    def _serialize_exception_for_logging(self, error: Exception) -> Dict[str, Any]:
        """Extract structured details from SDK and WebSocket exceptions."""
        payload: Dict[str, Any] = {
            "exception_type": type(error).__name__,
            "message": str(error),
            "args": [repr(arg) for arg in getattr(error, "args", ())],
        }

        for attr in ("code", "status", "message", "details"):
            value = getattr(error, attr, None)
            if value is not None:
                payload[attr] = self._serialize_response_for_logging(value)

        response = getattr(error, "response", None)
        if response is not None:
            payload["response_type"] = type(response).__name__
            for attr in ("status_code", "status", "reason_phrase", "reason"):
                value = getattr(response, attr, None)
                if value is not None:
                    payload[f"response_{attr}"] = value

        return payload

    async def _start_receive_loop(self) -> None:
        """Start the background receive loop.

        Creates an event queue and spawns a background task that continuously
        receives from the WebSocket and pushes events to the queue.
        """
        if self._receive_task is not None:
            logger.warning("Receive loop already running")
            return

        self._event_queue = asyncio.Queue()
        self._stop_receive = False
        self._current_item_id = self._generate_item_id()

        self._receive_task = asyncio.create_task(self._receive_loop_coro())
        logger.debug("Background receive loop started")

    async def _receive_loop_coro(self) -> None:
        """Background coroutine that continuously receives from the session.

        Runs until _stop_receive is set or an unrecoverable error occurs.
        Pushes all received events to _event_queue.
        """
        logger.debug("Receive loop coroutine starting")
        try:
            while not self._stop_receive and self._session is not None:
                try:
                    # Get a turn iterator
                    logger.debug("Getting turn iterator from session.receive()")
                    turn = self._session.receive()

                    # Consume all responses from this turn
                    response_count = 0
                    async for response in turn:
                        if self._stop_receive:
                            break

                        response_count += 1
                        # Parse and queue events
                        events = self._parse_response(response)
                        for event in events:
                            await self._event_queue.put(event)

                        # If GoAway was received and the deadline is approaching,
                        # force-break to reconnect before the server disconnects us.
                        if (
                            self._reconnect_at_turn_boundary
                            and self._reconnect_deadline is not None
                            and asyncio.get_running_loop().time()
                            >= self._reconnect_deadline
                        ):
                            logger.warning(
                                "GoAway deadline approaching, "
                                "force-breaking out of turn"
                            )
                            break

                    logger.debug(f"Turn completed with {response_count} responses")

                    # Completion and item rotation come only from the actual
                    # server_content.turn_complete/interrupted message in
                    # _parse_response, not from an iterator ending locally.
                    if response_count == 0 and not self._stop_receive:
                        raise RuntimeError("Gemini receive stream ended without a response")

                    # GoAway reconnection: signal the adapter and exit.
                    # The adapter will call perform_pending_reconnection() at
                    # the start of the next tick, before any session I/O. This
                    # avoids a race condition where closing the old session here
                    # would conflict with a concurrent send_audio() in the
                    # adapter's asyncio.gather.
                    if self._reconnect_at_turn_boundary and not self._stop_receive:
                        self._reconnect_at_turn_boundary = False
                        self._reconnect_deadline = None
                        self._pending_reconnection = True
                        logger.info(
                            "GoAway: signaling adapter to reconnect at next tick start"
                        )
                        break  # exit while loop cleanly

                except asyncio.CancelledError:
                    logger.debug("Receive loop cancelled")
                    break

                except Exception as e:
                    if self._stop_receive:
                        break

                    code = getattr(e, "code", None)
                    code_matches = code in (1000, 1001) or code in (
                        "1000",
                        "1001",
                    )
                    is_connection_closed = (
                        "ConnectionClosed" in type(e).__name__ or code_matches
                    )

                    logger.error(
                        "Error in receive loop "
                        "(model={}, session_id={}, current_item_id={}, details={})",
                        self.model,
                        self.session_id,
                        self._current_item_id,
                        self._serialize_exception_for_logging(e),
                    )

                    if is_connection_closed:
                        logger.warning(
                            "Gemini Live API: WebSocket connection closed unexpectedly"
                        )

                        can_resume = (
                            self._max_resumptions > 0
                            and self._resumption_handle is not None
                            and self._resumption_count < self._max_resumptions
                        )

                        # If GoAway was already received, defer reconnection to
                        # the adapter via _pending_reconnection instead of
                        # reconnecting directly here. Calling
                        # _reconnect_with_resumption() from the receive loop
                        # would race with concurrent send_audio() in the
                        # adapter's asyncio.gather.
                        if can_resume and self._go_away_received:
                            self._reconnect_at_turn_boundary = False
                            self._reconnect_deadline = None
                            self._pending_reconnection = True
                            logger.info(
                                "GoAway post-disconnect: signaling adapter "
                                "to reconnect at next tick start"
                            )
                            break

                        # For truly unexpected disconnects (no GoAway), only
                        # schedule resumption if resume_only_on_timeout
                        # is disabled.
                        if can_resume and self._resume_only_on_timeout:
                            logger.warning(
                                "Not attempting resumption for unexpected "
                                "disconnect (resume_only_on_timeout=True)"
                            )
                            can_resume = False

                        if can_resume:
                            # All reconnection runs at a tick boundary. Closing
                            # the socket here races with the concurrent audio
                            # or tool-result send performed by the adapter.
                            self._pending_reconnection = True
                            break

                        raise RuntimeError(
                            f"WebSocket connection closed and resumption failed: {e}"
                        ) from e

                    raise RuntimeError(
                        f"Error receiving from Gemini Live API: {e}"
                    ) from e

        except asyncio.CancelledError:
            logger.debug("Receive loop task cancelled")

        logger.debug("Background receive loop ended")

    async def _stop_receive_loop(self, owner_task=None) -> None:
        """Stop the background receive loop.

        Signals the loop to stop and cancels the task.
        """
        self._stop_receive = True

        try:
            if self._receive_task is not None:
                # Failed reconnection may call cleanup from the receive task itself.
                # It will exit through its error path; do not cancel/await itself.
                if self._receive_task not in (asyncio.current_task(), owner_task):
                    self._receive_task.cancel()
                    # Collect receiver cancellation/errors without swallowing a
                    # cancellation directed at the caller of disconnect().
                    await asyncio.gather(self._receive_task, return_exceptions=True)
        finally:
            if (
                self._receive_task is None
                or self._receive_task in (asyncio.current_task(), owner_task)
                or self._receive_task.done()
            ):
                self._receive_task = None
                self._event_queue = None
        logger.debug("Background receive loop stopped")

    def _raise_if_receive_failed(self) -> None:
        """Propagate background failures instead of returning empty ticks."""
        task = self._receive_task
        if task is None or not task.done() or self._stop_receive:
            return
        if self._pending_reconnection:
            return  # A normal receiver exit awaiting adapter-owned recovery.
        if task.cancelled():
            raise RuntimeError("Gemini background receiver was cancelled unexpectedly")
        error = task.exception()
        if error is not None:
            raise RuntimeError(f"Gemini background receive failed: {error}") from error
        raise RuntimeError("Gemini background receiver stopped unexpectedly")

    def is_tool_call_cancelled(self, call_id: str) -> bool:
        """Whether the server has already cancelled this nonempty wire ID."""
        return bool(call_id and call_id in self._cancelled_tool_call_ids)

    async def send_audio(self, audio_data: bytes) -> None:
        """Send audio data to the session.

        Audio should be in 16kHz PCM16 mono format.

        Args:
            audio_data: Raw audio bytes in 16kHz PCM16 format.

        Raises:
            RuntimeError: If not connected to the API.
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to API. Call connect() first.")

        # Start receive loop lazily on first audio send
        if self._receive_task is None:
            logger.debug("Starting receive loop on first audio send")
            await self._start_receive_loop()

        self._raise_if_receive_failed()

        from google.genai import types

        audio_blob = types.Blob(
            data=audio_data,
            mime_type=f"audio/pcm;rate={GEMINI_INPUT_SAMPLE_RATE}",
        )
        await self._session.send_realtime_input(audio=audio_blob)
        logger.debug(f"Sent {len(audio_data)} bytes of audio")

    async def send_tool_response(
        self,
        call_id: str,
        name: str,
        result: str,
        is_error: bool = False,
    ) -> None:
        """Send the result of a tool/function call back to the API.

        Args:
            call_id: The unique identifier of the function call.
            name: The name of the function that was called.
            result: The string result of the function execution.
            is_error: If True, send the result as an error using the "error"
                key instead of "output". This helps the model understand the
                tool call failed and adjust its behavior accordingly.

        Raises:
            RuntimeError: If not connected to the API.
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to API. Call connect() first.")

        from google.genai import types

        if is_error:
            response_payload = {"error": result}
        else:
            response_payload = {"output": result}

        function_response = types.FunctionResponse(
            id=call_id,
            name=name,
            response=response_payload,
        )

        await self._session.send_tool_response(function_responses=[function_response])
        logger.debug(f"Sent tool response for {name}({call_id}), is_error={is_error}")

    async def receive_events_for_duration(
        self, duration_seconds: float
    ) -> List[BaseGeminiEvent]:
        """Receive events for a specified duration.

        Pulls events from the background receive loop's queue for the
        specified duration. The background loop continuously receives from
        the WebSocket, so there are no gaps in reception.

        Args:
            duration_seconds: How long to collect events for.

        Returns:
            List of events received during the duration.

        Raises:
            RuntimeError: If not connected to the API.
        """
        if not self.is_connected:
            raise RuntimeError("Not connected to API. Call connect() first.")

        # If receive loop hasn't started yet (no audio sent), start it now
        if self._receive_task is None:
            logger.debug("Starting receive loop in receive_events_for_duration")
            await self._start_receive_loop()

        self._raise_if_receive_failed()

        if self._event_queue is None:
            raise RuntimeError("Background receive loop not running.")

        events: List[BaseGeminiEvent] = []

        # Prepend any events preserved from a pre-reconnection drain
        if self._preserved_events:
            events.extend(self._preserved_events)
            logger.debug(f"Prepended {len(self._preserved_events)} preserved events")
            self._preserved_events.clear()

        start_time = asyncio.get_running_loop().time()
        end_time = start_time + duration_seconds

        while True:
            self._raise_if_receive_failed()
            now = asyncio.get_running_loop().time()
            remaining = end_time - now
            if remaining <= 0:
                break

            try:
                # Use short timeout to check time frequently
                timeout = min(0.05, remaining)
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=timeout,
                )
                events.append(event)

            except asyncio.TimeoutError:
                # No event in queue within timeout, continue checking time
                continue

        self._raise_if_receive_failed()
        return events

    def _serialize_response_for_logging(self, obj: Any, depth: int = 0) -> Any:
        """Serialize a response object for logging, replacing audio data with size info.

        Args:
            obj: The object to serialize.
            depth: Current recursion depth (to prevent infinite recursion).

        Returns:
            A JSON-serializable representation of the object.
        """
        if depth > 10:
            return f"<max depth reached: {type(obj).__name__}>"

        # Handle None
        if obj is None:
            return None

        # Handle bytes - replace with size info
        if isinstance(obj, bytes):
            return f"<bytes: {len(obj)} bytes>"

        # Handle primitive types
        if isinstance(obj, (str, int, float, bool)):
            return obj

        # Handle lists
        if isinstance(obj, (list, tuple)):
            return [
                self._serialize_response_for_logging(item, depth + 1) for item in obj
            ]

        # Handle dicts
        if isinstance(obj, dict):
            return {
                k: self._serialize_response_for_logging(v, depth + 1)
                for k, v in obj.items()
            }

        # Handle objects with attributes
        result = {"_type": type(obj).__name__}
        for attr in dir(obj):
            if attr.startswith("_"):
                continue
            try:
                val = getattr(obj, attr)
                if callable(val):
                    continue
                # Skip some pydantic internals
                if attr in (
                    "model_computed_fields",
                    "model_config",
                    "model_fields",
                    "model_fields_set",
                    "model_extra",
                ):
                    continue
                result[attr] = self._serialize_response_for_logging(val, depth + 1)
            except Exception as e:
                result[attr] = f"<error: {e}>"

        return result

    def _parse_response(self, response: Any) -> List[BaseGeminiEvent]:
        """Parse a Gemini LiveServerMessage into typed events.

        Args:
            response: A LiveServerMessage from session.receive().

        Returns:
            List of typed event objects.
        """
        events: List[BaseGeminiEvent] = []

        server_content = getattr(response, "server_content", None)
        model_turn = getattr(server_content, "model_turn", None)
        parts = getattr(model_turn, "parts", None) or []
        audio_parts = [
            part.inline_data.data for part in parts
            if getattr(part, "inline_data", None)
            and getattr(part.inline_data, "data", None)
            and (getattr(part.inline_data, "mime_type", "") or "").startswith("audio/pcm")
        ]
        # SDK convenience .data may contain only the first inline part. Use
        # every PCM part exactly once, with a fallback for compatible clients.
        if not parts:
            audio_data = getattr(response, "data", None)
            if audio_data:
                audio_parts = [audio_data]
        for audio_data in audio_parts:
            events.append(
                GeminiAudioDeltaEvent(
                    type="audio.delta",
                    data=(
                        audio_data
                        if isinstance(audio_data, bytes)
                        else bytes(audio_data)
                    ),
                    item_id=self._current_item_id,
                )
            )

        cancellation = getattr(response, "tool_call_cancellation", None)
        if cancellation is not None:
            call_ids = list(getattr(cancellation, "ids", None) or [])
            self._cancelled_tool_call_ids.update(call_id for call_id in call_ids if call_id)
            events.append(GeminiToolCallCancellationEvent(
                call_ids=call_ids
            ))

        # Check for tool/function call - LiveServerToolCall contains function_calls array
        if hasattr(response, "tool_call") and response.tool_call:
            tool_call_container = response.tool_call
            # Get the function_calls array from LiveServerToolCall
            function_calls = getattr(tool_call_container, "function_calls", []) or []
            for func_call in function_calls:
                call_id = getattr(func_call, "id", "") or ""
                name = getattr(func_call, "name", "") or ""
                # args can be a dict or a protobuf Struct
                args = getattr(func_call, "args", {})
                if hasattr(args, "items"):
                    args_dict = dict(args)
                else:
                    # None is the SDK representation of a no-argument call.
                    # Other non-mappings must remain visible as agent errors.
                    args_dict = {} if args is None else args
                logger.info(f"Gemini function call received: {name}({args_dict})")
                events.append(
                    GeminiFunctionCallDoneEvent(
                        type="function_call.done",
                        call_id=call_id,
                        name=name,
                        arguments=args_dict,
                    )
                )

        # Check for go_away message (server is about to close connection)
        if hasattr(response, "go_away") and response.go_away:
            go_away = response.go_away
            time_left = None
            if hasattr(go_away, "time_left") and go_away.time_left:
                # Parse duration (e.g., "30s" or protobuf Duration)
                time_left_val = go_away.time_left
                if hasattr(time_left_val, "seconds"):
                    time_left = float(time_left_val.seconds)
                elif isinstance(time_left_val, str):
                    # Parse "30s" format
                    try:
                        time_left = float(time_left_val.rstrip("s"))
                    except ValueError:
                        pass
            logger.warning(f"GoAway received from server, time left: {time_left}s")
            self._go_away_received = True
            if self._max_resumptions > 0:
                self._reconnect_at_turn_boundary = True
                safety_margin = 5.0
                effective_time_left = time_left if time_left is not None else 30.0
                self._reconnect_deadline = asyncio.get_running_loop().time() + max(
                    effective_time_left - safety_margin, 1.0
                )
                logger.info(
                    f"Will reconnect at next turn boundary "
                    f"(deadline in {max(effective_time_left - safety_margin, 1.0):.1f}s)"
                )
            events.append(
                GeminiGoAwayEvent(
                    type="go_away",
                    time_left_seconds=time_left,
                )
            )

        # Check for session_resumption_update (handle for resuming session)
        if (
            hasattr(response, "session_resumption_update")
            and response.session_resumption_update
        ):
            update = response.session_resumption_update
            new_handle = getattr(update, "new_handle", None)
            resumable = getattr(update, "resumable", False)

            if new_handle and resumable:
                # Store the handle for potential reconnection
                self._resumption_handle = new_handle
                logger.debug(f"Session resumption handle updated: {new_handle[:20]}...")

            events.append(
                GeminiSessionResumptionEvent(
                    type="session_resumption",
                    new_handle=new_handle,
                    resumable=resumable,
                )
            )

        # Check for server_content (interruption, turn_complete, transcriptions, function calls)
        if hasattr(response, "server_content") and response.server_content:
            server_content = response.server_content
            # Check for output transcription (what Gemini said)
            if (
                hasattr(server_content, "output_transcription")
                and server_content.output_transcription
            ):
                transcription = server_content.output_transcription
                if hasattr(transcription, "text") and transcription.text:
                    events.append(
                        GeminiTextDeltaEvent(
                            type="text.delta",
                            text=transcription.text,
                            item_id=self._current_item_id,
                        )
                    )
            # Check for input transcription (what the user said) - inside server_content
            if (
                hasattr(server_content, "input_transcription")
                and server_content.input_transcription
            ):
                transcription = server_content.input_transcription
                if hasattr(transcription, "text") and transcription.text:
                    events.append(
                        GeminiInputTranscriptionEvent(
                            type="input_audio_transcription",
                            transcript=transcription.text,
                        )
                    )
            # Text in the terminal message still belongs to the old item.
            # Rotate only after retaining it, so new speech cannot inherit an
            # interrupted item's skip marker and disappear from playback.
            if getattr(server_content, "interrupted", False):
                events.append(GeminiInterruptionEvent(item_id=self._current_item_id))
                self._current_item_id = self._generate_item_id()
            elif getattr(server_content, "turn_complete", False):
                events.append(GeminiTurnCompleteEvent())
                events.append(GeminiAudioDoneEvent(item_id=self._current_item_id))
                self._current_item_id = self._generate_item_id()
        # If no events were extracted, return unknown event with debug info
        if not events:
            response_type = type(response).__name__
            logger.debug(f"Unknown Gemini response type: {response_type}")
            events.append(
                GeminiUnknownEvent(
                    type="unknown",
                    raw={"response_type": response_type},
                )
            )

        return events
