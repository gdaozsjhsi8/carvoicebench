"""DiscreteTimeAudioNativeAgent - Audio native agent with discrete-time tick semantics.

This agent uses a DiscreteTimeAdapter for tick-based interaction with audio native
APIs (e.g., OpenAI Realtime, Gemini Live). It integrates with the FullDuplexOrchestrator
and handles tool calls through the standard orchestrator flow.

The agent is provider-agnostic - it works with any adapter implementing DiscreteTimeAdapter.

Key features:
- Tick-based audio exchange: one tick = one call to get_next_chunk()
- Proper audio timing: agent audio capped per tick, excess buffered
- Proportional transcript: text distributed based on audio played
- Tool support: tool calls returned to orchestrator for execution
- Interruption handling: client-side truncation on user speech
- Multi-provider support: OpenAI Realtime, Qwen Audio Realtime, and Doubao
  Realtime Duplex (alongside the other registered adapters)

Usage:
    # OpenAI Realtime (default)
    agent = DiscreteTimeAudioNativeAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        tick_duration_ms=1000,
    )

    # Gemini Live
    agent = DiscreteTimeAudioNativeAgent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        tick_duration_ms=1000,
        provider="gemini",
    )

    state = agent.get_init_state()

    # In orchestrator loop:
    agent_chunk, state = agent.get_next_chunk(state, user_chunk)

See docs/architecture/discrete_time_audio_native_agent.md for design details.
"""

import base64
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Tuple, Union

from loguru import logger

if TYPE_CHECKING:
    from tau2.voice.audio_native.doubao.provider import DoubaoVADConfig
    from tau2.voice.audio_native.gemini.provider import GeminiVADConfig
    from tau2.voice.audio_native.gpt_live.provider import GPTLiveVADConfig
    from tau2.voice.audio_native.nova.provider import NovaVADConfig
    from tau2.voice.audio_native.openai.provider import OpenAIVADConfig
    from tau2.voice.audio_native.qwen.provider import QwenVADConfig
    from tau2.voice.audio_native.xai.provider import XAIVADConfig

from pydantic import ConfigDict, Field

from tau2.agent.base.streaming import StreamingState, _has_meaningful_content
from tau2.agent.base_agent import FullDuplexAgent, ValidAgentInputMessage
from tau2.config import (
    DEFAULT_AUDIO_NATIVE_MAX_INACTIVE_SECONDS,
    DEFAULT_AUDIO_NATIVE_PROVIDER,
    DEFAULT_SEND_AUDIO_INSTANT,
)
from tau2.data_model.audio import PCM_AUDIO_FORMAT, AudioFormat
from tau2.data_model.message import (
    AssistantMessage,
    EnvironmentMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.utils import get_now
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter, create_adapter
from tau2.voice.audio_native.tick_result import TickResult

# Provider type alias
AudioNativeProvider = Literal["openai", "gemini", "xai", "nova", "qwen", "doubao", "gpt-live"]

# VAD config union type (string annotations for lazy resolution)
VADConfig = Union[
    "OpenAIVADConfig",
    "GeminiVADConfig",
    "GPTLiveVADConfig",
    "XAIVADConfig",
    "NovaVADConfig",
    "QwenVADConfig",
    "DoubaoVADConfig",
]

AUDIO_NATIVE_VOICE_INSTRUCTION = """
You are the in-car voice assistant speaking with a driver or passenger.

# In-Car Voice Interaction

1. Respond in the user's language with short, natural, speakable sentences suitable for a driving context.

2. Follow the domain policy and use tools for vehicle controls, navigation, charging, weather, contacts, calendar, calling, and messaging as required.

3. Minimize driver distraction: do not use markdown, long lists, unnecessary greetings, repeated confirmations, or verbose explanations.

4. Ask only the shortest necessary clarification when required by ambiguity or safety policy. Never invent vehicle state, user preferences, locations, contacts, or tool results.
""".strip()

# System prompt without XML tags (for xAI and other providers that prefer plain text)
AUDIO_NATIVE_SYSTEM_PROMPT_PLAIN = """
{agent_instruction}

{domain_policy}
""".strip()

# System prompt with XML tags (for providers that work better with structured prompts)
AUDIO_NATIVE_SYSTEM_PROMPT_XML = """
<instructions>
{agent_instruction}
</instructions>
<policy>
{domain_policy}
</policy>
""".strip()


class DiscreteTimeAgentState(StreamingState[ValidAgentInputMessage, AssistantMessage]):
    """State for DiscreteTimeAudioNativeAgent.

    Tracks conversation history, tick information, and utterance transcripts.
    """

    # System messages (domain policy, etc.)
    system_messages: List[SystemMessage] = Field(default_factory=list)

    # Conversation history
    messages: List[Message] = Field(default_factory=list)

    # Tick tracking
    tick_count: int = 0
    total_user_audio_bytes: int = 0
    total_agent_audio_bytes: int = 0

    # Current tick result (for debugging/analysis)
    last_tick_result: Optional[TickResult] = None

    # Pending tool calls (detected but not yet returned)
    pending_tool_calls: List[ToolCall] = Field(default_factory=list)

    # Provider stall detection
    consecutive_inactive_ticks: int = 0

    model_config = ConfigDict(arbitrary_types_allowed=True)


class DiscreteTimeAudioNativeAgent(FullDuplexAgent[DiscreteTimeAgentState]):
    """Audio native agent with discrete-time tick semantics.

    Uses DiscreteTimeAdapter for tick-based API interaction. Supports multiple
    providers, including OpenAI Realtime, Qwen Audio Realtime, and Doubao
    Realtime Duplex.

    Integrates with FullDuplexOrchestrator for tool handling and coordination.

    Each call to get_next_chunk() represents one tick of the simulation:
    1. Tool results (if any) are queued on the adapter
    2. User audio is extracted from participant_chunk
    3. Audio is sent to API via adapter.run_tick()
    4. Agent audio (capped) and text are returned in AssistantMessage
    5. Tool calls are detected and returned for orchestrator handling
    """

    STOP_TOKEN = "###STOP###"
    STOP_FUNCTION_NAME = "transfer_to_human_agents"

    def __init__(
        self,
        tools: List[Tool],
        domain_policy: str,
        tick_duration_ms: int = 1000,
        adapter: Optional[DiscreteTimeAdapter] = None,
        vad_config: Optional[VADConfig] = None,
        send_audio_instant: bool = DEFAULT_SEND_AUDIO_INSTANT,
        audio_format: Optional[AudioFormat] = None,
        provider: AudioNativeProvider = DEFAULT_AUDIO_NATIVE_PROVIDER,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        backend_model: Optional[str] = None,
        max_inactive_seconds: float = DEFAULT_AUDIO_NATIVE_MAX_INACTIVE_SECONDS,
        use_xml_prompt: bool = False,
        audio_taps_dir: Optional[Path] = None,
    ):
        """Initialize the discrete-time audio native agent.

        Args:
            tools: List of tools the agent can use.
            domain_policy: Domain policy (system prompt content).
            tick_duration_ms: Duration of each tick in milliseconds.
            adapter: Optional adapter instance. Created if not provided.
            vad_config: VAD configuration. Type depends on provider:
                - OpenAI: server VAD by default; explicit VAD options take priority
                - Gemini: GeminiVADConfig (defaults to automatic VAD)
                - Doubao: DoubaoVADConfig (server-side turn detection only)
                Evaluation never uses simulator utterance boundaries to
                commit input audio; manual/explicit-commit modes are rejected.
            send_audio_instant: If True, send audio instantly (discrete-time mode).
            audio_format: Audio format for external communication. Defaults to
                PCM_S16LE mono at 16kHz. Provider-specific PCM rates are handled
                inside the adapters.
            provider: Audio native provider to use. Options:
                - "openai": OpenAI Realtime API (DEFAULT_AUDIO_NATIVE_PROVIDER)
                - "gemini": Google Gemini Live API
                - "qwen": Alibaba Qwen Audio Realtime API
                - "doubao": ByteDance Doubao Realtime Duplex API
            model: Model to use. Defaults to None. If not provided, the default
                model for the provider will be used.
            max_inactive_seconds: Maximum seconds without provider activity before
                raising a stall error. Set to 0 to disable stall detection.
                Default is 30 seconds.
            use_xml_prompt: Whether to use XML tags in system prompt. Defaults to False (plain text).
                - True: Use XML tags
                - False: Use plain text (no XML tags)
            audio_taps_dir: Directory to save audio taps. Only used when audio_taps_dir is not None.
        """
        self.tools = tools
        self.domain_policy = domain_policy
        self.tick_duration_ms = tick_duration_ms
        self.send_audio_instant = send_audio_instant
        self.provider = provider
        self.use_xml_prompt = use_xml_prompt
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.backend_model = backend_model
        if provider == "gpt-live" and (not backend_model or not backend_model.strip()):
            raise ValueError("gpt-live requires an explicit backend_model")
        if provider != "gpt-live" and backend_model is not None:
            raise ValueError("backend_model is only supported by gpt-live")
        self.max_inactive_seconds = max_inactive_seconds

        # Canonical full-duplex interaction format.
        self.audio_format = audio_format or PCM_AUDIO_FORMAT
        if (
            not self.audio_format.is_pcm16
            or self.audio_format.sample_rate != PCM_AUDIO_FORMAT.sample_rate
            or self.audio_format.channels != 1
        ):
            raise ValueError(
                "Audio-native full-duplex interaction requires mono PCM_S16LE "
                f"at {PCM_AUDIO_FORMAT.sample_rate}Hz, got {self.audio_format}"
            )
        # Calculate bytes_per_tick from audio format
        self.bytes_per_tick = int(
            self.audio_format.bytes_per_second * tick_duration_ms / 1000
        )

        # VAD config - defaults depend on provider (lazy imports to avoid
        # pulling in websockets/aiohttp when voice extras aren't installed)
        if vad_config is not None:
            self.vad_config = vad_config
        elif provider == "openai":
            from tau2.voice.audio_native.openai.provider import OpenAIVADConfig

            self.vad_config = OpenAIVADConfig.for_model(model)
        elif provider == "gpt-live":
            from tau2.voice.audio_native.gpt_live.provider import GPTLiveVADConfig

            self.vad_config = GPTLiveVADConfig()
        elif provider == "gemini":
            from tau2.voice.audio_native.gemini.provider import GeminiVADConfig

            self.vad_config = GeminiVADConfig()
        elif provider == "xai":
            from tau2.voice.audio_native.xai.provider import XAIVADConfig

            self.vad_config = XAIVADConfig()
        elif provider == "qwen":
            from tau2.voice.audio_native.qwen.provider import QwenVADConfig

            self.vad_config = QwenVADConfig()
        elif provider == "doubao":
            from tau2.voice.audio_native.doubao.provider import DoubaoVADConfig

            self.vad_config = DoubaoVADConfig()
        else:  # nova
            from tau2.voice.audio_native.nova.provider import NovaVADConfig

            self.vad_config = NovaVADConfig()

        from tau2.voice.audio_native.interaction_config import (
            validate_audio_only_evaluation,
        )

        validate_audio_only_evaluation(provider, self.vad_config)

        # Adapter - created lazily if not provided
        self._adapter = adapter
        self._owns_adapter = adapter is None
        self.last_shutdown_status: dict[str, Any] = {"status": "not_stopped"}

        # Build system prompt
        self.system_prompt = self._build_system_prompt()

        self.done = False

        # Audio taps for recording audio at pipeline stages
        self._agent_input_tap: Optional["AudioTap"] = None
        self._agent_output_tap: Optional["AudioTap"] = None
        if audio_taps_dir is not None:
            from tau2.voice.utils.audio_tap import AudioTap

            audio_taps_dir.mkdir(parents=True, exist_ok=True)
            self._agent_input_tap = AudioTap(
                name="agent_user-input",
                output_dir=audio_taps_dir,
                sample_rate=self.audio_format.sample_rate,
                encoding=self.audio_format.encoding,
            )
            self._agent_output_tap = AudioTap(
                name="agent_output",
                output_dir=audio_taps_dir,
                sample_rate=self.audio_format.sample_rate,
                encoding=self.audio_format.encoding,
            )
            logger.info(f"Agent audio taps enabled, output dir: {audio_taps_dir}")

    def _build_system_prompt(self) -> str:
        """Build the system prompt from domain policy with voice instructions.

        Uses plain text format by default for all providers.
        Can be overridden via use_xml_prompt parameter.
        """
        # Use plain text by default (use_xml_prompt=False), or XML if explicitly set to True
        template = (
            AUDIO_NATIVE_SYSTEM_PROMPT_XML
            if self.use_xml_prompt
            else AUDIO_NATIVE_SYSTEM_PROMPT_PLAIN
        )

        agent_instruction = AUDIO_NATIVE_VOICE_INSTRUCTION

        return template.format(
            agent_instruction=agent_instruction,
            domain_policy=self.domain_policy,
        )

    @property
    def adapter(self) -> DiscreteTimeAdapter:
        """Get the adapter, creating it if needed based on provider."""
        if self._adapter is None:
            self._adapter, self.model = create_adapter(
                provider=self.provider,
                tick_duration_ms=self.tick_duration_ms,
                send_audio_instant=self.send_audio_instant,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                backend_model=self.backend_model,
                audio_format=self.audio_format,
            )
        return self._adapter

    def get_init_state(
        self,
        message_history: Optional[List[Message]] = None,
    ) -> DiscreteTimeAgentState:
        """Initialize agent state and connect to API.

        Args:
            message_history: Optional initial message history.

        Returns:
            Initialized agent state.
        """
        if message_history is None:
            message_history = []

        # Connect adapter if not connected
        if not self.adapter.is_connected:
            self.adapter.connect(
                system_prompt=self.system_prompt,
                tools=self.tools,
                vad_config=self.vad_config,
            )

        return DiscreteTimeAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history),
        )

    def get_next_chunk(
        self,
        state: DiscreteTimeAgentState,
        participant_chunk: Optional[UserMessage] = None,
        tool_results: Optional[EnvironmentMessage] = None,
    ) -> Tuple[AssistantMessage, DiscreteTimeAgentState]:
        """Process one tick of the simulation.

        Each tick, the agent receives two independent channels:
        - participant_chunk: user audio/speech from the user simulator
        - tool_results: results from previously executed tool calls (if any)

        Tool results are queued on the adapter before running the tick, so
        the provider sees them alongside the new user audio in a single pass.

        Args:
            state: Current agent state.
            participant_chunk: User message with audio from the user simulator.
            tool_results: Tool results from the environment (ToolMessage or
                MultiToolMessage). None if no tool results are pending.

        Returns:
            Tuple of (AssistantMessage, updated state).
            The AssistantMessage may contain tool_calls if the agent
            requested tool execution.
        """
        # Queue tool results on the adapter so the provider sees them
        # at the start of run_tick, alongside the new user audio.
        if tool_results is not None:
            if isinstance(tool_results, ToolMessage):
                self._handle_tool_result(tool_results)
            elif isinstance(tool_results, MultiToolMessage):
                for i, tool_msg in enumerate(tool_results.tool_messages):
                    is_last = i == len(tool_results.tool_messages) - 1
                    self._handle_tool_result(tool_msg, request_response=is_last)

        state.tick_count += 1

        # Extract user audio from participant chunk
        user_audio = self._extract_user_audio(participant_chunk)
        # Only PCM crosses the user/provider boundary. Even a generic final
        # chunk flag reveals a simulator-known turn boundary; do not use it
        # to choose commit, cancellation or response creation.
        state.total_user_audio_bytes += len(user_audio)

        if self._agent_input_tap:
            self._agent_input_tap.record(user_audio)

        # Run tick through adapter
        try:
            tick_result = self.adapter.run_tick(
                user_audio=user_audio,
                tick_number=state.tick_count,
            )
        except RuntimeError as e:
            logger.error(f"Tick failed: {e}")
            # Re-raise to trigger proper error handling (retry, error.json, etc.)
            raise

        # Keep scripted turn-taking labels as offline annotations only. They
        # are deliberately attached after run_tick(), so no provider send,
        # commit, cancellation or response decision can observe them.
        self._annotate_simulator_event(tick_result, participant_chunk)

        state.last_tick_result = tick_result

        # Check for provider inactivity (warning only, does not raise)
        if tick_result.has_provider_activity:
            state.consecutive_inactive_ticks = 0
        else:
            state.consecutive_inactive_ticks += 1
            if self.max_inactive_seconds > 0:
                inactive_ms = state.consecutive_inactive_ticks * self.tick_duration_ms
                if inactive_ms >= self.max_inactive_seconds * 1000:
                    # Calculate conversation context for debugging
                    elapsed_ms = state.tick_count * self.tick_duration_ms
                    elapsed_sec = elapsed_ms / 1000
                    stall_start_tick = (
                        state.tick_count - state.consecutive_inactive_ticks
                    )
                    stall_start_sec = (stall_start_tick * self.tick_duration_ms) / 1000
                    inactive_sec = inactive_ms / 1000
                    logger.warning(
                        f"Provider inactivity detected: no activity for {inactive_sec:.1f}s "
                        f"({state.consecutive_inactive_ticks} consecutive ticks). "
                        f"Inactivity started at tick {stall_start_tick} ({stall_start_sec:.1f}s), "
                        f"current tick {state.tick_count} ({elapsed_sec:.1f}s). "
                        f"Audio so far: agent={state.total_agent_audio_bytes} bytes, "
                        f"user={state.total_user_audio_bytes} bytes"
                    )
                    # Reset counter to avoid spamming warnings every tick
                    state.consecutive_inactive_ticks = 0

        # Update audio tracking
        agent_audio = tick_result.get_played_agent_audio()
        state.total_agent_audio_bytes += len(agent_audio)

        if self._agent_output_tap:
            self._agent_output_tap.record(agent_audio)

        # Extract tool calls from events
        tool_calls = self._extract_tool_calls(tick_result)

        # Create response message
        response = self._create_response(tick_result, tool_calls)

        # Update speech timing
        if response.contains_speech:
            state.time_since_last_talk = 0
        else:
            state.time_since_last_talk += 1

        # Update input speech tracking
        if self.speech_detection(participant_chunk):
            state.time_since_last_other_talk = 0
        else:
            state.time_since_last_other_talk += 1

        # Record tick in history. Both channels recorded separately:
        # other_chunk for participant speech, env_chunk for tool results.
        state.record_tick(
            tick_id=state.tick_count,
            timestamp=get_now(),
            self_chunk=response if _has_meaningful_content(response) else None,
            other_chunk=(
                participant_chunk if self.speech_detection(participant_chunk) else None
            ),
            env_chunk=tool_results,
        )

        # Append to message history
        if response.is_tool_call() or _has_meaningful_content(response):
            state.messages.append(response)

        return response, state

    def _get_silence(self) -> bytes:
        """Get one tick of silence in the configured audio format."""
        silence_byte = b"\x00\x00"
        return silence_byte * (self.bytes_per_tick // len(silence_byte))

    def _extract_user_audio(self, chunk: ValidAgentInputMessage) -> bytes:
        """Extract audio bytes from user message.

        Args:
            chunk: Incoming message (UserMessage, ToolMessage, etc.).

        Returns:
            Audio bytes in the configured audio format.
            Returns silence if no audio present.
        """
        if not isinstance(chunk, UserMessage):
            # Tool messages don't have audio - return silence
            return self._get_silence()

        if not chunk.is_audio or not chunk.audio_content:
            return self._get_silence()

        # Decode audio content
        audio_bytes = chunk.get_audio_bytes()
        if audio_bytes is None:
            return self._get_silence()

        # Verify format matches configured audio format
        # The user simulator should already output the correct format
        if chunk.audio_format == self.audio_format:
            return audio_bytes

        raise ValueError(
            f"Expected user audio format {self.audio_format}, got {chunk.audio_format}"
        )

    @staticmethod
    def _annotate_simulator_event(
        tick_result: TickResult,
        participant_chunk: Optional[ValidAgentInputMessage],
    ) -> None:
        """Copy simulator labels into the audit record only.

        This function is called after the adapter has sent/received provider
        traffic.  It is intentionally not reachable from provider control
        paths and therefore cannot create an oracle-assisted interaction.
        """
        raw_data = getattr(participant_chunk, "raw_data", None)
        scripted_event = (
            raw_data.get("scripted_interruption")
            if isinstance(raw_data, dict)
            else None
        )
        if isinstance(scripted_event, dict):
            tick_result.simulator_event_kind = scripted_event.get("event_kind")
            tick_result.simulator_event_source = "scripted"
            return
        turn_action = getattr(participant_chunk, "turn_taking_action", None)
        action_name = getattr(turn_action, "action", None)
        if action_name in {"backchannel", "scripted_backchannel", "intent_change"}:
            tick_result.simulator_event_kind = action_name
            tick_result.simulator_event_source = "user_simulator"

    def _handle_tool_result(
        self,
        tool_msg: ToolMessage,
        request_response: bool = True,
    ) -> None:
        """Send tool result to the API.

        Args:
            tool_msg: Tool result message from orchestrator.
            request_response: If True, request continuation after tool result.
        """
        self.adapter.send_tool_result(
            call_id=tool_msg.id,
            result=tool_msg.content or "",
            request_response=request_response,
            is_error=tool_msg.error,
        )

    def _extract_tool_calls(self, tick_result: TickResult) -> List[ToolCall]:
        """Extract tool calls from tick result.

        Tool calls are now populated by the adapter in a provider-agnostic way,
        so we simply return them from the TickResult.

        Args:
            tick_result: Result from adapter.run_tick().

        Returns:
            List of ToolCall objects (may be empty).
        """
        return tick_result.tool_calls

    def _create_response(
        self,
        tick_result: TickResult,
        tool_calls: List[ToolCall],
    ) -> AssistantMessage:
        """Create AssistantMessage from tick result.

        Args:
            tick_result: Result from adapter.run_tick().
            tool_calls: Extracted tool calls (may be empty).

        Returns:
            AssistantMessage with text content and audio for playback.
            Audio is always exactly bytes_per_tick (padded by TickResult).
        """
        # get_played_agent_audio() returns exactly bytes_per_tick, already padded
        agent_audio = tick_result.get_played_agent_audio()
        transcript = tick_result.proportional_transcript or ""

        # Use the configured audio format
        audio_format = self.audio_format

        # Check if there was actual speech (not just silence padding)
        speech_override = getattr(tick_result, "contains_speech_override", None)
        has_speech = (speech_override if isinstance(speech_override, bool)
                      else len(tick_result.agent_audio_data) > 0)

        audio_content = base64.b64encode(agent_audio).decode("utf-8")
        content = transcript if transcript else None
        raw_data = tick_result.model_dump(serialize_as_any=True)
        # Full provider events remain excluded (they may contain large audio
        # payloads). Persist just the input ASR/boundary evidence used by the
        # offline user_transcript view; do not expose it in spoken content.
        raw_data["input_transcript_observations"] = (
            tick_result.get_input_transcript_observations()
        )

        message = AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls if tool_calls else None,
            is_audio=True,
            audio_content=audio_content,  # Always included for time alignment
            audio_format=audio_format,
            timestamp=get_now(),
            contains_speech=has_speech,
            raw_data=raw_data,
            # A continuous Live PCM stream is not one conversational utterance.
            # Keep its local stream key in raw_data, without merging every
            # spoken answer in the session into a single evaluator utterance.
            utterance_ids=(
                None if getattr(tick_result, "continuous_voice_stream", False) is True
                else tick_result.item_ids if tick_result.item_ids else None
            ),
        )
        # Check if this is a stop message (done or transfer tool call)
        message = self._check_if_stop_toolcall(message)
        return message

    def _create_empty_response(self) -> AssistantMessage:
        """Create empty response for error cases."""
        # PCM silence preserves one full-duplex tick after an error.
        silence_byte = b"\x00\x00"
        silence = silence_byte * (self.bytes_per_tick // len(silence_byte))
        message = AssistantMessage(
            role="assistant",
            content=None,
            is_audio=True,
            audio_content=base64.b64encode(silence).decode("utf-8"),
            audio_format=self.audio_format,
            timestamp=get_now(),
            chunk_id=0,
            is_final_chunk=True,
            contains_speech=False,
        )
        # check if the message should be considered a stop message.
        message = self._check_if_stop_toolcall(message)
        return message

    def create_initial_message(self) -> AssistantMessage:
        """Create an initial silent PCM tick so the vehicle user speaks first."""
        silence = self._get_silence()
        return AssistantMessage(
            role="assistant",
            content=None,
            is_audio=True,
            audio_content=base64.b64encode(silence).decode("utf-8"),
            audio_format=self.audio_format,
            timestamp=get_now(),
            chunk_id=0,
            is_final_chunk=True,
            contains_speech=False,
            cost=0.0,
        )

    def speech_detection(self, chunk: Optional[ValidAgentInputMessage]) -> bool:
        """Check if incoming chunk contains speech.

        Args:
            chunk: Incoming message.

        Returns:
            True if chunk contains speech, False otherwise.
        """
        if not isinstance(chunk, UserMessage):
            return False
        return chunk.contains_speech or False

    def set_seed(self, seed: int) -> None:
        """Set random seed (for reproducibility).

        Note: Audio native APIs may not fully support seeded generation.
        """
        pass  # Audio native APIs don't support seeding

    def stop(
        self,
        participant_chunk: Optional[Message] = None,
        state: Optional[DiscreteTimeAgentState] = None,
        tool_results: Optional[EnvironmentMessage] = None,
    ) -> None:
        """Stop the agent and clean up resources.

        Called by the orchestrator at the end of the simulation.
        Disconnects from the audio native API (OpenAI Realtime or Gemini Live).

        Args:
            participant_chunk: The last chunk from the user (unused).
            state: The final agent state (unused).
            tool_results: Any pending tool results not yet delivered.
        """
        # Give the provider one bounded silent tick to flush tool output and
        # observe terminal/control events before the socket is disconnected.
        # The simulator never exposes labels to this path; only queued tool
        # messages and adapter-owned state are considered.
        shutdown_work_complete = False
        try:
            if tool_results is not None:
                if isinstance(tool_results, ToolMessage):
                    self._handle_tool_result(tool_results)
                elif isinstance(tool_results, MultiToolMessage):
                    for i, tool_msg in enumerate(tool_results.tool_messages):
                        self._handle_tool_result(
                            tool_msg,
                            request_response=i == len(tool_results.tool_messages) - 1,
                        )
            try:
                self.last_shutdown_status = self.adapter.drain_for_shutdown()
            except Exception as error:
                self.last_shutdown_status = {
                    "status": "provider_error",
                    "errors": [str(error)],
                }
                raise
            if self.last_shutdown_status.get("status") == "provider_error":
                raise RuntimeError(
                    f"Provider failed during shutdown: {self.last_shutdown_status.get('errors')}"
                )
            self.audio_tap_errors = []
            for name, tap in (
                ("agent_input", self._agent_input_tap),
                ("agent_output", self._agent_output_tap),
            ):
                if tap is None:
                    continue
                try:
                    tap.save()
                except Exception as error:
                    # Diagnostic artifacts must not select a new conversation.
                    self.audio_tap_errors.append(
                        {
                            "tap": name,
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                    logger.warning("Failed to save {} audio tap: {}", name, error)
            shutdown_work_complete = True
        finally:
            # Tool-result handling, drain and audio saving can all raise.
            try:
                self.cleanup()
            except Exception as error:
                if shutdown_work_complete:
                    from tau2.utils.attempts import PostInteractionCleanupError

                    raise PostInteractionCleanupError(str(error)) from error
                raise

    def abort_attempt(self) -> None:
        """Disconnect a failed attempt without flushing or continuing it."""
        self.cleanup()

    def cleanup(self) -> None:
        """Clean up resources (disconnect from API).

        Note: Prefer using stop() which is called automatically by the orchestrator.
        This method is kept for backwards compatibility and explicit cleanup.
        """
        if self._owns_adapter and self._adapter is not None:
            from tau2.utils.attempts import AttemptIsolationError

            try:
                self._adapter.disconnect()
            except Exception as error:
                raise AttemptIsolationError(
                    f"Provider disconnect failed: {error}"
                ) from error
            finally:
                finalization = getattr(self._adapter, "finalization_evidence", None)
                if isinstance(finalization, dict) and finalization:
                    if not isinstance(self.last_shutdown_status, dict):
                        self.last_shutdown_status = {}
                    self.last_shutdown_status["provider_finalization"] = finalization
            adapter = self._adapter
            loop = getattr(adapter, "_bg_loop", None)
            loop_handle = getattr(loop, "loop", None)
            thread = getattr(loop, "_thread", None)
            provider = getattr(adapter, "_provider", None)
            if (
                adapter.is_connected is True
                or getattr(loop, "is_running", False) is True
                or (thread is not None and thread.is_alive() is True)
                or (loop_handle is not None and loop_handle.is_closed() is False)
                or (
                    getattr(adapter, "_owns_provider", False) is True
                    and (
                        getattr(provider, "is_connected", False) is True
                        or getattr(provider, "has_unclosed_connection", False) is True
                    )
                )
            ):
                raise AttemptIsolationError(
                    "Provider resources remain live after disconnect"
                )

    def _check_if_stop_toolcall(self, message: AssistantMessage) -> AssistantMessage:
        """Check if the message is a stop message.
        If the message contains a tool call with the name STOP_FUNCTION_NAME,
        then the message is a stop message.
        """
        is_stop = False
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.name == self.STOP_FUNCTION_NAME:
                    is_stop = True
                    break
        if is_stop:
            if message.content is None:
                message.content = self.STOP_TOKEN
            else:
                message.content += " " + self.STOP_TOKEN
        return message

    @classmethod
    def is_stop(cls, message: AssistantMessage) -> bool:
        """Check if the message is a stop message."""
        if message.content is None:
            return False
        return cls.STOP_TOKEN in message.content


# =============================================================================
# AGENT FACTORY FUNCTION
# =============================================================================


def create_discrete_time_audio_native_agent(tools, domain_policy, **kwargs):
    """Factory function for DiscreteTimeAudioNativeAgent.

    Args:
        tools: Environment tools the agent can call.
        domain_policy: Policy text the agent must follow.
        **kwargs: Additional arguments. Supports:
            - audio_native_config: AudioNativeConfig with provider settings.
              If provided, the following fields are extracted from it:
              tick_duration_ms, send_audio_instant, provider, model, use_xml_prompt.
            - Individual overrides for any of the above fields.
    """
    audio_native_config = kwargs.get("audio_native_config")
    audio_taps_dir = kwargs.get("audio_taps_dir")
    domain_name = kwargs.get("domain_name")
    from tau2.voice.audio_native.interaction_config import build_vad_config

    if audio_native_config is not None:
        return DiscreteTimeAudioNativeAgent(
            tools=tools,
            domain_policy=domain_policy,
            tick_duration_ms=audio_native_config.tick_duration_ms,
            send_audio_instant=audio_native_config.send_audio_instant,
            provider=audio_native_config.provider,
            vad_config=build_vad_config(
                audio_native_config.provider,
                kwargs.get(
                    "vad_config", getattr(audio_native_config, "vad_config", None)
                ),
            ),
            model=audio_native_config.model,
            reasoning_effort=audio_native_config.reasoning_effort,
            backend_model=audio_native_config.backend_model,
            use_xml_prompt=audio_native_config.use_xml_prompt,
            audio_taps_dir=audio_taps_dir,
        )
    else:
        # Fallback: use individual kwargs or defaults
        provider = kwargs.get("provider", DEFAULT_AUDIO_NATIVE_PROVIDER)
        return DiscreteTimeAudioNativeAgent(
            tools=tools,
            domain_policy=domain_policy,
            tick_duration_ms=kwargs.get("tick_duration_ms", 1000),
            provider=provider,
            vad_config=build_vad_config(provider, kwargs.get("vad_config")),
            model=kwargs.get("model"),
            backend_model=kwargs.get("backend_model"),
            reasoning_effort=kwargs.get("reasoning_effort"),
            audio_taps_dir=audio_taps_dir,
        )
