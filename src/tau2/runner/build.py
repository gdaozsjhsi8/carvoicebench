"""
Layer 2: Build functions.

Turn config/names into live instances (environment, agent, user, orchestrator).
Uses the registry for name resolution. Callers who want full control can skip
this layer and construct instances directly.
"""

import uuid
from copy import deepcopy
from pathlib import Path
from typing import Optional

from loguru import logger

from tau2.agent.base_agent import FullDuplexAgent
from tau2.data_model.persona import PersonaConfig
from tau2.data_model.simulation import (
    AudioNativeConfig,
    VoiceRunConfig,
)
from tau2.data_model.tasks import Task
from tau2.data_model.voice import SpeechComplexity, SynthesisConfig, VoiceSettings
from tau2.environment.environment import Environment
from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
from tau2.registry import registry
from tau2.user.user_simulator_base import FullDuplexUser
from tau2.user_simulation_voice_presets import (
    derive_task_seed,
    get_or_load_task_voice_config,
)

# =============================================================================
# Low-level build functions (no RunConfig needed)
# =============================================================================


def build_environment(
    domain: str,
    *,
    solo_mode: bool = False,
    env_kwargs: Optional[dict] = None,
) -> Environment:
    """Build an environment from a domain name.

    Uses the registry to resolve the domain name to an environment constructor.

    Args:
        domain: Domain name: "car_zh".
        solo_mode: If True, environment is built in solo mode (agent gets
            access to both agent and user tools).
        env_kwargs: Additional keyword arguments passed to the environment
            constructor.

    Returns:
        A fully constructed Environment instance.
    """
    env_constructor = registry.get_env_constructor(domain)
    kwargs = dict(env_kwargs or {})
    if solo_mode:
        kwargs["solo_mode"] = True
    return env_constructor(**kwargs)


def _build_task_scoped_agent_schema_environment(
    domain: str,
    task: Task,
) -> Environment:
    """Build an isolated environment whose tools reflect one task's state.

    Full-duplex agents retain the tool list supplied at construction and send
    that list when configuring their realtime session.  Task-level capability
    removals (``removed_part``) live in ``initial_state.agent_data``, so the
    ordinary, uninitialized environment would expose tools or parameters that
    the live task later rejects.  Apply the task state to a disposable schema
    environment before constructing the agent, while leaving the live
    environment to be initialized exactly once by the orchestrator.

    Full-duplex mode rejects initialized message history during normal
    orchestration.  It is intentionally omitted here as well: tool
    availability is determined by initialization data/actions, and a task
    with history will retain the existing runtime validation error.
    """
    schema_environment = build_environment(domain)
    initial_state = task.initial_state
    if initial_state is None:
        return schema_environment
    schema_environment.set_state(
        initialization_data=initial_state.initialization_data,
        initialization_actions=initial_state.initialization_actions,
        message_history=[],
    )
    return schema_environment


def build_agent(
    agent_name: str,
    environment: Environment,
    *,
    llm: Optional[str] = None,
    llm_args: Optional[dict] = None,
    task: Optional[Task] = None,
    audio_native_config: Optional[AudioNativeConfig] = None,
    solo_mode: bool = False,
    audio_taps_dir: Optional[Path] = None,
) -> FullDuplexAgent:
    """Build an agent from a registered name and an environment.

    Uses the registry to resolve the agent name to a factory function,
    then calls it with the appropriate parameters.

    Args:
        agent_name: Registered full-duplex agent name.
        environment: The environment to extract tools and policy from.
        llm: Reserved for factory compatibility.
        llm_args: Reserved for factory compatibility.
        task: Current task.
        audio_native_config: Full-duplex audio config.
        solo_mode: If True, agent tools include both agent and user tools.

    Returns:
        A fully constructed agent instance.

    Raises:
        ValueError: If the agent name has no factory registered.
    """
    agent_factory = registry.get_agent_factory(agent_name)
    if agent_factory is None:
        raise ValueError(
            f"Agent '{agent_name}' has no factory registered. "
            f"Register a factory with registry.register_agent_factory()."
        )

    # Collect tools from environment
    tools = environment.get_tools()
    if solo_mode:
        try:
            user_tools = environment.get_user_tools()
            if user_tools:
                tools = tools + user_tools
        except Exception:
            pass

    agent = agent_factory(
        tools=tools,
        domain_policy=environment.get_policy(),
        domain_name=environment.get_domain_name(),
        llm=llm,
        llm_args=llm_args,
        task=task,
        audio_native_config=audio_native_config,
        audio_taps_dir=audio_taps_dir,
    )
    if not isinstance(agent, FullDuplexAgent):
        raise TypeError(f"Agent '{agent_name}' is not full-duplex")
    return agent


def build_voice_user(
    environment: Environment,
    task: Task,
    audio_native_config: AudioNativeConfig,
    *,
    llm: Optional[str] = None,
    llm_args: Optional[dict] = None,
    voice_settings: Optional[VoiceSettings] = None,
    persona_config: Optional[PersonaConfig] = None,
    speech_complexity: SpeechComplexity = "regular",
    task_voice_config_file: Optional[str] = None,
    seed: int = 42,
    domain: Optional[str] = None,
    hallucination_feedback: Optional[str] = None,
    audio_taps_dir: Optional[Path] = None,
) -> FullDuplexUser:
    """Build a full-duplex voice user simulator.

    Handles all voice configuration wiring: sampling voice configs per task,
    merging effect configs, creating speech environment, and constructing the
    VoiceStreamingUserSimulator with all timing parameters from audio_native_config.

    Args:
        environment: The environment to extract user tools from.
        task: The task (used for user instructions and voice config sampling).
        audio_native_config: Full audio-native configuration (timing, thresholds, etc.).
        llm: LLM model name for the user simulator.
        llm_args: LLM arguments for the user simulator.
        voice_settings: Base voice settings. If None, defaults are created.
            Deep copied internally to avoid mutation.
        persona_config: Persona configuration. If None, derived from sampled voice config.
        speech_complexity: Speech environment complexity level.
        task_voice_config_file: Optional explicit task voice JSON. Missing or
            invalid entries raise instead of sampling a different voice policy.
        seed: Base seed for voice config sampling. A stable per-task seed is
            derived from this value and the task ID.
        domain: Domain name (used for loading pre-sampled voice configs).
            If None, extracted from environment.
        hallucination_feedback: Optional feedback from a previous hallucination
            check. If provided, appended to user instructions to help avoid
            repeating the same errors on retry.

    Returns:
        A fully constructed VoiceStreamingUserSimulator.
    """
    audio_native_config.require_background_user_generation()
    if domain is None:
        domain = environment.get_domain_name()

    try:
        user_tools = environment.get_user_tools(include=task.user_tools) or None
    except Exception:
        user_tools = None

    # Set up voice settings (deep copy to avoid mutating caller's settings)
    if voice_settings is not None:
        task_voice_settings = deepcopy(voice_settings)
    else:
        task_voice_settings = VoiceSettings(
            transcription_config=None,
            synthesis_config=SynthesisConfig(),
        )

    # User-side speech is synthesized exclusively by the custom TTS entry
    # point.  Keep agent-side provider selection independent from this setting.
    task_voice_settings.synthesis_config.provider = "custom"
    task_voice_settings.synthesis_config.provider_config = None

    # Get voice config for this task (from pre-sampled file or sample on the fly)
    task_seed = derive_task_seed(seed, task.id)
    sampled_voice_config = get_or_load_task_voice_config(
        domain=domain,
        task_id=task.id,
        task_seed=task_seed,
        complexity=speech_complexity,
        synthesis_config=task_voice_settings.synthesis_config,
        config_path=(
            Path(task_voice_config_file) if task_voice_config_file is not None else None
        ),
    )

    # Update synthesis_config with merged effect configs
    task_voice_settings.synthesis_config.channel_effects_config = (
        sampled_voice_config.channel_effects_config
    )
    task_voice_settings.synthesis_config.source_effects_config = (
        sampled_voice_config.source_effects_config
    )
    task_voice_settings.synthesis_config.speech_effects_config = (
        sampled_voice_config.speech_effects_config
    )

    # Set speech environment
    speech_environment = sampled_voice_config.to_speech_environment(task_seed)
    task_voice_settings.speech_environment = speech_environment

    # Use provided persona config or fall back to sampled config
    if persona_config is None:
        persona_config = sampled_voice_config.persona_config

    user_instructions = str(task.user_scenario)
    if hallucination_feedback:
        user_instructions += f"\n\n{hallucination_feedback}"

    from tau2.user.user_simulator_realtime import RealtimeVoiceStreamingUserSimulator

    return RealtimeVoiceStreamingUserSimulator(
        tools=user_tools,
        instructions=user_instructions,
        llm=llm,
        llm_args=llm_args,
        voice_settings=task_voice_settings,
        chunk_size=audio_native_config.user_chunk_size,
        wait_to_respond_threshold_other=audio_native_config.wait_to_respond_threshold_other_ticks,
        wait_to_respond_threshold_self=audio_native_config.wait_to_respond_threshold_self_ticks,
        yield_threshold_when_interrupted=audio_native_config.yield_threshold_when_interrupted_ticks,
        yield_threshold_when_interrupting=audio_native_config.yield_threshold_when_interrupting_ticks,
        backchannel_min_threshold=(
            int(
                sampled_voice_config.backchannel_min_threshold
                / audio_native_config.tick_duration_seconds
            )
            if sampled_voice_config.backchannel_min_threshold is not None
            else None
        ),
        backchannel_max_threshold=audio_native_config.backchannel_max_threshold_ticks,
        backchannel_poisson_rate=audio_native_config.backchannel_poisson_rate,
        use_llm_backchannel=sampled_voice_config.use_llm_backchannel,
        interruption_check_interval=audio_native_config.interruption_check_interval_ticks,
        integration_ticks=audio_native_config.integration_ticks,
        silence_annotation_threshold_ticks=audio_native_config.silence_annotation_threshold_ticks,
        tick_duration_seconds=audio_native_config.tick_duration_seconds,
        persona_config=persona_config,
        scripted_interruption_plan=task.scripted_interruption,
        audio_taps_dir=audio_taps_dir,
    )


# =============================================================================
# High-level build functions (use RunConfig)
# =============================================================================


def build_voice_orchestrator(
    config: VoiceRunConfig,
    task: Task,
    *,
    seed: Optional[int] = None,
    simulation_id: Optional[str] = None,
    user_voice_settings: Optional[VoiceSettings] = None,
    user_persona_config: Optional[PersonaConfig] = None,
    hallucination_feedback: Optional[str] = None,
    audio_taps_dir: Optional[Path] = None,
) -> FullDuplexOrchestrator:
    """Build a full-duplex (voice) orchestrator from a VoiceRunConfig.

    Args:
        config: Voice run configuration.
        task: The task to run.
        seed: Per-trial seed. If None, uses config.seed.
        simulation_id: Unique simulation ID. If None, a UUID is generated.
        user_voice_settings: Pre-computed voice settings (from run-level setup).
            If None, defaults are created.
        user_persona_config: Pre-computed persona config (from run-level setup).
            If None, derived from sampled voice config.
        hallucination_feedback: Optional feedback from a previous hallucination
            check. If provided, appended to user instructions to help avoid
            repeating the same errors on retry.

    Returns:
        A fully constructed FullDuplexOrchestrator, ready for run_simulation().

    Raises:
        ValueError: If the agent is registered with solo_mode=True, which is
            not supported for voice/full-duplex runs.

    Example:
        config = VoiceRunConfig(domain="car_zh", audio_native_config=AudioNativeConfig())
        tasks = get_tasks("car_zh")
        orchestrator = build_voice_orchestrator(config, tasks[0], seed=42)
        result = run_simulation(orchestrator)
    """
    if simulation_id is None:
        simulation_id = str(uuid.uuid4())
    if seed is None:
        seed = config.seed

    # Solo mode is not supported for voice/full-duplex runs
    solo_mode = registry.get_agent_metadata(
        config.effective_agent, "solo_mode", default=False
    )
    if solo_mode:
        raise ValueError(
            f"Agent '{config.effective_agent}' is registered with solo_mode=True, "
            f"but solo mode is not supported for voice/full-duplex runs."
        )

    domain = config.domain
    environment = build_environment(domain)
    agent_schema_environment = _build_task_scoped_agent_schema_environment(
        domain,
        task,
    )

    agent = build_agent(
        config.effective_agent,
        agent_schema_environment,
        audio_native_config=config.audio_native_config,
        audio_taps_dir=audio_taps_dir,
    )

    user = build_voice_user(
        environment,
        task,
        config.audio_native_config,
        llm=config.llm_user,
        llm_args=config.llm_args_user,
        voice_settings=user_voice_settings,
        persona_config=user_persona_config,
        speech_complexity=config.speech_complexity,
        task_voice_config_file=config.task_voice_config_file,
        seed=42 if seed is None else seed,
        domain=domain,
        hallucination_feedback=hallucination_feedback,
        audio_taps_dir=audio_taps_dir,
    )

    orchestrator = FullDuplexOrchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=config.effective_max_steps,
        max_errors=config.max_errors,
        seed=seed,
        simulation_id=simulation_id,
        tick_duration_seconds=config.audio_native_config.tick_duration_seconds,
        timeout=config.timeout,
    )

    logger.debug(
        f"Built voice orchestrator: domain={domain}, agent={config.effective_agent}, "
        f"user={config.effective_user}, task={task.id}"
    )

    return orchestrator


def build_orchestrator(
    config: VoiceRunConfig,
    task: Task,
    *,
    seed: Optional[int] = None,
    simulation_id: Optional[str] = None,
    user_voice_settings: Optional[VoiceSettings] = None,
    user_persona_config: Optional[PersonaConfig] = None,
    hallucination_feedback: Optional[str] = None,
    audio_taps_dir: Optional[Path] = None,
) -> FullDuplexOrchestrator:
    """Build the supported full-duplex voice orchestrator.

    Args:
        config: Full-duplex voice run configuration.
        task: The task to run.
        seed: Per-trial seed. If None, uses config.seed.
        simulation_id: Unique simulation ID. If None, a UUID is generated.
        user_voice_settings: Pre-computed voice settings (voice mode only).
        user_persona_config: Pre-computed persona config.
        hallucination_feedback: Optional feedback from a previous hallucination
            check (voice mode only). Passed through to build_voice_orchestrator.

    Returns:
        A fully constructed FullDuplexOrchestrator.
    """
    if not isinstance(config, VoiceRunConfig):
        raise TypeError("Only VoiceRunConfig full-duplex runs are supported")
    return build_voice_orchestrator(
        config,
        task,
        seed=seed,
        simulation_id=simulation_id,
        user_voice_settings=user_voice_settings,
        user_persona_config=user_persona_config,
        hallucination_feedback=hallucination_feedback,
        audio_taps_dir=audio_taps_dir,
    )
