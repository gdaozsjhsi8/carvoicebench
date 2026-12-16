"""
Layer 3: Batch runner.

Orchestrates batch execution with concurrency, checkpointing, retries,
logging, and optional side effects (auto-review, audio saving).

Uses Layer 2 (build) to construct instances and Layer 1 (simulation) to
execute them.
"""

import asyncio
import asyncio.base_events
import json
import multiprocessing
import os
import random
import tempfile
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Optional

from loguru import logger

from tau2.data_model.persona import InterruptTendency, PersonaConfig, Verbosity
from tau2.data_model.simulation import (
    AudioNativeConfig,
    Results,
    RunConfig,
    SimulationRun,
    TerminationReason,
    UserInfo,
    VoiceRunConfig,
)
from tau2.data_model.tasks import Task
from tau2.data_model.voice import SynthesisConfig, VoiceSettings
from tau2.data_model.voice_personas import warn_if_non_official_voices
from tau2.evaluator.evaluator import EvaluationType
from tau2.evaluator.reviewer import check_hallucination, format_hallucination_feedback
from tau2.metrics.agent_metrics import compute_metrics
from tau2.registry import registry
from tau2.runner.build import build_orchestrator
from tau2.runner.checkpoint import create_checkpoint_fns, try_resume
from tau2.runner.helpers import get_info, get_tasks, make_run_name
from tau2.runner.progress import StatusMonitor, infrastructure_failure, run_with_retry
from tau2.runner.simulation import run_simulation
from tau2.user.voice_guidelines import get_global_user_sim_guidelines_voice
from tau2.user_simulation_voice_presets import COMPLEXITY_CONFIGS
from tau2.utils.attempts import (
    AttemptIsolationError,
    InvalidSimulatorAttemptError,
)
from tau2.utils.display import ConsoleDisplay, Text
from tau2.utils.llm_utils import llm_log_mode, set_llm_log_dir, set_llm_log_mode
from tau2.utils.utils import DATA_DIR

# Context variable to track current simulation_id for log filtering
# This ensures task-specific log handlers only receive their own messages
_current_simulation_id: ContextVar[Optional[str]] = ContextVar(
    "_current_simulation_id", default=None
)


# =============================================================================
# Asyncio event loop management for worker threads
# =============================================================================

_original_del = asyncio.base_events.BaseEventLoop.__del__


def _patched_del(self):
    try:
        _original_del(self)
    except AttributeError:
        pass


asyncio.base_events.BaseEventLoop.__del__ = _patched_del


def _close_event_loop_safely(loop):
    if loop is None or loop.is_closed():
        return
    try:
        if hasattr(loop, "_ssock") and loop._ssock is not None:
            loop.close()
        elif hasattr(loop, "_closed") and not loop._closed:
            loop._closed = True
            if hasattr(loop, "_selector") and loop._selector is not None:
                loop._selector.close()
                loop._selector = None
    except (AttributeError, OSError):
        pass


def _init_thread_event_loop():
    _cleanup_thread_event_loop()
    asyncio.set_event_loop(asyncio.new_event_loop())


def _cleanup_thread_event_loop():
    """Confirm pending worker tasks are gone before another independent run."""
    try:
        loop = asyncio.get_event_loop_policy().get_event_loop()
    except RuntimeError:
        return
    if loop.is_closed():
        asyncio.set_event_loop(None)
        return
    if loop.is_running():
        raise AttemptIsolationError("Worker event loop is still running during cleanup")

    async def cancel_pending():
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        if pending:
            _, unfinished = await asyncio.wait(pending, timeout=5.0)
            if unfinished:
                raise AttemptIsolationError(
                    "Worker tasks did not stop after cancellation"
                )
        await asyncio.wait_for(loop.shutdown_asyncgens(), timeout=5.0)
        executor = getattr(loop, "_default_executor", None)
        await loop.shutdown_default_executor(timeout=5.0)
        if executor is not None and any(t.is_alive() for t in executor._threads):
            raise AttemptIsolationError("Worker executor threads are still running")

    try:
        loop.run_until_complete(cancel_pending())
        loop.close()
        asyncio.set_event_loop(None)
    except Exception as error:
        raise AttemptIsolationError(f"Worker loop cleanup failed: {error}") from error


def _run_in_task_thread(function, *args):
    """Run one task and its retries in a fresh, one-shot execution thread.

    A failed cleanup can leave a loop/thread-local state unusable. Never run
    another task on that same worker, even when max_concurrency is one.
    This contains raised exceptions; it cannot forcibly terminate blocked code.
    """
    outcome = Future()

    def invoke():
        try:
            result = function(*args)
        except BaseException as error:
            outcome.set_exception(error)
        else:
            outcome.set_result(result)

    worker = threading.Thread(target=invoke, name="tau2-task", daemon=True)
    worker.start()
    return outcome.result()


def _save_task_failure(save_fn, result: SimulationRun) -> None:
    """A failure-record write must not prevent other tasks from running."""
    try:
        save_fn(result)
    except Exception as error:
        result.info = dict(result.info or {})
        result.info["checkpoint_save_error"] = {
            "error_type": type(error).__name__,
            "error": str(error),
        }
        logger.error(
            "Could not persist failure for task {} / {}: {}. "
            "Retaining the failure in returned results; other tasks continue.",
            result.task_id,
            result.id,
            error,
        )


def _mark_task_status(save_dir: Path, result: SimulationRun) -> None:
    sim_dir = save_dir / "artifacts" / f"task_{result.task_id}" / f"sim_{result.id}"
    if sim_dir.exists():
        status = {
            "status": "failed"
            if result.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR
            else "used"
        }
        with (sim_dir / "sim_status.json").open("w") as stream:
            json.dump(status, stream, indent=2)


# =============================================================================
# Side-effect helpers
# =============================================================================


def run_auto_review(
    simulation: SimulationRun,
    task: Task,
    review_mode: str,
    review_model: str,
    user: str,
    llm_user: Optional[str],
    llm_args_user: Optional[dict],
    user_persona_config: Optional[PersonaConfig],
    user_voice_settings: Optional[VoiceSettings],
    policy: str,
    is_audio_native: bool,
) -> None:
    """Run LLM conversation review on a simulation and attach results.

    Args:
        simulation: The completed simulation to review.
        task: The task specification.
        review_mode: "full" (agent+user) or "user" (user only).
        review_model: LLM model to use for review and auth classification.
        user: User implementation name.
        llm_user: LLM used by user simulator.
        llm_args_user: LLM args for user simulator.
        user_persona_config: Persona config for user.
        user_voice_settings: Voice settings for user.
        policy: Environment policy string.
        is_audio_native: Whether audio-native mode was used.
    """
    from tau2.evaluator.reviewer import ReviewMode, review_simulation

    review_mode_enum = ReviewMode.FULL if review_mode == "full" else ReviewMode.USER

    review_guidelines = get_global_user_sim_guidelines_voice()

    review_user_info = UserInfo(
        implementation=user,
        llm=llm_user,
        llm_args=llm_args_user,
        global_simulation_guidelines=review_guidelines,
        persona_config=user_persona_config,
        voice_settings=user_voice_settings,
    )

    logger.info(f"Starting review for task {task.id} (mode: {review_mode})...")

    review_result, auth_result = review_simulation(
        simulation=simulation,
        task=task,
        mode=review_mode_enum,
        user_info=review_user_info,
        policy=policy,
        interruption_enabled=is_audio_native,
        review_model=review_model,
    )

    if review_mode == "full":
        simulation.review = review_result
        simulation.auth_classification = auth_result
    else:
        simulation.user_only_review = review_result

    logger.info(
        f"Review completed for task {task.id}: has_errors={review_result.has_errors}"
    )


def save_simulation_audio(
    simulation: SimulationRun,
    task: Task,
    simulation_id: str,
    save_dir: Path,
    audio_native_config: AudioNativeConfig,
    audio_debug: bool = False,
) -> None:
    """Save audio files for an audio-native simulation.

    Args:
        simulation: The completed simulation.
        task: The task specification.
        simulation_id: Unique simulation ID.
        save_dir: Base directory for saving files.
        audio_native_config: Audio-native configuration.
        audio_debug: Whether to generate debug audio analysis.
    """
    if simulation.id != simulation_id or simulation.task_id != task.id:
        raise ValueError(
            "Audio export identity does not match the completed simulation"
        )
    task_audio_dir = (
        save_dir / "artifacts" / f"task_{task.id}" / f"sim_{simulation_id}" / "audio"
    )
    task_audio_dir.mkdir(parents=True, exist_ok=True)

    if audio_debug:
        try:
            from tau2.voice.utils.audio_debug import generate_audio_debug_info

            debug_dir = task_audio_dir / "debug"
            report = generate_audio_debug_info(
                simulation,
                debug_dir,
                save_per_tick_audio_files=True,
                save_silence=True,
                tick_duration_ms=audio_native_config.tick_duration_ms,
            )
            logger.info(
                f"Audio debug info saved to: {debug_dir} "
                f"(agent: {report.agent_ticks_with_audio}, user: {report.user_ticks_with_audio} ticks)"
            )
            if report.warnings:
                logger.warning(
                    f"Audio analysis found {len(report.warnings)} warning(s)"
                )
        except Exception as e:
            logger.warning(f"Failed to generate audio debug info: {e}")

    from tau2.voice.synthesis.conversation_builder import generate_simulation_audio

    exported = generate_simulation_audio(simulation, task_audio_dir)
    if exported["both"] is None:
        logger.info(
            "Audio export skipped (no_audio) for task {} / simulation {}: "
            "no recorded audio to save.",
            task.id,
            simulation.id,
        )
    else:
        logger.debug(f"Audio saved to: {task_audio_dir}")


# =============================================================================
# Per-task logging context manager
# =============================================================================


class _TaskLogContext:
    """Manages per-task log files and LLM debug logging."""

    def __init__(
        self,
        simulation_id: str,
        save_dir: Optional[Path],
        task: Task,
        verbose_logs: bool,
    ):
        self.simulation_id = simulation_id
        self.save_dir = save_dir
        self.task = task
        self.verbose_logs = verbose_logs
        self.task_log_dir: Optional[Path] = None
        self._handler_id = None

    def __enter__(self):
        if self.save_dir:
            self.task_log_dir = (
                self.save_dir
                / "artifacts"
                / f"task_{self.task.id}"
                / f"sim_{self.simulation_id}"
            )

        if self.verbose_logs and self.task_log_dir:
            self.task_log_dir.mkdir(parents=True, exist_ok=True)
            _current_simulation_id.set(self.simulation_id)

            def make_simulation_filter(sim_id: str):
                def simulation_filter(record):
                    return _current_simulation_id.get() == sim_id

                return simulation_filter

            log_file_path = self.task_log_dir / "task.log"
            self._handler_id = logger.add(
                log_file_path,
                format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
                level="DEBUG",
                rotation=None,
                enqueue=True,
                filter=make_simulation_filter(self.simulation_id),
            )
            logger.debug(f"Task log file: {log_file_path}")

        if self.task_log_dir and self.verbose_logs:
            llm_log_dir = self.task_log_dir / "llm_debug"
            set_llm_log_dir(llm_log_dir)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None and self.task_log_dir and self.task_log_dir.exists():
            status = {
                "status": "failed",
                "reason": "infrastructure_error",
                "error": str(exc_val),
                "error_type": exc_type.__name__,
            }
            try:
                status_path = self.task_log_dir / "sim_status.json"
                with open(status_path, "w") as f:
                    json.dump(status, f, indent=2)
            except Exception:
                pass

        if self.save_dir:
            set_llm_log_dir(None)
        if self._handler_id is not None:
            logger.remove(self._handler_id)
            _current_simulation_id.set(None)
        return False


# =============================================================================
# Single task runner (Layer 3 wrapper over Layers 1+2)
# =============================================================================


def run_single_task(
    config: RunConfig,
    task: Task,
    *,
    seed: Optional[int] = None,
    evaluation_type: EvaluationType = EvaluationType.ALL,
    save_dir: Optional[Path] = None,
    user_voice_settings: Optional[VoiceSettings] = None,
    user_persona_config: Optional[PersonaConfig] = None,
    verbose_logs: bool = False,
    audio_debug: bool = False,
    audio_taps: bool = False,
    auto_review: bool = False,
    review_mode: str = "full",
    review_model: Optional[str] = None,
    hallucination_feedback: Optional[str] = None,
) -> SimulationRun:
    """Run a single task simulation with logging and optional side effects.

    This is the Layer 3 per-task function. It:
    1. Sets up per-task logging.
    2. Builds an orchestrator via Layer 2 (build_orchestrator).
    3. Runs the simulation via Layer 1 (run_simulation).
    4. Optionally runs auto-review and saves audio.
    5. Cleans up logging.

    Args:
        config: The run configuration.
        task: The task to run.
        seed: Random seed for this trial.
        evaluation_type: Evaluation type to use.
        save_dir: Directory for saving logs and audio.
        user_voice_settings: Pre-computed voice settings (run-level).
        user_persona_config: Pre-computed persona config (run-level).
        verbose_logs: Enable per-task log files.
        audio_debug: Enable audio debug analysis.
        auto_review: Run LLM conversation review after simulation.
        review_mode: Review mode ("full" or "user").
        review_model: LLM model to use for review and auth classification.

    Returns:
        The completed SimulationRun with reward_info attached.
    """
    simulation_id = str(uuid.uuid4())
    if not isinstance(config, VoiceRunConfig):
        raise TypeError("Only VoiceRunConfig full-duplex runs are supported")
    # Protect the original task/config even if a participant mutates its input.
    config = config.model_copy(deep=True)
    task = task.model_copy(deep=True)
    user_voice_settings = deepcopy(user_voice_settings)
    user_persona_config = deepcopy(user_persona_config)
    is_voice = True

    logger.info(
        f"STARTING SIMULATION: Domain: {config.domain}, Task: {task.id}, "
        f"Agent: {config.effective_agent}, User: {config.effective_user}"
    )

    orchestrator = None
    simulation = None
    try:
        with _TaskLogContext(simulation_id, save_dir, task, verbose_logs):
            # Compute audio taps directory if enabled
            taps_dir = None
            if audio_taps and save_dir:
                taps_dir = (
                    save_dir
                    / "artifacts"
                    / f"task_{task.id}"
                    / f"sim_{simulation_id}"
                    / "audio"
                    / "taps"
                )

            # Layer 2: Build the orchestrator
            orchestrator = build_orchestrator(
                config,
                task,
                seed=seed,
                simulation_id=simulation_id,
                user_voice_settings=user_voice_settings,
                user_persona_config=user_persona_config,
                hallucination_feedback=hallucination_feedback,
                audio_taps_dir=taps_dir,
            )

            simulation = run_simulation(
                orchestrator, evaluation_type=evaluation_type, env_kwargs=None
            )

            # Side effects
            if auto_review:
                run_auto_review(
                    simulation=simulation,
                    task=task,
                    review_mode=review_mode,
                    review_model=review_model or config.review_model,
                    user=config.effective_user,
                    llm_user=config.llm_user,
                    llm_args_user=config.llm_args_user,
                    user_persona_config=user_persona_config,
                    user_voice_settings=user_voice_settings,
                    policy=orchestrator.environment.get_policy(),
                    is_audio_native=is_voice,
                )

            if is_voice and save_dir:
                # Audio/labels are derived artifacts of an already completed
                # interaction. A filesystem or export error must not re-sample
                # the conversation, replace its reward, or hide agent errors.
                # Keep this boundary narrow: simulation/evaluation exceptions
                # above still follow the existing outer task retry policy.
                try:
                    save_simulation_audio(
                        simulation=simulation,
                        task=task,
                        simulation_id=simulation_id,
                        save_dir=save_dir,
                        audio_native_config=config.audio_native_config,
                        audio_debug=audio_debug,
                    )
                except Exception as error:
                    logger.warning(
                        "Audio export failed for task {} / simulation {}: {}: {}. "
                        "Keeping the completed interaction and evaluation unchanged; "
                        "this artifact error will not retry the task.",
                        task.id,
                        simulation.id,
                        type(error).__name__,
                        str(error),
                    )

            logger.info(
                f"FINISHED SIMULATION: Domain: {config.domain}, Task: {task.id}, "
                f"Reward: {simulation.reward_info.reward if simulation.reward_info else 'N/A'}"
            )

            return simulation
    except AttemptIsolationError:
        raise
    except Exception as error:
        # Cover the entire task scope, including log-context exit. An error
        # after unconfirmed teardown must not permit an unsafe ordinary retry.
        if getattr(orchestrator, "_cleanup_complete", None) is False or (
            simulation is not None and (simulation.info or {}).get("cleanup_errors")
        ):
            raise AttemptIsolationError(
                f"Attempt failed with unconfirmed resource cleanup: {error}"
            ) from error
        raise


# =============================================================================
# Batch runner
# =============================================================================


def _save_hallucination_discarded(
    simulation: SimulationRun,
    task: Task,
    results: Results,
    save_dir: Path,
    lock,
) -> None:
    """Keep the existing hallucination-only archive, not full attempt snapshots."""
    discarded_dir = save_dir / "hallucination_discarded"
    discarded_path = discarded_dir / "results_user_hallucination.json"
    # Multiple tasks append to this one pre-existing-format file.
    with lock:
        discarded_dir.mkdir(parents=True, exist_ok=True)
        if discarded_path.exists():
            with discarded_path.open(encoding="utf-8") as fp:
                data = json.load(fp)
            data["simulations"].append(simulation.model_dump(mode="json"))
            if task.id not in {t["id"] for t in data["tasks"]}:
                data["tasks"].append(task.model_dump(mode="json"))
        else:
            data = Results(
                info=results.info, tasks=[task], simulations=[simulation]
            ).model_dump(mode="json")
        fd, temporary = tempfile.mkstemp(suffix=".json", dir=discarded_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(data, fp, ensure_ascii=False, indent=2)
            os.replace(temporary, discarded_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    sim_dir = save_dir / "artifacts" / f"task_{task.id}" / f"sim_{simulation.id}"
    if sim_dir.exists():
        try:
            status = {
                "status": "discarded",
                "reason": "user_hallucination",
                "hallucination_errors": len(simulation.hallucination_check.errors),
            }
            with (sim_dir / "sim_status.json").open("w", encoding="utf-8") as fp:
                json.dump(status, fp, indent=2)
        except Exception as error:
            logger.warning("Could not mark discarded simulation status: {}", error)


def run_tasks(
    config: RunConfig,
    tasks: list[Task],
    *,
    save_path: Optional[Path] = None,
    save_dir: Optional[Path] = None,
    evaluation_type: EvaluationType = EvaluationType.ALL,
    console_display: bool = True,
    results_format: str = "json",
) -> Results:
    """Run simulations for a list of tasks with concurrency, checkpointing, and retries.

    This is the main batch execution function. It handles:
    - Seed management and trial repetition
    - Voice/persona config setup for audio-native mode
    - Checkpoint save/resume
    - Bounded concurrency with task-local exception handling in one-shot threads
    - Progress monitoring
    - Retry on failure

    Args:
        config: Full run configuration (includes domain, agent, user, LLM settings,
            num_trials, max_concurrency, retry settings, etc.).
        tasks: The tasks to run.
        save_path: Path to the results JSON file. If None, results are not persisted.
        save_dir: Directory for saving logs, audio, etc. If None, derived from save_path.
        evaluation_type: Evaluation type to use for all simulations.
        console_display: Whether to show console output for each simulation.

    Returns:
        Results object with all simulation runs.

    Raises:
        ValueError: If no tasks are provided, or trial/step/error counts are invalid.
    """
    if isinstance(save_path, str):
        save_path = Path(save_path)
    if save_dir is None and save_path is not None:
        save_dir = save_path.parent

    # Set log level from config
    logger.remove()
    logger.add(lambda msg: print(msg), level=config.log_level)

    if len(tasks) == 0:
        raise ValueError("No tasks to run")
    if config.num_trials <= 0:
        raise ValueError("Number of trials must be greater than 0")

    if config.effective_max_steps <= 0:
        raise ValueError("Max steps must be greater than 0")
    if config.max_errors <= 0:
        raise ValueError("Max errors must be greater than 0")

    if not isinstance(config, VoiceRunConfig):
        raise TypeError("Only VoiceRunConfig full-duplex runs are supported")
    is_voice = True

    # Seed management
    # Revalidate even model_copy/model_construct overrides before any task,
    # worker or retry loop is started.
    from tau2.voice.audio_native.interaction_config import build_vad_config

    build_vad_config(
        config.audio_native_config.provider,
        getattr(config.audio_native_config, "vad_config", None),
    )

    random.seed(config.seed)
    seeds = [random.randint(0, 1000000) for _ in range(config.num_trials)]
    if config.llm_args_user and "seed" in config.llm_args_user:
        logger.warning("Each trial will modify the seed for the user")

    lock = multiprocessing.Lock()

    # Create run-level voice settings and persona config.
    user_voice_settings = VoiceSettings(
        transcription_config=None,
        synthesis_config=SynthesisConfig(),
    )
    if config.task_voice_config_file is None:
        # Preserve the default run's existing persona and metadata.
        complexity_config = COMPLEXITY_CONFIGS[config.speech_complexity]
        user_persona_config = PersonaConfig(
            verbosity=Verbosity(complexity_config["verbosity"]),
            interrupt_tendency=InterruptTendency(complexity_config["interrupt_tendency"]),
        )
    else:
        # An explicit task file supplies its own persona. Global defaults
        # (e.g. waits) must not silently disable its interruption setting.
        user_persona_config = None

    policy_override = None

    # Build Info and initial Results
    info = get_info(
        config,
        user_persona_config=user_persona_config,
        user_voice_settings=user_voice_settings,
        policy_override=policy_override,
    )
    simulation_results = Results(
        info=info,
        tasks=tasks,
        simulations=[],
    )

    # Checkpoint resume
    done_runs: set = set()
    if save_path is not None:
        simulation_results, done_runs, tasks = try_resume(
            save_path=save_path,
            simulation_results=simulation_results,
            tasks=tasks,
            num_trials=config.num_trials,
            auto_resume=config.auto_resume,
            results_format=results_format,
        )

    # Create checkpoint saver and replacer (shared state for dir format)
    save_fn, _ = create_checkpoint_fns(save_path, lock)

    # Build argument list (skip already-completed runs)
    args = []
    for trial in range(config.num_trials):
        for i, task in enumerate(tasks):
            if (trial, task.id, seeds[trial]) in done_runs:
                console_text = Text(
                    text=f"Skipping task {task.id}, trial {trial + 1} because it has already been run.",
                    style="bold yellow",
                )
                ConsoleDisplay.console.print(console_text)
                continue
            progress_str = f"{i}/{len(tasks)} (trial {trial + 1}/{config.num_trials})"
            args.append((task, trial, seeds[trial], progress_str))

    # Status monitor
    total_count = len(tasks) * config.num_trials
    monitor = StatusMonitor(total_count, initial_completed=len(done_runs))
    monitor.set_results(simulation_results)
    monitor.start()

    hallucination_retries = config.hallucination_retries
    shutdown_event = threading.Event()

    # Capture ContextVar values from the main thread so worker threads
    # (which get a fresh default context) can re-apply them.
    _main_thread_llm_log_mode = llm_log_mode.get()

    def _run_tracked(
        task: Task, trial: int, seed: int, progress_str: str
    ) -> SimulationRun:
        """Run a single task with tracking, retry, and hallucination retry."""
        if shutdown_event.is_set():
            raise AttemptIsolationError("Batch stopped before task startup")

        task_key = f"{task.id}.{trial}"
        run_seed = seed
        hallucination_feedback = None
        hallucination_retry_count = 0
        cleanup_done = False
        result = None

        def _finish_worker(result_to_save: Optional[SimulationRun]) -> None:
            nonlocal cleanup_done
            if cleanup_done:
                return
            cleanup_done = True
            try:
                _cleanup_thread_event_loop()
            except Exception as error:
                logger.warning("Task {} worker cleanup failed: {}", task.id, error)
                if result_to_save is not None:
                    result_to_save.info = dict(result_to_save.info or {})
                    result_to_save.info.setdefault("cleanup_errors", []).append(
                        {
                            "phase": "worker_teardown",
                            "error_type": type(error).__name__,
                            "error": str(error),
                        }
                    )
                # This one-shot thread will not execute another task. A valid
                # completed result is still valid; do not resample it here.

        def _save_result(completed: SimulationRun) -> None:
            # Include teardown diagnostics in the SAME checkpoint write. No
            # second UUID or overwrite of an already accepted result is needed.
            _finish_worker(completed)
            save_fn(completed)

        def _execute():
            return run_single_task(
                config,
                task,
                seed=run_seed,
                evaluation_type=evaluation_type,
                save_dir=save_dir,
                user_voice_settings=user_voice_settings,
                user_persona_config=user_persona_config,
                verbose_logs=config.verbose_logs,
                audio_debug=config.audio_debug if is_voice else False,
                audio_taps=config.audio_taps if is_voice else False,
                auto_review=config.auto_review,
                review_mode=config.review_mode,
                review_model=config.review_model,
                hallucination_feedback=hallucination_feedback,
            )

        def _validate_simulator(result: SimulationRun) -> None:
            nonlocal run_seed, hallucination_feedback, hallucination_retry_count
            # Match the original bounded hallucination loop: after the final
            # allowed rerun, use its result without another hallucination check.
            if hallucination_retry_count < hallucination_retries and result.ticks:
                result.hallucination_check = check_hallucination(result, task)
                if result.hallucination_check.hallucination_found:
                    feedback = format_hallucination_feedback(result.hallucination_check)
                    if save_dir is not None:
                        _save_hallucination_discarded(
                            result,
                            task,
                            simulation_results,
                            save_dir,
                            lock,
                        )
                    hallucination_retry_count += 1
                    hallucination_feedback = feedback
                    run_seed = seed + hallucination_retry_count * 1000
                    logger.info(
                        "Task {}: simulator hallucination rerun {}/{} with feedback",
                        task.id,
                        hallucination_retry_count,
                        hallucination_retries,
                    )
                    raise InvalidSimulatorAttemptError(result)
            # Preserve original trial/seed matching for checkpoint and resume.
            # Discarded simulations above retain the seed they actually used.
            result.seed = seed

        def _before_retry() -> None:
            nonlocal cleanup_done
            _init_thread_event_loop()
            cleanup_done = False
            monitor.task_restarted(task_key)

        try:
            monitor.task_started(task_key, trial)
            _init_thread_event_loop()
            set_llm_log_mode(_main_thread_llm_log_mode)
            console_text = Text(
                text=f"{progress_str}. Running task {task.id}, trial {trial + 1}",
                style="bold green",
            )
            ConsoleDisplay.console.print(console_text)
            result = run_with_retry(
                _execute,
                task=task,
                trial=trial,
                seed=seed,
                max_retries=config.max_retries,
                retry_delay=config.retry_delay,
                console_display=console_display,
                save_fn=_save_result,
                on_retry=_before_retry,
                shutdown_event=shutdown_event,
                validate_fn=_validate_simulator,
                max_simulator_retries=hallucination_retries,
            )

        except Exception as error:
            if shutdown_event.is_set():
                raise
            # Setup, exhausted error-record saving, and isolation failures are
            # local to this task/trial. Preserve the rest of the batch queue.
            result = infrastructure_failure(
                task,
                trial,
                seed,
                error,
                failure_category=(
                    "attempt_isolation"
                    if isinstance(error, AttemptIsolationError)
                    else "task_execution"
                ),
                attempts_made=getattr(error, "attempts_made", None),
                runtime_retries_used=getattr(error, "runtime_retries_used", 0),
                hallucination_retries_used=getattr(
                    error, "hallucination_retries_used", 0
                ),
            )
            _finish_worker(result)
            _save_task_failure(save_fn, result)
            logger.error(
                "Task {} failed without stopping other tasks: {}", task.id, error
            )
        finally:
            _finish_worker(result)
            try:
                monitor.task_finished(task_key)
            except Exception as error:
                logger.warning(
                    "Could not update progress for task {}: {}", task.id, error
                )

        # This status describes the final task outcome, not merely audio export.
        if save_dir is not None:
            try:
                _mark_task_status(save_dir, result)
            except Exception as error:
                logger.warning("Could not mark task {} status: {}", task.id, error)
        return result

    executor = ThreadPoolExecutor(max_workers=config.max_concurrency)
    futures: dict = {}
    try:
        futures = {
            executor.submit(_run_in_task_thread, _run_tracked, *arg): arg
            for arg in args
        }
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                if shutdown_event.is_set():
                    raise
                # Last-resort containment, e.g. failure starting a task thread.
                task, trial, seed, _ = futures[future]
                result = infrastructure_failure(task, trial, seed, error)
                _save_task_failure(save_fn, result)
            simulation_results.simulations.append(result)
    except KeyboardInterrupt:
        ConsoleDisplay.console.print(
            "\n[bold red]Ctrl+C received — cancelling remaining tasks...[/bold red]"
        )
        shutdown_event.set()
        executor.shutdown(wait=False, cancel_futures=True)

        n = len(simulation_results.simulations)
        ConsoleDisplay.console.print(
            f"[bold yellow]{n} simulation(s) already checkpointed. "
            f"Use --auto-resume to continue later.[/bold yellow]"
        )
        monitor.stop()

        # Force-exit: background threads (litellm, websocket loops, etc.)
        # hold the process alive and produce noisy errors during interpreter
        # shutdown.  All completed results are already on disk via save_fn.
        os._exit(130)
    except BaseException:
        # Explicit process/user stop remains global; ordinary task exceptions
        # were contained above and never set this shared cancellation signal.
        shutdown_event.set()
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        monitor.stop()
        if not shutdown_event.is_set():
            executor.shutdown(wait=True)

    infrastructure_errors = sum(
        sim.termination_reason == TerminationReason.INFRASTRUCTURE_ERROR
        for sim in simulation_results.simulations
    )
    ConsoleDisplay.console.print(
        f"\n[bold green]Finished processing all tasks "
        f"({infrastructure_errors} infrastructure failure(s)).[/bold green]\n"
        "To review the simulations, run: [bold blue]tau2 view[/bold blue]"
    )
    return simulation_results


# =============================================================================
# Top-level entry points
# =============================================================================


def run_domain(config: RunConfig) -> Results:
    """Run simulations for a domain from a RunConfig.

    This is the main entry point for the CLI and API. It:
    1. Validates the config.
    2. Loads and filters tasks.
    3. Determines save paths.
    4. Delegates to run_tasks() for batch execution.
    5. Computes and displays metrics.

    Args:
        config: Full run configuration.

    Returns:
        Results object with all simulation runs.
    """
    if not isinstance(config, VoiceRunConfig):
        raise TypeError("Only VoiceRunConfig full-duplex runs are supported")
    config.validate()
    ConsoleDisplay.display_run_config(config)

    warn_if_non_official_voices()

    # Load tasks
    task_set_name = config.task_set_name or config.domain
    tasks = get_tasks(
        task_set_name=task_set_name,
        task_split_name=config.task_split_name,
        task_ids=config.task_ids,
        num_tasks=config.num_tasks,
    )

    # Filter tasks based on agent's registered task filter (if any)
    effective_agent = config.effective_agent
    task_filter = registry.get_agent_task_filter(effective_agent)
    if task_filter is not None:
        total_num_tasks = len(tasks)
        tasks = [task for task in tasks if task_filter(task)]
        num_tasks = len(tasks)
        console_text = Text(
            text=f"Running {num_tasks} out of {total_num_tasks} tasks for {effective_agent} (filtered).",
            style="bold green",
        )
        ConsoleDisplay.console.print(console_text)

    # Determine save paths
    run_name = config.save_to or make_run_name(config)
    save_dir = DATA_DIR / "simulations" / run_name
    save_path = save_dir / "results.json"

    # Voice runs use directory format (individual sim files) because voice
    # simulations with tick data are very large; text runs use monolithic JSON.
    results_format = "dir"

    # Run batch
    simulation_results = run_tasks(
        config,
        tasks,
        save_path=save_path,
        save_dir=save_dir,
        results_format=results_format,
    )

    # Compute and display metrics
    metrics = compute_metrics(simulation_results)
    ConsoleDisplay.display_agent_metrics(metrics)

    return simulation_results
