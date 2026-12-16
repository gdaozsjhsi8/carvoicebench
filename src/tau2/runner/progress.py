"""
Progress monitoring and retry logic for batch simulation runs.
"""

import threading
import time
import traceback
import uuid
from typing import Callable, Optional

from loguru import logger

from tau2.data_model.simulation import Results, SimulationRun, TerminationReason
from tau2.data_model.tasks import Task
from tau2.utils.attempts import (
    AttemptIsolationError,
    InvalidSimulatorAttemptError,
)
from tau2.utils.display import ConsoleDisplay, Text
from tau2.utils.utils import get_now


def infrastructure_failure(
    task: Task,
    trial: int,
    seed: int,
    error: Exception,
    *,
    failure_category: str = "task_execution",
    attempts_made: Optional[int] = None,
    runtime_retries_used: int = 0,
    hallucination_retries_used: int = 0,
) -> SimulationRun:
    """Record one task outcome without inventing an agent reward or trajectory."""
    now = get_now()
    return SimulationRun(
        id=str(uuid.uuid4()),
        task_id=task.id,
        timestamp=now,
        start_time=now,
        end_time=now,
        duration=0.0,
        termination_reason=TerminationReason.INFRASTRUCTURE_ERROR,
        reward_info=None,
        messages=[],
        trial=trial,
        seed=seed,
        hallucination_retries_used=hallucination_retries_used,
        info={
            "error": str(error),
            "error_type": type(error).__name__,
            "error_traceback": "".join(traceback.format_exception(error)),
            "failed_after_attempts": attempts_made,
            "retryable_infrastructure_error": True,
            "valid_for_scoring": False,
            "failure_category": failure_category,
            "runtime_retries_used": runtime_retries_used,
        },
    )


def run_with_retry(
    run_fn: Callable[[], SimulationRun],
    task: Task,
    trial: int,
    seed: int,
    *,
    max_retries: int = 3,
    retry_delay: float = 1.0,
    console_display: bool = True,
    save_fn: Optional[Callable[[SimulationRun], None]] = None,
    on_retry: Optional[Callable[[], None]] = None,
    shutdown_event: Optional[threading.Event] = None,
    validate_fn: Optional[Callable[[SimulationRun], None]] = None,
    max_simulator_retries: int = 0,
) -> SimulationRun:
    """Restart a failed run from scratch; never retry based on agent reward.

    Like tau2-bench-main, retry any ordinary Exception from retry preparation,
    execution/evaluation, result display or saving. Provider-level retry
    classifications do not restrict this outer policy. Each retry calls run_fn
    again; it never resumes the previous conversation or retries just one stage.

    Tool errors returned normally, low reward and normal termination reasons
    are NOT exceptions and do not trigger retry. Simulator validation retains
    its separate bounded budget, feedback and seed policy. Unconfirmed cleanup
    stops only this task: another attempt must not overlap a still-live previous
    session. Explicit process/user exits still stop the batch. Ordinary failures
    use the existing logs, not a separate attempt archive.
    """
    if max_retries < 0 or max_simulator_retries < 0 or retry_delay < 0:
        raise ValueError("Retry counts and delay must be non-negative")
    max_attempts = max_retries + max_simulator_retries + 1
    last_exception = None
    last_traceback = ""
    attempts_made = 0
    runtime_failures = simulator_failures = 0

    for attempt in range(max_attempts):
        if shutdown_event is not None and shutdown_event.is_set():
            raise AttemptIsolationError("Batch stopped before starting a new attempt")
        attempts_made = attempt + 1
        simulation = None
        try:
            # Keep ordinary preparation errors inside the same retry boundary
            # as execution, matching tau2-bench-main's outer policy.
            if attempt > 0:
                if on_retry:
                    on_retry()
                if shutdown_event is not None:
                    if shutdown_event.wait(retry_delay):
                        raise AttemptIsolationError(
                            "Batch stopped while waiting to retry"
                        )
                else:
                    time.sleep(retry_delay)

            simulation = run_fn()
            simulation.trial = trial
            if validate_fn is not None:
                validate_fn(simulation)
            simulation.info = dict(simulation.info or {})
            simulation.info.update(
                runtime_retries_used=runtime_failures,
                valid_for_scoring=True,
            )
            simulation.hallucination_retries_used = simulator_failures
            # Match the reference ordering: display before saving. A failed
            # display restarts the task without first committing that result.
            if console_display:
                ConsoleDisplay.display_simulation(simulation, show_details=False)
            if save_fn:
                save_fn(simulation)
        except AttemptIsolationError as error:
            # Do not reuse this attempt's resources, but do not stop unrelated
            # tasks. The batch boundary records a task-local unscored outcome.
            error.attempts_made = attempts_made
            error.runtime_retries_used = runtime_failures
            error.hallucination_retries_used = simulator_failures
            raise
        except Exception as e:
            if simulation is not None and (simulation.info or {}).get("cleanup_errors"):
                # A completed trajectory may be scored despite teardown errors.
                # If validation/persistence then asks for a rerun, do not reuse
                # unconfirmed resources to resample it in this task thread.
                error = AttemptIsolationError(
                    f"Cannot retry after unconfirmed cleanup: {e}"
                )
                error.attempts_made = attempts_made
                error.runtime_retries_used = runtime_failures
                error.hallucination_retries_used = simulator_failures
                raise error from e
            last_exception = e
            last_traceback = traceback.format_exc()
            simulator_error = isinstance(e, InvalidSimulatorAttemptError)
            if simulator_error:
                simulator_failures += 1
                retry_allowed = simulator_failures <= max_simulator_retries
            else:
                runtime_failures += 1
                retry_allowed = runtime_failures <= max_retries
            logger.warning(
                "Task {} attempt {} failed: {} (retry={})",
                task.id,
                attempt + 1,
                e,
                retry_allowed,
            )
            if not retry_allowed:
                break
            continue
        except BaseException:
            # Ctrl+C/SystemExit must stop work, never select a new sample.
            if shutdown_event is not None:
                shutdown_event.set()
            raise

        return simulation

    # Preserve the original final-error result, without full attempt snapshots.
    now = get_now()
    failed_simulation = SimulationRun(
        id=str(uuid.uuid4()),
        task_id=task.id,
        timestamp=now,
        start_time=now,
        end_time=now,
        duration=0.0,
        termination_reason=TerminationReason.INFRASTRUCTURE_ERROR,
        messages=[],
        trial=trial,
        seed=seed,
        hallucination_retries_used=max(
            0,
            simulator_failures
            - int(isinstance(last_exception, InvalidSimulatorAttemptError)),
        ),
        info={
            "error": str(last_exception),
            "error_type": type(last_exception).__name__,
            "error_traceback": last_traceback,
            "failed_after_attempts": attempts_made,
            "retryable_infrastructure_error": True,
            "valid_for_scoring": False,
            "failure_category": (
                "user_simulator_validation"
                if isinstance(last_exception, InvalidSimulatorAttemptError)
                else "execution_exception"
            ),
            "runtime_retries_used": max(
                0,
                runtime_failures
                - int(not isinstance(last_exception, InvalidSimulatorAttemptError)),
            ),
        },
    )
    if save_fn:
        save_fn(failed_simulation)
    return failed_simulation


class StatusMonitor:
    """Periodic status monitoring for concurrent batch runs.

    Prints progress every 30 seconds with running task info and average reward.
    """

    def __init__(self, total_count: int, initial_completed: int = 0):
        self.total_count = total_count
        self.completed_count = initial_completed
        self.running_tasks: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._simulation_results: Optional[Results] = None

    def set_results(self, results: Results):
        """Set the results object for reward tracking."""
        self._simulation_results = results

    def task_started(self, task_key: str, trial: int):
        """Record that a task has started."""
        with self._lock:
            self.running_tasks[task_key] = {
                "start_time": time.time(),
                "trial": trial,
                "retries": 0,
            }

    def task_restarted(self, task_key: str):
        """Reset the start time for a task and increment retry count."""
        with self._lock:
            if task_key in self.running_tasks:
                self.running_tasks[task_key]["start_time"] = time.time()
                self.running_tasks[task_key]["retries"] += 1

    def task_finished(self, task_key: str):
        """Record that a task has finished."""
        with self._lock:
            self.running_tasks.pop(task_key, None)
            self.completed_count += 1

    def start(self):
        """Start the background monitoring thread."""
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the monitoring thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _monitor(self):
        """Print status every 30 seconds."""
        while not self._stop_event.wait(timeout=30.0):
            with self._lock:
                running_count = len(self.running_tasks)
                if running_count == 0:
                    continue
                now = time.time()
                task_statuses = []
                for task_id, info in self.running_tasks.items():
                    elapsed = now - info["start_time"]
                    retries = info.get("retries", 0)
                    retry_str = f" R{retries}" if retries > 0 else ""
                    task_statuses.append(f"{task_id}({elapsed:.0f}s{retry_str})")

                reward_str = "Avg reward: N/A."
                if self.completed_count > 0 and self._simulation_results:
                    rewards = [
                        sim.reward_info.reward
                        for sim in self._simulation_results.simulations
                        if sim.reward_info is not None
                    ]
                    if rewards:
                        avg_reward = sum(rewards) / len(rewards)
                        reward_str = f"Avg reward: {avg_reward:.2f} (N={len(rewards)})."

                status_text = Text(
                    text=f"Status: {self.completed_count}/{self.total_count} complete. {reward_str} "
                    f"{running_count} running: {', '.join(task_statuses[:10])}"
                    + (f" +{running_count - 10} more" if running_count > 10 else ""),
                    style="cyan",
                )
                ConsoleDisplay.console.print(status_text)
