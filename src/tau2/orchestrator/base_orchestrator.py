"""Shared lifecycle and environment plumbing for full-duplex orchestration."""

import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Generic, Optional, TypeVar

from loguru import logger

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
)
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import EnvFunctionCall, InitializationData, Task
from tau2.environment.environment import Environment, EnvironmentInfo
from tau2.utils.attempts import AttemptIsolationError
from tau2.utils.utils import get_now

DEFAULT_FIRST_AGENT_MESSAGE = AssistantMessage(
    role="assistant", content="Hi! How can I help you today?", cost=0.0
)

AgentT = TypeVar("AgentT")
UserT = TypeVar("UserT")
TrajectoryItemT = TypeVar("TrajectoryItemT")


class BaseOrchestrator(ABC, Generic[AgentT, UserT, TrajectoryItemT]):
    """Common lifecycle used by the full-duplex voice orchestrator."""

    def __init__(
        self,
        domain: str,
        agent: AgentT,
        user: UserT,
        environment: Environment,
        task: Task,
        max_steps: int = 100,
        max_errors: int = 10,
        seed: Optional[int] = None,
        simulation_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        self.domain = domain
        self.agent = agent
        self.user = user
        self.environment = environment
        self.task = task
        self.seed = seed
        self.simulation_id = simulation_id or str(uuid.uuid4())

        self.agent_state: Optional[Any] = None
        self.user_state: Optional[Any] = None
        self.max_steps = max_steps
        self.max_errors = max_errors
        self.timeout = timeout
        self.step_count = 0
        self.done = False
        self.termination_reason: Optional[TerminationReason] = None
        self.num_errors = 0
        self._run_start_time: Optional[str] = None
        self._run_start_perf: Optional[float] = None
        self._cleanup_complete = False
        self._cleanup_errors: list[str] = []

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the full-duplex simulation."""

    @abstractmethod
    def step(self) -> None:
        """Advance the full-duplex simulation by one tick."""

    @abstractmethod
    def get_trajectory(self) -> list[TrajectoryItemT]:
        """Return the tick trajectory."""

    @abstractmethod
    def get_messages(self) -> list[Message]:
        """Return the trajectory linearized into messages."""

    @abstractmethod
    def _validate_mode_compatibility(self) -> None:
        """Validate full-duplex participant compatibility."""

    @abstractmethod
    def _check_termination(self) -> None:
        """Check full-duplex termination conditions."""

    @abstractmethod
    def _finalize(self) -> SimulationRun:
        """Stop participants and build the final result."""

    def _check_timeout(self) -> None:
        if (
            self.timeout is not None
            and self._run_start_perf is not None
            and not self.done
        ):
            elapsed = time.perf_counter() - self._run_start_perf
            if elapsed >= self.timeout:
                self.done = True
                self.termination_reason = TerminationReason.TIMEOUT
                logger.info(
                    f"Simulation timed out after {elapsed:.1f}s "
                    f"(timeout={self.timeout}s)"
                )

    def _cleanup(self) -> None:
        """Abort, never continue, a failed conversation before allowing retry."""
        errors = []
        for name, participant, state in (
            ("agent", self.agent, self.agent_state),
            ("user", self.user, self.user_state),
        ):
            try:
                abort = getattr(participant, "abort_attempt", None)
                if callable(abort):
                    abort()
                else:
                    participant.stop(None, state)
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        self._cleanup_errors = errors
        self._cleanup_complete = not errors
        if errors:
            raise AttemptIsolationError("Attempt cleanup failed: " + "; ".join(errors))

    def run(self) -> SimulationRun:
        """Run the full-duplex simulation until termination."""
        self._run_start_time = get_now()
        self._run_start_perf = time.perf_counter()
        finalized = False
        try:
            self.initialize()
            while not self.done:
                self.step()
                self._check_termination()
            result = self._finalize()
            finalized = True
            self._cleanup_complete = not bool((result.info or {}).get("cleanup_errors"))
            return result
        finally:
            if not finalized:
                logger.warning(
                    "Simulation loop exited with an exception — running emergency cleanup"
                )
                self._cleanup()

    def _initialize_environment(
        self,
        initialization_data: Optional[InitializationData],
        initialization_actions: Optional[list[EnvFunctionCall]],
        message_history: list[Message],
    ) -> None:
        self.environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )

    def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> list[ToolMessage]:
        tool_results = []
        for tool_call in tool_calls:
            tool_result = self.environment.get_response(tool_call)
            if tool_result.error:
                self.num_errors += 1
            tool_results.append(tool_result)
        return tool_results

    def _wrap_tool_results(self, tool_results: list[ToolMessage]) -> Message:
        if len(tool_results) > 1:
            return MultiToolMessage(role="tool", tool_messages=tool_results)
        return tool_results[0]

    def _get_environment_info(self) -> EnvironmentInfo:
        return self.environment.get_info()
