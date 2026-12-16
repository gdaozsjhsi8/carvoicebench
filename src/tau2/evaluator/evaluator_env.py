from typing import Any, Callable, Iterable, Optional

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    Tick,
    ToolCall,
    UserMessage,
)
from tau2.data_model.simulation import DBCheck, EnvAssertionCheck, RewardInfo
from tau2.data_model.tasks import Action, RewardType, Task
from tau2.data_model.tool_result_status import ToolResultStatus, classify_tool_result
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator_base import EvaluatorBase
from tau2.evaluator.trace_evidence import (
    InvalidReferenceError,
    decode_result,
    collect_tick_evidence,
)


def _get_golden_actions(task: Task) -> list[Action] | list[ToolCall]:
    """Select the reference path used to derive the final target DB.

    Ordinary tasks replay ``evaluation_criteria.actions`` unchanged. Scripted
    intent-change tasks derive their target from replacement intent B only, so
    restoring an A-only field to its initial value can pass. If B has an
    explicitly declared path for the case where A never executed, that path is
    replayed from the initial environment.
    """
    criteria = task.evaluation_criteria
    if criteria is None:
        return []
    if (
        RewardType.INTERRUPTION_ACTION not in criteria.reward_basis
        or task.scripted_interruption is None
        or task.scripted_interruption.intent_after is None
    ):
        return criteria.actions or []

    scripted_plan = task.scripted_interruption
    initial_state_plans = [
        action_plan
        for action_plan in scripted_plan.action_policy.allowed_equivalent_write_plans
        if action_plan.when in {"always", "intent_before_not_executed"}
    ]
    if initial_state_plans:
        return initial_state_plans[0].tool_calls
    return scripted_plan.intent_after.expected_tool_calls


def _golden_tool_result_error(
    result: Any, tool_name: str | None = None
) -> Optional[str]:
    """Diagnose failed or unconfirmed reference execution, not Agent failure."""
    result = decode_result(result)
    status = classify_tool_result(tool_name, result)
    if status == ToolResultStatus.FAILURE:
        return f"tool returned FAILURE: {result}"
    if status == ToolResultStatus.UNKNOWN:
        return f"tool returned invalid or unconfirmed execution evidence: {result}"
    return None


def _replay_golden_actions(
    gold_environment: Environment,
    golden_actions: Iterable[Action | ToolCall],
) -> Optional[str]:
    """Replay the reference path atomically from the evaluator's perspective.

    The environment instance is disposable, so callers can safely abandon it
    after the first error instead of comparing against a partially replayed
    target state.
    """
    for action in golden_actions:
        try:
            result = gold_environment.make_tool_call(
                tool_name=action.name,
                requestor=action.requestor,
                **action.arguments,
            )
        except Exception as exc:
            return (
                f"Golden action {action.name}({action.arguments}) raised "
                f"{type(exc).__name__}: {exc}"
            )
        result_error = _golden_tool_result_error(result, action.name)
        if result_error is not None:
            return (
                f"Golden action {action.name}({action.arguments}) failed: "
                f"{result_error}"
            )
    return None


def _golden_replay_failure_reward(task: Task, diagnostic: str) -> RewardInfo:
    """An invalid reference is not an agent verdict. Preserve ordinary retry."""
    raise InvalidReferenceError(f"golden_replay_failed task={task.id}: {diagnostic}")


class EnvironmentEvaluator(EvaluatorBase[Message]):
    """
    Evaluator focuses on endstate of the simulation environment.
    """

    @classmethod
    def calculate_reward(
        cls,
        environment_constructor: Callable[[], Environment],
        task: Task,
        full_trajectory: list[
            Message
        ],  # FIXME: It would be better to be able to get only the messages that are after the initial state
        solo_mode: bool = False,
        env_kwargs: dict = None,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation.
        Args:
            environment_constructor: Callable[[], Environment]
            task: Task
            full_trajectory: list[Message] (Must include the message history from task initial state)
            solo_mode: bool
        Returns:
            RewardInfo
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                info={"note": "No evaluation criteria"},
            )
        expected_actions = task.evaluation_criteria.actions
        env_assertions = task.evaluation_criteria.env_assertions
        if expected_actions is None and env_assertions is None:
            return RewardInfo(
                reward=1.0,
                db_check=DBCheck(db_match=True, db_reward=1.0),
                env_assertions=[],
                reward_breakdown={RewardType.DB: 1.0, RewardType.ENV_ASSERTION: 1.0},
                info={"note": "No expected actions or env assertions"},
            )

        initialization_data = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_data is not None
        ):
            initialization_data = task.initial_state.initialization_data

        initialization_actions = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_actions is not None
        ):
            initialization_actions = task.initial_state.initialization_actions

        message_history = []
        if (
            task.initial_state is not None
            and task.initial_state.message_history is not None
        ):
            message_history = task.initial_state.message_history

        if env_kwargs is None:
            env_kwargs = {}

        predicted_environment = environment_constructor(
            solo_mode=solo_mode, **env_kwargs
        )

        predicted_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=list(full_trajectory),
        )

        # Setting up gold environment
        gold_environment = environment_constructor(**env_kwargs)
        gold_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )
        golden_actions = _get_golden_actions(task)
        replay_error = _replay_golden_actions(
            gold_environment,
            golden_actions,
        )
        if replay_error is not None:
            return _golden_replay_failure_reward(task, replay_error)

        # Comparing the environments
        agent_db_hash = gold_environment.get_db_hash()
        user_db_hash = gold_environment.get_user_db_hash()
        predicted_agent_db_hash = predicted_environment.get_db_hash()
        predicted_user_db_hash = predicted_environment.get_user_db_hash()
        agent_db_match = agent_db_hash == predicted_agent_db_hash
        user_db_match = user_db_hash == predicted_user_db_hash
        if agent_db_match and user_db_match:
            db_reward = 1.0
            db_match = True
        else:
            db_reward = 0.0
            db_match = False

        db_check = DBCheck(db_match=db_match, db_reward=db_reward)

        # Run env assertions
        env_assertions = task.evaluation_criteria.env_assertions or []
        env_assertion_checks = []
        env_assertion_reward = 1.0
        for env_assertion in env_assertions:
            success = predicted_environment.run_env_assertion(
                env_assertion,
                raise_assertion_error=False,
            )
            res = EnvAssertionCheck(
                env_assertion=env_assertion,
                met=success,
                reward=1.0 if success else 0.0,
            )
            env_assertion_checks.append(res)
            env_assertion_reward *= res.reward

        reward = 1.0
        reward_breakdown = {}
        if RewardType.DB in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.DB] = db_reward
            reward *= db_reward
        if RewardType.ENV_ASSERTION in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.ENV_ASSERTION] = env_assertion_reward
            reward *= env_assertion_reward

        return RewardInfo(
            reward=reward,
            db_check=db_check,
            env_assertions=env_assertion_checks,
            reward_basis=task.evaluation_criteria.reward_basis,
            reward_breakdown=reward_breakdown,
        )


class FullDuplexEnvironmentEvaluator(EvaluatorBase[Tick]):
    """
    Evaluator focuses on endstate of the simulation environment.
    """

    @classmethod
    def ticks_to_message_history(cls, ticks: list[Tick]) -> list[Message]:
        """
        Convert a list of Ticks to a message history suitable for Environment.set_state().

        The order follows the execution order in FullDuplexOrchestrator:
        - User tool calls are processed before agent tool calls within each tick
        - Each tool call message is followed by its corresponding tool results

        Args:
            ticks: List of Tick objects from full-duplex simulation.

        Returns:
            List of Messages in the format expected by Environment.set_state():
            [UserMessage with tool_calls, ToolMessage results, AssistantMessage with tool_calls, ToolMessage results, ...]
        """
        messages: list[Message] = []
        ticks_by_id = {tick.tick_id: tick for tick in ticks}
        # Results may be logged in a later tick or in a different batch order.
        # Match occurrences by requestor/call ID; do not drop result-only ticks.
        for evidence in collect_tick_evidence(ticks):
            tick = ticks_by_id[evidence.call_tick]
            user_call = evidence.call.requestor == "user"
            chunk = tick.user_chunk if user_call else tick.agent_chunk
            message_type = UserMessage if user_call else AssistantMessage
            messages.append(
                message_type(
                    role="user" if user_call else "assistant",
                    content=chunk.content if chunk else None,
                    tool_calls=[evidence.call],
                    timestamp=chunk.timestamp
                    if chunk and chunk.timestamp
                    else tick.timestamp,
                    contains_speech=chunk.contains_speech if chunk else False,
                )
            )
            messages.append(evidence.result)
        return messages

    @classmethod
    def calculate_reward(
        cls,
        environment_constructor: Callable[[], Environment],
        task: Task,
        full_trajectory: list[Tick],
        solo_mode: bool = False,
        env_kwargs: dict = None,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation.
        Args:
            environment_constructor: Callable[[], Environment]
            task: Task
            full_trajectory: list[Tick]
            solo_mode: bool
            env_kwargs: dict
        Returns:
            RewardInfo
        """
        if env_kwargs is None:
            env_kwargs = {}
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                info={"note": "No evaluation criteria"},
            )
        expected_actions = task.evaluation_criteria.actions
        env_assertions = task.evaluation_criteria.env_assertions
        if expected_actions is None and env_assertions is None:
            return RewardInfo(
                reward=1.0,
                db_check=DBCheck(db_match=True, db_reward=1.0),
                env_assertions=[],
                reward_breakdown={RewardType.DB: 1.0, RewardType.ENV_ASSERTION: 1.0},
                info={"note": "No expected actions or env assertions"},
            )

        initialization_data = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_data is not None
        ):
            initialization_data = task.initial_state.initialization_data

        initialization_actions = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_actions is not None
        ):
            initialization_actions = task.initial_state.initialization_actions

        message_history = []
        if (
            task.initial_state is not None
            and task.initial_state.message_history is not None
        ):
            message_history = task.initial_state.message_history

        # Convert ticks to message history for set_state
        # Note: Audio native does not support task history, so we only use the simulation trajectory
        predicted_message_history = cls.ticks_to_message_history(full_trajectory)

        predicted_environment = environment_constructor(
            solo_mode=solo_mode, **env_kwargs
        )
        predicted_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=predicted_message_history,
        )

        # Setting up gold environment
        gold_environment = environment_constructor(**env_kwargs)
        gold_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )
        golden_actions = _get_golden_actions(task)
        replay_error = _replay_golden_actions(
            gold_environment,
            golden_actions,
        )
        if replay_error is not None:
            return _golden_replay_failure_reward(task, replay_error)

        # Comparing the environments
        agent_db_hash = gold_environment.get_db_hash()
        user_db_hash = gold_environment.get_user_db_hash()
        predicted_agent_db_hash = predicted_environment.get_db_hash()
        predicted_user_db_hash = predicted_environment.get_user_db_hash()
        agent_db_match = agent_db_hash == predicted_agent_db_hash
        user_db_match = user_db_hash == predicted_user_db_hash
        if agent_db_match and user_db_match:
            db_reward = 1.0
            db_match = True
        else:
            db_reward = 0.0
            db_match = False

        db_check = DBCheck(db_match=db_match, db_reward=db_reward)

        # Run env assertions
        env_assertions = task.evaluation_criteria.env_assertions or []
        env_assertion_checks = []
        env_assertion_reward = 1.0
        for env_assertion in env_assertions:
            success = predicted_environment.run_env_assertion(
                env_assertion,
                raise_assertion_error=False,
            )
            res = EnvAssertionCheck(
                env_assertion=env_assertion,
                met=success,
                reward=1.0 if success else 0.0,
            )
            env_assertion_checks.append(res)
            env_assertion_reward *= res.reward

        reward = 1.0
        reward_breakdown = {}
        if RewardType.DB in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.DB] = db_reward
            reward *= db_reward
        if RewardType.ENV_ASSERTION in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.ENV_ASSERTION] = env_assertion_reward
            reward *= env_assertion_reward

        return RewardInfo(
            reward=reward,
            db_check=db_check,
            env_assertions=env_assertion_checks,
            reward_basis=task.evaluation_criteria.reward_basis,
            reward_breakdown=reward_breakdown,
        )
