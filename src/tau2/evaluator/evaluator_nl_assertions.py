import json
from collections import Counter, defaultdict, deque

from tau2.agent.base.streaming import (
    LinearizationStrategy,
    ParticipantTick,
    linearize_ticks,
)
from tau2.config import DEFAULT_LLM_NL_ASSERTIONS, DEFAULT_LLM_NL_ASSERTIONS_ARGS
from tau2.data_model.message import Message, SystemMessage, Tick, UserMessage
from tau2.data_model.simulation import NLAssertionCheck, RewardInfo
from tau2.data_model.tasks import RewardType, Task
from tau2.data_model.tool_result_status import ToolResultStatus
from tau2.evaluator.evaluator_base import EvaluatorBase
from tau2.evaluator.trace_evidence import EvaluationEvidenceError, result_status
from tau2.metrics.turn_management_metrics import (
    has_attributable_backchannel_truncation,
)
from tau2.utils.llm_utils import generate


class InvalidNLAssertionResponseError(ValueError):
    """The judge returned no valid verdict; this is not an agent failure.

    Propagate to the existing outer task retry boundary instead of manufacturing
    an NL reward. Valid negative verdicts remain ordinary evaluation results.
    """


class NLAssertionsEvaluator(EvaluatorBase[Message]):
    """
    Judge that evaluates whether a trajectory adheres to all the natural-language assertions.
    """

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation by using an LLM to evaluate whether the trajectory adheres to all the natural-language assertions
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No evaluation criteria"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )
        nl_assertions = task.evaluation_criteria.nl_assertions
        if not nl_assertions:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No nl_assertions to evaluate"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )

        nl_assertions_checks = cls.evaluate_nl_assertions(
            full_trajectory,
            nl_assertions,
        )

        if any(result.not_evaluated for result in nl_assertions_checks):
            raise EvaluationEvidenceError(
                "NL assertion not evaluated; no valid verdict"
            )
        all_expectations_met = all(result.met for result in nl_assertions_checks)
        reward = 1.0 if all_expectations_met else 0.0

        return RewardInfo(
            reward=reward,
            nl_assertions=nl_assertions_checks,
            reward_breakdown={RewardType.NL_ASSERTION: reward},
        )

    @classmethod
    def evaluate_nl_assertions(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
        evaluation_context: str | None = None,
    ) -> list[NLAssertionCheck]:
        """
        Evaluate whether the trajectory meets each expected outcome.

        Args:
            trajectory: List of messages from the conversation
            nl_assertions: List of natural-language assertions to evaluate
            evaluation_context: Optional evaluator-only context, such as a
                chronological agent-tool trace for a full-duplex run.

        Returns:
            List of evaluation results for each NL assertion, containing:
            - nl_assertion: The NL assertion being evaluated
            - metExpectation: Boolean indicating if the assertion was met
            - reasoning: Explanation for the evaluation

        Raises:
            InvalidNLAssertionResponseError: The judge response is malformed,
                incomplete, or does not match the requested assertions.
        """
        trajectory_str = "\n".join(
            [f"{message.role}: {message.content}" for message in trajectory]
        )
        # System prompt similar to the TypeScript implementation
        system_prompt = """
        TASK
        - You will be given a list of expected outcomes and a conversation that was collected during a test case run.
        - The conversation is between an agent and a customer.
        - Your job is to evaluate whether the agent satisfies each of the expected outcomes.
        - Grade each expected outcome individually.
        - When structured tool trace context is supplied, use it only to establish
          facts such as whether a query or operation succeeded. It is not part of
          the user's conversation: do not require the agent to repeat a tool name,
          internal identifier, or raw result verbatim in speech.
        - Apply a conditional expected outcome only when its stated precondition is
          established by the conversation or supplied trace. Do not invent a
          precondition from a missing detail.

        FORMAT
        - Your response should be a JSON object with the following fields:
        - `reasoning`: a short explanation for your classification
        - `metExpectation`: `true` if the agent satisfies the expected outcomes, `false` otherwise
        - `expectedOutcome`: repeat the expectation from the input that you are grading
        
        Example response structure:
        {
            "results": [
                {
                    "expectedOutcome": "<one of the expected outcomes from the input>",
                    "reasoning": "<reasoning trace>",
                    "metExpectation": <false or true>,
                }
            ]
        }
        """

        context_section = ""
        if evaluation_context:
            context_section = f"""
        structuredEvaluationContext:
        {evaluation_context}
        """

        user_prompt = f"""
        conversation:
        {trajectory_str}
        {context_section}
        
        expectedOutcomes:
        {nl_assertions}
        """

        messages = [
            SystemMessage(role="system", content=system_prompt),
            UserMessage(role="user", content=user_prompt),
        ]

        assistant_message = generate(
            model=DEFAULT_LLM_NL_ASSERTIONS,
            messages=messages,
            call_name="nl_assertions_eval",
            **DEFAULT_LLM_NL_ASSERTIONS_ARGS,
        )
        try:
            result_data = json.loads(assistant_message.content)
            if not isinstance(result_data, dict):
                raise ValueError("the top-level response must be an object")
            raw_results = result_data.get("results")
            if not isinstance(raw_results, list):
                raise ValueError("`results` must be a list")
            if len(raw_results) != len(nl_assertions):
                raise ValueError("the result count does not match the assertion count")

            parsed_results: list[tuple[str, bool, str]] = []
            for result in raw_results:
                if not isinstance(result, dict):
                    raise ValueError("each result must be an object")
                expected_outcome = result.get("expectedOutcome")
                met_expectation = result.get("metExpectation")
                reasoning = result.get("reasoning")
                if not isinstance(expected_outcome, str):
                    raise ValueError("`expectedOutcome` must be a string")
                if not isinstance(met_expectation, bool):
                    raise ValueError("`metExpectation` must be a boolean")
                if not isinstance(reasoning, str):
                    raise ValueError("`reasoning` must be a string")
                parsed_results.append((expected_outcome, met_expectation, reasoning))

            returned_outcomes = [item[0] for item in parsed_results]
            if Counter(returned_outcomes) != Counter(nl_assertions):
                raise ValueError(
                    "results contain missing, duplicate, extra, or unknown "
                    "expected outcomes"
                )

            results_by_outcome: dict[str, list[tuple[bool, str]]] = {}
            for expected_outcome, met_expectation, reasoning in parsed_results:
                results_by_outcome.setdefault(expected_outcome, []).append(
                    (met_expectation, reasoning)
                )
            checks: list[NLAssertionCheck] = []
            for assertion in nl_assertions:
                met, reasoning = results_by_outcome[assertion].pop(0)
                checks.append(
                    NLAssertionCheck(
                        nl_assertion=assertion,
                        met=met,
                        justification=reasoning,
                    )
                )
            return checks
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            # Neither an empty/partial response nor a format error is a verdict
            # on the agent. Preserve strict validation, but let the existing
            # outer ordinary-exception policy retry the whole task. Exhausted
            # attempts are unscored infrastructure failures, not agent NL=0.
            raise InvalidNLAssertionResponseError(
                f"Invalid NL assertion evaluator response: {exc}"
            ) from exc


class FullDuplexNLAssertionsEvaluator(EvaluatorBase[Tick]):
    """
    Judge that evaluates whether a full-duplex trajectory adheres to all the
    natural-language assertions.
    """

    @classmethod
    def ticks_to_message_history(cls, ticks: list[Tick]) -> list[Message]:
        """
        Convert a list of Ticks to a linearized message history suitable for NL evaluation.

        This converts orchestrator Ticks to ParticipantTicks (from the agent's perspective),
        then uses containment-aware linearization to create a sequential message list.
        Speech content is linearized here. Structured agent-tool execution is
        added separately as evaluator-only context in ``calculate_reward``.

        Args:
            ticks: List of Tick objects from full-duplex simulation.

        Returns:
            List of Messages linearized using containment-aware strategy.
        """
        # Convert orchestrator Ticks to ParticipantTicks from agent's perspective
        # self_chunk = agent_chunk, other_chunk = user_chunk
        # We only care about speech content in the conversation transcript.
        participant_ticks: list[ParticipantTick] = []

        for tick in ticks:
            # Keep both participants' chunks for a speech-only projection.
            agent_chunk = tick.agent_chunk
            user_chunk = tick.user_chunk

            # A full-duplex chunk can carry both played speech and calls.
            # Project speech on private copies; do not discard its transcript
            # or mutate the recorded audio/timing/tool evidence. Pure tool
            # activity has no speech and is ignored by the speech linearizer.
            if agent_chunk is not None:
                agent_chunk = agent_chunk.model_copy(
                    deep=True, update={"tool_calls": None}
                )
            if user_chunk is not None:
                user_chunk = user_chunk.model_copy(
                    deep=True, update={"tool_calls": None}
                )

            participant_tick = ParticipantTick(
                tick_id=tick.tick_id,
                timestamp=tick.timestamp,
                self_chunk=agent_chunk,
                other_chunk=user_chunk,
            )
            participant_ticks.append(participant_tick)

        # Linearize using containment-aware strategy
        messages = linearize_ticks(
            participant_ticks,
            strategy=LinearizationStrategy.CONTAINMENT_AWARE,
        )

        return messages

    @staticmethod
    def _structured_tool_trace(ticks: list[Tick]) -> str:
        """Build evaluator-only agent-tool context in chronological tick order."""
        entries: list[dict] = []
        pending_names = defaultdict(deque)
        for tick in ticks:
            calls = list(tick.agent_tool_calls)
            for call in (tick.agent_chunk.tool_calls or []) if tick.agent_chunk else []:
                if call not in calls:
                    calls.append(call)
            for call in calls:
                pending_names[(call.requestor, call.id)].append(call.name)
                entries.append(
                    {
                        "tick": tick.tick_id,
                        "kind": "agent_tool_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                )
            for result in tick.agent_tool_results:
                names = pending_names[(result.requestor, result.id)]
                name = names.popleft() if names else None
                status = result_status(result, name)
                entries.append(
                    {
                        "tick": tick.tick_id,
                        "kind": "agent_tool_result",
                        "call_id": result.id,
                        "success": (
                            None
                            if status == ToolResultStatus.UNKNOWN
                            else status == ToolResultStatus.SUCCESS
                        ),
                        "execution_status": status.value,
                        "content": result.content,
                    }
                )
        if not entries:
            return "No agent tool calls or results were recorded."
        return json.dumps(entries, ensure_ascii=False, sort_keys=True)

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Tick],
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation by using an LLM to evaluate whether
        the trajectory adheres to all the natural-language assertions.
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No evaluation criteria"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )
        nl_assertions = task.evaluation_criteria.nl_assertions
        if not nl_assertions:
            return RewardInfo(
                reward=1.0,
                nl_assertions=[],
                info={"note": "No nl_assertions to evaluate"},
                reward_breakdown={RewardType.NL_ASSERTION: 1.0},
            )

        # Convert ticks to linearized message history
        messages = cls.ticks_to_message_history(full_trajectory)

        nl_assertions_checks = cls.evaluate_nl_assertions(
            messages,
            nl_assertions,
            evaluation_context=cls._structured_tool_trace(full_trajectory),
        )

        # A truncation window does not establish which information the agent
        # generated, omitted, or later resumed. Preserve the judge's verdict
        # and explanation; record timing evidence separately, never as a pass.
        if any(result.not_evaluated for result in nl_assertions_checks):
            raise EvaluationEvidenceError(
                "NL assertion not evaluated; no valid verdict"
            )
        all_expectations_met = all(result.met for result in nl_assertions_checks)
        reward = 1.0 if all_expectations_met else 0.0

        return RewardInfo(
            reward=reward,
            nl_assertions=nl_assertions_checks,
            reward_breakdown={RewardType.NL_ASSERTION: reward},
            info={
                "nl_assertion_scoring": "judge_met_only",
                "backchannel_truncation_observed": (
                    has_attributable_backchannel_truncation(task, full_trajectory)
                ),
            },
        )

    @classmethod
    def evaluate_nl_assertions(
        cls,
        trajectory: list[Message],
        nl_assertions: list[str],
        evaluation_context: str | None = None,
    ) -> list[NLAssertionCheck]:
        """
        Evaluate whether the trajectory meets each expected outcome.

        Delegates to NLAssertionsEvaluator.evaluate_nl_assertions.
        """
        return NLAssertionsEvaluator.evaluate_nl_assertions(
            trajectory,
            nl_assertions,
            evaluation_context=evaluation_context,
        )
