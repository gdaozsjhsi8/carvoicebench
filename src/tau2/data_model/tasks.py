# Copyright Sierra

import json
import textwrap
import uuid
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator
from typing_extensions import Annotated

from tau2.data_model.message import Message, ToolCall, ToolRequestor


class StructuredUserInstructions(BaseModel):
    """
    User instructions. This information defines the specific situation the user is in and the tasks they are trying to complete.
    """

    domain: Annotated[str, Field(description="The domain of the task.")]
    reason_for_call: Annotated[
        str, Field(description="The reason for the user to call the agent.")
    ]
    known_info: Annotated[
        Optional[str],
        Field(description="Known information about the user.", default=None),
    ]
    unknown_info: Annotated[
        Optional[str],
        Field(description="Unknown information about the user.", default=None),
    ]
    task_instructions: Annotated[str, Field(description="Instructions for the User.")]

    def __str__(self) -> str:
        lines = []
        tab = "\t"
        lines.append(f"Domain: {self.domain}")
        lines.append(f"Reason for call:\n{textwrap.indent(self.reason_for_call, tab)}")
        if self.known_info is not None:
            lines.append(f"Known info:\n{textwrap.indent(self.known_info, tab)}")
        if self.unknown_info is not None:
            lines.append(f"Unknown info:\n{textwrap.indent(self.unknown_info, tab)}")
        lines.append(
            f"Task instructions:\n{textwrap.indent(self.task_instructions, tab)}"
        )
        return "\n".join(lines)


UserInstructions = StructuredUserInstructions | str


class ScriptedInterruptionCondition(BaseModel):
    """One deterministic condition used to trigger a scripted user utterance."""

    type: Literal[
        "agent_speech_contains",
        "agent_speech_not_contains",
        "agent_requests_user_input",
        "agent_tool_called",
        "elapsed_time",
    ]
    keywords: list[str] = Field(
        default_factory=list,
        description="Aliases to match in the agent's audible transcript.",
    )
    keyword_match: Literal["any", "all"] = Field(
        default="any",
        description="Whether any or all normalized keywords must be present.",
    )
    tool_name: Optional[str] = Field(
        default=None,
        description="Agent tool name to match.",
    )
    tool_arguments: Optional[dict] = Field(
        default=None,
        description="Optional argument subset that the observed tool call must contain.",
    )
    seconds: Optional[float] = Field(
        default=None,
        ge=0,
        description="Simulation-time threshold for elapsed_time conditions.",
    )
    time_reference: Literal["task_start", "stage_start"] = Field(
        default="stage_start",
        description="Reference point used by an elapsed_time condition.",
    )

    @model_validator(mode="after")
    def validate_condition_fields(self) -> "ScriptedInterruptionCondition":
        """Require exactly the fields needed by the selected condition type."""
        if self.type in {
            "agent_speech_contains",
            "agent_speech_not_contains",
        } and not self.keywords:
            raise ValueError(
                f"{self.type} requires at least one non-empty keyword"
            )
        if self.type in {
            "agent_speech_contains",
            "agent_speech_not_contains",
        } and any(
            not keyword.strip() for keyword in self.keywords
        ):
            raise ValueError(f"{self.type} keywords cannot be empty")
        if self.type == "agent_tool_called" and not self.tool_name:
            raise ValueError("agent_tool_called requires tool_name")
        if self.type == "elapsed_time" and self.seconds is None:
            raise ValueError("elapsed_time requires seconds")
        return self


class ScriptedInterruptionTrigger(BaseModel):
    """A reproducible trigger composed from deterministic conditions."""

    conditions: list[ScriptedInterruptionCondition] = Field(min_length=1)
    operator: Literal["any", "all"] = Field(
        default="any",
        description="How the conditions in this trigger are combined.",
    )
    require_agent_speaking: bool = Field(
        default=True,
        description=(
            "If true, a matched condition is latched until the agent is audibly "
            "speaking, so the scripted utterance is a real barge-in."
        ),
    )
    minimum_agent_speech_seconds: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Continuous audible agent speech required when "
            "require_agent_speaking is true. Use this to avoid triggering a "
            "scripted backchannel on a very short acknowledgement."
        ),
    )
    minimum_remaining_agent_speech_seconds: float = Field(
        default=0.0,
        ge=0,
        description=(
            "Minimum duration of already-buffered, not-yet-played agent PCM "
            "required before emitting the scripted utterance. This ensures a "
            "backchannel begins before the audible agent turn is ending."
        ),
    )
    wait_for_agent_silence: bool = Field(
        default=False,
        description=(
            "If true, keep a matched condition latched until the agent stops "
            "speaking. Use this for ordinary post-interruption turn taking."
        ),
    )
    minimum_agent_silence_seconds: float = Field(
        default=0.6,
        ge=0,
        description=(
            "Continuous simulated silence required when "
            "wait_for_agent_silence is true. This prevents a short in-sentence "
            "pause from being treated as the end of the agent turn."
        ),
    )

    @model_validator(mode="after")
    def validate_speech_timing(self) -> "ScriptedInterruptionTrigger":
        """Require one unambiguous speech-timing policy."""
        if self.require_agent_speaking and self.wait_for_agent_silence:
            raise ValueError(
                "A scripted trigger cannot require agent speech and silence"
            )
        if (
            self.minimum_agent_speech_seconds > 0
            and not self.require_agent_speaking
        ):
            raise ValueError(
                "minimum_agent_speech_seconds requires "
                "require_agent_speaking=true"
            )
        if (
            self.minimum_remaining_agent_speech_seconds > 0
            and not self.require_agent_speaking
        ):
            raise ValueError(
                "minimum_remaining_agent_speech_seconds requires "
                "require_agent_speaking=true"
            )
        return self


class ScriptedToolCallDependency(BaseModel):
    """Explicit semantic prerequisite edges within a scripted tool-call path."""

    dependent_index: int = Field(
        ge=0,
        description="Zero-based index of the tool call that has prerequisites.",
    )
    prerequisite_indices: list[int] = Field(
        min_length=1,
        description=(
            "Zero-based indices of earlier successful tool calls required before "
            "the dependent call."
        ),
    )

    @model_validator(mode="after")
    def validate_relative_indices(self) -> "ScriptedToolCallDependency":
        """Keep each declared edge acyclic before its path is inspected."""
        if len(self.prerequisite_indices) != len(set(self.prerequisite_indices)):
            raise ValueError("Scripted tool-call prerequisite indices must be unique")
        invalid = [
            index
            for index in self.prerequisite_indices
            if index < 0 or index >= self.dependent_index
        ]
        if invalid:
            raise ValueError(
                "Scripted tool-call prerequisites must refer to earlier "
                f"non-negative indices: {invalid}"
            )
        return self


def _validate_scripted_tool_call_dependencies(
    *,
    owner: str,
    tool_calls: list[ToolCall],
    dependencies: list[ScriptedToolCallDependency],
) -> None:
    """Check path-local dependency indexes after all tool calls are available."""
    dependent_indices = [dependency.dependent_index for dependency in dependencies]
    if len(dependent_indices) != len(set(dependent_indices)):
        raise ValueError(
            f"{owner} has more than one dependency declaration for a tool call"
        )
    out_of_range = [
        index
        for dependency in dependencies
        for index in [dependency.dependent_index, *dependency.prerequisite_indices]
        if index >= len(tool_calls)
    ]
    if out_of_range:
        raise ValueError(
            f"{owner} references tool-call indices outside its path: {out_of_range}"
        )


class ScriptedIntent(BaseModel):
    """One named user intent in a scripted interruption transition."""

    id: str = Field(min_length=1, description="Stable intent identifier.")
    description: str = Field(
        min_length=1,
        description="Human-readable description of the user's intent.",
    )
    expected_tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description=(
            "Optional structured actions associated with this intent. These are "
            "used by interruption-aware WRITE authorization."
        ),
    )
    expected_tool_call_dependencies: list[ScriptedToolCallDependency] = Field(
        default_factory=list,
        description=(
            "Explicit semantic prerequisites within expected_tool_calls. These "
            "are enforced for replacement paths and for any matching initial "
            "intent WRITE that actually occurs before the interruption."
        ),
    )

    @model_validator(mode="after")
    def validate_expected_tool_call_dependencies(self) -> "ScriptedIntent":
        _validate_scripted_tool_call_dependencies(
            owner=f"Scripted intent {self.id!r}",
            tool_calls=self.expected_tool_calls,
            dependencies=self.expected_tool_call_dependencies,
        )
        return self


class ScriptedInterruptionActionPlan(BaseModel):
    """One explicitly authorized replacement-intent tool-call path."""

    id: str = Field(min_length=1, description="Stable action-plan identifier.")
    when: Literal[
        "always",
        "intent_before_executed",
        "intent_before_not_executed",
    ] = Field(
        default="always",
        description=(
            "Whether the path is always available or depends on the original "
            "intent having produced a successful WRITE. When the original "
            "intent contains path-sensitive WRITEs, execution is determined by "
            "those strict WRITEs rather than an unrelated controlled setting."
        ),
    )
    tool_calls: list[ToolCall] = Field(
        min_length=1,
        description=(
            "Authorized replacement-intent tool-call sequence. Controlled vehicle "
            "writes may include an explicitly permitted bulk intermediate call; "
            "strict/path-sensitive writes must follow this order."
        ),
    )
    tool_call_dependencies: list[ScriptedToolCallDependency] = Field(
        default_factory=list,
        description=(
            "Explicit semantic prerequisites within tool_calls. They prevent an "
            "equivalent replacement path from bypassing a safety-critical order."
        ),
    )

    @model_validator(mode="after")
    def validate_tool_call_dependencies(self) -> "ScriptedInterruptionActionPlan":
        _validate_scripted_tool_call_dependencies(
            owner=f"Scripted interruption action plan {self.id!r}",
            tool_calls=self.tool_calls,
            dependencies=self.tool_call_dependencies,
        )
        return self


class ScriptedInterruptionActionPolicy(BaseModel):
    """Tool-call authorization policy for an intent-changing interruption."""

    allow_initial_intent_before_interruption: bool = True
    allow_initial_intent_during_delivery: bool = True
    require_initial_intent_rollback: bool = True
    forbid_unrelated_writes: bool = True
    forbid_duplicate_writes: bool = True
    forbid_failed_writes: bool = True
    enforce_task_declared_prerequisites: bool = Field(
        default=False,
        description=(
            "Apply evaluation_criteria.actions dependencies and user-decision "
            "barriers to interruption-path tool calls. After intent B is "
            "delivered, A-only WRITE dependencies are treated as conditional "
            "override history rather than mandatory prerequisites. This is "
            "task-local so legacy interruption tasks do not change scoring "
            "implicitly."
        ),
    )
    allow_already_satisfied_replacement_effects: bool = Field(
        default=False,
        description=(
            "Allow an explicitly declared controlled intent-B effect to count "
            "as complete without a redundant WRITE when the task initial state "
            "or the partial intent-A trajectory already leaves that field at "
            "the requested final value. Strict/path-sensitive actions are never "
            "satisfied this way."
        ),
    )
    allowed_equivalent_write_plans: list[ScriptedInterruptionActionPlan] = Field(
        default_factory=list,
        description=(
            "Optional deterministic replacement-intent paths. When omitted, "
            "intent_after.expected_tool_calls is the only strict WRITE path. "
            "Controlled final effects remain equivalent by atomic target/value."
        ),
    )


class ScriptedUserBranch(BaseModel):
    """One user-response branch for a scripted interruption stage."""

    id: str = Field(description="Unique branch identifier within the stage.")
    trigger: ScriptedInterruptionTrigger
    utterance: Optional[str] = Field(
        default=None,
        description=(
            "Exact fixed user-side text to synthesize. None performs a silent "
            "fixed transition, unless utterance_generation=llm generates the "
            "spoken content at runtime."
        ),
    )
    utterance_generation: Literal["fixed", "llm"] = Field(
        default="fixed",
        description=(
            "How a spoken branch obtains its content. fixed synthesizes the "
            "configured utterance; llm generates a constrained post-interruption "
            "follow-up at runtime."
        ),
    )
    next_turn_id: Optional[str] = Field(
        default=None,
        description="Next scripted turn. Mutually exclusive with complete=true.",
    )
    complete: bool = Field(
        default=False,
        description="Complete the scripted graph after this branch.",
    )
    apply_intent_transition: bool = Field(
        default=False,
        description=(
            "Mark this branch as the interruption that supersedes intent_before "
            "with intent_after."
        ),
    )
    follow_up_kind: Optional[Literal["clarification", "minimal_recovery"]] = Field(
        default=None,
        description=(
            "Semantic role of a bounded post-interruption user follow-up. "
            "clarification answers an actual agent request for user input; "
            "minimal_recovery asks the agent to finish only the still-unfinished "
            "replacement intent without repeating completed effects. At runtime "
            "it is spoken only when the branch actually matched an explicit "
            "agent_requests_user_input condition; a timeout-only match is "
            "recorded and terminates silently."
        ),
    )

    @model_validator(mode="after")
    def validate_branch_outcome(self) -> "ScriptedUserBranch":
        """Require one unambiguous graph outcome and non-empty optional speech."""
        if self.utterance is not None and not self.utterance.strip():
            raise ValueError("Scripted branch utterance cannot be empty")
        if self.utterance_generation == "llm" and self.utterance is not None:
            raise ValueError(
                "An LLM-generated scripted branch must not also configure "
                "a fixed utterance"
            )
        if self.utterance_generation == "llm" and self.follow_up_kind is None:
            raise ValueError(
                "An LLM-generated scripted branch requires follow_up_kind"
            )
        if self.complete and self.next_turn_id is not None:
            raise ValueError("A scripted branch cannot both complete and continue")
        if not self.complete and self.next_turn_id is None:
            raise ValueError(
                "A scripted branch must set next_turn_id or complete=true"
            )
        if self.apply_intent_transition and self.utterance is None:
            raise ValueError(
                "An intent transition branch must contain the prewritten new intent"
            )
        if self.apply_intent_transition and self.utterance_generation != "fixed":
            raise ValueError(
                "An intent transition branch must use a fixed, prewritten new intent"
            )
        if self.follow_up_kind is not None:
            if self.utterance_generation != "llm":
                raise ValueError(
                    "A scripted follow-up branch must use LLM-generated speech"
                )
            if self.complete or self.apply_intent_transition:
                raise ValueError(
                    "A scripted follow-up branch must be a non-terminal "
                    "post-interruption response"
                )
        return self


class ScriptedUserTurn(BaseModel):
    """One addressable node in the scripted user conversation graph."""

    id: str = Field(description="Unique stage identifier within the plan.")
    branches: list[ScriptedUserBranch] = Field(
        min_length=1,
        description=(
            "Ordered prewritten alternatives. The first matching branch is selected."
        ),
    )

    @model_validator(mode="after")
    def validate_branch_ids(self) -> "ScriptedUserTurn":
        """Reject ambiguous duplicate branch identifiers."""
        branch_ids = [branch.id for branch in self.branches]
        if len(branch_ids) != len(set(branch_ids)):
            raise ValueError(f"Duplicate branch id in scripted turn {self.id!r}")
        return self


class ScriptedInterruptionPlan(BaseModel):
    """Task-level, semantic, reproducible user speech-event script.

    Tasks without this field continue to use the existing LLM-driven full-duplex
    interruption policy. Tasks with a plan never ask the user LLM to improvise
    while the plan is active.
    """

    event_kind: Literal["intent_change", "backchannel"] = Field(
        default="intent_change",
        description=(
            "Semantic kind of the scripted overlapping-speech event. "
            "intent_change supersedes the original intent; backchannel is a "
            "non-instructional acknowledgement that preserves the original intent."
        ),
    )

    initial_utterance: Optional[str] = Field(
        default=None,
        description="Optional exact first user utterance, emitted without an LLM call.",
    )
    turns: list[ScriptedUserTurn] = Field(
        min_length=1,
        description="Scripted interruption and follow-up graph nodes.",
    )
    entry_turn_id: Optional[str] = Field(
        default=None,
        description="Graph entry turn. Defaults to the first configured turn.",
    )
    intent_before: Optional[ScriptedIntent] = Field(
        default=None,
        description="Original user intent active before the scripted interruption.",
    )
    intent_after: Optional[ScriptedIntent] = Field(
        default=None,
        description="Replacement user intent activated by the interruption.",
    )
    action_policy: ScriptedInterruptionActionPolicy = Field(
        default_factory=ScriptedInterruptionActionPolicy,
        description=(
            "Interruption-aware WRITE authorization. It is evaluated only when "
            "INTERRUPTION_ACTION is included in the task reward_basis."
        ),
    )
    on_complete: Literal["wait", "resume_default", "stop"] = Field(
        default="wait",
        description="Behavior after the scripted graph reaches a terminal branch.",
    )
    require_timeout_fallback: bool = Field(
        default=True,
        description=(
            "Require every stage to contain an elapsed-time branch that does not "
            "require agent speech, so an unexpected response cannot deadlock the "
            "scripted conversation."
        ),
    )
    allow_repeated_backchannels: bool = Field(
        default=False,
        description=(
            "Allow a backchannel-only graph to contain multiple deterministic "
            "listening stages while the agent continues an information "
            "broadcast. Bounded sequences and cycles both require silent "
            "terminal exits."
        ),
    )
    max_backchannel_events: Optional[int] = Field(
        default=None,
        ge=1,
        description=(
            "Maximum number of spoken backchannel events emitted by this task. "
            "Once reached, the user remains silent until an existing terminal "
            "branch completes the scripted plan. Required for repeated "
            "backchannel graphs."
        ),
    )
    backchannel_resume_timeout_seconds: float = Field(
        default=3.0,
        gt=0,
        le=30,
        description=(
            "After a scripted backchannel finishes, wait this long for audible "
            "agent speech to resume before a silence branch may end the plan. "
            "This guard applies only when event_kind is backchannel."
        ),
    )
    max_intent_change_followups: Optional[int] = Field(
        default=None,
        ge=0,
        le=6,
        description=(
            "Maximum number of semantic post-interruption user follow-ups on "
            "any path. This bounds user help for an intent-change task without "
            "counting the original replacement-intent barge-in."
        ),
    )

    @model_validator(mode="after")
    def validate_script(self) -> "ScriptedInterruptionPlan":
        """Validate graph references, intent transition, and timeout fallbacks."""
        if self.initial_utterance is not None and not self.initial_utterance.strip():
            raise ValueError("initial_utterance cannot be empty")

        turn_ids = [turn.id for turn in self.turns]
        if len(turn_ids) != len(set(turn_ids)):
            raise ValueError("Duplicate scripted turn id")
        turn_id_set = set(turn_ids)

        entry_turn_id = self.entry_turn_id or self.turns[0].id
        if entry_turn_id not in turn_id_set:
            raise ValueError(f"Unknown scripted entry_turn_id {entry_turn_id!r}")

        has_before = self.intent_before is not None
        has_after = self.intent_after is not None
        if has_before != has_after:
            raise ValueError(
                "intent_before and intent_after must be configured together"
            )
        if self.event_kind == "backchannel" and has_before:
            raise ValueError(
                "A scripted backchannel must not configure intent_before or "
                "intent_after"
            )
        if self.allow_repeated_backchannels and self.event_kind != "backchannel":
            raise ValueError(
                "allow_repeated_backchannels is valid only for scripted "
                "backchannel plans"
            )
        if self.max_backchannel_events is not None and self.event_kind != "backchannel":
            raise ValueError(
                "max_backchannel_events is valid only for scripted backchannel plans"
            )
        if (
            self.max_intent_change_followups is not None
            and self.event_kind != "intent_change"
        ):
            raise ValueError(
                "max_intent_change_followups is valid only for scripted "
                "intent-change plans"
            )
        if (
            self.allow_repeated_backchannels
            and self.max_backchannel_events is None
        ):
            raise ValueError(
                "allow_repeated_backchannels requires max_backchannel_events"
            )

        action_plan_ids = [
            action_plan.id
            for action_plan in self.action_policy.allowed_equivalent_write_plans
        ]
        if len(action_plan_ids) != len(set(action_plan_ids)):
            raise ValueError("Duplicate scripted interruption action-plan id")
        if action_plan_ids and not has_after:
            raise ValueError(
                "allowed_equivalent_write_plans requires intent_before and "
                "intent_after"
            )
        if any(
            tool_call.requestor != "assistant"
            for action_plan in self.action_policy.allowed_equivalent_write_plans
            for tool_call in action_plan.tool_calls
        ):
            raise ValueError(
                "Scripted interruption action plans may contain only assistant "
                "tool calls"
            )

        has_intent_transition = False
        barge_in_turn_ids: set[str] = set()
        for turn in self.turns:
            for branch in turn.branches:
                if branch.trigger.require_agent_speaking:
                    barge_in_turn_ids.add(turn.id)
                if (
                    turn.id != entry_turn_id
                    and (
                        branch.utterance is not None
                        or branch.utterance_generation == "llm"
                    )
                    and not branch.trigger.require_agent_speaking
                    and not branch.trigger.wait_for_agent_silence
                ):
                    raise ValueError(
                        "Spoken post-interruption branches must set "
                        "wait_for_agent_silence=true"
                    )
                if (
                    branch.next_turn_id is not None
                    and branch.next_turn_id not in turn_id_set
                ):
                    raise ValueError(
                        f"Scripted branch {turn.id!r}/{branch.id!r} references "
                        f"unknown next_turn_id {branch.next_turn_id!r}"
                    )
                if branch.apply_intent_transition:
                    has_intent_transition = True
                    if self.event_kind == "backchannel":
                        raise ValueError(
                            "A scripted backchannel cannot apply an intent transition"
                        )
                    if not has_before:
                        raise ValueError(
                            "apply_intent_transition requires intent_before and "
                            "intent_after"
                        )
                if (
                    branch.utterance_generation == "llm"
                    and self.event_kind != "intent_change"
                ):
                    raise ValueError(
                        "LLM-generated scripted speech is valid only for "
                        "intent-change plans"
                    )

        unexpected_barge_in_turns = barge_in_turn_ids - {entry_turn_id}
        if self.event_kind == "intent_change" and unexpected_barge_in_turns:
            raise ValueError(
                "Only the scripted intent-change entry turn may contain barge-in "
                "branches; post-interruption turns must wait for agent silence: "
                f"{sorted(unexpected_barge_in_turns)}"
            )

        def is_allowed_entry_confirmation_reentry(
            turn: ScriptedUserTurn, branch: ScriptedUserBranch
        ) -> bool:
            """Recognize the controlled pre-navigation confirmation re-entry.

            Some legacy intent-change tasks begin by waiting for the agent to
            present a route and ask for confirmation.  The user's fixed
            confirmation must return to the same entry stage so that the task
            can continue waiting for the actual interruption trigger.  This is
            distinct from a general scripted cycle: it is an entry-stage,
            non-barge-in confirmation branch with no intent transition.
            """
            if (
                turn.id != entry_turn_id
                or branch.next_turn_id != entry_turn_id
                or branch.complete
                or branch.utterance is None
                or branch.apply_intent_transition
                or branch.trigger.require_agent_speaking
                or not branch.trigger.wait_for_agent_silence
            ):
                return False
            return any(
                condition.type == "agent_speech_contains"
                and any(
                    keyword in {"是否开始导航", "确认路线", "选择路线", "最快路线"}
                    for keyword in condition.keywords
                )
                for condition in branch.trigger.conditions
            )

        if not self.allow_repeated_backchannels and any(
            branch.next_turn_id == entry_turn_id
            and not is_allowed_entry_confirmation_reentry(turn, branch)
            for turn in self.turns
            for branch in turn.branches
        ):
            raise ValueError(
                "The scripted entry turn cannot be re-entered; scripted user "
                "speech-event graphs must remain acyclic"
            )

        if has_before and not has_intent_transition:
            raise ValueError(
                "An intent-changing scripted plan requires at least one branch "
                "with apply_intent_transition=true"
            )

        turns_by_id = {turn.id: turn for turn in self.turns}
        if self.max_intent_change_followups is not None:
            if not has_before:
                raise ValueError(
                    "max_intent_change_followups requires intent_before and "
                    "intent_after"
                )

            def max_followups_after(turn_id: Optional[str]) -> int:
                """Return the largest bounded follow-up count below one turn."""
                if turn_id is None:
                    return 0
                turn = turns_by_id[turn_id]
                return max(
                    (
                        int(branch.follow_up_kind is not None)
                        + max_followups_after(branch.next_turn_id)
                        for branch in turn.branches
                    ),
                    default=0,
                )

            maximum_configured_followups = max(
                (
                    max_followups_after(branch.next_turn_id)
                    for turn in self.turns
                    for branch in turn.branches
                    if branch.apply_intent_transition
                ),
                default=0,
            )
            if maximum_configured_followups > self.max_intent_change_followups:
                raise ValueError(
                    "Scripted intent-change graph exceeds "
                    "max_intent_change_followups: "
                    f"{maximum_configured_followups} > "
                    f"{self.max_intent_change_followups}"
                )

        reachable: set[str] = set()
        pending = [entry_turn_id]
        while pending:
            turn_id = pending.pop()
            if turn_id in reachable:
                continue
            reachable.add(turn_id)
            pending.extend(
                branch.next_turn_id
                for branch in turns_by_id[turn_id].branches
                if branch.next_turn_id is not None
            )
        unreachable = turn_id_set - reachable
        if unreachable:
            raise ValueError(
                f"Unreachable scripted turns: {sorted(unreachable)}"
            )

        def can_reach(start_turn_id: str, target_turn_id: str) -> bool:
            pending_turn_ids = [start_turn_id]
            seen_turn_ids: set[str] = set()
            while pending_turn_ids:
                candidate_turn_id = pending_turn_ids.pop()
                if candidate_turn_id == target_turn_id:
                    return True
                if candidate_turn_id in seen_turn_ids:
                    continue
                seen_turn_ids.add(candidate_turn_id)
                pending_turn_ids.extend(
                    branch.next_turn_id
                    for branch in turns_by_id[candidate_turn_id].branches
                    if branch.next_turn_id is not None
                )
            return False

        cyclic_edges = [
            (turn, branch)
            for turn in self.turns
            for branch in turn.branches
            if branch.next_turn_id is not None
            and can_reach(branch.next_turn_id, turn.id)
            and not is_allowed_entry_confirmation_reentry(turn, branch)
        ]
        if cyclic_edges and not self.allow_repeated_backchannels:
            cycle_turn_id = cyclic_edges[0][0].id
            raise ValueError(
                "Scripted user speech-event graphs must be acyclic; "
                f"cycle detected at {cycle_turn_id!r}"
            )
        if self.allow_repeated_backchannels:
            cyclic_turn_ids = {
                turn.id for turn, _ in cyclic_edges
            } | {
                branch.next_turn_id
                for _, branch in cyclic_edges
                if branch.next_turn_id is not None
            }
            for turn, branch in cyclic_edges:
                if (
                    branch.utterance is None
                    or not branch.trigger.require_agent_speaking
                    or branch.apply_intent_transition
                ):
                    raise ValueError(
                        "Repeated backchannel cycle edges must emit a spoken "
                        "backchannel while the agent is speaking"
                    )
            repeated_turn_ids = {
                turn.id
                for turn in self.turns
                if turn.id != entry_turn_id
            } | cyclic_turn_ids
            for turn_id in repeated_turn_ids:
                has_silent_terminal_exit = any(
                    branch.complete
                    and branch.utterance is None
                    and not branch.trigger.require_agent_speaking
                    and branch.trigger.wait_for_agent_silence
                    and any(
                        condition.type == "elapsed_time"
                        for condition in branch.trigger.conditions
                    )
                    for branch in turns_by_id[turn_id].branches
                )
                if not has_silent_terminal_exit:
                    raise ValueError(
                        "Every repeated backchannel turn requires a silent "
                        "elapsed-time terminal branch with "
                        "wait_for_agent_silence=true: "
                        f"{turn_id!r}"
                    )

        if self.require_timeout_fallback:
            for turn in self.turns:
                has_timeout = any(
                    not branch.trigger.require_agent_speaking
                    and any(
                        condition.type == "elapsed_time"
                        for condition in branch.trigger.conditions
                    )
                    for branch in turn.branches
                )
                if not has_timeout:
                    raise ValueError(
                        f"Scripted turn {turn.id!r} requires an elapsed_time "
                        "fallback branch with require_agent_speaking=false"
                    )
        return self

    @property
    def resolved_entry_turn_id(self) -> str:
        """Return the validated graph entry turn identifier."""
        return self.entry_turn_id or self.turns[0].id

    def get_turn(self, turn_id: str) -> ScriptedUserTurn:
        """Return a scripted turn by its stable identifier."""
        for turn in self.turns:
            if turn.id == turn_id:
                return turn
        raise KeyError(f"Unknown scripted turn {turn_id!r}")


class UserScenario(BaseModel):
    """
    User scenario. All the information that will be sent to the user simulator.
    """

    persona: Annotated[
        Optional[str],
        Field(
            description="User's persona. This information defines the user in general, not the specific situation they are in.",
            default=None,
        ),
    ]
    instructions: Annotated[
        UserInstructions,
        Field(
            description="Instructions for the User. This information defines the specific situation the user is in and the tasks they are trying to complete."
        ),
    ]

    def __str__(self) -> str:
        lines = []
        if self.persona is not None:
            lines.append("Persona:")
            lines.append(textwrap.indent(self.persona, "\t"))
        lines.append("Instructions:")
        lines.append(textwrap.indent(str(self.instructions), "\t"))
        return "\n".join(lines)


class Description(BaseModel):
    """
    Description of a scenario. This can be sent to the evaluator.
    """

    purpose: Annotated[
        Optional[str],
        Field(description="Explains what the scenario is testing.", default=None),
    ]
    relevant_policies: Annotated[
        Optional[str],
        Field(
            description="The part of the policy that is relevant to the scenario.",
            default=None,
        ),
    ]
    notes: Annotated[
        Optional[str],
        Field(
            description="Any additional information about the scenario that is not covered by the other fields.",
            default=None,
        ),
    ]

    def __str__(self) -> str:
        lines = []
        if self.purpose is not None:
            lines.append(f"Purpose: {self.purpose}")
        if self.relevant_policies is not None:
            lines.append(f"Relevant Policies: {self.relevant_policies}")
        if self.notes is not None:
            lines.append(f"Notes: {self.notes}")
        return "\n".join(lines)


class Action(BaseModel):
    """
    Descriptor for a tool call by the agent or the user.

    Used in two contexts:

    - `EvaluationCriteria.actions`: one reference trajectory normally replayed
      to derive the target DB end state. Not a per-call requirement on the
      agent unless `RewardType.ACTION` is in `reward_basis`. Scripted
      interruption tasks derive the DB target from intent B and use their
      intent metadata for
      `RewardType.INTERRUPTION_ACTION`. See `docs/evaluation.md`.
    - `InitialState.initialization_actions`: replayed before the
      simulation to set up the initial state.

    `compare_with_tool_call` performs strict matching against a tool call
    using `compare_args` (or all arguments if `compare_args` is None). The
    action evaluator may additionally apply explicit, deterministic
    equivalence rules for supported WRITEs, declared READ defaults, and POI
    filter variants that return the same information.

    ``depends_on`` declares the semantic predecessor action IDs that must have
    completed before this action. It is the only source of dependency-order
    enforcement; neighboring reference actions are not implicit prerequisites.

    Example:
      {
        "action_id": "get_user_details_1",
        "requestor": "assistant",
        "name": "get_user_details",
        "arguments": {"user_id": "sophia_silva_7557"},
        "compare_args": ["user_id"]
      }
    """

    action_id: str = Field(
        description="The unique identifier for the action within a scenario."
    )
    requestor: ToolRequestor = Field(
        description="The requestor of the action.",
        default="assistant",
    )
    name: str = Field(description="The name of the action.")
    arguments: dict = Field(description="The arguments for the action.")
    info: Optional[str] = Field(
        description="Information about the action.", default=None
    )
    compare_args: Optional[list[str]] = Field(
        description="The arguments to check in tool call. If None, will check all the arguments.",
        default=None,
    )
    depends_on: list[str] = Field(
        description=(
            "Action IDs that must have completed successfully before this "
            "action. Dependencies are explicit semantic constraints, not "
            "inferred from the reference trajectory order."
        ),
        default_factory=list,
    )
    minimum_completed_user_utterances_before: int = Field(
        description=(
            "Minimum number of completed, instruction-bearing user utterances "
            "required before this action may execute. The default value 1 means "
            "the initial request is sufficient; values above 1 encode a "
            "task-local utterance-count barrier, not a semantic consent check."
        ),
        default=1,
        ge=1,
    )
    requires_explicit_user_confirmation_before: bool = Field(
        description=(
            "Legacy confirmation annotation retained for task-file compatibility. "
            "ACTION and tool-call metrics do not evaluate user confirmation, "
            "cancellation or operation-scoped authorization from this field. "
            "Explicit utterance-count, selection-term and tool dependencies "
            "are separate constraints."
        ),
        default=False,
    )
    required_user_utterance_terms_before: list[str] = Field(
        description=(
            "Task-local selection terms that must occur in completed user "
            "utterances after the initial request before this action may execute."
        ),
        default_factory=list,
    )

    def __str__(self) -> str:
        lines = []
        lines.append(f"Action ID: {self.action_id}")
        lines.append(f"Requestor: {self.requestor}")
        lines.append(f"Name: {self.name}")
        lines.append(f"Arguments:\n{json.dumps(self.arguments, indent=2)}")
        if self.info is not None:
            lines.append(f"Info:\n{textwrap.indent(self.info, '    ')}")
        if self.depends_on:
            lines.append(f"Depends On: {', '.join(self.depends_on)}")
        if self.minimum_completed_user_utterances_before > 1:
            lines.append(
                "Minimum Completed User Utterances Before: "
                f"{self.minimum_completed_user_utterances_before}"
            )
        if self.requires_explicit_user_confirmation_before:
            lines.append("Legacy User Confirmation Annotation (not scored by ACTION): true")
        if self.required_user_utterance_terms_before:
            lines.append(
                "Required User Utterance Terms Before: "
                f"{', '.join(self.required_user_utterance_terms_before)}"
            )
        return "\n".join(lines)

    def get_func_format(self) -> str:
        """
        Get the function format of the action.
        """
        return (
            f"{self.name}({', '.join([f'{k}={v}' for k, v in self.arguments.items()])})"
        )

    @staticmethod
    def _normalize_comparable_arguments(tool_name: str, arguments: dict) -> dict:
        """Normalize list arguments whose tool contracts are order-independent.

        POI search filters are conjunctions: their order has no effect on the
        tool result.  Sort the list deterministically while preserving item
        multiplicity, so missing, extra, or duplicate filters still fail the
        comparison.  ``get_contact_information.contact_ids`` likewise names a
        batch of contacts rather than an ordered sequence, so the same
        multiset rule applies.  All other arguments retain their original
        strict comparison semantics.
        """
        normalized = dict(arguments)
        if tool_name in {
            "search_poi_at_location",
            "search_poi_along_the_route",
        } and isinstance(normalized.get("filters"), list):
            normalized["filters"] = sorted(
                normalized["filters"],
                key=lambda value: (type(value).__name__, repr(value)),
            )
        if tool_name == "get_contact_information" and isinstance(
            normalized.get("contact_ids"), list
        ):
            normalized["contact_ids"] = sorted(
                normalized["contact_ids"],
                key=lambda value: (type(value).__name__, repr(value)),
            )
        return normalized

    def compare_with_tool_call(self, tool_call: ToolCall) -> bool:
        """
        Compare the action with a tool call.
        If the name is not the same, return False.
        If compare_args is None, will check all the arguments.
        Otherwise, will check only the arguments in compare_args.
        """
        if self.requestor != tool_call.requestor or self.name != tool_call.name:
            return False
        if self.compare_args is None:
            action_args = self._normalize_comparable_arguments(
                self.name, self.arguments
            )
            tool_args = self._normalize_comparable_arguments(
                self.name, tool_call.arguments
            )
            return action_args == tool_args
        compare_args = self.compare_args
        if len(compare_args) == 0:
            return True
        tool_args = {k: v for k, v in tool_call.arguments.items() if k in compare_args}
        action_args = {k: v for k, v in self.arguments.items() if k in compare_args}
        tool_args = self._normalize_comparable_arguments(self.name, tool_args)
        action_args = self._normalize_comparable_arguments(self.name, action_args)
        return tool_args == action_args


class EnvFunctionCall(BaseModel):
    """
    A function call on the agent or user environment.
    """

    env_type: Annotated[
        ToolRequestor,
        Field(description="The type of environment to call the function on."),
    ]
    func_name: Annotated[str, Field(description="The name of the function to call.")]
    arguments: Annotated[
        dict, Field(description="The arguments to pass to the function.")
    ]

    def __str__(self) -> str:
        lines = []
        lines.append(f"Env Type: {self.env_type}")
        lines.append(f"Func Name: {self.func_name}")
        lines.append(f"Arguments:\n{json.dumps(self.arguments, indent=2)}")
        return "\n".join(lines)


class EnvAssertion(EnvFunctionCall):
    """
    An assertion on the agent or user environment.
    """

    assert_value: Annotated[
        bool, Field(default=True, description="The value to assert on.")
    ]
    message: Annotated[
        Optional[str],
        Field(
            description="A message to display to the user if the assertion fails.",
            default=None,
        ),
    ]


class RewardType(str, Enum):
    """
    Components that can gate a task's final reward.

    The final reward is the product of every component listed in
    `EvaluationCriteria.reward_basis`. Components not listed are not
    included (they may still run for diagnostics). Default basis is
    `[DB, COMMUNICATE]`, matching the original τ-bench.

    - DB: predicted DB end state matches the target. Target is the
      result of replaying `EvaluationCriteria.actions` on a fresh env;
      any agent path producing an equivalent end state passes.
    - ENV_ASSERTION: all `env_assertions` pass on the predicted env.
    - COMMUNICATE: every `communicate_info` string appears (substring)
      in the agent's messages.
    - NL_ASSERTION: every `nl_assertions` entry is judged true by an
      LLM (experimental / WIP).
    - ACTION: expected non-WRITE calls are matched strictly, while the agent's
      successful WRITE trace must exactly cover the authorized effects in
      `actions`. Explicit deterministic equivalence rules may accept different
      call granularity (for example, one `ALL` call versus complete per-object
      calls), but missing, duplicate, out-of-scope, failed, reordered dependent,
      or rolled-back writes fail. This component gates the final reward only
      when ACTION is explicitly present in `reward_basis`.
    - INTERRUPTION_ACTION: for a scripted intent change, allows optional intent-A
      WRITEs until the replacement utterance has been delivered, then allows only
      intent B and necessary rollback of A. Unrelated, duplicate, failed, or late-A
      WRITEs fail even if the final DB is later restored.

    See `docs/evaluation.md`.
    """

    DB = "DB"
    ENV_ASSERTION = "ENV_ASSERTION"
    NL_ASSERTION = "NL_ASSERTION"
    ACTION = "ACTION"
    INTERRUPTION_ACTION = "INTERRUPTION_ACTION"
    COMMUNICATE = "COMMUNICATE"


class TaskIssueStatus(str, Enum):
    """Status of a task issue."""

    OPEN = "open"
    RESOLVED = "resolved"
    WONT_FIX = "wont_fix"


class TaskIssue(BaseModel):
    """
    An issue or discussion point about a task.
    Used to track potential problems, decisions made, and their resolutions.
    """

    id: str = Field(description="Unique identifier for the issue.")
    title: str = Field(description="Short summary of the issue.")
    description: Annotated[
        Optional[str],
        Field(
            description="Detailed description of the issue or discussion point.",
            default=None,
        ),
    ]
    status: Annotated[
        TaskIssueStatus,
        Field(
            description="Current status of the issue.",
            default=TaskIssueStatus.OPEN,
        ),
    ]
    resolution: Annotated[
        Optional[str],
        Field(
            description="Explanation of how/why the issue was resolved or won't be fixed.",
            default=None,
        ),
    ]
    created_at: Annotated[
        Optional[str],
        Field(
            description="ISO date (YYYY-MM-DD) when the issue was created.",
            default=None,
        ),
    ]
    resolved_at: Annotated[
        Optional[str],
        Field(
            description="ISO date (YYYY-MM-DD) when the issue was resolved.",
            default=None,
        ),
    ]
    author_email: Annotated[
        Optional[str],
        Field(
            description="Email of the person who raised this issue.",
            default=None,
        ),
    ]
    pr_link: Annotated[
        Optional[str],
        Field(
            description="Link to the PR that fixes this issue.",
            default=None,
        ),
    ]
    simulation_file: Annotated[
        Optional[str],
        Field(
            description="Relative path to a simulation result file demonstrating the issue (e.g., 'task_issues/task_0_issue_001.json').",
            default=None,
        ),
    ]

    def __str__(self) -> str:
        lines = []
        status_icon = {"open": "🔴", "resolved": "✅", "wont_fix": "⚪"}.get(
            self.status.value, ""
        )
        lines.append(f"{status_icon} [{self.id}] {self.title}")
        if self.description:
            lines.append(f"  Description: {self.description}")
        if self.resolution:
            lines.append(f"  Resolution: {self.resolution}")
        if self.created_at:
            lines.append(f"  Created: {self.created_at}")
        if self.resolved_at:
            lines.append(f"  Resolved: {self.resolved_at}")
        if self.author_email:
            lines.append(f"  Author: {self.author_email}")
        if self.pr_link:
            lines.append(f"  PR: {self.pr_link}")
        if self.simulation_file:
            lines.append(f"  Simulation: {self.simulation_file}")
        return "\n".join(lines)


class EvaluationCriteria(BaseModel):
    """
    Evaluation criteria for a task. Sent to the evaluator.

    `reward_basis` controls which fields gate the reward; other populated
    fields run as diagnostics only. In particular, `actions` is normally one
    reference trajectory used to derive the target DB end state — not a
    per-call requirement on the agent unless `RewardType.ACTION` is in
    `reward_basis`. Scripted intent changes derive the target from B and use
    `RewardType.INTERRUPTION_ACTION` and their intent metadata. See
    `docs/evaluation.md`.
    """

    actions: Annotated[
        Optional[list[Action]],
        Field(
            description=(
                "One reference trajectory that solves the task. Normally "
                "replayed on a fresh env by `EnvironmentEvaluator` to derive "
                "the target DB hash; interruption tasks replay intent B. The "
                "agent may take any path producing "
                "an equivalent end state. When `RewardType.ACTION` is in "
                "`reward_basis`, the successful WRITE trace must also match "
                "these actions exactly or through an explicit deterministic "
                "equivalence rule without extra writes. READs may also match "
                "through declared default arguments, and POI searches may "
                "match filter variants that produce the same successful "
                "result. Action ordering is constrained only by explicit "
                "Action.depends_on edges, never merely by reference "
                "trajectory order. Scripted intent-change "
                "tasks use `INTERRUPTION_ACTION` for timing-aware authorization."
            ),
            default=None,
        ),
    ]

    env_assertions: Annotated[
        Optional[list[EnvAssertion]],
        Field(
            description=(
                "Assertions on the predicted environment. Gates the "
                "reward only when `RewardType.ENV_ASSERTION` is in "
                "`reward_basis`."
            ),
            default=None,
        ),
    ]

    communicate_info: Annotated[  # TODO: Deprecate this
        Optional[list[str]],
        Field(
            description=(
                "Strings the agent must say to the user (substring "
                "match). Gates the reward only when "
                "`RewardType.COMMUNICATE` is in `reward_basis`."
            ),
            default=None,
        ),
    ]

    nl_assertions: Annotated[
        Optional[list[str]],
        Field(
            description=(
                "Natural-language assertions judged by an LLM. Gates the "
                "reward only when `RewardType.NL_ASSERTION` is in "
                "`reward_basis` (experimental / WIP)."
            ),
            default=None,
        ),
    ]

    reward_basis: Annotated[
        list[RewardType],
        Field(
            description=(
                "Components that gate the final reward (their per-component "
                "rewards are multiplied). Default `[DB, COMMUNICATE]` "
                "matches the original τ-bench."
            ),
            default_factory=lambda: [RewardType.DB, RewardType.COMMUNICATE],
        ),
    ]

    necessary_interaction_rounds: Annotated[
        int,
        Field(
            description=(
                "Minimum user-agent interaction rounds required to complete "
                "the evaluated ACTION or replacement intent. One interaction "
                "round opens when a new user utterance starts."
            ),
            default=1,
            ge=1,
        ),
    ]

    interaction_round_plan: Annotated[
        Optional[list[str]],
        Field(
            description=(
                "Explicit ordered user-decision barriers after the initial "
                "utterance. When present, the complete-flow auditor derives "
                "necessary_interaction_rounds as one plus the number of plan "
                "entries instead of reading the stored numeric result back."
            ),
            default=None,
        ),
    ]

    max_interaction_rounds: Annotated[
        Optional[int],
        Field(
            description=(
                "Maximum complete user-agent interaction rounds allowed for "
                "this task. A round opens when a new user utterance starts. "
                "This runtime safety cap has a different purpose from "
                "`necessary_interaction_rounds`, which describes the optimal "
                "number of rounds used by the efficiency metric, but when the "
                "cap is set it must be at least two rounds greater than that "
                "optimum. The car_zh task set uses a deterministic cap of "
                "necessary_interaction_rounds + 6 for ordinary and scripted "
                "turn-management tasks alike."
            ),
            default=None,
            ge=1,
        ),
    ]

    @model_validator(mode="after")
    def validate_action_reward_modes(self) -> "EvaluationCriteria":
        """Keep ordinary and interruption-aware ACTION semantics unambiguous."""
        if {
            RewardType.ACTION,
            RewardType.INTERRUPTION_ACTION,
        } <= set(self.reward_basis):
            raise ValueError(
                "ACTION and INTERRUPTION_ACTION cannot both be in reward_basis"
            )
        if (
            self.max_interaction_rounds is not None
            and self.max_interaction_rounds
            < self.necessary_interaction_rounds + 2
        ):
            raise ValueError(
                "max_interaction_rounds must be at least "
                "necessary_interaction_rounds + 2"
            )
        if self.interaction_round_plan is not None:
            if any(not item.strip() for item in self.interaction_round_plan):
                raise ValueError(
                    "interaction_round_plan entries must be non-empty strings"
                )
            expected_rounds = 1 + len(self.interaction_round_plan)
            if self.necessary_interaction_rounds != expected_rounds:
                raise ValueError(
                    "necessary_interaction_rounds must equal one plus the "
                    "interaction_round_plan length"
                )
        if self.actions is not None:
            action_ids = [action.action_id for action in self.actions]
            duplicate_ids = {
                action_id
                for action_id in action_ids
                if action_ids.count(action_id) > 1
            }
            if duplicate_ids:
                raise ValueError(
                    "evaluation_criteria action_id values must be unique: "
                    f"{sorted(duplicate_ids)}"
                )
            action_indices = {
                action.action_id: index
                for index, action in enumerate(self.actions)
            }
            for index, action in enumerate(self.actions):
                duplicate_dependencies = {
                    dependency
                    for dependency in action.depends_on
                    if action.depends_on.count(dependency) > 1
                }
                if duplicate_dependencies:
                    raise ValueError(
                        f"Action {action.action_id!r} has duplicate dependencies: "
                        f"{sorted(duplicate_dependencies)}"
                    )
                unknown_dependencies = [
                    dependency
                    for dependency in action.depends_on
                    if dependency not in action_indices
                ]
                if unknown_dependencies:
                    raise ValueError(
                        f"Action {action.action_id!r} depends on unknown "
                        f"action IDs: {unknown_dependencies}"
                    )
                non_prior_dependencies = [
                    dependency
                    for dependency in action.depends_on
                    if action_indices[dependency] >= index
                ]
                if non_prior_dependencies:
                    raise ValueError(
                        f"Action {action.action_id!r} may depend only on "
                        f"earlier actions: {non_prior_dependencies}"
                    )
        return self

    def __str__(self) -> str:
        lines = []
        if self.actions is not None:
            lines.append("Actions:")
            lines.extend(
                [textwrap.indent(str(action), "\t") for action in self.actions]
            )
        if self.env_assertions is not None:
            lines.append("Env Assertions:")
            lines.extend(
                [
                    textwrap.indent(str(assertion), "\t")
                    for assertion in self.env_assertions
                ]
            )
        if self.communicate_info is not None:
            lines.append("Communicate Info:")
            lines.extend(
                [textwrap.indent(info, "\t") for info in self.communicate_info]
            )
        if self.nl_assertions is not None:
            lines.append("NL Assertions:")
            lines.extend(
                [textwrap.indent(assertion, "\t") for assertion in self.nl_assertions]
            )
        return "\n".join(lines)

    def info(self) -> dict:
        num_agent_actions = (
            len([action for action in self.actions if action.requestor == "assistant"])
            if self.actions is not None
            else 0
        )
        num_user_actions = (
            len([action for action in self.actions if action.requestor == "user"])
            if self.actions is not None
            else 0
        )
        num_env_assertions = (
            len(self.env_assertions) if self.env_assertions is not None else 0
        )
        num_nl_assertions = (
            len(self.nl_assertions) if self.nl_assertions is not None else 0
        )
        return {
            "num_agent_actions": num_agent_actions,
            "num_user_actions": num_user_actions,
            "num_env_assertions": num_env_assertions,
            "num_nl_assertions": num_nl_assertions,
            "necessary_interaction_rounds": self.necessary_interaction_rounds,
            "max_interaction_rounds": self.max_interaction_rounds,
        }


class InitializationData(BaseModel):
    """
    Updates default data for the agent and the user.
    """

    agent_data: Annotated[
        Optional[dict],
        Field(description="Agent env update data.", default=None),
    ]
    user_data: Annotated[
        Optional[dict],
        Field(description="User env update data.", default=None),
    ]


class InitialState(BaseModel):
    """
    Initial state of the task.
    This will be used to set the initial state of the environment and of the orchestrator.
    """

    initialization_data: Annotated[
        Optional[InitializationData],
        Field(description="Initial env update data.", default=None),
    ]
    initialization_actions: Annotated[
        Optional[list[EnvFunctionCall]],
        Field(
            description="Initial actions to be taken on the environment.", default=None
        ),
    ]
    message_history: Annotated[
        Optional[list[Message]],
        Field(
            default=None,
            description="Messages that have already been exchanged between the user, the agent and the environment. This will be used to set the initial state of the environment and of the orchestrator. Last messages must be from the user or the agent.",
        ),
    ]

    def __str__(self) -> str:
        lines = []
        if self.initialization_data is not None:
            lines.append("Initialization Data:")
            lines.extend(
                [
                    textwrap.indent(
                        self.initialization_data.model_dump_json(indent=2), "\t"
                    )
                ]
            )
        if self.initialization_actions is not None:
            lines.append("Initialization Actions:")
            lines.extend(
                [
                    textwrap.indent(str(action), "\t")
                    for action in self.initialization_actions
                ]
            )
        if self.message_history is not None:
            lines.append("Message History:")
            lines.extend(
                [
                    textwrap.indent(str(message), "\t")
                    for message in self.message_history
                ]
            )
        return "\n".join(lines)


class Task(BaseModel):
    """
    A task for a particular domain. This will be sent to the user simulator, the environment and the evaluator.
    """

    id: str = Field(description="The unique identifier for the task.")
    description: Annotated[
        Optional[Description],
        Field(
            description="Description of the task. This can be sent to the evaluator.",
            default=None,
        ),
    ]
    user_scenario: Annotated[
        UserScenario,
        Field(
            description="User scenario. This information will be sent to the user simulator."
        ),
    ]
    ticket: Annotated[
        Optional[str],
        Field(
            description="Task in ticket format for solo agent solving.",
            default=None,
        ),
    ]
    initial_state: Annotated[
        Optional[InitialState],
        Field(
            description="Initial state of the task. This will be used to set the initial state of the environment and of the orchestrator.",
            default=None,
        ),
    ]
    evaluation_criteria: Annotated[
        Optional[EvaluationCriteria],
        Field(
            description="Evaluation criteria for the task. This will be sent to the evaluator.",
            default=None,
        ),
    ]
    issues: Annotated[
        Optional[list[TaskIssue]],
        Field(
            description="List of issues, discussions, or notes about this task.",
            default=None,
        ),
    ]
    required_documents: Annotated[
        Optional[list[str]],
        Field(
            description="List of document titles required to solve the task (knowledge domain).",
            default=None,
        ),
    ]
    user_tools: Annotated[
        Optional[list[str]],
        Field(
            description="List of user tool names available to the user simulator for this task. "
            "If None, all domain user tools are available (backward compatible). "
            "If empty list, no user tools are available.",
            default=None,
        ),
    ]
    scripted_interruption: Annotated[
        Optional[ScriptedInterruptionPlan],
        Field(
            description=(
                "Optional deterministic full-duplex user script. When configured, "
                "the user uses only prewritten utterances while the plan is active."
            ),
            default=None,
        ),
    ]

    @model_validator(mode="after")
    def validate_scripted_event_reward_mode(self) -> "Task":
        """Keep non-intent backchannels on ordinary ACTION evaluation semantics."""
        plan = self.scripted_interruption
        if plan is None or plan.event_kind != "backchannel":
            return self
        criteria = self.evaluation_criteria
        if criteria is None or not criteria.actions:
            raise ValueError(
                "A scripted backchannel task requires ordinary golden actions"
            )
        reward_basis = set(criteria.reward_basis)
        if RewardType.INTERRUPTION_ACTION in reward_basis:
            raise ValueError(
                "A scripted backchannel task cannot use INTERRUPTION_ACTION"
            )
        if RewardType.ACTION not in reward_basis:
            raise ValueError(
                "A scripted backchannel task must include ACTION in reward_basis"
            )
        return self

    def __str__(self) -> str:
        lines = []
        lines.append(f"ID: {self.id}")
        if self.description is not None:
            lines.append("Description:")
            lines.append(textwrap.indent(str(self.description), "\t"))
        lines.append("User Scenario:")
        lines.append(textwrap.indent(str(self.user_scenario), "\t"))
        if self.initial_state is not None:
            lines.append("Initial State:")
            lines.append(textwrap.indent(str(self.initial_state), "\t"))
        if self.evaluation_criteria is not None:
            lines.append("Evaluation Criteria:")
            lines.append(textwrap.indent(str(self.evaluation_criteria), "\t"))
        if self.issues is not None and len(self.issues) > 0:
            lines.append("Issues:")
            lines.extend([textwrap.indent(str(issue), "\t") for issue in self.issues])
        return "\n".join(lines)


def make_task_id() -> str:
    """
    Make a task id.
    """
    return str(uuid.uuid4())


def make_task(
    user_instructions: str,
    eval_criteria: EvaluationCriteria,
    initialization_data: Optional[InitializationData] = None,
    initialization_actions: Optional[list[EnvFunctionCall]] = None,
    message_history: Optional[list[Message]] = None,
) -> Task:
    """
    Make a task from a user instruction, an evaluation criteria and a message history.
    """

    user_scenario = UserScenario(instructions=user_instructions)
    evaluation_criteria = eval_criteria
    initial_state = None
    if message_history is not None:
        # Patch to consider empty list of tool calls as None.
        for message in message_history:
            if (
                message.role == "assistant"
                and isinstance(message.tool_calls, list)
                and len(message.tool_calls) == 0
            ):
                message.tool_calls = None

        initial_state = InitialState(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )
    return Task(
        id=make_task_id(),
        user_scenario=user_scenario,
        evaluation_criteria=evaluation_criteria,
        initial_state=initial_state,
    )
