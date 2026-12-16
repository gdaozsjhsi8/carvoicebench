"""Provider-neutral response/turn state used by full-duplex adapters.

The realtime providers expose different event names, but the simulation needs a
single ownership model for a session, user turn, response, output item and
tool call.  This module deliberately contains no provider or simulator
semantics: it only tracks identifiers and terminal state.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ResponseStateMachine:
    """Track ownership of realtime turns without leaking simulator labels."""

    session_generation: int = 0
    next_user_turn_id: int = 0
    next_response_generation: int = 0
    active_user_turn_id: Optional[int] = None
    active_response_id: Optional[str] = None
    active_response_generation: Optional[int] = None
    active_item_id: Optional[str] = None
    active_content_index: Optional[int] = None
    response_state: str = "idle"
    superseded_response_ids: set[str] = field(default_factory=set)
    invalid_response_ids: set[str] = field(default_factory=set)
    invalid_response_generations: set[int] = field(default_factory=set)
    retired_tool_call_ids: set[str] = field(default_factory=set)
    delivered_tool_call_ids: set[str] = field(default_factory=set)
    tool_call_context: dict[
        str, tuple[int, Optional[str], Optional[str], Optional[int]]
    ] = field(default_factory=dict)

    def start_session(self) -> int:
        """Start a new provider session and invalidate all old identifiers."""
        self.session_generation += 1
        self.next_user_turn_id = 0
        self.next_response_generation = 0
        self.active_user_turn_id = None
        self.active_response_id = None
        self.active_response_generation = None
        self.active_item_id = None
        self.active_content_index = None
        self.response_state = "idle"
        self.superseded_response_ids.clear()
        self.invalid_response_ids.clear()
        self.invalid_response_generations.clear()
        self.retired_tool_call_ids.clear()
        self.delivered_tool_call_ids.clear()
        self.tool_call_context.clear()
        return self.session_generation

    def clear_runtime(self) -> None:
        """Clear identifiers owned by a disconnected/failed runtime.

        Keep ``session_generation`` intact so queued asynchronous callbacks
        from the old runtime cannot become current again.  This is different
        from :meth:`start_session`, which starts a new provider session.
        """
        self.active_user_turn_id = None
        self.active_response_id = None
        self.active_response_generation = None
        self.active_item_id = None
        self.active_content_index = None
        self.response_state = "idle"
        self.superseded_response_ids.clear()
        self.invalid_response_ids.clear()
        self.invalid_response_generations.clear()
        self.retired_tool_call_ids.update(self.tool_call_context)
        self.tool_call_context.clear()

    def invalidate_session(self) -> int:
        """Invalidate the current provider session without starting a new one."""
        self.session_generation += 1
        self.clear_runtime()
        return self.session_generation

    def start_user_turn(self) -> int:
        """Return the stable ID for the current server-detected user turn."""
        if self.active_user_turn_id is None:
            self.next_user_turn_id += 1
            self.active_user_turn_id = self.next_user_turn_id
        return self.active_user_turn_id

    def finish_user_turn(self) -> None:
        self.active_user_turn_id = None

    def start_response(self, response_id: Optional[str]) -> None:
        """Install a response ID; a missing ID does not erase a known one."""
        response_is_active = self.response_state == "active"
        previous_generation = self.active_response_generation
        previous_response_id = self.active_response_id
        # A new explicit provider response is an ownership transition.  Do
        # not leave tool calls from the previous generation apparently live;
        # adapters may receive the new response before the old terminal event.
        if (
            response_is_active
            and response_id is not None
            and previous_response_id is not None
            and response_id != previous_response_id
        ):
            if previous_generation is not None:
                self.invalid_response_generations.add(previous_generation)
            self.retired_tool_call_ids.update(
                call_id
                for call_id, context in self.tool_call_context.items()
                if context[3] == previous_generation
            )
            if previous_response_id is not None:
                self.superseded_response_ids.add(previous_response_id)
        if not response_is_active:
            self.next_response_generation += 1
            self.active_response_generation = self.next_response_generation
        if response_id is not None:
            if (
                self.active_response_id is not None
                and response_id != self.active_response_id
            ):
                self.next_response_generation += 1
                self.active_response_generation = self.next_response_generation
                self.active_item_id = None
                self.active_content_index = None
            # Bind a provider ID that appears on a later delta to the same
            # already-active response that was initially emitted without one.
            self.active_response_id = response_id
        self.response_state = "active"

    def set_item(
        self,
        item_id: Optional[str],
        content_index: Optional[int] = None,
    ) -> None:
        if item_id is not None:
            self.active_item_id = item_id
        if content_index is not None:
            self.active_content_index = content_index

    def finish_response(
        self,
        response_id: Optional[str],
        status: str,
    ) -> bool:
        """Close only the response that owns the terminal event."""
        # Some provider terminal events omit the response ID.  Resolve that
        # omission against the response that is currently active before
        # clearing it; otherwise a cancelled/failed response could leave its
        # tool calls looking valid and a stale result could be sent later.
        effective_response_id = response_id or self.active_response_id
        normalized_status = (status or "completed").lower()
        terminal_invalid = normalized_status in {
            "superseded",
            "cancelled",
            "canceled",
            "failed",
            "incomplete",
            "error",
        }
        mismatched_active_response = (
            self.active_response_id is not None
            and response_id is not None
            and response_id != self.active_response_id
        )
        if mismatched_active_response:
            # A delayed terminal event can still invalidate tool calls bound
            # to its explicit old ID, but must not alter the live response.
            if terminal_invalid and response_id is not None:
                self.invalid_response_ids.add(response_id)
            return False

        # Once an explicit response has already been retired, a duplicate or
        # delayed terminal event must not be allowed to make adapter-local
        # successor state look terminal.
        if (
            self.active_response_id is None
            and response_id is not None
            and response_id in self.invalid_response_ids
        ):
            return False

        self.response_state = normalized_status
        if terminal_invalid:
            if effective_response_id is not None:
                self.invalid_response_ids.add(effective_response_id)
            if (
                not mismatched_active_response
                and self.active_response_generation is not None
            ):
                self.invalid_response_generations.add(self.active_response_generation)

        self.active_response_id = None
        self.active_response_generation = None
        self.active_item_id = None
        self.active_content_index = None
        return True

    def supersede_response(self, response_id: Optional[str]) -> bool:
        effective_response_id = response_id or self.active_response_id
        if effective_response_id:
            self.superseded_response_ids.add(effective_response_id)
        return self.finish_response(effective_response_id, "superseded")

    def register_tool_call(
        self,
        call_id: str,
        *,
        response_id: Optional[str] = None,
        item_id: Optional[str] = None,
    ) -> None:
        """Bind a tool call to the response generation that emitted it."""
        # Replayed events must never rebind an existing call to a successor.
        if call_id in self.tool_call_context:
            return
        self.retired_tool_call_ids.discard(call_id)
        self.tool_call_context[call_id] = (
            self.session_generation,
            response_id if response_id is not None else self.active_response_id,
            item_id if item_id is not None else self.active_item_id,
            self.active_response_generation,
        )

    def tool_call_is_current(self, call_id: str) -> bool:
        """Whether this call may request continuation of its original response.

        This is NOT an execution or result-delivery authorization check.
        Cancelling speech does not undo an already executed external action.
        """
        if call_id in self.retired_tool_call_ids:
            return False
        context = self.tool_call_context.get(call_id)
        if context is None:
            # A tool result without a locally registered owner is unsafe.  A
            # provider that omits response IDs must still register the call
            # against the current local response generation.
            return False
        session_generation, response_id, _item_id, response_generation = context
        if session_generation != self.session_generation:
            return False
        if response_id in self.invalid_response_ids:
            return False
        if (
            response_generation is not None
            and response_generation in self.invalid_response_generations
        ):
            return False
        return True

    def tool_result_is_deliverable(self, call_id: str) -> bool:
        """Return executed results once, to their registered session/call.

        Response cancellation/supersession suppresses continuation only.
        Unregistered calls and calls from a disconnected session remain denied.
        """
        context = self.tool_call_context.get(call_id)
        return bool(
            context is not None
            and context[0] == self.session_generation
            and call_id not in self.delivered_tool_call_ids
        )

    def mark_tool_result_delivered(self, call_id: str) -> None:
        self.delivered_tool_call_ids.add(call_id)
