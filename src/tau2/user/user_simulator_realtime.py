"""Nonblocking user generation shared by audio-native providers.

Like tau2's realtime user, workers generate from snapshots while the tick thread
continues listening and playing PCM. Only the tick thread commits speech,
script events, background effects and history. No listener labels leave the user.
Provider adapters retain their own audio transport and turn-detection policy.
"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy

from loguru import logger

from tau2.data_model.audio import PCM_AUDIO_FORMAT, audio_bytes_to_string
from tau2.data_model.message import AssistantMessage, TurnTakingAction, UserMessage
from tau2.user.user_simulator_streaming import _VoiceStreamingUserSimulatorBase
from tau2.voice_config import BACKCHANNEL_PHRASES


class RealtimeVoiceStreamingUserSimulator(_VoiceStreamingUserSimulatorBase):
    _GENERATION_ACTIONS = frozenset(
        {
            "generate_message",
            "backchannel",
            "scripted_message",
            "scripted_backchannel",
            "scripted_llm_message",
        }
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._executor = None
        self._generation = None
        self._listener = None
        self._ready_message = None
        self._prepared_audio = {}
        self.audio_preparation_errors = []
        self._reset_reaction_context()

    def prepare_realtime_audio(self):
        """Pre-synthesize fixed text before agent connection, never its triggers.

        Cache raw TTS only. Voice effects still use the real utterance index at
        delivery. Text modified by speech effects misses this cache and follows
        the asynchronous synthesis path instead.
        """
        # Optional prewarming must not become a new prerequisite for starting
        # a task. Required initial speech still follows the normal failure path.
        self._prepared_audio = {}
        self.audio_preparation_errors = []
        phrases = set()
        required = None
        plan = self.scripted_interruption_plan
        if plan is not None:
            if plan.initial_utterance:
                required = plan.initial_utterance
            for turn in plan.turns:
                for branch in turn.branches:
                    if branch.utterance and branch.utterance_generation == "fixed":
                        phrases.add(branch.utterance)
        if self.use_llm_backchannel or (
            self.backchannel_min_threshold is not None
            and self.backchannel_poisson_rate is not None
        ):
            phrases.update(BACKCHANNEL_PHRASES)
        synthesis = self.voice_settings.synthesis_config
        texts = ([required] if required else []) + sorted(phrases - {required})
        for text in texts:
            try:
                self._prepared_audio[text] = super()._synthesize_text_audio(
                    text=text,
                    provider=synthesis.provider,
                    provider_config=deepcopy(synthesis.provider_config),
                    accent=self.voice_settings.speech_environment.accent,
                )
            except Exception as error:
                if text == required:
                    raise
                diagnostic = {
                    "text": text,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
                self.audio_preparation_errors.append(diagnostic)
                logger.warning(
                    "Optional user audio prewarm failed; synthesize if selected: {}",
                    diagnostic,
                )

    def _synthesize_text_audio(self, **kwargs):
        prepared = self._prepared_audio.get(kwargs["text"])
        if prepared is not None:
            return deepcopy(prepared)
        return super()._synthesize_text_audio(**kwargs)

    def _close_generation(self):
        # A running network call cannot be killed safely. Detach its isolated
        # snapshot; it has no callback that can publish into this or a new task.
        for future in (self._generation, self._listener):
            if future is not None:
                future.cancel()
        self._generation = self._listener = self._ready_message = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def get_init_state(self, message_history=None):
        self._close_generation()
        self._reset_reaction_context()
        return super().get_init_state(message_history)

    def stop(self, participant_chunk=None, state=None, tool_results=None):
        self._close_generation()
        return super().stop(participant_chunk, state, tool_results)

    def abort_attempt(self):
        self._close_generation()
        return super().abort_attempt()

    def _submit(self, function, *args):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="voice-user"
            )
        return self._executor.submit(copy_context().run, function, *args)

    @staticmethod
    def _snapshot(state):
        # The generation methods read tick/message history but never mutate its
        # entries. Isolate append/clear operations and all mutable worker state.
        snapshot = state.model_copy(
            update={
                "ticks": list(state.ticks),
                "messages": list(state.messages),
                "input_turn_taking_buffer": list(state.input_turn_taking_buffer),
                "output_streaming_queue": list(state.output_streaming_queue),
                "pending_scripted_event": deepcopy(state.pending_scripted_event),
                "backchannel_rng": deepcopy(state.backchannel_rng),
            }
        )
        snapshot._realtime_generation_snapshot = True
        return snapshot

    def _apply_chunk_effects(self, chunk, state, *, is_speech):
        if getattr(state, "_realtime_generation_snapshot", False):
            # The base generator builds a control frame for STOP. A worker must
            # not advance the live noise/filter/timeline state to construct it.
            if chunk is not None or is_speech:
                raise RuntimeError("Worker attempted to publish user audio")
            return UserMessage(
                role="user",
                content=None,
                is_audio=True,
                contains_speech=False,
                audio_format=PCM_AUDIO_FORMAT,
                audio_content=audio_bytes_to_string(bytes(self.chunk_size * 2)),
            )
        return super()._apply_chunk_effects(chunk, state, is_speech=is_speech)

    @staticmethod
    def _wait(info):
        return TurnTakingAction(action="wait", info=info)

    def _reset_reaction_context(self):
        self._reaction_epoch = 0
        self._reaction_active = False
        self._reaction_utterance_ids = frozenset()
        self._reaction_input_key = None

    @staticmethod
    def _heard_text(message):
        # Only text already delivered to the user is relevant. Do not inspect
        # raw provider transcripts, tool observations or simulator task labels.
        if not isinstance(message, AssistantMessage):
            return ""
        raw = message.raw_data or {}
        if message.contains_speech or raw.get("transcript_catch_up") is True:
            return message.content or ""
        return ""

    def _reaction_context(self, state):
        """Track a listener context without treating every PCM pause as a turn.

        Use actual utterance IDs when available, the existing response silence
        threshold, and explicit questions in heard text. Live has no native
        voice-turn ID/end event. Default is_final_chunk and its continuous stream
        ID are NOT conversational boundaries. This is a local scheduling guard,
        not a semantic classifier or a provider interruption signal.
        """
        message = (
            state.input_turn_taking_buffer[-1]
            if state.input_turn_taking_buffer
            else None
        )
        key = (state.tick_count, id(message))
        if key != self._reaction_input_key:
            self._reaction_input_key = key
            if self.speech_detection(message):
                raw = message.raw_data or {}
                ids = (
                    frozenset(message.utterance_ids or ())
                    if not raw.get("continuous_voice_stream")
                    else frozenset()
                )
                changed = (
                    ids
                    and self._reaction_utterance_ids
                    and ids.isdisjoint(self._reaction_utterance_ids)
                )
                if not self._reaction_active or changed:
                    self._reaction_epoch += 1
                    self._reaction_utterance_ids = frozenset()
                self._reaction_active = True
                if ids:
                    self._reaction_utterance_ids = ids
            elif (
                state.time_since_last_other_talk > self.wait_to_respond_threshold_other
            ):
                self._reaction_active = False
            # An explanation can become a question without any audio pause or
            # new ID. Invalidate reactions selected before that visible change.
            if any(mark in self._heard_text(message) for mark in ("?", "？")):
                self._reaction_epoch += 1
        return self._reaction_epoch if self._reaction_active else None

    def _next_turn_taking_action(self, state):
        context = self._reaction_context(state)
        if self._generation is not None:
            return (
                self._generation_action
                if self._generation.done()
                else self._wait("User LLM/TTS pending; audio ticks continue")
            )
        scripted = self._next_scripted_turn_taking_action(state)
        if scripted is not None:
            return scripted
        # Playing the user's queued PCM and deterministic yielding do not call
        # an LLM. Only listening decisions need a background worker.
        if state.is_talking:
            return self._compute_turn_taking_action(state)
        speaking = state.input_ongoing_speech_duration() > 0
        if self._listener is not None and self._listener.done():
            action = self._listener.result()  # Preserve worker failures.
            self._listener = None
            if context is not None and context == self._listener_context:
                return action
            # Keep timing/cost evidence, but do not interrupt a different turn
            # using a decision made about an earlier speech segment.
            action.action = "wait"
            action.info = "Listener decision expired before delivery"
            return action
        if speaking and (
            self.enable_user_initiated_interruption or self.use_llm_backchannel
        ):
            on_interval = (
                self.interruption_check_interval is None
                or state.tick_count % self.interruption_check_interval == 0
            )
            if self._listener is None and on_interval:
                self._listener_context = context
                self._listener = self._submit(
                    self._compute_turn_taking_action, self._snapshot(state)
                )
            return self._wait("Listener decision pending; audio ticks continue")
        return self._compute_turn_taking_action(state)

    def _start_generation(self, state, action, tool_result=None):
        if self._listener is not None:
            if self._listener.done():
                self._listener.result()
            self._listener.cancel()
            self._listener = None
        snapshot = self._snapshot(state)
        self._generation_context = self._reaction_context(state)
        # Tool-result generations keep the entire participant buffer on commit,
        # but only input arriving AFTER this snapshot can make STOP stale.
        self._generation_observed_input_count = len(state.input_turn_taking_buffer)
        self._generation_input_count = (
            len(state.input_turn_taking_buffer) if tool_result is None else 0
        )
        self._generation_from_tool = tool_result is not None
        self._generation_action = action
        self._generation_started_tick = state.tick_count
        if tool_result is not None:
            snapshot.input_turn_taking_buffer = [tool_result]
        event = state.pending_scripted_event
        if action.action.startswith("scripted_") and isinstance(event, dict):
            # Selection is not audible emission. The real timestamps are set
            # when the completed PCM reaches the first output tick.
            event.setdefault("selected_at_tick", max(0, state.tick_count - 1))
            for field in (
                "user_emitted_at_tick",
                "effective_for_agent_at_tick",
                "intent_delivery_started_at_tick",
            ):
                event[field] = None
        self._generation = self._submit(self._run_generation, snapshot, action.action)

    def _run_generation(self, snapshot, action):
        parent = super()
        if action == "generate_message":
            incoming = (
                snapshot.input_turn_taking_buffer[-1]
                if snapshot.input_turn_taking_buffer
                else None
            )
            message, snapshot = parent._generate_full_duplex_voice_message(
                incoming, snapshot
            )
        elif action in {"scripted_message", "scripted_backchannel"}:
            message = parent._generate_scripted_voice_message(snapshot)
        elif action == "scripted_llm_message":
            message = parent._generate_scripted_llm_voice_message(snapshot)
        elif action == "backchannel":
            message = parent._generate_backchannel_message(snapshot)
        else:
            raise ValueError(f"Unsupported asynchronous user action: {action}")
        return message, snapshot

    def _discard_generation(self, state, action, message, snapshot, reason):
        # Keep costs and the rejected decision in the saved tick, without
        # presenting unspoken text as dialogue or committing its utterance/RNG
        # state. Only the ordinary silent tick advances the live audio effects.
        wait = action.model_copy(update={"action": "wait", "info": reason})
        wait.llm_generation_seconds = getattr(snapshot, "_llm_generation_seconds", None)
        wait.tts_synthesis_seconds = getattr(snapshot, "_tts_synthesis_seconds", None)
        chunk, state = super()._perform_turn_taking_action(state, wait)
        chunk.cost = message.cost
        chunk.usage = message.usage
        chunk.raw_data = {
            **(chunk.raw_data or {}),
            "user_generation": {
                "mode": "asynchronous",
                "action": action.action,
                "status": "discarded",
                "reason": reason,
                "started_at_tick": self._generation_started_tick,
                "ready_at_tick": state.tick_count,
                "generated_content": message.content,
                "target_context": self._generation_context,
                "current_context": self._reaction_context(state),
            },
        }
        return chunk, state

    def _perform_turn_taking_action(self, state, action):
        if action.action not in self._GENERATION_ACTIONS:
            return super()._perform_turn_taking_action(state, action)
        if self._generation is None:
            self._start_generation(state, action)
        if not self._generation.done():
            return super()._perform_turn_taking_action(
                state, self._wait("User LLM/TTS pending; audio ticks continue")
            )
        message, snapshot = self._generation.result()
        self._generation = None
        context = self._reaction_context(state)
        new_input = state.input_turn_taking_buffer[
            self._generation_observed_input_count :
        ]
        if self.is_stop(message) and any(
            self.speech_detection(incoming)
            or any(char.isalnum() for char in self._heard_text(incoming))
            for incoming in new_input
        ):
            chunk, state = self._discard_generation(
                state,
                action,
                message,
                snapshot,
                "Terminal decision expired after new user-visible agent input",
            )
            # Reevaluate against current heard history; no old STOP or unspoken
            # generation is added to the dialogue. Ticks continue during work.
            self._start_generation(
                state,
                TurnTakingAction(
                    action=action.action,
                    info="Reevaluate terminal decision using updated heard context",
                ),
            )
            return chunk, state
        if action.action == "backchannel" and (
            context is None or context != self._generation_context
        ):
            return self._discard_generation(
                state,
                action,
                message,
                snapshot,
                "Backchannel context expired before audio delivery",
            )
        fresh_input = state.input_turn_taking_buffer[self._generation_input_count :]
        state.user_utterance_count = snapshot.user_utterance_count
        state.backchannel_rng.setstate(snapshot.backchannel_rng.getstate())
        for field in ("_llm_generation_seconds", "_tts_synthesis_seconds"):
            setattr(state, field, getattr(snapshot, field, None))
        if action.action == "generate_message":
            state.delivering_tool_result_speech = self._generation_from_tool
        event = state.pending_scripted_event
        if action.action.startswith("scripted_") and isinstance(event, dict):
            if event.get(
                "event_type"
            ) != "scripted_initial_utterance" and not event.get("intent_transition"):
                # Same-intent acknowledgements may retain observations. A new
                # request cannot use actions from before its audible delivery
                # to satisfy the replacement intent's graph conditions.
                self._remember_scripted_tool_calls(state, fresh_input)
            generated_event = (message.raw_data or {}).get(
                "scripted_interruption"
            ) or {}
            event.update(
                {k: v for k, v in generated_event.items() if k.startswith("llm_")}
            )
            event.update(
                user_emitted_at_tick=max(0, state.tick_count - 1),
                effective_for_agent_at_tick=state.tick_count,
                intent_delivery_started_at_tick=state.tick_count,
            )
            message.raw_data = {
                **(message.raw_data or {}),
                "scripted_interruption": event,
            }
        message.raw_data = {
            **(message.raw_data or {}),
            "user_generation": {
                "mode": "asynchronous",
                "action": action.action,
                "started_at_tick": self._generation_started_tick,
                "ready_at_tick": state.tick_count,
            },
        }
        if self.is_stop(message):
            control = self._apply_chunk_effects(None, state, is_speech=False)
            message.audio_content = control.audio_content
            message.audio_format = control.audio_format
            message.source_effects = control.source_effects
            message.is_audio = True
            message.contains_speech = False
        self._ready_message = message
        try:
            # Reuse existing speech chunking, effects, script completion and
            # timing logic. Generator overrides below consume the ready result.
            chunk, state = super()._perform_turn_taking_action(state, action)
        finally:
            self._ready_message = None
        if action.action == "generate_message":
            # Scripts intentionally reset their semantic observation stage at
            # delivery. All received speech/tool evidence remains in ticks.
            state.input_turn_taking_buffer = fresh_input
        return chunk, state

    def _generate_full_duplex_voice_message(self, message, state):
        return self._ready_message, state

    def _generate_scripted_voice_message(self, state):
        return self._ready_message

    def _generate_scripted_llm_voice_message(self, state):
        return self._ready_message

    def _generate_backchannel_message(self, state):
        return self._ready_message

    def _process_tool_result(self, tool_result, state):
        if self._generation is not None:
            raise RuntimeError("User tool result arrived while generation is pending")
        action = TurnTakingAction(action="generate_message", info="User tool result")
        self._start_generation(state, action, tool_result)
        return super()._perform_turn_taking_action(
            state, self._wait("User tool-result response pending; audio ticks continue")
        )
