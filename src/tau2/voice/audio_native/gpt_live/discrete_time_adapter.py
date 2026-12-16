"""Tick bridge for continuous Live media and independent Responses tool work."""

import asyncio
import base64
import json
from collections import deque
from time import monotonic

import numpy as np

from tau2.config import (
    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
    DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
)
from tau2.data_model.message import ToolCall
from tau2.utils.attempts import AttemptIsolationError
from tau2.voice.audio_native.adapter import DiscreteTimeAdapter
from tau2.voice.audio_native.async_loop import BackgroundAsyncLoop
from tau2.voice.audio_native.errors import provider_application_error
from tau2.voice.audio_native.gpt_live.provider import (
    GPTLiveProvider,
    GPTLiveVADConfig,
    LiveEvent,
)


class DiscreteTimeGPTLiveAdapter(DiscreteTimeAdapter):
    continuous_media_clock = True

    CONTINUATION_RECOVERY_TIMEOUT = DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER
    CONTINUATION_CONFIRMATION_TIMEOUT = DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER

    def __init__(
        self,
        tick_duration_ms,
        *,
        backend_model,
        model="gpt-live-1",
        reasoning_effort=None,
        send_audio_instant=False,
        provider=None,
        audio_format=None,
    ):
        super().__init__(
            tick_duration_ms,
            send_audio_instant=send_audio_instant,
            audio_format=audio_format,
        )
        if not isinstance(backend_model, str) or not backend_model.strip():
            raise ValueError("GPT-Live requires an explicit backend_model")
        if send_audio_instant:
            raise ValueError(
                "GPT-Live requires paced continuous PCM; send_audio_instant=False"
            )
        self.model = model
        self.backend_model = backend_model
        self.reasoning_effort = reasoning_effort
        self._provider = provider
        self._owns_provider = provider is None
        self._bg_loop = BackgroundAsyncLoop(executor_workers=2)
        self._connected = False
        self._reset_live_state()

    def _reset_live_state(self):
        self._response_by_delegation = {}
        self._response_by_item = {}
        self._response_by_call = {}
        self._backend_status = {}
        self._emitted_calls = {}
        self._backend_usage = {}
        self._pending_continuations = {}
        self._continuation_requested = False
        self._uncontinued_response_ids = set()
        self._tool_outputs_sent = 0
        self._rejected_continuation_output_count = -1
        self._last_continuation_output_count = 0
        self._continuation_recovery_started_at = None
        self._voice_stream = None
        self._audio_receipts = deque()
        self._audio_played_bytes = 0
        self._transcript_fragments = deque()

    @property
    def provider(self):
        if self._provider is None:
            self._provider = GPTLiveProvider(
                backend_model=self.backend_model,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
            )
        return self._provider

    @property
    def is_connected(self):
        return self._connected and self._bg_loop.is_running

    def connect(self, system_prompt, tools, vad_config=None):
        if self._connected:
            self.disconnect()
        if self._provider is not None and self._provider.has_unclosed_connection:
            raise AttemptIsolationError("GPT-Live previous connection is still open")
        config = GPTLiveVADConfig.model_validate(
            vad_config.model_dump()
            if hasattr(vad_config, "model_dump")
            else vad_config or {}
        )
        self._bg_loop.start()
        try:
            self._bg_loop.run_coroutine(
                asyncio.wait_for(
                    self.provider.connect(system_prompt, tools, config),
                    DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT,
                ),
                timeout=DEFAULT_AUDIO_NATIVE_CONNECT_TIMEOUT
                + DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT
                + 1,
            )
            self.begin_provider_session()
            self._reset_live_state()
            # Local playback key only: Live has no provider voice item/response ID.
            self._voice_stream = f"gpt-live-pcm-{self.session_generation}"
            self._playback_context[self._voice_stream] = (None, None, 0)
            self._connected = True
        except BaseException:
            self.invalidate_provider_session()
            self._bg_loop.stop()
            raise

    def disconnect(self):
        try:
            if self._bg_loop.is_running and self._provider is not None:
                self._bg_loop.run_coroutine(
                    self.provider.disconnect(),
                    timeout=DEFAULT_AUDIO_NATIVE_DISCONNECT_TOTAL_TIMEOUT,
                )
                self.record_runtime_diagnostic(
                    kind="live_session_finalization",
                    detail=json.dumps(self.provider.finalization, ensure_ascii=False),
                )
        finally:
            if self._provider is not None and "playback_at_shutdown" not in self._provider.finalization:
                buffered = sum(len(pcm) for pcm, _ in self._buffered_agent_audio)
                self._provider.finalization["playback_at_shutdown"] = {
                    "played_pcm_bytes": self._audio_played_bytes,
                    "buffered_unplayed_pcm_bytes": buffered,
                    "received_unhandled_pcm_bytes": max(
                        0, self._provider._received_audio_bytes - self._audio_played_bytes - buffered
                    ),
                    "pending_transcript_fragments": len(self._transcript_fragments),
                    "pending_transcript_chars": sum(
                        len(fragment.delta) for fragment in self._transcript_fragments
                    ),
                    "scope": "adapter_including_termination_drain; WAV uses accepted simulation ticks only",
                }
            self._connected = False
            self.invalidate_provider_session()
            self.clear_buffers()
            self._reset_live_state()
            self._bg_loop.stop()

    @property
    def finalization_evidence(self):
        if self._provider is None:
            return {}
        return {
            **self._provider.finalization,
            "backend_model": self.backend_model,
            "backend_usage_by_response": dict(self._provider.backend_usage),
            "protocol_errors": list(self._provider.protocol_errors),
        }

    def check_provider_timeouts(self):
        if self._provider is not None:
            self._provider.check_health()
            # Already received evidence gets processed before a deadline is
            # judged. Normal ticks call this again after draining the queue.
            if not self._provider._event_queue.empty():
                return
        self._check_continuation_confirmation_timeout()
        self._check_continuation_recovery_timeout()

    def _check_continuation_confirmation_timeout(self):
        now = monotonic()
        for command_id, pending in self._pending_continuations.items():
            # Live may accept response.create while another backend response
            # is running. That documented queueing is not a lost confirmation.
            if any(
                self._backend_status.get(rid) in {"queued", "in_progress"}
                for rid in pending.get("waiting_response_ids", ())
            ):
                continue
            if pending.get("confirmation_started_at") is None:
                pending["confirmation_started_at"] = now
            if now - pending["confirmation_started_at"] < self.CONTINUATION_CONFIRMATION_TIMEOUT:
                continue
            context = json.dumps(
                {
                    "client_event_id": command_id,
                    "response_ids": sorted(pending["response_ids"]),
                    "wait_seconds": now - pending["confirmation_started_at"],
                    "total_seconds_since_sent": now - pending["sent_at"],
                }
            )
            self.record_runtime_diagnostic(
                kind="live_continuation_confirmation_timeout", detail=context
            )
            failure = TimeoutError(
                "GPT-Live backend continuation was sent but no correlated "
                "backend response confirmed it within "
                f"{self.CONTINUATION_CONFIRMATION_TIMEOUT:g}s"
            )
            failure.add_note(context)
            # Do not resend a possibly accepted request or replay tools here.
            # Let the existing outer attempt policy handle the protocol stall.
            raise failure

    def _check_continuation_recovery_timeout(self):
        started = self._continuation_recovery_started_at
        if (
            started is not None
            and monotonic() - started >= self.CONTINUATION_RECOVERY_TIMEOUT
        ):
            detail = (
                "GPT-Live rejected backend continuation because tool outputs "
                "were missing; the missing call/output did not become available "
                f"within {self.CONTINUATION_RECOVERY_TIMEOUT:g}s"
            )
            self.record_runtime_diagnostic(
                kind="live_continuation_recovery_timeout", detail=detail
            )
            # A protocol recovery failure is not a silent MAX_STEPS model loss.
            raise TimeoutError(detail)

    def _backend_pending(self):
        return bool(
            any(
                status in {"queued", "in_progress"}
                for status in self._backend_status.values()
            )
            or any(
                self.tool_result_is_deliverable(call_id)
                for call_id in self._emitted_calls
            )
            or self._pending_tool_results
            or self._pending_continuations
            or self._continuation_requested
        )

    def has_pending_provider_state(self):
        return bool(
            super().has_pending_provider_state()
            or self._backend_pending()
            or (self._provider and not self._provider._event_queue.empty())
        )

    def run_tick(self, user_audio, tick_number=None):
        if not self.is_connected:
            raise RuntimeError("GPT-Live is not connected")
        if tick_number is None:
            tick_number = self._tick_count
        self._tick_count = tick_number + 1
        return self._bg_loop.run_coroutine(
            self._async_run_tick(user_audio, tick_number),
            timeout=self.tick_duration_ms / 1000
            + DEFAULT_AUDIO_NATIVE_TICK_TIMEOUT_BUFFER,
        )

    async def _execute_tick(self, user_audio, tick_number, result, tick_start):
        # Queue once. RTP clocks samples independently, including underrun
        # silence while the simulator/tools are not advancing evaluation ticks.
        await self._send_live_audio(user_audio, result)
        deadline = tick_start + self.tick_duration_ms / 1000
        async for event in self.provider.receive_until(deadline):
            result.events.append(event)
            if not event.type.startswith("live.media."):
                result.provider_event_types.append(event.type)
            result.provider_event_observed_at_tick_ms = round(
                (asyncio.get_running_loop().time() - tick_start) * 1000
            )
            self._process_event(event, result)
        result.input_media_frames = self.provider.take_input_media_records()
        result.media_clock_statistics = self.provider.media_statistics()
        result.audio_stream_id = self._voice_stream
        # Results still leave at tick start. Revisit continuation after all
        # queued calls/terminal events have been consumed, without waiting for
        # spoken audio to finish or changing any other provider's scheduler.
        await self._request_backend_continuation()

    async def _send_live_audio(self, pcm, result):
        await self.provider.send_audio(pcm)
        result.input_audio_delivery_mode = "continuous_webrtc_media"
        result.audio_enqueued_bytes = len(pcm)

    def _get_playback_transcript(self, result):
        played_end = self._audio_played_bytes + result.agent_audio_bytes
        now = monotonic()
        # FIFO byte ranges tie decoded media receipt to actual retained playback. This
        # is queue latency, not word alignment or a provider interruption event.
        for start, end, received_at in self._audio_receipts:
            left, right = max(start, self._audio_played_bytes), min(end, played_end)
            if right > left:
                result.record_timing_event(
                    kind="live_audio_playback_queue", bytes_count=right - left,
                    source="local_decoded_media_to_playback",
                    detail=json.dumps({
                        "stream_start_byte": left, "stream_end_byte": right,
                        "received_at_monotonic": received_at,
                        "played_at_monotonic": now,
                        "queue_age_ms": max(0.0, now - received_at) * 1000,
                    }),
                )
        self._audio_played_bytes = played_end
        while self._audio_receipts and self._audio_receipts[0][1] <= played_end:
            self._audio_receipts.popleft()
        # Classify decoded PCM16 activity, not encoded bytes. Widen before abs
        # so -32768 remains a loud sample. Preserve every byte in playback.
        samples = np.frombuffer(result.agent_audio_data, dtype="<i2")
        peak = int(np.abs(samples.astype(np.int32)).max()) if samples.size else 0
        result.contains_speech_override = peak > 32
        result.media_clock_statistics["speech_activity"] = {
            "pcm16_absolute_peak": peak, "threshold_exclusive": 32,
        }
        result.continuous_voice_stream = True
        result.backend_work_pending = self._backend_pending()
        # Match the reference Live adapter: each complete fragment waits for
        # playback to reach the PCM receipt position captured at its ingress.
        # Several delayed fragments may share a position. Do not allocate an
        # exclusive audio window, interpolate characters, or require new PCM.
        # Position zero is immediately eligible, including text-before-audio;
        # this is an arrival-order approximation, not acoustic word alignment.
        text = []
        while (
            self._transcript_fragments
            and self._transcript_fragments[0]._transcript_audio_position_bytes
            <= self._audio_played_bytes
        ):
            fragment = self._transcript_fragments.popleft()
            text.append(fragment.delta)
            if fragment.delta:
                result.record_timing_event(
                    kind="transcript_shown",
                    source="live_fragment_ingress_audio_position",
                    time_source="simulation_tick_end",
                    time_precision="ingress_audio_position_estimate",
                    sim_time_ms=(
                        result.cumulative_user_audio_at_tick_start_ms
                        + int(result.audio_sent_duration_ms)
                    ),
                    text_chars=len(fragment.delta),
                    detail=json.dumps({
                        "event_id": getattr(fragment, "event_id", None),
                        "ingress_audio_position_bytes": fragment._transcript_audio_position_bytes,
                        "played_pcm_bytes": self._audio_played_bytes,
                        "received_at_monotonic": fragment._received_at_monotonic,
                        "provider_start_ms": getattr(fragment, "start_ms", None),
                        "provider_end_ms": getattr(fragment, "end_ms", None),
                    }),
                )
        result.media_clock_statistics["transcript_release"] = {
            "policy": "fragment_ingress_audio_position",
            "byte_unit": "mono_16000hz_pcm16",
            "played_pcm_bytes": self._audio_played_bytes,
            "pending_fragments": len(self._transcript_fragments),
        }
        return "".join(text)

    def _annotate_agent_output_lifecycle(self, result):
        # No provider voice done/cancel exists. Never let a nested backend
        # completion masquerade as audio completion or clear queued speech.
        result.agent_output_generation = 0
        result.agent_output_done = False
        result.agent_output_done_generation = None

    def _process_event(self, event, result):
        payload = event.model_dump()
        if event.type == "live.media.audio":
            pcm = base64.b64decode(payload["delta"], validate=True)
            if len(pcm) % 2:
                raise ValueError("GPT-Live returned an incomplete PCM16 sample")
            if event._received_at_monotonic is not None and event._audio_start_byte is not None:
                start = event._audio_start_byte
                self._audio_receipts.append((
                    start, start + len(pcm), event._received_at_monotonic
                ))
                result.record_timing_event(
                    kind="live_audio_media_received", bytes_count=len(pcm),
                    source="local_webrtc_decoder",
                    time_source="simulation_tick_start",
                    time_precision="tick_approximation_local_monotonic_in_detail",
                    detail=json.dumps({
                        "received_at_monotonic": event._received_at_monotonic,
                        "handled_at_monotonic": monotonic(),
                        "stream_start_byte": start,
                        "stream_end_byte": start + len(pcm),
                        "media": payload.get("media", {}),
                    }),
                )
            result.agent_audio_chunks.append((pcm, self._voice_stream))
        elif event.type in {
            "session.output_transcript.delta",
            "session.input_transcript.delta",
        }:
            result.transcript_observations.append(payload)
            if event.type == "session.output_transcript.delta":
                position = event._transcript_audio_position_bytes
                if type(position) is not int or position < 0:
                    raise ValueError("GPT-Live transcript is missing its local PCM ingress position")
                if not isinstance(payload.get("delta"), str):
                    raise ValueError("GPT-Live transcript delta must be a string")
                self._transcript_fragments.append(event)
                result.record_timing_event(
                    kind="transcript_received",
                    source="live_data_channel_ingress",
                    time_precision="local_ingress_evidence_in_detail",
                    text_chars=len(payload["delta"]),
                    detail=json.dumps({
                        "event_id": payload.get("event_id"),
                        "ingress_audio_position_bytes": position,
                        "received_at_monotonic": event._received_at_monotonic,
                        "provider_start_ms": payload.get("start_ms"),
                        "provider_end_ms": payload.get("end_ms"),
                    }),
                )
        elif event.type == "session.delegation.created":
            delegation = payload["delegation"]
            if delegation["target"] != "responses":
                raise ValueError("GPT-Live returned an unexpected delegation mode")
            if delegation.get("response_id"):
                rid = delegation["response_id"]
                self._observe_backend_response(
                    delegation["id"], rid, payload.get("client_event_id"), result
                )
                self._backend_status.setdefault(rid, "queued")
        elif event.type == "response.event":
            self._process_backend_event(payload, result)
        elif event.type == "error":
            self._process_command_error(payload, result)
        elif event.type == "session.usage.updated":
            result.record_provider_control(
                action="live_voice_usage",
                phase="confirmed",
                detail=json.dumps(payload.get("usage")),
            )

    def _observe_backend_response(self, delegation_id, rid, client_id, result):
        """Confirm continuation before delegation metadata replaces its owner."""
        self._confirm_backend_continuation(
            delegation_id, rid, client_id, result, allow_delegation_fallback=True
        )
        if isinstance(delegation_id, str) and delegation_id:
            self._response_by_delegation[delegation_id] = rid

    def _confirm_backend_continuation(
        self, delegation_id, rid, client_id, result, *, allow_delegation_fallback=False
    ):
        """Consume confirmation without changing response/item ownership.

        Correlation can first appear on a later Responses event. Such evidence
        may confirm a command, but must never roll a delegation back to an old
        response. Delegation-only inference remains limited to creation events.
        """
        if not isinstance(rid, str) or not rid:
            return
        command_id = None
        basis = None
        if client_id is not None:
            # An explicit foreign/invalid command ID must not fall through to
            # weaker delegation inference. Preserve it in the raw event.
            pending = (
                self._pending_continuations.get(client_id)
                if isinstance(client_id, str)
                else None
            )
            if pending is not None and rid not in pending["response_ids"]:
                command_id = client_id
                basis = "client_event_id"
        elif allow_delegation_fallback:
            prior = (
                self._response_by_delegation.get(delegation_id)
                if isinstance(delegation_id, str) and delegation_id
                else None
            )
            matches = [
                key
                for key, pending in self._pending_continuations.items()
                if prior is not None
                and rid != prior
                and prior in pending["response_ids"]
                and rid not in pending["response_ids"]
            ]
            if len(matches) == 1:
                command_id = matches[0]
                basis = "delegation_transition"
        if command_id is not None:
            self._pending_continuations.pop(command_id)
            self.provider.retire_continuation_command(command_id)
            result.record_provider_control(
                action="backend_continuation",
                phase="confirmed" if basis == "client_event_id" else "inferred",
                response_id=rid,
                detail=json.dumps(
                    {
                        "client_event_id": command_id,
                        "observed_client_event_id": client_id,
                        "delegation_id": delegation_id,
                        "confirmation_basis": basis,
                    }
                ),
            )

    def _resolve_backend_response(self, envelope, result):
        """Resolve stable identities before using the current delegation owner.

        A missing delegation is not an anonymous shared conversation. Item and
        call bindings survive a delegation moving to its next response.
        Return whether identity evidence, rather than only the current
        delegation, resolved this event's response.
        """
        nested = envelope["event"]
        response = nested.get("response") or {}
        item = nested.get("item") or {}

        def valid_id(value):
            return isinstance(value, str) and bool(value)

        item_ids = {
            value
            for value in (nested.get("item_id"), item.get("id"))
            if valid_id(value)
        }
        call_ids = {
            value
            for value in (nested.get("call_id"), item.get("call_id"))
            if valid_id(value)
        }
        owners = {
            value
            for value in (response.get("id"), nested.get("response_id"))
            if valid_id(value)
        }
        owners.update(
            self._response_by_item[i] for i in item_ids if i in self._response_by_item
        )
        owners.update(
            self._response_by_call[c] for c in call_ids if c in self._response_by_call
        )
        if len(owners) > 1:
            detail = json.dumps(
                {
                    "delegation_id": envelope.get("delegation_id"),
                    "event_id": envelope.get("event_id"),
                    "event_type": nested["type"],
                    "response_ids": sorted(owners),
                    "item_ids": sorted(item_ids),
                    "call_ids": sorted(call_ids),
                }
            )
            result.tool_call_observations.append(
                {
                    "session_generation": self.session_generation,
                    "delegation_id": envelope.get("delegation_id"),
                    "event": nested,
                }
            )
            self.record_runtime_diagnostic(
                kind="live_backend_association_error", detail=detail
            )
            failure = ValueError(
                "GPT-Live backend event has conflicting response ownership"
            )
            failure.add_note(detail)
            raise failure
        rid = next(iter(owners), None)
        delegation_id = envelope.get("delegation_id")
        if (
            rid is None
            and valid_id(delegation_id)
            and nested["type"] != "response.created"
        ):
            rid = self._response_by_delegation.get(delegation_id)
        if rid is not None:
            for item_id in item_ids:
                self._response_by_item[item_id] = rid
            for call_id in call_ids:
                self._response_by_call[call_id] = rid
        return rid, bool(owners)

    def _process_command_error(self, payload, result):
        error = payload.get("error") or {}
        command_id = error.get("client_event_id") or payload.get("client_event_id")
        pending = self._pending_continuations.get(command_id)
        recoverable = (
            error.get("code") in self.provider.MISSING_TOOL_OUTPUT_CODES
            and pending is not None
        )
        failure = self.provider.record_protocol_error(payload, fatal=not recoverable)
        if not recoverable:
            raise failure
        self._pending_continuations.pop(command_id)
        self.provider.retire_continuation_command(command_id)
        if pending["outputs_sent"] >= self._last_continuation_output_count:
            self._uncontinued_response_ids.update(pending["response_ids"])
            self._continuation_requested = True
            self._continuation_recovery_started_at = monotonic()
        # Do not spin on a rejected command. It can only be reconsidered after
        # an additional call's actual output has been sent. Previously sent
        # outputs are never retransmitted and tools are never re-executed.
        self._rejected_continuation_output_count = max(
            self._rejected_continuation_output_count, pending["outputs_sent"]
        )
        detail = json.dumps({"client_event_id": command_id, "error": error})
        result.record_provider_control(
            action="backend_continuation",
            phase="rejected",
            detail=detail,
        )
        self.record_runtime_diagnostic(
            kind="live_continuation_rejected",
            detail=detail,
        )

    def _process_backend_event(self, envelope, result):
        event = envelope["event"]
        kind = event["type"]
        delegation_id = envelope.get("delegation_id")
        response = event.get("response") or {}
        rid, identity_bound = self._resolve_backend_response(envelope, result)
        if kind == "error":
            # Responses errors use code/message directly, unlike Live's
            # top-level error wrapper. Do not leave them as in_progress work.
            if rid is not None:
                self._backend_status[rid] = "failed"
            failure = self.provider.record_protocol_error(envelope)
            detail = json.dumps({"delegation_id": delegation_id, "event": event})
            result.record_provider_control(
                action="live_backend_error",
                phase="failed",
                response_id=rid,
                detail=detail,
            )
            self.record_runtime_diagnostic(
                kind="live_backend_error",
                response_id=rid,
                detail=detail,
            )
            raise failure
        if kind == "response.created":
            if not rid:
                raise ValueError("Live backend response.created has no response ID")
            self._observe_backend_response(
                delegation_id, rid, envelope.get("client_event_id"), result
            )
            self._backend_status[rid] = response.get("status", "in_progress")
        elif identity_bound and kind.startswith("response."):
            self._confirm_backend_continuation(
                delegation_id, rid, envelope.get("client_event_id"), result
            )
        if rid is not None:
            self._backend_status.setdefault(rid, "in_progress")
        if kind in {"response.completed", "response.incomplete", "response.failed"}:
            if not rid:
                raise ValueError(
                    "Live backend terminal event has no attributable response"
                )
            status = kind.removeprefix("response.")
            self._backend_status[rid] = status
            if response.get("usage") is not None:
                self._backend_usage[rid] = response["usage"]
            result.record_provider_control(
                action="live_backend_terminal",
                phase="confirmed",
                response_id=rid,
                detail=json.dumps(
                    {
                        "status": status,
                        "usage": response.get("usage"),
                        "incomplete_details": response.get("incomplete_details"),
                    }
                ),
            )
            if status == "failed":
                error = response.get("error") or {}
                raise provider_application_error(
                    "GPT-Live backend", **{k: error.get(k) for k in ("code", "message")}
                )
            # An incomplete backend answer is retained as model evidence.
            # Score the actual actions/speech; do not invent a tool error when
            # the unfinished item was ordinary text or reasoning.
        if "function_call_arguments" in kind or kind == "response.output_item.added":
            result.tool_call_observations.append(
                {
                    "session_generation": self.session_generation,
                    "delegation_id": delegation_id,
                    "event": {**event, "response_id": rid},
                }
            )
        if kind != "response.output_item.done":
            return
        item = event.get("item") or {}
        if item.get("type") != "function_call":
            return
        observed = LiveEvent.model_validate({**event, "response_id": rid})
        self.observe_tool_event(result, observed)
        if not rid:
            raise ValueError("Live tool call has no unambiguous backend response owner")
        if item.get("status") not in {None, "completed"}:
            result.tool_output_errors.append(
                {
                    "response_id": rid,
                    "call_id": item.get("call_id"),
                    "reasons": ["incomplete_tool_item"],
                    "payload": item,
                    "execution_status": "not_executable",
                    "eligible_for_scoring": True,
                }
            )
            return
        call_id, name = item.get("call_id"), item.get("name")
        if not isinstance(call_id, str) or not call_id:
            return  # No valid provider call ID to which a result can be sent.
        if call_id in self._emitted_calls:
            if (
                self._emitted_calls[call_id] != item
                or self.tool_response_id(call_id) != rid
            ):
                result.tool_output_errors.append(
                    {
                        "call_id": call_id,
                        "response_id": rid,
                        "reasons": ["conflicting_duplicate_call"],
                        "payload": item,
                        "execution_status": "not_executable",
                        "eligible_for_scoring": True,
                    }
                )
            return
        if not isinstance(name, str) or not name:
            if name:  # observe_tool_event already records missing/empty names.
                result.tool_output_errors.append(
                    {
                        "response_id": rid,
                        "call_id": call_id,
                        "reasons": ["invalid_tool_name"],
                        "payload": item,
                        "execution_status": "not_executable",
                        "eligible_for_scoring": True,
                    }
                )
            self._emitted_calls[call_id] = item
            self.register_tool_call(call_id, response_id=rid, item_id=item.get("id"))
            # Report a validation failure without guessing a tool or acting.
            # This also prevents a missing-output protocol error from retrying
            # away the model's malformed call when other calls are valid.
            self.send_tool_result(
                call_id,
                json.dumps({"error": "Function call name must be a non-empty string"}),
                is_error=True,
            )
            return
        raw_arguments = item.get("arguments")
        try:
            arguments = json.loads(raw_arguments)
        except (TypeError, json.JSONDecodeError):
            arguments = {
                "__tau2_invalid_tool_arguments__": "missing_arguments"
                if raw_arguments is None
                else "invalid_json"
            }
        if not isinstance(arguments, dict):
            arguments = {"__tau2_invalid_tool_arguments__": "non_object_json"}
        self._emitted_calls[call_id] = item
        # Parallel delegations do not supersede one another. Voice has no
        # response ID, so the common active voice response remains unbound.
        self.register_tool_call(call_id, response_id=rid, item_id=item.get("id"))
        result.tool_calls.append(ToolCall(id=call_id, name=name, arguments=arguments))
        result.tool_call_ids.append(call_id)

    async def _flush_pending_tool_results(self):
        while self._pending_tool_results:
            call_id, output, request_response, _is_error = self._pending_tool_results[0]
            if not self.tool_result_is_deliverable(call_id):
                self.record_provider_control(
                    action="tool_result",
                    phase="suppressed",
                    detail=f"call_id={call_id}: unregistered, old session or already delivered",
                )
                self._pending_tool_results.pop(0)
                continue
            await self.provider.send(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": output,
                    },
                }
            )
            self.mark_tool_result_delivered(call_id)
            self._pending_tool_results.pop(0)
            self._tool_outputs_sent += 1
            self._uncontinued_response_ids.add(self.tool_response_id(call_id))
            self._continuation_requested |= request_response
            self.record_provider_control(
                action="tool_result",
                phase="sent",
                detail=f"tool_call:{call_id}",
                response_id=self.tool_response_id(call_id),
            )
        await self._request_backend_continuation()

    async def _request_backend_continuation(self):
        self.check_provider_timeouts()
        if (
            self._continuation_requested
            and self._tool_outputs_sent > self._rejected_continuation_output_count
            and self.provider._event_queue.empty()
            and all(
                self._backend_status.get(rid) in {"completed", "incomplete"}
                for rid in self._uncontinued_response_ids
            )
            and not any(self.tool_result_is_deliverable(c) for c in self._emitted_calls)
        ):
            # This command continues Responses work only. It does not start or
            # interrupt a Live voice reply and carries no Realtime request body.
            sent_at = monotonic()
            event_id = await self.provider.send({"type": "response.create"})
            waiting_response_ids = {
                rid for rid, status in self._backend_status.items()
                if status in {"queued", "in_progress"}
            }
            self._pending_continuations[event_id] = {
                "response_ids": set(self._uncontinued_response_ids),
                "outputs_sent": self._tool_outputs_sent,
                "sent_at": sent_at,
                "waiting_response_ids": waiting_response_ids,
                "confirmation_started_at": None if waiting_response_ids else sent_at,
            }
            self._last_continuation_output_count = self._tool_outputs_sent
            self._continuation_recovery_started_at = None
            self._uncontinued_response_ids.clear()
            self._continuation_requested = False
            self.record_provider_control(
                action="backend_continuation",
                phase="sent",
                detail=json.dumps({"client_event_id": event_id}),
            )
