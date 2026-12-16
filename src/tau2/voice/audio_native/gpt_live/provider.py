"""GPT-Live WebRTC transport with independent continuous media clocks.

Only continuous PCM enters from the simulated user. Responses delegation owns
backend context; simulator text and turn labels are not accepted by this API.
"""

import asyncio
import base64
import json
import os
import uuid
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

import httpx
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, ConfigDict, PrivateAttr

from tau2.environment.tool import Tool
from tau2.utils.attempts import AttemptIsolationError
from tau2.voice.audio_native.errors import provider_application_error
from tau2.voice.audio_native.interaction_config import session_settings_evidence

FRONTEND_LISTENING_POLICY = (
    "\n语音交互规则：在你正在讲述时，如果用户的短语音仅表示正在倾听或附和，"
    "没有提出新请求、纠正、停止或等待要求，也不是对你提问的回答，"
    "不要为这次附和单独回应，继续原来的内容，不要从头重复。"
    "请根据实际听到的语音和对话上下文判断，不能仅凭话语短或某个关键词判断。"
    "用户说‘停’‘等等’‘不对’等，或对问题作出简短回答、确认时，应按其实际意图处理。"
)


class GPTLiveVADConfig(BaseModel):
    """Live owns listening/speaking; there is no Realtime VAD override."""

    model_config = ConfigDict(extra="forbid")


class LiveEvent(BaseModel):
    """Preserve wire events without renaming backend events into voice events."""

    model_config = ConfigDict(extra="allow")
    type: str
    # Local ingress evidence, never a provider timestamp or an outgoing field.
    _received_at_monotonic: float | None = PrivateAttr(default=None)
    _audio_start_byte: int | None = PrivateAttr(default=None)
    _transcript_audio_position_bytes: int | None = PrivateAttr(default=None)


class GPTLiveProvider:
    CLOSE_EVENT_TIMEOUT = 3.0
    TRANSPORT_CLOSE_TIMEOUT = 2.0
    MEDIA_STOP_TIMEOUT = 1.0
    STATS_TIMEOUT = 0.25
    MISSING_TOOL_OUTPUT_CODES = frozenset(
        {"tool_outputs_required", "function_call_outputs_required"}
    )

    def __init__(
        self,
        *,
        backend_model: str,
        model: str = "gpt-live-1",
        reasoning_effort: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        voice: str = "marin",
    ):
        if not isinstance(backend_model, str) or not backend_model.strip():
            raise ValueError("GPT-Live requires an explicit backend_model")
        load_dotenv()
        self.model = model
        self.backend_model = backend_model
        self.reasoning_effort = reasoning_effort
        self.voice = voice
        # Keep Live credentials separate from other OpenAI clients without
        # changing the shared environment. Retain the old key as a fallback.
        self._api_key = (
            api_key
            or os.environ.get("GPT_LIVE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        self.base_url = base_url or os.environ.get(
            "GPT_LIVE_BASE_URL", "https://api.openai.com/v1/live/sessions"
        )
        url = urlsplit(self.base_url)
        if (url.scheme not in {"https", "http", "wss", "ws"} or not url.netloc
                or url.username or url.password or url.query or url.fragment):
            raise ValueError(
                "GPT_LIVE_BASE_URL must be an HTTP(S) session endpoint without "
                "credentials/query/fragment"
            )
        self._url_scheme_migrated = url.scheme in {"wss", "ws"}
        if self._url_scheme_migrated:
            # Preserve an existing endpoint's host/path, but never silently
            # treat WebRTC as a WebSocket connection or fall back on rejection.
            url = url._replace(scheme={"wss": "https", "ws": "http"}[url.scheme])
            self.base_url = urlunsplit(url)
            logger.warning(
                "GPT-Live now uses WebRTC: converting the configured WS scheme "
                "to HTTP for SDP session creation (host/path unchanged)."
            )
        self._peer = None
        self._peer_close_task = None
        self._channel = None
        self._input_track = None
        self._audio_tasks = set()
        self._diagnostic_tasks = set()
        self._audio_nack = None
        self._data_channel_messages = None
        self._network_statistics = {"status": "not_collected"}
        self._event_queue = asyncio.Queue()
        self._channel_open = asyncio.Event()
        self._ready = asyncio.Event()
        self._closed = asyncio.Event()
        self._failure = None
        self._closing = False
        self._started = False
        self.session_id = None
        self.interaction_config = {}
        self.voice_usage = None
        self.backend_usage = {}
        self.protocol_errors = []
        self._continuation_commands = set()
        self._received_audio_bytes = 0
        self._received_audio_gap_ms = 0.0
        self._received_audio_overlap_ms = 0.0
        self._media_track_seen = False
        self.finalization = {"status": "not_started"}

    @property
    def has_unclosed_connection(self):
        # aiortc sets connectionState=closed before all its teardown awaits
        # finish. Both the close coroutine and media consumers must terminate.
        return bool(
            self._peer is not None and (
                self._peer.connectionState != "closed"
                or self._peer_close_task is None
                or not self._peer_close_task.done()
                or self._peer_close_task.cancelled()
                or self._peer_close_task.exception() is not None
            )
            or any(not task.done() for task in self._audio_tasks)
            or any(not task.done() for task in self._diagnostic_tasks)
        )

    @property
    def is_connected(self):
        return bool(
            self._started and not self._closing and not self._closed.is_set()
            and self._peer is not None
            and self._peer.connectionState not in {"failed", "closed"}
            and self._channel is not None and self._channel.readyState == "open"
        )

    def check_health(self):
        if self._failure is not None:
            raise self._failure
        if self._closed.is_set() and not self._closing:
            raise ConnectionError("GPT-Live session closed before the task ended")

    def session_config(self, system_prompt: str, tools: list[Tool]):
        backend = {
            "model": self.backend_model,
            "instructions": system_prompt,
            # Non-strict preserves optional parameters in the benchmark schema.
            "tools": [
                {"type": "function", **t.openai_schema["function"], "strict": False}
                for t in tools
            ],
            "tool_choice": "auto",
        }
        if self.reasoning_effort is not None:
            backend["reasoning"] = {"effort": self.reasoning_effort}
        return {
            "model": self.model,
            # Fixed conversation policy only; no simulator intent labels or
            # per-utterance hints are exposed to the frontend.
            "instructions": system_prompt
            + (
                "\nUse your Responses backend for reasoning and tool operations; "
                "communicate its results through the spoken conversation."
            ) + FRONTEND_LISTENING_POLICY,
            "audio": {
                "output": {"voice": self.voice},
            },
            "delegation": {"type": "responses", "responses": backend},
        }

    async def connect(self, system_prompt: str, tools: list[Tool], vad_config=None):
        GPTLiveVADConfig.model_validate(
            vad_config.model_dump()
            if hasattr(vad_config, "model_dump")
            else vad_config or {}
        )
        if self.has_unclosed_connection:
            raise AttemptIsolationError("GPT-Live previous resources are still open")
        if not self._api_key:
            raise ValueError(
                "GPT-Live requires GPT_LIVE_API_KEY or OPENAI_API_KEY "
                "(or an explicit api_key)"
            )
        self._event_queue = asyncio.Queue()
        self._channel_open = asyncio.Event()
        self._ready = asyncio.Event()
        self._closed = asyncio.Event()
        self._failure = None
        self._closing = False
        self._started = False
        self.session_id = None
        self.voice_usage = None
        self.backend_usage = {}
        self.protocol_errors = []
        self._continuation_commands = set()
        self.finalization = {"status": "pending"}
        self._received_audio_bytes = 0
        self._received_audio_gap_ms = 0.0
        self._received_audio_overlap_ms = 0.0
        self._media_track_seen = False
        self._audio_nack = None
        self._data_channel_messages = None
        self._network_statistics = {"status": "not_collected"}
        self._diagnostic_tasks.clear()
        session = self.session_config(system_prompt, tools)
        try:
            self._peer = self._create_peer()
            self._peer_close_task = None
            peer = self._peer
            from aiortc import RTCSessionDescription

            from tau2.voice.audio_native.gpt_live.media import LiveInputAudioTrack
            from tau2.voice.audio_native.gpt_live.webrtc_support import (
                AudioNackSupport,
                DataChannelMessageSupport,
            )

            self._data_channel_messages = DataChannelMessageSupport()
            self._input_track = LiveInputAudioTrack()
            peer.addTrack(self._input_track)
            self._channel = peer.createDataChannel("")
            channel = self._channel

            @channel.on("open")
            def on_open():
                if peer is self._peer:
                    self._channel_open.set()

            @channel.on("message")
            def on_message(raw):
                if peer is not self._peer or self._closed.is_set():
                    return
                try:
                    self._data_channel_messages.record_received_message(raw)
                    self._accept_event(json.loads(raw))
                except Exception as error:
                    self._set_failure(error)

            @channel.on("close")
            def on_channel_close():
                if peer is self._peer and not self._closing:
                    self._set_failure(ConnectionError("GPT-Live data channel closed"))

            @peer.on("connectionstatechange")
            def on_state():
                if (peer is self._peer and not self._closing
                        and peer.connectionState in {"failed", "closed"}):
                    self._set_failure(ConnectionError(
                        f"GPT-Live WebRTC connection {peer.connectionState}"
                    ))

            @peer.on("track")
            def on_track(track):
                if peer is not self._peer or self._closing:
                    track.stop()
                    return
                if track.kind != "audio" or self._media_track_seen:
                    track.stop()
                    self._set_failure(ValueError("GPT-Live expected one remote audio track"))
                    return
                self._media_track_seen = True
                task = asyncio.create_task(self._receive_audio(track))
                self._audio_tasks.add(task)
                def finished(task):
                    self._audio_tasks.discard(task)
                    if not task.cancelled() and task.exception() is not None:
                        self._set_failure(task.exception())
                task.add_done_callback(finished)

            self._audio_nack = AudioNackSupport(peer)
            offer = self._audio_nack.prepare_offer(await peer.createOffer())
            offer = self._data_channel_messages.prepare_offer(offer)
            await peer.setLocalDescription(offer)
            self._data_channel_messages.confirm_local_description(peer.localDescription.sdp)
            answer = await self._exchange_sdp(session, peer.localDescription.sdp)
            transport = answer.get("transport") or {}
            if transport.get("type") != "webrtc" or not transport.get("sdp"):
                raise ValueError("GPT-Live session creation did not return a WebRTC SDP answer")
            self.session_id = (answer.get("session") or {}).get("id")
            self._data_channel_messages.accept_answer(transport["sdp"])
            await peer.setRemoteDescription(RTCSessionDescription(
                sdp=transport["sdp"], type="answer"
            ))
            self._audio_nack.accept_answer(transport["sdp"])
            await self._channel_open.wait()
            self.check_health()
            await self._ready.wait()
            self.check_health()
            if not self._started:
                raise ConnectionError("GPT-Live did not confirm session.started")
            self.interaction_config = session_settings_evidence(
                provider="gpt-live",
                model=self.model,
                sent=session,
                confirmed=self._confirmed_session,
                input_sample_rate=16000,
                output_sample_rate=16000,
            )
            self.interaction_config.update(
                {
                    "transport": "webrtc",
                    "session_endpoint_scheme_migrated": self._url_scheme_migrated,
                    "backend_model": self.backend_model,
                    "delegation_mode": "responses",
                    "turn_detection": "live_native_continuous_audio",
                    "provider_voice_done_event": False,
                    "provider_interruption_event": False,
                    "transcript_alignment": "fragment_ingress_audio_position",
                    "round_completion": "existing_task_stop_rules",
                    "silence_implies_completion": False,
                    "audio_nack": self._audio_nack.evidence(),
                    "data_channel": self._data_channel_messages.evidence(),
                    # Local evidence only: the adapter flushes tool outputs
                    # before receiving this tick's provider events.
                    "client_strategies": {
                        "tool_result_delivery": "before_tick_receive",
                        "continuation_gate": "completed_output_owners_and_all_known_tool_results",
                        "input_pacing": "independent_rtp_track_20ms_no_burst_catchup",
                        "audio_queue_timing": "local_monotonic_receipt_and_playback",
                        "speech_activity": "pcm16_absolute_peak_gt_32_no_audio_mutation",
                    },
                }
            )
        except BaseException as error:
            try:
                await self.disconnect()
            except BaseException as cleanup_error:
                error.add_note(f"GPT-Live startup cleanup unconfirmed: {cleanup_error!r}")
            raise

    @staticmethod
    def _create_peer():
        try:
            from aiortc import RTCConfiguration, RTCPeerConnection
        except ImportError as error:
            raise ImportError("GPT-Live WebRTC requires the live extra: pip install '.[live]'") from error
        return RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))

    async def _exchange_sdp(self, session, sdp):
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=False) as client:
            response = await client.post(
                self.base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"session": session, "transport": {"type": "webrtc", "sdp": sdp}},
            )
            response.raise_for_status()
            return response.json()

    def _set_failure(self, error):
        if self._failure is None:
            self._failure = error
        self._ready.set()
        self._channel_open.set()

    async def _send_raw(self, event):
        payload = {"event_id": uuid.uuid4().hex, **event}
        # Register before queueing the command so later rejection events
        # can be correlated even before the adapter handles its return value.
        if payload["type"] == "response.create":
            self._continuation_commands.add(payload["event_id"])
        if self._channel is None or self._channel.readyState != "open":
            raise ConnectionError("GPT-Live data channel is not open")
        self._channel.send(json.dumps(payload))
        return payload["event_id"]

    def retire_continuation_command(self, event_id):
        self._continuation_commands.discard(event_id)

    def record_protocol_error(self, envelope, *, fatal=True):
        """Keep error identity even when a failed tick is never serialized."""
        nested = (
            envelope.get("event") if envelope.get("type") == "response.event" else None
        )
        source = nested if isinstance(nested, dict) else envelope
        error = source.get("error") or source
        detail = {
            "source": "responses" if nested is not None else "live",
            "event_id": envelope.get("event_id"),
            "client_event_id": error.get("client_event_id")
            or envelope.get("client_event_id"),
            "delegation_id": envelope.get("delegation_id"),
            "response_id": source.get("response_id")
            or (source.get("response") or {}).get("id"),
            "sequence_number": source.get("sequence_number"),
            "code": error.get("code"),
            "message": error.get("message"),
            "param": error.get("param"),
            "fatal": fatal,
        }
        if detail not in self.protocol_errors:
            self.protocol_errors.append(detail)
        failure = provider_application_error(
            "GPT-Live backend" if nested is not None else "GPT-Live",
            code=detail["code"],
            message=detail["message"],
            details=json.dumps(detail, ensure_ascii=False),
        )
        failure.add_note(
            "GPT-Live error context: " + json.dumps(detail, ensure_ascii=False)
        )
        return failure

    async def send(self, event):
        self.check_health()
        if not self.is_connected:
            raise ConnectionError("GPT-Live is not ready for application input")
        return await self._send_raw(event)

    async def send_audio(self, audio: bytes):
        self.check_health()
        if not self.is_connected:
            raise ConnectionError("GPT-Live is not ready for application input")
        self._input_track.append(audio)

    def take_input_media_records(self):
        return self._input_track.take_records() if self._input_track is not None else []

    def media_statistics(self):
        return {
            "input": self._input_track.statistics() if self._input_track is not None else {},
            "received_pcm_bytes": self._received_audio_bytes,
            "remote_pts_gap_ms": self._received_audio_gap_ms,
            "remote_pts_overlap_ms": self._received_audio_overlap_ms,
            "audio_nack": self._audio_nack.evidence() if self._audio_nack else {"status": "not_started"},
            "data_channel": (
                self._data_channel_messages.evidence()
                if self._data_channel_messages else {"status": "not_started"}
            ),
            "network": self._network_statistics,
        }

    async def _capture_network_statistics(self):
        """Bounded, diagnostic-only snapshot before closing the peer."""
        from tau2.voice.audio_native.gpt_live.webrtc_support import (
            serialize_audio_stats,
        )

        if self._peer is None or self._network_statistics["status"] != "not_collected":
            return
        task = None
        try:
            task = asyncio.create_task(self._peer.getStats())
            self._diagnostic_tasks.add(task)
            # Consume any exception even if a badly behaved SDK returns late.
            def finished(done):
                self._diagnostic_tasks.discard(done)
                if not done.cancelled():
                    done.exception()
            task.add_done_callback(finished)
            done, _ = await asyncio.wait({task}, timeout=self.STATS_TIMEOUT)
            if not done:
                task.cancel()
                self._network_statistics = {"status": "timeout"}
            elif task.cancelled():
                self._network_statistics = {"status": "cancelled"}
            else:
                self._network_statistics = serialize_audio_stats(task.result())
        except asyncio.CancelledError:
            if task is not None:
                task.cancel()
            self._network_statistics = {"status": "cancelled"}
            raise
        except Exception as error:
            self._network_statistics = {"status": "unavailable", "error_type": type(error).__name__}

    def _accept_event(self, payload):
        # Audio belongs to RTP, never to the data channel. Locally synthesized
        # media events are also forbidden on the remote event ingress.
        event = LiveEvent.model_validate(payload)
        if event.type.startswith("live.media.") or event.type == "session.output_audio.delta":
            raise ValueError("GPT-Live WebRTC data channel carried an invalid audio event")
        event._received_at_monotonic = monotonic()
        if event.type == "session.output_transcript.delta":
            # Snapshot at data-channel ingress, before tick/event-queue delays.
            # Both this counter and adapter playback use mono 16 kHz PCM16.
            # A private local value cannot be supplied by the remote payload.
            event._transcript_audio_position_bytes = self._received_audio_bytes
        elif event.type == "session.started":
            self._confirmed_session = payload.get("session", {})
            self.session_id = self._confirmed_session.get("id") or self.session_id
            self._started = True
            self._ready.set()
        elif event.type == "error":
            error = payload.get("error", {})
            command_id = error.get("client_event_id") or payload.get(
                "client_event_id"
            )
            recoverable = (
                error.get("code") in self.MISSING_TOOL_OUTPUT_CODES
                and command_id in self._continuation_commands
            )
            failure = self.record_protocol_error(payload, fatal=not recoverable)
            if not recoverable:
                self._set_failure(failure)
        elif event.type == "response.event":
            nested = payload.get("event") or {}
            if nested.get("type") == "error":
                self._set_failure(self.record_protocol_error(payload))
            snapshot = nested.get("response") or {}
            if snapshot.get("id") and snapshot.get("usage") is not None:
                self.backend_usage[snapshot["id"]] = snapshot["usage"]
        elif event.type in {"session.usage.updated", "session.closed"}:
            if isinstance(payload.get("usage"), dict):
                self.voice_usage = payload["usage"]  # cumulative, not additive
            if event.type == "session.closed":
                self.finalization = {
                    "status": "confirmed",
                    "reason": payload.get("reason"),
                    "voice_usage": self.voice_usage,
                    "session_id": self.session_id,
                }
                self._closed.set()
                self._ready.set()
                self._channel_open.set()
        self._event_queue.put_nowait(event)

    async def _receive_audio(self, track):
        from fractions import Fraction

        from aiortc.mediastreams import MediaStreamError
        from av import AudioResampler

        # Per-session state; no old decoded samples or resampler history can
        # enter a reconnect. Decoding runs continuously, independent of ticks.
        resampler = AudioResampler(format="s16", layout="mono", rate=16000)
        expected_audio_time = None
        try:
            while not self._closing:
                frame = await track.recv()
                received_at = monotonic()
                audio_time = frame.pts * frame.time_base if frame.pts is not None else None
                gap_ms = 0.0
                if audio_time is not None:
                    if expected_audio_time is not None:
                        gap_ms = float(audio_time - expected_audio_time) * 1000
                        self._received_audio_gap_ms += max(0, gap_ms)
                        self._received_audio_overlap_ms += max(0, -gap_ms)
                    expected_audio_time = audio_time + Fraction(frame.samples, frame.sample_rate)
                for converted in resampler.resample(frame):
                    pcm = converted.to_ndarray().reshape(-1).astype("<i2", copy=False).tobytes()
                    event = LiveEvent(
                        type="live.media.audio", delta=base64.b64encode(pcm).decode("ascii"),
                        media={"source": "local_webrtc_decoded_audio", "pts": frame.pts,
                               "time_base": str(frame.time_base), "sample_rate": frame.sample_rate,
                               "samples": frame.samples, "pts_gap_ms": gap_ms},
                    )
                    event._received_at_monotonic = received_at
                    event._audio_start_byte = self._received_audio_bytes
                    self._received_audio_bytes += len(pcm)
                    self._event_queue.put_nowait(event)
        except MediaStreamError:
            if not self._closing:
                raise ConnectionError("GPT-Live remote audio track ended unexpectedly") from None
        finally:
            track.stop()

    async def receive_until(self, deadline):
        while True:
            self.check_health()
            remaining = deadline - asyncio.get_running_loop().time()
            if not self._event_queue.empty():
                yield self._event_queue.get_nowait()
            elif remaining <= 0:
                break
            else:
                try:
                    event = await asyncio.wait_for(
                        self._event_queue.get(), min(remaining, 0.05)
                    )
                    yield event
                except asyncio.TimeoutError:
                    continue

    async def disconnect(self):
        if self._closing and self._peer is None and not self._audio_tasks and not self._diagnostic_tasks:
            return  # Idempotent cleanup preserves the first final media ledger.
        self._closing = True
        try:
            if self._started and self._channel is not None and not self._closed.is_set():
                try:
                    await self._send_raw({"type": "session.close"})
                    await asyncio.wait_for(self._closed.wait(), self.CLOSE_EVENT_TIMEOUT)
                except Exception as error:
                    self.finalization = {
                        "status": "unconfirmed", "reason": type(error).__name__,
                        "voice_usage": self.voice_usage, "session_id": self.session_id,
                    }
        finally:
            # A stopped input track cannot hand queued audio to a later session.
            if self._input_track is not None:
                self._input_track.stop()
            tasks = list(self._audio_tasks | self._diagnostic_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                _, pending = await asyncio.wait(tasks, timeout=self.MEDIA_STOP_TIMEOUT)
                if pending:
                    self.finalization["media_stop_unconfirmed"] = len(pending)
            try:
                await self._capture_network_statistics()
            finally:
                # Cancelling the optional snapshot must still close transports.
                if self._peer is not None:
                    if self._peer_close_task is None:
                        self._peer_close_task = asyncio.create_task(self._peer.close())
                    try:
                        # Do not cancel aiortc midway through closing its transports.
                        await asyncio.wait_for(asyncio.shield(self._peer_close_task), self.TRANSPORT_CLOSE_TIMEOUT)
                    except Exception as error:
                        self.finalization["transport_close_error"] = type(error).__name__
                self._started = False
                if self.finalization["status"] == "pending":
                    self.finalization.update(status="unconfirmed", reason="startup_not_confirmed")
                self.finalization["media"] = self.media_statistics()
                self.finalization.setdefault("input_media_tail", []).extend(self.take_input_media_records())
                self.finalization["transport_closed"] = not self.has_unclosed_connection
                if not self.has_unclosed_connection:
                    self._peer = None
                    self._channel = None
                    self._input_track = None
                    self._peer_close_task = None
                    self._audio_tasks.clear()
                    self._diagnostic_tasks.clear()
        if self.has_unclosed_connection:
            raise AttemptIsolationError("GPT-Live transport closure was not confirmed")
