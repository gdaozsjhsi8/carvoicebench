"""Continuous WebRTC input media with an auditable local PCM timeline.

The framework queues mono PCM16 at 16 kHz. aiortc's negotiated audio encoder
resamples these frames as needed (Opus uses 48 kHz). No simulator text, turn
labels or tool information enters the media track.
"""

import asyncio
from collections import deque
from fractions import Fraction
from time import monotonic

import numpy as np
from aiortc import AudioStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame

from tau2.config import DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS
from tau2.data_model.audio import PCM_SAMPLE_RATE


class LiveInputAudioTrack(AudioStreamTrack):
    """Clock actual queued samples independently of the simulator's ticks.

    Records describe handoff to the local RTP sender, not remote receipt or
    semantic recognition. Underrun padding has no simulator source span.
    All queue access happens on the provider's single background event loop.
    """

    def __init__(self):
        super().__init__()
        self.sample_rate = PCM_SAMPLE_RATE
        self.frame_ms = DEFAULT_AUDIO_NATIVE_VOIP_PACKET_INTERVAL_MS
        self.samples_per_frame = self.sample_rate * self.frame_ms // 1000
        self.frame_bytes = self.samples_per_frame * 2
        self._segments = deque()
        self._records = []
        self._next_frame_at = None
        self._timestamp = 0
        self._queued_bytes = 0
        self._enqueued_bytes = 0
        self._consumed_bytes = 0
        self._padding_bytes = 0
        self._frames = 0
        self._max_queued_bytes = 0
        self._max_schedule_lag_ms = 0.0
        self._schedule_gap_ms = 0.0

    def append(self, audio: bytes):
        if self.readyState != "live":
            raise ConnectionError("GPT-Live input track is closed")
        if len(audio) % 2:
            raise ValueError("GPT-Live requires complete PCM16 samples")
        if audio:
            self._segments.append((bytes(audio), 0, self._enqueued_bytes))
            self._enqueued_bytes += len(audio)
            self._queued_bytes += len(audio)
            self._max_queued_bytes = max(self._max_queued_bytes, self._queued_bytes)

    async def recv(self):
        if self.readyState != "live":
            raise MediaStreamError
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._next_frame_at is None:
            self._next_frame_at = now
        await asyncio.sleep(max(0.0, self._next_frame_at - loop.time()))
        if self.readyState != "live":
            raise MediaStreamError
        # Measure after waking: a stalled loop can oversleep even when recv()
        # began early. Rebase this frame as well, avoiding a second immediate
        # frame on the next call after a long sleep overshoot.
        now = loop.time()
        lag_ms = max(0.0, (now - self._next_frame_at) * 1000)
        self._max_schedule_lag_ms = max(self._max_schedule_lag_ms, lag_ms)
        if lag_ms > self.frame_ms:
            self._schedule_gap_ms += lag_ms
            self._next_frame_at = now
        self._next_frame_at += self.frame_ms / 1000

        audio = bytearray()
        spans = []
        while self._segments and len(audio) < self.frame_bytes:
            data, offset, source_start = self._segments.popleft()
            size = min(len(data) - offset, self.frame_bytes - len(audio))
            spans.append({
                "source_start_byte": source_start + offset,
                "source_end_byte": source_start + offset + size,
                "frame_start_byte": len(audio),
                "frame_end_byte": len(audio) + size,
            })
            audio.extend(data[offset:offset + size])
            offset += size
            if offset < len(data):
                self._segments.appendleft((data, offset, source_start))
        consumed = len(audio)
        padding = self.frame_bytes - consumed
        self._queued_bytes -= consumed
        self._consumed_bytes += consumed
        self._padding_bytes += padding
        self._frames += 1
        audio.extend(bytes(padding))
        frame = AudioFrame.from_ndarray(
            np.frombuffer(audio, dtype="<i2").reshape(1, -1),
            format="s16", layout="mono",
        )
        frame.sample_rate = self.sample_rate
        frame.time_base = Fraction(1, self.sample_rate)
        frame.pts = self._timestamp
        self._records.append({
            "frame_index": self._frames - 1,
            "pts_samples": self._timestamp,
            "sample_rate": self.sample_rate,
            "duration_ms": self.frame_ms,
            "handed_at_monotonic": monotonic(),
            "measurement": "local_rtp_sender_frame_handoff_not_remote_ack",
            "source_bytes": consumed,
            "padding_bytes": padding,
            "source_spans": spans,
            "schedule_lag_ms": lag_ms,
        })
        self._timestamp += self.samples_per_frame
        return frame

    def take_records(self):
        records, self._records = self._records, []
        return records

    def statistics(self):
        return {
            "frame_count": self._frames,
            "source_enqueued_bytes": self._enqueued_bytes,
            "source_handed_to_sender_bytes": self._consumed_bytes,
            "source_pending_bytes": self._queued_bytes,
            "padding_handed_to_sender_bytes": self._padding_bytes,
            "max_queued_ms": self._max_queued_bytes * 500 / self.sample_rate,
            "max_schedule_lag_ms": self._max_schedule_lag_ms,
            "schedule_gap_ms": self._schedule_gap_ms,
            "measurement": "local_rtp_sender_frame_handoff_not_remote_ack",
        }
