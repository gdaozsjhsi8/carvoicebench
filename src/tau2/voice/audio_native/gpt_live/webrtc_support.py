"""Scoped aiortc SDP configuration and JSON-safe transport diagnostics.

aiortc 1.15.0 does not enable an audio NACK generator itself. This shim is
deliberately version/field guarded, touches only this peer's audio receivers,
and requires an affirmative SDP answer. It never modifies global codec tables.
"""

from datetime import datetime
from time import monotonic


class DataChannelMessageSupport:
    """Advertise tested receive capacity on this peer, without global patches.

    SDP max-message-size describes the sender of that SDP's RECEIVE limit.
    The answer's limit therefore applies to client-to-server messages, not to
    server events. Large JSON events are reassembled by SCTP; we never split,
    truncate or rewrite application events here.
    """

    SUPPORTED_AIORTC = "1.15.0"
    RECEIVE_LIMIT_BYTES = 256 * 1024
    SDP_DEFAULT_LIMIT_BYTES = 64 * 1024

    def __init__(self):
        import aiortc

        self._version = aiortc.__version__
        self._status = "not_offered"
        self._mid = None
        self._local_receive_limit = None
        self._remote_receive_limit = None
        self._remote_limit_source = None
        self._received_count = 0
        self._received_bytes = 0
        self._received_max_bytes = 0
        self._received_over_limit = 0

    @staticmethod
    def _data_section(parsed):
        sections = [m for m in parsed.media if m.kind == "application" and m.port != 0]
        if len(sections) != 1 or sections[0].sctp_port is None:
            raise ValueError("GPT-Live SDP must contain one active SCTP data section")
        return sections[0]

    def prepare_offer(self, offer):
        from aiortc import RTCSctpCapabilities, RTCSessionDescription
        from aiortc.sdp import SessionDescription

        if self._version != self.SUPPORTED_AIORTC:
            raise RuntimeError(
                "GPT-Live data channel receive capacity is verified only with "
                f"aiortc {self.SUPPORTED_AIORTC}; found {self._version}"
            )
        parsed = SessionDescription.parse(offer.sdp)
        section = self._data_section(parsed)
        section.sctpCapabilities = RTCSctpCapabilities(
            maxMessageSize=self.RECEIVE_LIMIT_BYTES
        )
        self._mid = section.rtp.muxId
        self._status = "offered"
        return RTCSessionDescription(sdp=str(parsed), type=offer.type)

    def confirm_local_description(self, sdp):
        """Verify the actual SDP sent to the API after setLocalDescription."""
        from aiortc.sdp import SessionDescription

        section = self._data_section(SessionDescription.parse(sdp))
        if (section.rtp.muxId != self._mid or section.sctpCapabilities is None
                or section.sctpCapabilities.maxMessageSize != self.RECEIVE_LIMIT_BYTES):
            raise ValueError("GPT-Live local SDP did not retain the data channel receive limit")
        self._local_receive_limit = section.sctpCapabilities.maxMessageSize
        self._status = "local_description_verified"

    def accept_answer(self, sdp):
        """Record the other direction; do not reduce our receive limit to it."""
        from aiortc.sdp import SessionDescription

        section = self._data_section(SessionDescription.parse(sdp))
        if section.rtp.muxId != self._mid:
            raise ValueError("GPT-Live SDP answer changed the data channel MID")
        capabilities = section.sctpCapabilities
        limit = (
            capabilities.maxMessageSize if capabilities is not None
            else self.SDP_DEFAULT_LIMIT_BYTES
        )
        if limit < 0:
            raise ValueError("GPT-Live SDP answer has a negative data channel receive limit")
        self._remote_receive_limit = limit  # Zero means no advertised limit.
        self._remote_limit_source = "sdp" if capabilities is not None else "sdp_default"
        self._status = "sdp_recorded"

    def record_received_message(self, raw):
        """Count wire UTF-8 bytes before parsing; never alter event delivery."""
        size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
        self._received_count += 1
        self._received_bytes += size
        self._received_max_bytes = max(self._received_max_bytes, size)
        self._received_over_limit += size > self.RECEIVE_LIMIT_BYTES

    def evidence(self):
        return {
            "status": self._status,
            "aiortc_version": self._version,
            "local_receive_limit_bytes": self._local_receive_limit,
            "remote_receive_limit_bytes": self._remote_receive_limit,
            "remote_receive_limit_source": self._remote_limit_source,
            "received_message_count": self._received_count,
            "received_total_bytes": self._received_bytes,
            "received_max_message_bytes": self._received_max_bytes,
            "received_over_advertised_limit_count": self._received_over_limit,
        }


class _NegotiatedNackGenerator:
    """Delegate sequence tracking to aiortc, restricted to negotiated payloads."""

    def __init__(self, payload_types):
        from aiortc.rtcrtpreceiver import NackGenerator

        self._factory = NackGenerator
        self._generator = NackGenerator()
        self._payload_types = set(payload_types)
        self._stream = None
        self.gap_notifications = 0

    @property
    def missing(self):
        return self._generator.missing

    def add(self, packet):
        stream = (packet.ssrc, packet.payload_type)
        if stream != self._stream:
            self._generator = self._factory()
            self._stream = stream
        if packet.payload_type not in self._payload_types:
            return False
        detected = self._generator.add(packet)
        if detected:
            self.gap_notifications += 1
        return detected


class AudioNackSupport:
    SUPPORTED_AIORTC = "1.15.0"
    RECEIVER_FIELD = "_RTCRtpReceiver__nack_generator"

    def __init__(self, peer):
        import aiortc

        self._peer = peer
        self._version = aiortc.__version__
        self._offered = {}
        self._enabled = []
        self._status = "not_offered"

    def prepare_offer(self, offer):
        from aiortc import RTCSessionDescription
        from aiortc.rtcrtpparameters import RTCRtcpFeedback
        from aiortc.sdp import SessionDescription

        audio = [t for t in self._peer.getTransceivers() if t.kind == "audio"]
        if self._version != self.SUPPORTED_AIORTC:
            self._status = "unsupported_aiortc_version"
            return offer
        if not audio or any(
            not hasattr(t.receiver, self.RECEIVER_FIELD)
            or getattr(t.receiver, self.RECEIVER_FIELD) is not None for t in audio
        ):
            self._status = "unsupported_receiver_layout"
            return offer
        parsed = SessionDescription.parse(offer.sdp)
        for section in parsed.media:
            if (section.kind != "audio" or section.port == 0
                    or section.direction not in {"sendrecv", "recvonly", None}):
                continue
            payloads = {}
            for codec in section.rtp.codecs:
                if codec.mimeType.lower() == "audio/rtx":
                    continue
                if not any(f.type == "nack" and not f.parameter for f in codec.rtcpFeedback):
                    codec.rtcpFeedback.append(RTCRtcpFeedback(type="nack"))
                payloads[codec.payloadType] = (codec.mimeType.lower(), codec.clockRate, codec.channels)
            self._offered[section.rtp.muxId] = payloads
        self._status = "offered" if self._offered else "no_receiving_audio"
        return RTCSessionDescription(sdp=str(parsed), type=offer.type)

    def accept_answer(self, answer_sdp):
        from aiortc.sdp import SessionDescription

        if self._status != "offered":
            return
        self._status = "not_negotiated"
        parsed = SessionDescription.parse(answer_sdp)
        for section in parsed.media:
            if (section.kind != "audio" or section.port == 0
                    or section.direction not in {"sendrecv", "sendonly", None}):
                continue
            mid = section.rtp.muxId
            offered = self._offered.get(mid, {})
            accepted = {
                codec.payloadType for codec in section.rtp.codecs
                if offered.get(codec.payloadType)
                == (codec.mimeType.lower(), codec.clockRate, codec.channels)
                and any(f.type == "nack" and not f.parameter for f in codec.rtcpFeedback)
            }
            if not accepted:
                continue
            for transceiver in self._peer.getTransceivers():
                if transceiver.kind != "audio" or transceiver.mid != mid:
                    continue
                receiver = transceiver.receiver
                if (not hasattr(receiver, self.RECEIVER_FIELD)
                        or getattr(receiver, self.RECEIVER_FIELD) is not None):
                    self._status = "unsupported_receiver_layout"
                    continue
                generator = _NegotiatedNackGenerator(accepted)
                setattr(receiver, self.RECEIVER_FIELD, generator)
                self._enabled.append((mid, sorted(accepted), generator))
        if self._enabled:
            self._status = "enabled"

    def evidence(self):
        return {
            "status": self._status,
            "aiortc_version": self._version,
            "offered_audio_mids": sorted(self._offered),
            "receivers": [
                {"mid": mid, "payload_types": payloads,
                 # This is the generator requesting feedback, not proof that
                 # the peer retransmitted or a decoder recovered the audio.
                 "gap_notifications": generator.gap_notifications}
                for mid, payloads, generator in self._enabled
            ],
        }


def serialize_audio_stats(report):
    """Keep SDK fields and units; absent remote reports stay absent, not zero."""
    fields = (
        "id", "type", "timestamp", "kind", "ssrc", "transportId",
        "packetsReceived", "packetsLost", "jitter", "packetsSent", "bytesSent",
        "bytesReceived", "roundTripTime", "fractionLost", "remoteTimestamp",
        "iceRole", "dtlsState",
    )
    records = []
    for entry in report.values():
        if entry.type != "transport" and getattr(entry, "kind", None) != "audio":
            continue
        record = {}
        for field in fields:
            if hasattr(entry, field):
                value = getattr(entry, field)
                record[field] = value.isoformat() if isinstance(value, datetime) else value
        records.append(record)
    return {
        "status": "collected", "source": "aiortc_peer_getStats_before_close",
        "collected_at_monotonic": monotonic(), "records": records,
        "units": {"jitter": "rtp_timestamp_units", "roundTripTime": "seconds",
                  "fractionLost": "rtcp_fraction_0_to_255"},
        "counter_semantics": "cumulative_per_stream_do_not_sum_local_and_remote",
    }
