"""ByteDance Doubao Realtime Duplex provider integration."""

from tau2.voice.audio_native.doubao.discrete_time_adapter import (
    DiscreteTimeDoubaoAdapter,
)
from tau2.voice.audio_native.doubao.events import (
    BaseDoubaoEvent,
    DoubaoAudioDeltaEvent,
    DoubaoAudioStartedEvent,
    DoubaoConversationItemEvent,
    DoubaoErrorEvent,
    DoubaoFunctionCallArgumentsDoneEvent,
    DoubaoInputAudioBufferCommittedEvent,
    DoubaoResponseDoneEvent,
    DoubaoSessionClosedEvent,
    DoubaoTimeoutEvent,
    DoubaoTranscriptionCompletedEvent,
    DoubaoTranscriptionDeltaEvent,
    DoubaoTranscriptionFailedEvent,
    DoubaoTranscriptionStartedEvent,
    parse_doubao_event,
)
from tau2.voice.audio_native.doubao.provider import (
    DoubaoRealtimeProvider,
    DoubaoVADConfig,
    DoubaoVADMode,
)

__all__ = [
    "BaseDoubaoEvent",
    "DiscreteTimeDoubaoAdapter",
    "DoubaoAudioDeltaEvent",
    "DoubaoAudioStartedEvent",
    "DoubaoConversationItemEvent",
    "DoubaoErrorEvent",
    "DoubaoFunctionCallArgumentsDoneEvent",
    "DoubaoInputAudioBufferCommittedEvent",
    "DoubaoRealtimeProvider",
    "DoubaoResponseDoneEvent",
    "DoubaoSessionClosedEvent",
    "DoubaoTimeoutEvent",
    "DoubaoTranscriptionCompletedEvent",
    "DoubaoTranscriptionDeltaEvent",
    "DoubaoTranscriptionFailedEvent",
    "DoubaoTranscriptionStartedEvent",
    "DoubaoVADConfig",
    "DoubaoVADMode",
    "parse_doubao_event",
]
