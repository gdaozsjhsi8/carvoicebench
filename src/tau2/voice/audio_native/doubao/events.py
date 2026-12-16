"""Typed events for the Doubao Realtime Duplex WebSocket protocol.

The Doubao protocol uses a ``session.create`` handshake and ``items`` arrays
for function calls.  These models normalize only the events consumed by the
discrete-time adapter while preserving unknown payloads for diagnostics.
"""

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class BaseDoubaoEvent(BaseModel):
    """Base event emitted by the Doubao Realtime Duplex API."""

    type: str
    event_id: Optional[str] = None


class DoubaoAudioDeltaEvent(BaseDoubaoEvent):
    """A base64-encoded 24 kHz PCM audio fragment."""

    type: Literal["response.output_audio.delta"]
    delta: str = Field(default="", exclude=True)
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = None


class DoubaoAudioStartedEvent(BaseDoubaoEvent):
    """The service has begun synthesizing audio for one response."""

    type: Literal["response.output_audio.started"]
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = None
    tts_type: Optional[str] = None


class DoubaoAudioDoneEvent(BaseDoubaoEvent):
    """Audio output for one response has completed."""

    type: Literal["response.output_audio.done"]
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = None
    status_code: Optional[int] = None


class DoubaoTextDeltaEvent(BaseDoubaoEvent):
    """Incremental text corresponding to the assistant response."""

    type: Literal["response.output_text.delta"]
    delta: str = ""
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = None


class DoubaoTextDoneEvent(BaseDoubaoEvent):
    """Completed assistant response text."""

    type: Literal["response.output_text.done"]
    text: str = ""
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    content_index: Optional[int] = None


class DoubaoTranscriptionStartedEvent(BaseDoubaoEvent):
    """Server-side ASR detected the start of user speech."""

    type: Literal["conversation.item.input_audio_transcription.started"]
    item_id: Optional[str] = None


class DoubaoTranscriptionCompletedEvent(BaseDoubaoEvent):
    """Server-side ASR completed one user utterance."""

    type: Literal["conversation.item.input_audio_transcription.completed"]
    item_id: Optional[str] = None
    transcript: str = ""


class DoubaoTranscriptionDeltaEvent(BaseDoubaoEvent):
    """Incremental server-side ASR text for the active user utterance."""

    type: Literal["conversation.item.input_audio_transcription.delta"]
    item_id: Optional[str] = None
    delta: str = ""


class DoubaoTranscriptionFailedEvent(BaseDoubaoEvent):
    """Server-side ASR failed for an input-audio utterance."""

    type: Literal["conversation.item.input_audio_transcription.failed"]
    item_id: Optional[str] = None
    # The service normally returns an object, but some protocol versions
    # preserve an upstream ASR failure as a plain string. Diagnostics must not
    # turn that provider error into a local Pydantic validation failure.
    error: Any = Field(default_factory=dict)


class DoubaoInputAudioBufferCommittedEvent(BaseDoubaoEvent):
    """Acknowledgement that a client explicitly finalized input audio."""

    type: Literal["input_audio_buffer.committed"]
    item_id: Optional[str] = None


class DoubaoConversationItemEvent(BaseDoubaoEvent):
    """Conversation item lifecycle notification retained for diagnostics."""

    type: Literal["conversation.item.added", "conversation.item.updated"]
    item: dict[str, Any] = Field(default_factory=dict)


class DoubaoFunctionCallArgumentsDoneEvent(BaseDoubaoEvent):
    """One or more completed function calls in the protocol's ``items`` form."""

    type: Literal["response.function_call_arguments.done"]
    response_id: Optional[str] = None
    item_id: Optional[str] = None
    items: list[dict[str, Any]] = Field(default_factory=list)


class DoubaoResponseDoneEvent(BaseDoubaoEvent):
    """The assistant response lifecycle completed."""

    type: Literal["response.done"]
    response_id: Optional[str] = None
    status: Optional[str] = None
    status_details: Any = None


class DoubaoResponseCancelledEvent(BaseDoubaoEvent):
    """The service cancelled an in-progress response."""

    type: Literal["response.canceled"]
    response_id: Optional[str] = None


class DoubaoSessionCreatedEvent(BaseDoubaoEvent):
    """Session creation acknowledgement."""

    type: Literal["session.created"]
    session: dict[str, Any] = Field(default_factory=dict)


class DoubaoSessionUpdatedEvent(BaseDoubaoEvent):
    """Session update acknowledgement."""

    type: Literal["session.updated"]
    session: dict[str, Any] = Field(default_factory=dict)


class DoubaoSessionClosedEvent(BaseDoubaoEvent):
    """Acknowledgement that a realtime session has closed."""

    type: Literal["session.closed"]


class DoubaoErrorEvent(BaseDoubaoEvent):
    """Error returned by the realtime service."""

    type: Literal["error"]
    error: dict[str, Any] = Field(default_factory=dict)


class DoubaoTimeoutEvent(BaseDoubaoEvent):
    """Synthetic timeout used when a tick receives no provider event."""

    type: Literal["timeout"]


class DoubaoUnknownEvent(BaseDoubaoEvent):
    """An event not currently needed by the adapter."""

    raw: dict[str, Any] = Field(default_factory=dict)


_EVENT_TYPES: dict[str, type[BaseDoubaoEvent]] = {
    "response.output_audio.started": DoubaoAudioStartedEvent,
    "response.output_audio.delta": DoubaoAudioDeltaEvent,
    "response.output_audio.done": DoubaoAudioDoneEvent,
    "response.output_text.delta": DoubaoTextDeltaEvent,
    "response.output_text.done": DoubaoTextDoneEvent,
    "conversation.item.input_audio_transcription.started": DoubaoTranscriptionStartedEvent,
    "conversation.item.input_audio_transcription.delta": DoubaoTranscriptionDeltaEvent,
    "conversation.item.input_audio_transcription.completed": DoubaoTranscriptionCompletedEvent,
    "conversation.item.input_audio_transcription.failed": DoubaoTranscriptionFailedEvent,
    "input_audio_buffer.committed": DoubaoInputAudioBufferCommittedEvent,
    "conversation.item.added": DoubaoConversationItemEvent,
    "conversation.item.updated": DoubaoConversationItemEvent,
    "response.function_call_arguments.done": DoubaoFunctionCallArgumentsDoneEvent,
    "response.done": DoubaoResponseDoneEvent,
    "response.canceled": DoubaoResponseCancelledEvent,
    "session.created": DoubaoSessionCreatedEvent,
    "session.updated": DoubaoSessionUpdatedEvent,
    "session.closed": DoubaoSessionClosedEvent,
    "error": DoubaoErrorEvent,
    "timeout": DoubaoTimeoutEvent,
}


def parse_doubao_event(raw_data: dict[str, Any]) -> BaseDoubaoEvent:
    """Convert a raw Doubao WebSocket payload into a typed event."""

    event_type = str(raw_data.get("type", "unknown"))
    event_class = _EVENT_TYPES.get(event_type)
    if event_class is None:
        return DoubaoUnknownEvent(type=event_type, raw=raw_data)
    if event_type == "response.done" and isinstance(raw_data.get("response"), dict):
        response = raw_data["response"]
        raw_data = {
            **raw_data,
            "response_id": raw_data.get("response_id") or response.get("id"),
            "status": raw_data.get("status") or response.get("status"),
            "status_details": raw_data.get("status_details")
            or response.get("status_details"),
        }
    return event_class.model_validate(raw_data)
