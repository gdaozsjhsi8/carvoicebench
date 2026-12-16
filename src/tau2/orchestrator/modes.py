"""Communication mode for the full-duplex voice orchestrator."""

from enum import Enum


class CommunicationMode(str, Enum):
    """
    Streaming chunk-based communication where agent and user can send audio
    concurrently and interrupt each other.
    """

    FULL_DUPLEX = "full_duplex"
