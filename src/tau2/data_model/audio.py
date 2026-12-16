import base64
from enum import Enum
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, computed_field

from tau2.config import DEFAULT_PCM_SAMPLE_RATE

# Standard sample rates (sourced from config.py - single source of truth)
PCM_SAMPLE_RATE = DEFAULT_PCM_SAMPLE_RATE


def audio_bytes_to_string(data: bytes) -> str:
    """Convert audio bytes to base64 string."""
    return base64.b64encode(data).decode("ascii")


def audio_string_to_bytes(data: str) -> bytes:
    """Convert base64 string to audio bytes."""
    return base64.b64decode(data.encode("ascii"))


class AudioEncoding(str, Enum):
    """Audio encoding format.

    Linear PCM formats (little-endian):
        - PCM_U8: 8-bit unsigned PCM (1 byte per sample) - WAV standard for 8-bit
        - PCM_S16LE: 16-bit signed PCM (2 bytes per sample) - most common
        - PCM_S24LE: 24-bit signed PCM (3 bytes per sample)
        - PCM_S32LE: 32-bit signed PCM (4 bytes per sample)
    """

    # Linear PCM formats with explicit bit depth
    PCM_U8 = "pcm_u8"  # Unsigned 8-bit (WAV standard for 8-bit)
    PCM_S16LE = "pcm_s16le"
    PCM_S24LE = "pcm_s24le"
    PCM_S32LE = "pcm_s32le"

    @property
    def sample_width(self) -> int:
        """Return the sample width in bytes for this encoding."""
        return _ENCODING_SAMPLE_WIDTH[self]

    @property
    def bits_per_sample(self) -> int:
        """Return the bits per sample for this encoding."""
        return self.sample_width * 8

# Mapping from encoding to sample width in bytes
_ENCODING_SAMPLE_WIDTH: dict[AudioEncoding, int] = {
    AudioEncoding.PCM_U8: 1,
    AudioEncoding.PCM_S16LE: 2,
    AudioEncoding.PCM_S24LE: 3,
    AudioEncoding.PCM_S32LE: 4,
}


class AudioFormat(BaseModel):
    """Audio format metadata describing how to interpret raw audio bytes.

    The sample_width is derived from the encoding - no need to specify it separately.

    Examples:
        AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000)  # 16-bit, 16kHz
        AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=44100, channels=2)  # stereo CD
    """

    encoding: AudioEncoding = Field(
        default=AudioEncoding.PCM_S16LE,
        description="Audio encoding format (determines sample width)",
    )
    sample_rate: int = Field(
        default=PCM_SAMPLE_RATE,
        description="Sample rate in Hz (e.g., 8000 for telephony, 16000 for wideband, 44100 for CD quality)",
    )
    channels: Literal[1, 2] = Field(
        default=1,
        description="Number of audio channels (1 for mono, 2 for stereo)",
    )

    def __str__(self) -> str:
        """Human-readable format description."""
        channel_str = "mono" if self.channels == 1 else "stereo"
        return f"{self.encoding.value}, {self.sample_rate} Hz, {self.bits_per_sample}-bit, {channel_str}"

    @computed_field  # type: ignore[misc]
    @property
    def sample_width(self) -> int:
        """Sample width in bytes (derived from encoding)."""
        return self.encoding.sample_width

    @computed_field  # type: ignore[misc]
    @property
    def bits_per_sample(self) -> int:
        """Bits per sample (derived from encoding)."""
        return self.encoding.bits_per_sample

    @computed_field  # type: ignore[misc]
    @property
    def bytes_per_sample(self) -> int:
        """Bytes per sample (sample_width * channels)."""
        return self.sample_width * self.channels

    @property
    def is_pcm16(self) -> bool:
        """Return True if this is 16-bit PCM format."""
        return self.encoding == AudioEncoding.PCM_S16LE

    @property
    def bytes_per_second(self) -> int:
        """Bytes per second for this format (sample_rate * bytes_per_sample)."""
        return self.sample_rate * self.bytes_per_sample


class AudioData(BaseModel):
    """Audio data in bytes with format metadata."""

    data: bytes = Field(description="Audio data in bytes")
    format: AudioFormat = Field(description="Audio format metadata")
    audio_path: Optional[Path] = Field(
        default=None, description="Path to the generated audio file"
    )

    @computed_field  # type: ignore[misc]
    @property
    def num_samples(self) -> int:
        """Number of samples.

        Formula: num_samples = num_bytes / (sample_width * channels)
        """
        return len(self.data) // self.format.bytes_per_sample

    @computed_field  # type: ignore[misc]
    @property
    def duration(self) -> float:
        """
        Calculate duration of the audio in seconds from the raw bytes and format metadata.

        Formula: duration = num_samples / sample_rate

        Example for PCM16 (16-bit, 16000 Hz, mono):
        - 16000 samples / 16000 Hz = 1.0 second
        """
        return self.num_samples / self.format.sample_rate


# Canonical format for every full-duplex interaction boundary.
PCM_AUDIO_FORMAT = AudioFormat(
    encoding=AudioEncoding.PCM_S16LE,
    sample_rate=PCM_SAMPLE_RATE,
    channels=1,
)
