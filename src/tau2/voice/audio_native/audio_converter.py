"""Shared streaming PCM converter between the framework and provider rates.

The simulation framework exposes PCM_S16LE mono at 16 kHz. Voice providers
also use PCM_S16LE, but some require 24 kHz. This module performs only
stateful sample-rate conversion; it never applies μ-law/A-law companding.

Usage:
    converter = StreamingPCMConverter(
        input_sample_rate=16000,   # provider expects 16kHz PCM16 input
        output_sample_rate=24000,  # provider produces 24kHz PCM16 output
    )

    # In each tick:
    provider_audio = converter.convert_input(framework_pcm)
    framework_pcm = converter.convert_output(provider_audio)

    # On interruption or new session:
    converter.reset()
"""

import audioop
from typing import Optional, Tuple

from tau2.config import DEFAULT_AUDIO_SAMPLE_RATE


def resample_pcm16(
    audio_bytes: bytes,
    source_sample_rate: int,
    target_sample_rate: int,
    resample_state: Optional[Tuple] = None,
) -> Tuple[bytes, Optional[Tuple]]:
    """Resample mono PCM_S16LE while preserving streaming filter state.

    Returns:
        Tuple of (converted audio bytes, new resample state for streaming).
    """
    if len(audio_bytes) == 0:
        return b"", resample_state

    if source_sample_rate == target_sample_rate:
        return audio_bytes, resample_state

    pcm16_resampled, new_state = audioop.ratecv(
        audio_bytes,
        2,  # sample width (16-bit)
        1,  # channels (mono)
        source_sample_rate,
        target_sample_rate,
        resample_state,
    )

    return pcm16_resampled, new_state


class StreamingPCMConverter:
    """Streaming PCM_S16LE sample-rate converter.

    Maintains resample state across calls to avoid audio artifacts at chunk
    boundaries.

    Args:
        input_sample_rate: Provider's expected input rate (e.g., 16000).
        output_sample_rate: Provider's output rate (e.g., 24000).
    """

    def __init__(
        self,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        framework_sample_rate: int = DEFAULT_AUDIO_SAMPLE_RATE,
    ):
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.framework_sample_rate = framework_sample_rate
        self._input_resample_state: Optional[Tuple] = None
        self._output_resample_state: Optional[Tuple] = None
        self._discarded_output_states: dict[tuple, Optional[Tuple]] = {}

    def convert_input(self, framework_audio: bytes) -> bytes:
        """Convert framework PCM to the provider's PCM input rate."""
        result, self._input_resample_state = resample_pcm16(
            framework_audio,
            self.framework_sample_rate,
            self.input_sample_rate,
            self._input_resample_state,
        )
        return result

    def convert_output(self, provider_audio: bytes) -> bytes:
        """Convert provider PCM output to the framework's PCM rate."""
        result, self._output_resample_state = resample_pcm16(
            provider_audio,
            self.output_sample_rate,
            self.framework_sample_rate,
            self._output_resample_state,
        )
        return result

    def count_discarded_output_bytes(
        self, provider_audio: bytes, *, stream_key: tuple = (None, None, None)
    ) -> int:
        """Measure discarded PCM without touching the live playback resampler.

        Counts are framework-rate PCM16 equivalents on an independent dropped
        stream, not played bytes. Keep the measurement state per owner so
        splitting a dropped stream into packets does not change its count.
        It intentionally cannot change either input or live output history.
        """
        converted, state = resample_pcm16(
            provider_audio,
            self.output_sample_rate,
            self.framework_sample_rate,
            self._discarded_output_states.get(stream_key),
        )
        self._discarded_output_states[stream_key] = state
        return len(converted)

    def set_output_sample_rate(self, output_sample_rate: int) -> None:
        """Update the provider output rate and reset output resampling state."""
        if output_sample_rate <= 0:
            raise ValueError("output_sample_rate must be positive")
        if output_sample_rate == self.output_sample_rate:
            return

        self.output_sample_rate = output_sample_rate
        self._output_resample_state = None
        self._discarded_output_states.clear()

    def reset(self) -> None:
        """Reset resample state. Call on interruption or new session."""
        self._input_resample_state = None
        self._output_resample_state = None
        self._discarded_output_states.clear()
