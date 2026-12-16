"""PCM-only OpenAI Realtime audio format conversion helpers."""

from tau2.config import DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE
from tau2.data_model.audio import AudioEncoding, AudioFormat

OPENAI_PCM16_SAMPLE_RATE = DEFAULT_OPENAI_OUTPUT_SAMPLE_RATE


def audio_format_to_openai(audio_format: AudioFormat) -> dict:
    """Convert a 24kHz PCM16 format to the OpenAI GA format object."""
    if audio_format.encoding != AudioEncoding.PCM_S16LE:
        raise ValueError(
            "OpenAI provider is restricted to PCM_S16LE audio, got "
            f"{audio_format.encoding}"
        )
    if audio_format.sample_rate != OPENAI_PCM16_SAMPLE_RATE:
        raise ValueError(
            f"OpenAI audio/pcm requires {OPENAI_PCM16_SAMPLE_RATE}Hz, "
            f"got {audio_format.sample_rate}Hz"
        )
    if audio_format.channels != 1:
        raise ValueError("OpenAI audio/pcm requires mono audio")
    return {"type": "audio/pcm", "rate": OPENAI_PCM16_SAMPLE_RATE}


def openai_format_to_audio_format(fmt: dict) -> AudioFormat:
    """Create the fixed PCM16 AudioFormat from an OpenAI format object."""
    if fmt.get("type") != "audio/pcm":
        raise ValueError(
            f"Unsupported OpenAI audio format: {fmt.get('type')}. "
            "Only audio/pcm is supported"
        )
    rate = fmt.get("rate", OPENAI_PCM16_SAMPLE_RATE)
    if rate != OPENAI_PCM16_SAMPLE_RATE:
        raise ValueError(
            f"OpenAI audio/pcm requires {OPENAI_PCM16_SAMPLE_RATE}Hz, got {rate}Hz"
        )
    return AudioFormat(
        encoding=AudioEncoding.PCM_S16LE,
        sample_rate=OPENAI_PCM16_SAMPLE_RATE,
        channels=1,
    )
