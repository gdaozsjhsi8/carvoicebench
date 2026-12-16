from tau2.data_model.audio import AudioData, AudioEncoding, AudioFormat
from tts import tts_http_stream


def tts_custom(text: str, accent: str = "none") -> AudioData:
    """Synthesize user speech through the custom TTS entry point.

    ``accent`` is part of the project-level custom TTS contract and is passed
    through to the external custom TTS entry point.
    """
    audio_bytes = tts_http_stream(text=text, accent=accent)

    return AudioData(
        data=audio_bytes,
        format=AudioFormat(
            encoding=AudioEncoding.PCM_S16LE,
            sample_rate=16000,
            channels=1,
        ),
    )
