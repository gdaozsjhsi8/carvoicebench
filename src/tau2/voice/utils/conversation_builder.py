import logging
from copy import deepcopy
from pathlib import Path
from typing import Optional

from tau2.data_model.audio import AudioData
from tau2.data_model.message import Message, ParticipantMessageBase, ParticipantRole
from tau2.data_model.simulation import SimulationRun
from tau2.voice.utils.audio_io import load_wav_file, play_audio
from tau2.voice.utils.audio_preprocessing import merge_audio_datas

logger = logging.getLogger(__name__)


def make_conversation_audio(
    audio_datas: list[AudioData], silence_duration_ms: int = 1000
) -> AudioData:
    """
    Make a conversation audio from a list of audio datas.

    Args:
        audio_datas: List of audio datas to make a conversation audio from.
        silence_duration_ms: Duration of silence between audio datas in milliseconds.

    Returns:
        AudioData: The conversation audio.
    """
    #

    # Concatenate all audio datas with silence between them.
    return merge_audio_datas(audio_datas, silence_duration_ms)


def get_audio_datas(
    messages: list[Message], roles: list[ParticipantRole]
) -> dict[ParticipantRole, list[tuple[Optional[int], Optional[str], AudioData]]]:
    """
    Get the audio datas from a list of messages.

    Args:
        messages: List of messages to get the audio datas from.
        roles: List of roles to get the audio datas for.
    Returns:
        Dictionary of audio datas by role.
    """
    audio_datas = {role: [] for role in roles}
    for message in messages:
        if not isinstance(message, ParticipantMessageBase):
            continue
        if message.role not in roles:
            continue
        if message.is_tool_call():
            continue
        if message.is_audio:
            if message.role not in audio_datas:
                raise ValueError(f"Invalid role: {message.role}")
            if message.audio_content is not None:
                audio_bytes = message.get_audio_bytes()
                # Skip if audio_content exists but decodes to None/empty
                if audio_bytes is None or len(audio_bytes) == 0:
                    raise ValueError(f"No audio bytes for audio message: {message}")
                if message.audio_format is None:
                    raise ValueError(f"No audio format info for message: {message}")
                audio_data = AudioData(
                    data=audio_bytes,
                    format=deepcopy(message.audio_format),
                    audio_path=message.audio_path,
                )
            elif message.audio_path is not None:
                audio_data = load_wav_file(message.audio_path)
            else:
                raise ValueError(f"No audio source for audio message: {message}")
            audio_datas[message.role].append(
                (message.turn_idx, message.timestamp, audio_data)
            )
    return audio_datas


def generate_simulation_audio(
    simulation: SimulationRun, output_dir: str | Path | None = None
) -> dict[str, Optional[AudioData]]:
    """Compatibility entry point using the canonical full-duplex tick timeline.

    Concatenating the flattened message view separately for each speaker
    discards silence and overlap. Use the same PCM/labels as the batch exporter;
    ``output_dir=None`` retains the original in-memory playback interface.
    """
    from tau2.voice.synthesis.conversation_builder import (
        generate_simulation_audio as generate_tick_audio,
    )

    return generate_tick_audio(simulation, output_dir)


def play_conversation_audio(simulation: SimulationRun, role: str) -> None:
    """
    Play a conversation audio from a list of audio datas.
    Args:
        simulation: Simulation run to play audio for.
        role: Role to play audio for. Can be "user", "assistant", or "both".
    """
    audio_datas = generate_simulation_audio(simulation, None)
    audio_data = audio_datas.get(role, None)
    if audio_data is None:
        raise ValueError(f"No audio data found for role: {role}")
    play_audio(audio_data)
