"""Full-duplex streaming voice user exports."""

from tau2.user.user_simulator_base import FullDuplexUser, FullDuplexVoiceUser


def __getattr__(name: str):
    if name == "VoiceStreamingUserSimulator":
        from tau2.user.user_simulator_streaming import VoiceStreamingUserSimulator

        return VoiceStreamingUserSimulator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FullDuplexUser",
    "FullDuplexVoiceUser",
    "VoiceStreamingUserSimulator",
]
