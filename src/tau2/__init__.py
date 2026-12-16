"""Tau2 full-duplex PCM voice benchmark framework."""

import tau2.runner as runner
from tau2.agent.base_agent import FullDuplexAgent
from tau2.data_model.simulation import (
    AudioNativeConfig,
    BaseRunConfig,
    RunConfig,
    SimulationRun,
    VoiceRunConfig,
)
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.modes import CommunicationMode
from tau2.registry import Registry, registry
from tau2.run import run_domain
from tau2.user.user_simulator_base import FullDuplexUser
from tau2.utils.display import ConsoleDisplay, MarkdownDisplay


def __getattr__(name: str):
    """Lazily expose the streaming voice user to avoid eager voice imports."""
    if name == "VoiceStreamingUserSimulator":
        from tau2.user.user_simulator_streaming import VoiceStreamingUserSimulator

        return VoiceStreamingUserSimulator
    if name == "FullDuplexOrchestrator":
        from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator

        return FullDuplexOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AudioNativeConfig",
    "BaseRunConfig",
    "CommunicationMode",
    "ConsoleDisplay",
    "Environment",
    "EvaluationType",
    "FullDuplexAgent",
    "FullDuplexOrchestrator",
    "FullDuplexUser",
    "MarkdownDisplay",
    "Registry",
    "RunConfig",
    "SimulationRun",
    "Task",
    "VoiceRunConfig",
    "VoiceStreamingUserSimulator",
    "evaluate_simulation",
    "registry",
    "run_domain",
    "runner",
]
