"""
Layer 1: Simulation execution.

Runs a pre-built orchestrator and evaluates the result.
No registry dependency, no config parsing, no side effects.
"""

from typing import Optional

from loguru import logger

from tau2.data_model.simulation import SimulationRun
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.full_duplex_orchestrator import FullDuplexOrchestrator
from tau2.orchestrator.modes import CommunicationMode


def run_simulation(
    orchestrator: FullDuplexOrchestrator,
    *,
    evaluation_type: EvaluationType = EvaluationType.ALL,
    env_kwargs: Optional[dict] = None,
) -> SimulationRun:
    """Run a simulation and evaluate the result.

    Takes a fully constructed orchestrator (with agent, user, environment, and task
    already wired in), runs the simulation, evaluates it, and returns the result
    with reward_info attached.

    This is the lowest-level entry point. It has no dependency on the registry
    or RunConfig -- everything is already encapsulated in the orchestrator.

    Args:
        orchestrator: A fully constructed FullDuplexOrchestrator with agent,
            user, environment, and task set.
        evaluation_type: The type of evaluation to perform. Defaults to ALL.
        env_kwargs: Additional kwargs passed to the evaluator's environment
            constructor.

    Returns:
        SimulationRun with reward_info attached.

    Example:
        orchestrator = FullDuplexOrchestrator(
            domain="car_zh", agent=agent, user=user,
            environment=env, task=task, max_steps=6000,
            tick_duration_seconds=0.2,
        )
        result = run_simulation(orchestrator)
        print(result.reward_info.reward)
    """
    if not isinstance(orchestrator, FullDuplexOrchestrator):
        raise TypeError("Only full-duplex voice orchestrators are supported")

    # Run the orchestrator
    simulation = orchestrator.run()

    # Save the actual policy used for this simulation
    simulation.policy = orchestrator.environment.get_policy()

    # Extract context from the orchestrator -- no external params needed
    domain = orchestrator.environment.get_domain_name()
    task = orchestrator.task
    mode = CommunicationMode.FULL_DUPLEX
    solo_mode = getattr(orchestrator, "solo_mode", False)

    # Evaluate
    reward_info = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=evaluation_type,
        solo_mode=solo_mode,
        domain=domain,
        mode=mode,
        env_kwargs=env_kwargs,
    )
    simulation.reward_info = reward_info

    logger.info(
        f"Simulation complete: domain={domain}, task={task.id}, "
        f"reward={reward_info.reward}"
    )

    return simulation
