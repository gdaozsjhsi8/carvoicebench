import pandas as pd
from loguru import logger

from tau2.data_model.simulation import Results, RewardInfo, RewardType
from tau2.environment.toolkit import ToolType
from tau2.metrics.agent_metrics import is_successful
from tau2.registry import registry


def get_write_tools(domain):
    env = registry.get_env_constructor(domain)()
    user_write_tools = []
    agent_write_tools = []

    for tool in env.tools.get_tools():
        tool_type = getattr(env.tools, tool).__tool_type__
        if tool_type == ToolType.WRITE:
            agent_write_tools.append(tool)

    if env.user_tools:
        for tool in env.user_tools.get_tools():
            tool_type = getattr(env.user_tools, tool).__tool_type__
            if tool_type == ToolType.WRITE:
                user_write_tools.append(tool)
    return set(agent_write_tools), set(user_write_tools)


def analyze_reward(
    reward_info: RewardInfo, agent_write_tools: set[str], user_write_tools: set[str]
):
    """
    Analyze the reward breakdown.
    """
    # Older/partial results may intentionally omit reward_basis or the
    # component breakdown (for example a task without evaluation criteria or
    # a run that terminated before evaluation).  Treat those components as
    # not applicable instead of failing the whole report with ``TypeError`` or
    # ``KeyError``.  A component that is declared in the basis but has no
    # recorded value is represented as ``False`` because it was not achieved.
    basis = set(reward_info.reward_basis or [])
    reward_breakdown = reward_info.reward_breakdown or {}

    def component_success(component: RewardType):
        if component not in basis:
            return None
        value = reward_breakdown.get(component)
        return is_successful(value) if value is not None else False

    communicate_success = component_success(RewardType.COMMUNICATE)
    env_success = component_success(RewardType.ENV_ASSERTION)
    db_success = component_success(RewardType.DB)

    write_checks = []
    if reward_info.action_checks is not None:
        for action_check in reward_info.action_checks:
            if action_check.action.requestor == "assistant":
                if action_check.action.name in agent_write_tools:
                    write_checks.append(action_check)
            else:
                if action_check.action.name in user_write_tools:
                    write_checks.append(action_check)

    num_write_checks = len(write_checks)
    num_successful_write_checks = sum(1 for check in write_checks if check.action_match)
    reward_analysis = {
        "success": is_successful(reward_info.reward),
        "communication": communicate_success,
        "environment": env_success,
        "database": db_success,
        "num_correct_write_action": num_successful_write_checks,
        "num_write_action": num_write_checks,
    }
    return reward_analysis


def analyze_reward_actions(reward_info: RewardInfo) -> pd.DataFrame:
    """
    Analyze the actions taken by the agent and the user.
    """
    if reward_info is None:
        return None
    reward_breakdown = reward_info.reward_breakdown
    if reward_breakdown is None:
        return None
    rows = []
    if reward_info.action_checks is None:
        return None
    for action_check in reward_info.action_checks:
        row = {
            "requestor": action_check.action.requestor,
            "action_name": action_check.action.name,
            "action": action_check.action.get_func_format(),
            "action_match": action_check.action_match,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def result_reward_analysis(results: Results):
    """
    Analyze the reward breakdown.
    """
    rows = []
    agent_write_tools, user_write_tools = get_write_tools(
        results.info.environment_info.domain_name
    )
    for simulation in results.simulations:
        if simulation.reward_info is None:
            logger.warning(
                f"Skipping reward breakdown for {simulation.task_id} trial "
                f"{simulation.trial}: reward_info is missing",
            )
            continue
        reward_analysis = analyze_reward(
            simulation.reward_info, agent_write_tools, user_write_tools
        )
        reward_analysis["task_id"] = simulation.task_id
        reward_analysis["trial"] = simulation.trial
        rows.append(reward_analysis)
    return pd.DataFrame(rows)


def result_reward_actions_analysis(results: Results):
    """
    Analyze the actions taken by the agent and the user.
    """
    if results.simulations is None:
        logger.warning("Results has no simulations - skipping reward actions analysis")
        return None
    dfs = []
    skipped_count = 0
    for simulation in results.simulations:
        if simulation.reward_info is None:
            skipped_count += 1
            continue
        reward_actions_analysis = analyze_reward_actions(simulation.reward_info)
        if reward_actions_analysis is None:
            continue
        reward_actions_analysis["task_id"] = simulation.task_id
        reward_actions_analysis["trial"] = simulation.trial
        dfs.append(reward_actions_analysis)
    if skipped_count > 0:
        llm = (
            getattr(results.info.agent_info, "llm", "unknown")
            if results.info
            else "unknown"
        )
        domain = (
            getattr(results.info.environment_info, "domain_name", "unknown")
            if results.info
            else "unknown"
        )
        logger.warning(
            f"Skipped {skipped_count}/{len(results.simulations)} simulations with missing reward_info "
            f"for {llm}/{domain}"
        )
    if not dfs:
        return None
    return pd.concat(dfs)
