#!/usr/bin/env python3
"""
Script to recombine rewards in results.json using updated reward_basis from tasks.json.

This script does NOT re-run evaluators - it just recombines existing component rewards
using the new reward_basis defined in the current task definitions.

Usage:
    python src/tau2/scripts/recombine_rewards.py <experiment_dir>

Example:
    python src/tau2/scripts/recombine_rewards.py data/tmp/gdrive/experiment_2025_01_22_v3_regular_openai_low_vad
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tau2.utils.io_utils import load_results_dict
from tau2.evaluator.trace_evidence import EvaluationEvidenceError
from tau2.data_model.simulation import SimulationIndexEntry
from tau2.data_model.reward_validation import (
    IncompleteRewardError,
    validate_reward_consistency,
    validated_components,
)


def compute_component_reward(reward_info: dict, component: str) -> float:
    """Recompose only complete, explicitly evaluated components."""
    try:
        return validated_components(reward_info, [component])[component]
    except IncompleteRewardError as error:
        raise EvaluationEvidenceError(str(error)) from error


def recombine_reward(reward_info: dict, new_basis: list[str]) -> tuple[float, dict]:
    """
    Recombine reward using a new reward_basis.

    Returns:
        Tuple of (new_reward, new_breakdown)
    """
    # Recombination may change the selected basis, but must not silently repair
    # an already contradictory source total or component breakdown.
    try:
        validate_reward_consistency(reward_info)
    except IncompleteRewardError as error:
        raise EvaluationEvidenceError(str(error)) from error
    reward = 1.0
    breakdown = {}

    for component in new_basis:
        component_reward = compute_component_reward(reward_info, component)
        breakdown[component] = component_reward
        reward *= component_reward

    return reward, breakdown


def recombine_results(experiment_dir: str, domain: str | None = None) -> None:
    """
    Recombine rewards in results.json files using updated task definitions.

    Args:
        experiment_dir: Path to experiment directory containing subdirectories with results.json
        domain: Optional domain to filter (e.g., 'car_zh'). If None, processes all.
    """
    experiment_path = Path(experiment_dir)
    if not experiment_path.exists():
        print(f"Error: Directory not found: {experiment_dir}")
        sys.exit(1)

    # Find all results.json files (follow symlinks, use find for speed on network drives)
    print(f"Searching for results.json files in {experiment_dir}...")
    try:
        result = subprocess.run(
            ["find", "-L", str(experiment_path), "-name", "results.json", "-type", "f"],
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout for find
        )
        results_files = [Path(p) for p in result.stdout.strip().split("\n") if p]
    except subprocess.TimeoutExpired:
        print("Error: Search timed out. Try a more specific directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error searching for files: {e}")
        sys.exit(1)

    if not results_files:
        print(f"No results.json files found in {experiment_dir}")
        sys.exit(1)

    print(f"Found {len(results_files)} results.json file(s)")

    for results_file in results_files:
        print(f"\nProcessing: {results_file}")

        # Load results (supports both JSON and directory formats)
        results = load_results_dict(results_file)

        # Get domain from results
        domain_name = (
            results.get("info", {}).get("environment_info", {}).get("domain_name")
        )
        if not domain_name:
            print("  Warning: Could not determine domain, skipping")
            continue

        if domain and domain_name != domain:
            print(f"  Skipping domain {domain_name}")
            continue

        # Load current task definitions
        tasks_file = Path(f"data/tau2/domains/{domain_name}/tasks.json")
        if not tasks_file.exists():
            print(f"  Warning: Tasks file not found: {tasks_file}, skipping")
            continue

        with open(tasks_file, "r") as f:
            tasks_data = json.load(f)

        # Build task lookup by ID
        tasks_by_id = {task["id"]: task for task in tasks_data}

        # Update tasks in results with new reward_basis
        updated_task_count = 0
        for task in results.get("tasks", []):
            task_id = task.get("id")
            if task_id in tasks_by_id:
                new_ec = tasks_by_id[task_id].get("evaluation_criteria", {})
                new_basis = new_ec.get("reward_basis")
                if new_basis:
                    if task.get("evaluation_criteria") is None:
                        task["evaluation_criteria"] = {}
                    task["evaluation_criteria"]["reward_basis"] = new_basis
                    updated_task_count += 1

        print(f"  Updated reward_basis for {updated_task_count} tasks")

        # Recombine rewards for each simulation
        simulations = results.get("simulations", [])
        updated_sim_count = 0
        skipped_not_evaluated = 0
        for sim in simulations:
            task_id = sim.get("task_id")
            reward_info = sim.get("reward_info")

            if not reward_info:
                continue

            # Recombine only supported, previously evaluated terminations.
            # Other records retain their original score and error evidence.
            # Check 1: Original reward_basis was None (evaluation never ran)
            original_basis = reward_info.get("reward_basis")
            # Check 2: Termination reason indicates premature end (more reliable)
            termination_reason = sim.get("termination_reason")
            valid_terminations = {"agent_stop", "user_stop", "max_interaction_rounds"}

            if original_basis is None or termination_reason not in valid_terminations:
                # Recombination is not reevaluation. Preserve original error
                # and termination evidence; never fabricate or erase scores.
                skipped_not_evaluated += 1
                continue

            # Get new reward_basis from updated task
            task = tasks_by_id.get(task_id)
            if not task:
                continue

            new_basis = task.get("evaluation_criteria", {}).get("reward_basis")
            if not new_basis:
                continue

            # Recombine reward
            old_reward = reward_info.get("reward")
            try:
                new_reward, new_breakdown = recombine_reward(reward_info, new_basis)
            except EvaluationEvidenceError as exc:
                sim["info"] = dict(sim.get("info") or {})
                sim["info"].update(
                    {
                        "valid_for_scoring": False,
                        "evaluation_status": "needs_reevaluation",
                        "evaluation_error": str(exc),
                    }
                )
                skipped_not_evaluated += 1
                continue

            # Update reward_info
            reward_info["reward"] = new_reward
            reward_info["reward_basis"] = new_basis
            reward_info["reward_breakdown"] = new_breakdown

            if old_reward != new_reward:
                updated_sim_count += 1

        print(
            f"  Recombined rewards for {len(simulations)} simulations ({updated_sim_count} changed, {skipped_not_evaluated} skipped - not evaluated)"
        )

        # Save updated results (format-aware)
        results_path = Path(results_file)
        by_id = {sim["id"]: sim for sim in simulations}
        for entry in results.get("simulation_index") or []:
            sim = by_id.get(entry["id"])
            if sim:
                entry.update(
                    SimulationIndexEntry.from_simulation(sim).model_dump(mode="json")
                )
        sims_dir = results_path.parent / "simulations"
        if sims_dir.is_dir():
            # Dir format: update metadata and individual sim files
            meta = {k: v for k, v in results.items() if k != "simulations"}
            with open(results_path, "w") as f:
                json.dump(meta, f, indent=2)
            for sim in results.get("simulations", []):
                sim_path = sims_dir / f"{sim['id']}.json"
                with open(sim_path, "w") as f:
                    json.dump(sim, f, indent=2)
        else:
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)

        print(f"  Saved: {results_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Recombine rewards in results.json using updated task reward_basis"
    )
    parser.add_argument(
        "experiment_dir",
        help="Path to experiment directory containing results.json files",
    )
    parser.add_argument(
        "--domain",
        help="Optional: only process this domain (e.g., 'car_zh')",
        default=None,
    )

    args = parser.parse_args()
    recombine_results(args.experiment_dir, args.domain)


if __name__ == "__main__":
    main()
