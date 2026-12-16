"""Read-only component validation shared by scoring indices and recombination.

This module intentionally depends on neither evaluators nor simulation models,
so persisted dictionaries and validated model instances use the same contract.
"""

from math import isclose, isfinite, prod


class IncompleteRewardError(ValueError):
    """A component has no complete recorded verdict; it is not an agent failure."""


def record_field(record, name, default=None):
    return (
        record.get(name, default)
        if isinstance(record, dict)
        else getattr(record, name, default)
    )


def _numeric_verdict(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and 0 <= value <= 1
    )


def component_reward(reward_info, component: str) -> float:
    """Return an existing verdict, never infer success from missing checks.

    An explicit breakdown can witness an evaluated empty criterion. Nonempty
    checks take precedence, including negative and N/A verdicts, so a stale
    breakdown cannot hide them. Optional components are validated only when a
    caller asks to score them.
    """
    component = getattr(component, "value", component)
    contracts = {
        "DB": ("db_check", "db_reward"),
        "ACTION": ("action_checks", "action_reward"),
        "INTERRUPTION_ACTION": ("action_checks", "action_reward"),
        "ENV_ASSERTION": ("env_assertions", "reward"),
        "NL_ASSERTION": ("nl_assertions", "met"),
        "COMMUNICATE": ("communicate_checks", "met"),
    }
    if component not in contracts:
        raise IncompleteRewardError(f"Unknown reward component: {component}")
    info = record_field(reward_info, "info") or {}
    if info.get("golden_replay_failed") or (info.get("env") or {}).get(
        "golden_replay_failed"
    ):
        raise IncompleteRewardError("Invalid reference replay requires reevaluation")
    key, field = contracts[component]
    stored = record_field(reward_info, key)
    if stored is None or stored == []:
        value = (record_field(reward_info, "reward_breakdown") or {}).get(component)
        if _numeric_verdict(value):
            return float(value)
        raise IncompleteRewardError(f"Component not evaluated: {component}")
    if component == "DB":
        checks = [stored]
    elif isinstance(stored, list):
        checks = stored
    else:
        raise IncompleteRewardError(f"Invalid check collection: {component}")
    reward = 1.0
    for check in checks:
        value = record_field(check, field)
        if record_field(check, "not_evaluated", False) or value is None:
            raise IncompleteRewardError(f"Incomplete or N/A component: {component}")
        if field == "met":
            if not isinstance(value, bool):
                raise IncompleteRewardError(f"Non-boolean verdict: {component}")
        elif not _numeric_verdict(value):
            raise IncompleteRewardError(f"Invalid numeric verdict: {component}")
        else:
            verdict_field = {
                "DB": "db_match",
                "ACTION": "action_match",
                "INTERRUPTION_ACTION": "action_match",
                "ENV_ASSERTION": "met",
            }[component]
            verdict = record_field(check, verdict_field)
            if not isinstance(verdict, bool):
                raise IncompleteRewardError(
                    f"Missing or non-boolean verdict: {component}.{verdict_field}"
                )
            if not isclose(value, float(verdict), rel_tol=0, abs_tol=1e-6):
                raise IncompleteRewardError(
                    f"Inconsistent boolean/numeric verdict: {component} "
                    f"({verdict_field}={verdict!r}, {field}={value!r})"
                )
        reward *= float(value)
    return reward


def validated_components(reward_info, basis) -> dict[str, float]:
    """Read complete component verdicts, rejecting contradictory breakdowns.

    The lower-level reader intentionally returns the detailed verdict. Scoring
    and rewriting callers must additionally validate the persisted aggregate;
    silently preferring either side would erase evidence of an evaluator bug.
    """
    breakdown = record_field(reward_info, "reward_breakdown") or {}
    values = {}
    for component in basis:
        key = getattr(component, "value", component)
        value = component_reward(reward_info, key)
        if key in breakdown and (
            not _numeric_verdict(breakdown[key])
            or not isclose(value, breakdown[key], rel_tol=0, abs_tol=1e-6)
        ):
            raise IncompleteRewardError(
                f"Inconsistent component breakdown: {key} "
                f"(checks={value}, breakdown={breakdown[key]!r})"
            )
        values[key] = value
    return values


def validate_reward_consistency(reward_info) -> None:
    """Check the ORIGINAL active basis and total without changing the record.

    A None/empty basis retains the existing no-criteria/premature-end contract.
    Optional diagnostic components outside the basis do not invalidate a score.
    """
    basis = record_field(reward_info, "reward_basis")
    if not basis:
        return
    expected = prod(validated_components(reward_info, basis).values())
    total = record_field(reward_info, "reward")
    if not _numeric_verdict(total) or not isclose(
        expected, total, rel_tol=0, abs_tol=1e-6
    ):
        raise IncompleteRewardError(
            f"Inconsistent total reward (components={expected}, reward={total!r})"
        )
