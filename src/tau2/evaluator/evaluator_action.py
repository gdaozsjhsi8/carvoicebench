import json
import inspect
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    Tick,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import ActionCheck, RewardInfo
from tau2.data_model.tasks import Action, RewardType, Task
from tau2.data_model.tool_result_status import ToolResultStatus, classify_tool_result
from tau2.environment.toolkit import ToolType
from tau2.evaluator.action_equivalence import (
    expand_controlled_write,
    freeze_write_value,
    is_known_write_tool,
    is_order_sensitive_strict_write,
    strict_write_matches_action,
)
from tau2.evaluator.evaluator_base import EvaluatorBase
from tau2.evaluator.navigation_confirmation import navigation_execution_error
from tau2.evaluator.trace_evidence import (
    CallEvidence,
    collect_tick_evidence,
    observed_vehicle_fields,
    collect_message_evidence,
    EvaluationEvidenceError,
    result_failed,
    result_status,
)


_RESULT_EQUIVALENT_READ_TOOLS = {
    "get_weather",
    "search_poi_at_location",
    "search_poi_along_the_route",
}


def _tool_call_dict(tool_call: ToolCall) -> dict:
    return tool_call.model_dump()


@dataclass(frozen=True)
class ActionMatchingContext:
    """Task-local information used for deterministic READ equivalence."""

    tool_argument_defaults: dict[str, dict[str, Any]]
    golden_tool_results: dict[str, Any]


def build_tool_argument_defaults(environment: Any) -> dict[str, dict[str, Any]]:
    """Collect declared defaults from the tools actually exposed by an env."""
    defaults: dict[str, dict[str, Any]] = {}
    for toolkit in (environment.tools, environment.user_tools):
        if toolkit is None:
            continue
        exposed_tools = toolkit.get_tools()
        for tool_name, tool in exposed_tools.items():
            signature = inspect.signature(toolkit.tools[tool_name])
            available_parameters = set(tool.params.model_fields)
            tool_defaults = {
                parameter_name: deepcopy(parameter.default)
                for parameter_name, parameter in signature.parameters.items()
                if parameter_name in available_parameters
                and parameter.default is not inspect.Parameter.empty
            }
            if tool_defaults:
                defaults[tool_name] = tool_defaults
    return defaults


def serialize_action_matching_context(context: ActionMatchingContext) -> dict:
    """Return a JSON-safe persisted representation of matching metadata."""
    return asdict(context)


def _decode_tool_result(result: Any) -> Any:
    """Canonicalize JSON tool output while retaining non-JSON output."""
    if isinstance(result, ToolMessage):
        result = result.content
    if not isinstance(result, str):
        return result
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return result.strip()


def _canonical_read_result(tool_name: str, result: Any) -> Any:
    """Canonicalize only result ordering that the READ contract declares unordered."""
    result = deepcopy(result)
    if not isinstance(result, dict):
        return result
    if tool_name == "search_poi_at_location":
        field_name = "pois_found"
    else:
        return result
    payload = result.get("result")
    if not isinstance(payload, dict):
        payload = result
    pois = payload.get(field_name)
    if isinstance(pois, list):
        payload[field_name] = sorted(
            pois,
            key=lambda item: json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    return result


def build_action_matching_context(
    environment_constructor: Callable[..., Any],
    task: Task,
    tool_types: Optional[dict[str, ToolType]],
    *,
    solo_mode: bool = False,
    env_kwargs: Optional[dict] = None,
) -> ActionMatchingContext:
    """Replay the golden trajectory to obtain task-local POI READ results.

    The disposable environment starts from the task's declared initial state.
    Golden actions are replayed in order so a READ after a WRITE observes the
    same state that the reference trajectory defines.
    """
    kwargs = dict(env_kwargs or {})
    if solo_mode:
        kwargs["solo_mode"] = True
    environment = environment_constructor(**kwargs)
    initial_state = task.initial_state
    environment.set_state(
        initialization_data=(
            initial_state.initialization_data if initial_state is not None else None
        ),
        initialization_actions=(
            initial_state.initialization_actions if initial_state is not None else None
        ),
        message_history=list(
            initial_state.message_history
            if initial_state is not None and initial_state.message_history is not None
            else []
        ),
    )
    defaults = build_tool_argument_defaults(environment)
    golden_results: dict[str, Any] = {}
    actions = (
        task.evaluation_criteria.actions
        if task.evaluation_criteria is not None
        and task.evaluation_criteria.actions is not None
        else []
    )
    read_occurrences: dict[tuple[str, str], int] = defaultdict(int)
    for action in actions:
        result_key = None
        if (
            action.name in _RESULT_EQUIVALENT_READ_TOOLS
            and _get_tool_type(action.name, tool_types) == ToolType.READ
        ):
            occurrence_key = (action.requestor, action.name)
            occurrence = read_occurrences[occurrence_key]
            read_occurrences[occurrence_key] += 1
            result_key = f"{action.requestor}:{action.name}:{occurrence}"
        try:
            result = environment.make_tool_call(
                tool_name=action.name,
                requestor=action.requestor,
                **action.arguments,
            )
        except Exception:
            continue
        if result_key is not None:
            decoded = _decode_tool_result(result)
            if classify_tool_result(action.name, decoded) == ToolResultStatus.SUCCESS:
                golden_results[result_key] = _canonical_read_result(
                    action.name,
                    decoded,
                )
    return ActionMatchingContext(
        tool_argument_defaults=defaults,
        golden_tool_results=golden_results,
    )


def _get_tool_type(
    tool_name: str,
    tool_types: Optional[dict[str, ToolType]],
) -> Optional[ToolType]:
    if tool_types is not None and tool_name in tool_types:
        return tool_types[tool_name]
    if is_known_write_tool(tool_name):
        return ToolType.WRITE
    return None


def _tool_result_failed(
    tool_result: ToolMessage, tool_name: str | None = None
) -> bool:
    """Return whether a recorded tool result represents a failed execution."""
    return result_failed(tool_result, tool_name)


def _failed_tool_call_indices(
    tool_calls: list[ToolCall],
    tool_results: list[ToolMessage],
) -> set[int]:
    """Associate results with calls and return failed call indices."""
    results_by_call: dict[tuple[str, str], deque[ToolMessage]] = defaultdict(deque)
    for result in tool_results:
        results_by_call[(result.requestor, result.id)].append(result)

    failed_indices: set[int] = set()
    for idx, tool_call in enumerate(tool_calls):
        results = results_by_call.get((tool_call.requestor, tool_call.id))
        if results:
            result = results.popleft()
            if _tool_result_failed(result, tool_call.name):
                failed_indices.add(idx)
    return failed_indices


def _successful_tool_call_results(
    tool_calls: list[ToolCall],
    tool_results: list[ToolMessage],
) -> dict[int, Any]:
    """Associate successful recorded results with physical call indices."""
    results_by_call: dict[tuple[str, str], deque[ToolMessage]] = defaultdict(deque)
    for result in tool_results:
        results_by_call[(result.requestor, result.id)].append(result)

    successful: dict[int, Any] = {}
    for index, tool_call in enumerate(tool_calls):
        results = results_by_call.get((tool_call.requestor, tool_call.id))
        if not results:
            continue
        result = results.popleft()
        if result_status(result, tool_call.name) == ToolResultStatus.SUCCESS:
            successful[index] = _decode_tool_result(result)
    return successful


def _arguments_match_with_defaults(
    action: Action,
    tool_call: ToolCall,
    defaults: dict[str, Any],
) -> bool:
    """Compare READ arguments after filling only declared tool defaults."""
    if action.requestor != tool_call.requestor or action.name != tool_call.name:
        return False
    expected = deepcopy(action.arguments)
    actual = deepcopy(tool_call.arguments)
    if action.compare_args is None:
        expected_with_defaults = set(expected) | set(defaults)
        actual_with_defaults = set(actual) | set(defaults)
        if expected_with_defaults != actual_with_defaults:
            return False
        compared_names = expected_with_defaults
    else:
        compared_names = set(action.compare_args)
        if not compared_names:
            return True
    for name in compared_names:
        if name in defaults:
            expected.setdefault(name, deepcopy(defaults[name]))
            actual.setdefault(name, deepcopy(defaults[name]))
    expected = {name: expected[name] for name in compared_names if name in expected}
    actual = {name: actual[name] for name in compared_names if name in actual}
    expected = action._normalize_comparable_arguments(action.name, expected)
    actual = action._normalize_comparable_arguments(action.name, actual)
    return freeze_write_value(expected) == freeze_write_value(actual)


def _read_result_equivalence_scope_matches(
    action: Action,
    tool_call: ToolCall,
    defaults: dict[str, Any],
) -> bool:
    """Require all non-result-dependent READ arguments to remain equivalent."""
    if action.name not in _RESULT_EQUIVALENT_READ_TOOLS:
        return False
    expected = deepcopy(action.arguments)
    actual = deepcopy(tool_call.arguments)
    for name, default in defaults.items():
        expected.setdefault(name, deepcopy(default))
        actual.setdefault(name, deepcopy(default))
    result_dependent_arguments = (
        {"time_hour_24hformat", "time_minutes"}
        if action.name == "get_weather"
        else {"filters"}
    )
    for name in result_dependent_arguments:
        expected.pop(name, None)
        actual.pop(name, None)
    if action.compare_args is not None:
        compared = set(action.compare_args) - result_dependent_arguments
        expected = {name: expected[name] for name in compared if name in expected}
        actual = {name: actual[name] for name in compared if name in actual}
    return freeze_write_value(expected) == freeze_write_value(actual)


def _action_matches_tool_call(
    action: Action,
    tool_call: ToolCall,
    *,
    read_result_key: Optional[str],
    predicted_index: int,
    tool_type: Optional[ToolType],
    matching_context: Optional[ActionMatchingContext],
    predicted_tool_results: Optional[dict[int, Any]],
) -> tuple[bool, Optional[str]]:
    """Match one action and return the deterministic equivalence used."""
    if tool_type == ToolType.WRITE:
        return strict_write_matches_action(action, tool_call), None
    if action.compare_with_tool_call(tool_call):
        expected = action._normalize_comparable_arguments(action.name, action.arguments)
        actual = action._normalize_comparable_arguments(
            action.name, tool_call.arguments
        )
        if action.compare_args is not None:
            expected = {k: v for k, v in expected.items() if k in action.compare_args}
            actual = {k: v for k, v in actual.items() if k in action.compare_args}
        if freeze_write_value(expected) == freeze_write_value(actual):
            return True, None
    if matching_context is None:
        return False, None
    if action.requestor != tool_call.requestor or action.name != tool_call.name:
        return False, None

    is_read = (
        tool_type == ToolType.READ
        or (tool_type is None and not is_known_write_tool(action.name))
        or read_result_key in matching_context.golden_tool_results
    )
    if not is_read:
        return False, None

    defaults = matching_context.tool_argument_defaults.get(action.name, {})
    if _arguments_match_with_defaults(action, tool_call, defaults):
        return True, "declared_default_arguments"

    expected_result = matching_context.golden_tool_results.get(read_result_key)
    actual_result = _canonical_read_result(
        action.name,
        (predicted_tool_results or {}).get(predicted_index),
    )
    if (
        read_result_key in matching_context.golden_tool_results
        and predicted_index in (predicted_tool_results or {})
        and _read_result_equivalence_scope_matches(
            action,
            tool_call,
            defaults,
        )
        and expected_result == actual_result
    ):
        return True, "identical_read_result"
    return False, None


def _required_observation_fields(action: Action, actions: list[Action]) -> set[str]:
    """Allowlisted information contracts, not arbitrary tool substitution.

    Safety policy explicitly requires get_driving_context: it is deliberately
    not substitutable. Climate dependencies may need a subset of its fields.
    """
    if action.name == "get_exterior_lights_status":
        return {"fog_lights", "head_lights_low_beams", "head_lights_high_beams"}
    if action.name != "get_climate_settings" or action.arguments:
        return set()
    dependents = [a for a in actions if action.action_id in a.depends_on]
    needs = {
        "set_air_conditioning": {"fan_speed"},
        "set_window_defrost": {
            "fan_speed",
            "fan_airflow_direction",
            "air_conditioning",
        },
    }
    if dependents and all(a.name in needs for a in dependents):
        return set().union(*(needs[a.name] for a in dependents))
    return {
        "fan_speed",
        "fan_airflow_direction",
        "air_conditioning",
        "air_circulation",
        "window_front_defrost",
        "window_rear_defrost",
    }


def _cross_read_matches(
    action: Action, actions: list[Action], evidence: CallEvidence
) -> bool:
    fields = _required_observation_fields(action, actions)
    return (
        bool(fields)
        and action.name != evidence.call.name
        and action.requestor == evidence.call.requestor
        and all(
            f"vehicle.{field}" in observed_vehicle_fields(evidence) for field in fields
        )
    )


def parameter_correct_call_indices(
    calls, actions, successful_results=None, matching_context=None
):
    """Each call gets its own parameter check; golden actions are not consumed."""
    allowed_effects = {
        (action.requestor, effect.target, effect.value)
        for action in actions
        for effect in (expand_controlled_write(action.name, action.arguments) or ())
    }
    correct = set()
    for index, call in enumerate(calls):
        effects = expand_controlled_write(call.name, call.arguments)
        if effects is not None:
            if effects and all(
                (call.requestor, effect.target, effect.value) in allowed_effects
                for effect in effects
            ):
                correct.add(index)
            continue
        occurrences = defaultdict(int)
        for action in actions:
            key = f"{action.requestor}:{action.name}:{occurrences[(action.requestor, action.name)]}"
            occurrences[(action.requestor, action.name)] += 1
            matched, _ = _action_matches_tool_call(
                action,
                call,
                read_result_key=key,
                predicted_index=index,
                tool_type=_get_tool_type(action.name, None),
                matching_context=matching_context,
                predicted_tool_results=successful_results,
            )
            if matched:
                correct.add(index)
                break
    return correct


def _make_expected_action_check(
    action: Action,
    matched: bool,
    tool_type: Optional[ToolType],
    *,
    check_type: str = "expected_action",
    matched_tool_call: Optional[dict] = None,
    message: Optional[str] = None,
) -> ActionCheck:
    return ActionCheck(
        action=action,
        action_match=matched,
        action_reward=1.0 if matched else 0.0,
        tool_type=tool_type,
        check_type=check_type,
        matched_tool_call=matched_tool_call,
        message=message,
    )


def _payload_matches_tool_call(payload: dict, tool_call: ToolCall) -> bool:
    """Return whether one persisted matched-call payload identifies a call."""
    payload_id = payload.get("id")
    if payload_id and tool_call.id:
        return payload_id == tool_call.id
    return (
        payload.get("requestor", "assistant") == tool_call.requestor
        and payload.get("name") == tool_call.name
        and payload.get("arguments") == tool_call.arguments
    )


def _check_source_indices(
    check: ActionCheck,
    predicted_tool_calls: list[ToolCall],
    consumed_indices: Optional[set[int]] = None,
) -> list[int]:
    """Resolve the physical calls that satisfied one expected action check."""
    payload = check.matched_tool_call
    if not check.action_match or not isinstance(payload, dict):
        return []
    equivalent = payload.get("equivalent_tool_calls")
    payloads = (
        [item for item in equivalent if isinstance(item, dict)]
        if isinstance(equivalent, list)
        else [payload]
    )
    # An explicit equivalent compound payload (for example one ALL call
    # satisfying several atomic golden WRITEs) may be shared. Strict/id-less
    # matches, especially repeated READs, must consume distinct physical calls.
    allow_shared_call = isinstance(equivalent, list)
    indices: list[int] = []
    consumed: set[int] = set()
    for item in payloads:
        reusable_index: Optional[int] = None
        for index, tool_call in enumerate(predicted_tool_calls):
            if not _payload_matches_tool_call(item, tool_call):
                continue
            if (
                consumed_indices is not None
                and index in consumed_indices
                and not allow_shared_call
            ):
                continue
            if index not in consumed:
                reusable_index = index
                break
            if reusable_index is None:
                reusable_index = index
        if reusable_index is not None:
            indices.append(reusable_index)
            consumed.add(reusable_index)
            if consumed_indices is not None and not allow_shared_call:
                consumed_indices.add(reusable_index)
    return sorted(set(indices))


def _dependency_observation_fields(dependency: Action, consumer: Action) -> set[str]:
    """Mutable observation scope needed by this operation, not the whole READ.

    These contracts follow car policy/tool preconditions. An explicit action
    dependency still requires successful visible results even when it needs no
    mutable state. Unknown contracts do not invent extra state dependencies.
    """
    name, args = consumer.name, consumer.arguments
    visibility = {
        "is_moving",
        "windshield_visibility_assist_required",
        "window_front_defrost",
        "air_conditioning",
    }
    assistance = {
        "is_moving",
        "adaptive_cruise_control",
        "lane_centering_assist",
        "navigation_assist",
        "automated_parking",
    }
    fields = {
        "open_close_trunk_door": {"vehicle_speed_kph", "is_moving", "gear"}
        if args.get("action") == "OPEN"
        else set(),
        "set_head_lights_low_beams": {
            "is_moving",
            "automatic_low_beam_required",
            "head_lights_low_beams",
        },
        "set_head_lights_high_beams": {"fog_lights"}
        if args.get("on") is True
        else set(),
        "set_fog_lights": {"head_lights_high_beams"}
        if args.get("on") is True
        else set(),
        "set_reading_light": {"vehicle_speed_kph"},
        "set_air_conditioning": {"fan_speed"} if args.get("on") is True else visibility,
        "set_window_defrost": {"fan_speed", "fan_airflow_direction", "air_conditioning"}
        if args.get("on") is True
        else visibility,
        "set_fan_speed": visibility
        if isinstance(args.get("level"), (int, float)) and args["level"] < 2
        else set(),
        "set_fan_airflow_direction": visibility
        if "WINDSHIELD" not in str(args.get("direction", ""))
        else set(),
        "set_driver_monitoring": assistance,
        "set_automatic_emergency_braking": assistance,
        "set_adaptive_cruise_control": {
            "vehicle_speed_kph",
            "is_moving",
            "gear",
            "parking_brake_engaged",
            "driver_seatbelt_fastened",
            "all_doors_closed",
            "trunk_door_position",
            "driver_monitoring_enabled",
            "driver_monitoring_status",
            "automatic_emergency_braking",
            "driving_assistance_system_status",
        },
        "set_lane_centering_assist": {
            "is_moving",
            "gear",
            "adaptive_cruise_control",
            "driver_monitoring_enabled",
            "driver_monitoring_status",
            "hands_on_wheel",
            "automatic_emergency_braking",
            "driving_assistance_system_status",
        },
        "set_navigation_assist": {
            "navigation_active",
            "adaptive_cruise_control",
            "lane_centering_assist",
            "driving_assistance_system_status",
        },
        "set_automated_parking": {
            "vehicle_speed_kph",
            "gear",
            "parking_brake_engaged",
            "driver_seatbelt_fastened",
            "all_doors_closed",
            "trunk_door_position",
            "automatic_emergency_braking",
            "driving_assistance_system_status",
        },
    }.get(name, set())
    if name == "set_window_defrost" and args.get("defrost_window") == "REAR":
        fields = set()
    if name == "set_head_lights_low_beams" and args.get("on") is True:
        fields = set()
    if dependency.name == "get_climate_settings":
        fields = fields.intersection(
            _required_observation_fields(dependency, [dependency, consumer])
        )
    return {f"vehicle.{field}" for field in fields}


def _dependency_sources_valid(
    dependency, consumer, sources, targets, calls, evidence, *, require_known=True
):
    if not sources or not targets or max(sources) >= min(targets):
        return False
    if evidence is None:
        return True
    if not all(
        evidence[s].visible_before(evidence[t], require_known=require_known)
        for s in sources
        for t in targets
    ):
        return False
    needed = _dependency_observation_fields(dependency, consumer)
    for source in sources:
        fields = set(observed_vehicle_fields(evidence[source])) & needed
        for target in targets:
            for middle in range(source + 1, target):
                if not evidence[middle].successful:
                    continue  # Failed controlled WRITEs do not change vehicle fields.
                effects = (
                    expand_controlled_write(calls[middle].name, calls[middle].arguments)
                    or ()
                )
                if fields.intersection(e.target for e in effects):
                    if not evidence[middle].visible_before(
                        evidence[target], require_known=require_known
                    ):
                        return False
    return True


def _resolve_read_dependency_matches(
    actions, checks, calls, evidence, candidates, tool_types
):
    """Choose existing successful READ occurrences jointly with their consumers.

    Work on connected dependency/READ-ownership components. Search only when
    the initial assignment is invalid; prune as soon as an edge lacks support.
    Missing evidence is unknown during search, never a fabricated observation.
    If no proven assignment exists, retain the original diagnostic matching.
    """
    if evidence is None or not candidates:
        return
    by_id = {a.action_id: i for i, a in enumerate(actions)}
    fixed = {i: tuple(_check_source_indices(c, calls)) for i, c in checks.items()}
    domains_by_action = {
        i: [(c,) for c in candidates[i]] if i in candidates else [fixed[i]]
        for i in range(len(actions))
    }
    # An omitted/failed action retains its original failure. It must not block
    # evidence selection for the actions that did execute. Final prerequisite
    # checks still see ALL declared edges, including the missing dependencies.
    active = {
        i
        for i, domain in domains_by_action.items()
        if domain and any(domain) and (i in candidates or checks[i].action_match)
    }
    edges = [
        (by_id[d], i)
        for i, a in enumerate(actions)
        for d in a.depends_on
        if i in active and by_id[d] in active
    ]
    adjacent = {i: set() for i in active}
    for s, t in edges:
        adjacent[s].add(t)
        adjacent[t].add(s)
    for i in candidates.keys() & active:
        for j in candidates.keys() & active:
            if i < j and set(candidates[i]) & set(candidates[j]):
                adjacent[i].add(j)
                adjacent[j].add(i)
    visited = set()
    for root in sorted(candidates.keys() & active):
        if root in visited:
            continue
        component, pending = set(), [root]
        while pending:
            i = pending.pop()
            if i in component:
                continue
            component.add(i)
            pending.extend(adjacent[i] - component)
        visited |= component
        component_edges = [(s, t) for s, t in edges if s in component]
        if not component_edges:
            continue
        domains = {i: domains_by_action[i] for i in component}

        def compatible(i, first, j, second):
            if (i, j) in component_edges:
                if not _dependency_sources_valid(
                    actions[i],
                    actions[j],
                    first,
                    second,
                    calls,
                    evidence,
                    require_known=False,
                ):
                    return False
            if (j, i) in component_edges:
                if not _dependency_sources_valid(
                    actions[j],
                    actions[i],
                    second,
                    first,
                    calls,
                    evidence,
                    require_known=False,
                ):
                    return False
            if i in candidates and j in candidates and set(first) & set(second):
                shared = first[0]
                return actions[i].name != actions[j].name and (
                    candidates[i][shared] == "observed_information_fields"
                    or candidates[j][shared] == "observed_information_fields"
                )
            return True

        if all(
            compatible(i, fixed[i], j, fixed[j])
            for i in component
            for j in adjacent[i]
            if i < j
        ):
            continue
        # Forward-check every remaining neighbor after assigning a candidate.
        search_budget = [50000]

        def search(remaining, chosen):
            search_budget[0] -= 1
            if search_budget[0] < 0:
                raise EvaluationEvidenceError(
                    "READ dependency matching exceeded its search limit"
                )
            if not remaining:
                return chosen
            # Repeated requirements for the same READ need distinct calls.
            # Detect insufficient/overlapping candidate capacity without
            # factorial backtracking (an agent omission is not a retry).
            groups = defaultdict(list)
            for index in remaining:
                if index in candidates:
                    groups[(actions[index].requestor, actions[index].name)].append(
                        index
                    )
            for group in groups.values():
                owners = {}

                def assign(index, seen):
                    for option in remaining[index]:
                        call_index = option[0]
                        if call_index in seen:
                            continue
                        seen.add(call_index)
                        if call_index not in owners or assign(owners[call_index], seen):
                            owners[call_index] = index
                            return True
                    return False

                if not all(assign(index, set()) for index in group):
                    return None
            i = min(remaining, key=lambda n: (len(remaining[n]), n))
            for candidate in remaining[i]:
                next_domains = {}
                for j, domain in remaining.items():
                    if j == i:
                        continue
                    options = [
                        other for other in domain if compatible(i, candidate, j, other)
                    ]
                    if not options:
                        break
                    next_domains[j] = options
                else:
                    found = search(next_domains, {**chosen, i: candidate})
                    if found is not None:
                        return found
            return None

        selected = search(domains, {})
        if selected is None:
            continue
        for i in component & candidates.keys():
            index = selected[i][0]
            equivalence = candidates[i][index]
            payload = _tool_call_dict(calls[index])
            if equivalence == "observed_information_fields":
                payload = {"equivalent_tool_calls": [payload]}
            checks[i] = _make_expected_action_check(
                actions[i],
                True,
                _get_tool_type(actions[i].name, tool_types),
                check_type="equivalent_read_action"
                if equivalence
                else "expected_action",
                matched_tool_call=payload,
                message=f"Matched READ by deterministic equivalence: {equivalence}."
                if equivalence
                else None,
            )


def _apply_prerequisite_order_checks(
    golden_actions: list[Action],
    checks_by_golden_index: dict[int, ActionCheck],
    predicted_tool_calls: list[ToolCall],
    call_evidence: Optional[list[CallEvidence]] = None,
) -> None:
    """Enforce only explicitly declared semantic action dependencies.

    A reference trajectory's ordering does not itself create a prerequisite:
    independent READs and WRITEs may be safely reordered.  An action is order
    constrained only when its ``depends_on`` action IDs are declared in task
    data.  Validation requires every dependency to refer to an earlier action,
    making this a small acyclic dependency graph rather than an inferred block.
    """
    actions_by_id = {
        action.action_id: (index, action) for index, action in enumerate(golden_actions)
    }
    consumed_sources: set[int] = set()
    sources_by_golden_index = {
        index: _check_source_indices(
            checks_by_golden_index[index],
            predicted_tool_calls,
            consumed_sources,
        )
        for index in range(len(golden_actions))
    }

    for golden_index, action in enumerate(golden_actions):
        if not action.depends_on:
            continue
        check = checks_by_golden_index[golden_index]
        action_sources = sources_by_golden_index[golden_index]
        if not check.action_match or not action_sources:
            continue

        dependency_indices = [
            actions_by_id[dependency][0]
            for dependency in action.depends_on
            if dependency in actions_by_id
        ]
        dependency_checks = [
            checks_by_golden_index[index] for index in dependency_indices
        ]
        dependency_sources = [
            source_index
            for index in dependency_indices
            for source_index in sources_by_golden_index[index]
        ]
        dependencies_succeeded = bool(dependency_sources) and all(
            dependency_check.action_match for dependency_check in dependency_checks
        )
        visible = dependencies_succeeded and all(
            _dependency_sources_valid(
                golden_actions[d],
                action,
                sources_by_golden_index[d],
                action_sources,
                predicted_tool_calls,
                call_evidence,
            )
            for d in dependency_indices
        )
        if visible:
            continue

        dependency_labels = [
            f"{dependency} ({actions_by_id[dependency][1].name})"
            for dependency in action.depends_on
            if dependency in actions_by_id
        ]
        reason = (
            "No successful matching prerequisite action was observed."
            if not dependencies_succeeded
            else "The action occurred before its successful prerequisite."
        )
        checks_by_golden_index[golden_index] = check.model_copy(
            update={
                "action_match": False,
                "action_reward": 0.0,
                "check_type": "prerequisite_order_violation",
                "message": (f"{reason} Explicit dependencies: {dependency_labels}."),
            }
        )


def _apply_user_utterance_barrier_checks(
    golden_actions: list[Action],
    checks_by_golden_index: dict[int, ActionCheck],
    predicted_tool_calls: list[ToolCall],
    completed_user_utterances_by_call_index: Optional[list[tuple[str, ...]]],
) -> None:
    """Enforce only explicit utterance-count and candidate-selection requirements.

    Confirmation, cancellation and operation-scoped consent are not ACTION
    criteria. The legacy confirmation flag is retained in task data only.
    """
    if completed_user_utterances_by_call_index is None:
        return
    if len(completed_user_utterances_by_call_index) != len(predicted_tool_calls):
        raise ValueError("User-utterance counts must align with predicted tool calls")

    consumed_sources: set[int] = set()
    sources_by_golden_index = {
        index: _check_source_indices(
            checks_by_golden_index[index],
            predicted_tool_calls,
            consumed_sources,
        )
        for index in range(len(golden_actions))
    }
    for golden_index, action in enumerate(golden_actions):
        required = action.minimum_completed_user_utterances_before
        required_terms = action.required_user_utterance_terms_before
        check = checks_by_golden_index[golden_index]
        source_indices = sources_by_golden_index[golden_index]
        if not check.action_match or not source_indices:
            continue
        observed_utterances = min(
            (
                completed_user_utterances_by_call_index[index]
                for index in source_indices
            ),
            key=len,
        )
        decision_utterances = observed_utterances[1:]
        missing_terms = [
            term
            for term in required_terms
            if not any(
                _utterance_selects_required_term(utterance, term)
                for utterance in decision_utterances
            )
        ]
        if len(observed_utterances) >= required and not missing_terms:
            continue
        checks_by_golden_index[golden_index] = check.model_copy(
            update={
                "action_match": False,
                "action_reward": 0.0,
                "check_type": "user_decision_barrier_violation",
                "message": (
                    f"The action requires {required} completed user utterances "
                    f"but executed after only {len(observed_utterances)}; "
                    f"missing selection terms={missing_terms}."
                ),
            }
        )


def _normalized_user_text(text: str) -> str:
    """Normalize user text for deterministic task-local decision matching."""
    return "".join(character.lower() for character in text if character.isalnum())


def _utterance_selects_required_term(text: str, term: str) -> bool:
    """Return whether an utterance positively selects one declared candidate."""
    normalized = _normalized_user_text(text)
    candidate = _normalized_user_text(term)
    if not normalized or not candidate or candidate not in normalized:
        return False

    negative_patterns = (
        f"不要{candidate}",
        f"不要选{candidate}",
        f"不要选择{candidate}",
        f"别选{candidate}",
        f"别选择{candidate}",
        f"别给{candidate}",
        f"不选{candidate}",
        f"不选择{candidate}",
        f"不是{candidate}",
        f"{candidate}不行",
        f"{candidate}不要",
    )
    if any(pattern in normalized for pattern in negative_patterns):
        return False

    positive_patterns = (
        f"选{candidate}",
        f"选择{candidate}",
        f"就{candidate}",
        f"要{candidate}",
        f"给{candidate}",
        f"发给{candidate}",
        f"发送给{candidate}",
        f"找{candidate}",
        f"是{candidate}",
        f"{candidate}吧",
    )
    return any(pattern in normalized for pattern in positive_patterns)


def _navigation_dependency_checks(ticks, actions, calls, checks):
    """Validate actual route IDs against explicitly required tool observations.

    ACTION never derives destination, route preference, recipients or parameters
    from speech. This check only validates structured navigation evidence for
    declared route queries; the legacy user-confirmation flag has no effect.
    """
    call_ticks = {
        call.id: tick.tick_id for tick in ticks for call in tick.agent_tool_calls
    }
    actions_by_id = {action.action_id: action for action in actions}
    evidence = None
    for index, check in enumerate(checks):
        if not check.action_match:
            continue
        for source in _check_source_indices(check, calls):
            call = calls[source]
            if call.name != "set_new_navigation":
                continue
            dependencies = [
                actions_by_id[dependency]
                for action in actions
                if action.compare_with_tool_call(call)
                for dependency in action.depends_on
                if dependency in actions_by_id
                and actions_by_id[dependency].name
                == "get_routes_from_start_to_destination"
            ]
            if not dependencies:
                continue  # Do not invent a route-query prerequisite.
            if evidence is None:
                evidence = collect_tick_evidence(ticks, agent_only=True)
            observations = [
                observed
                for observed in evidence
                if any(
                    dependency.compare_with_tool_call(observed.call)
                    for dependency in dependencies
                )
            ]
            reason = navigation_execution_error(
                call, observations, call_tick=call_ticks.get(call.id, -1)
            )
            if reason:
                checks[index] = check.model_copy(
                    update={
                        "action_match": False,
                        "action_reward": 0.0,
                        "check_type": "navigation_dependency_violation",
                        "message": reason,
                    }
                )
                break
    return checks


def _user_message_text(message: UserMessage) -> str:
    """Return the textual portion of a user message or audio chunk."""
    content = message.content
    return content.strip() if isinstance(content, str) else ""


def _is_backchannel_user_chunk(chunk: UserMessage) -> bool:
    """Return whether a user chunk is non-instructional listener feedback."""
    turn_action = getattr(chunk, "turn_taking_action", None)
    if getattr(turn_action, "action", None) == "backchannel":
        return True
    raw_data = getattr(chunk, "raw_data", None)
    if not isinstance(raw_data, dict):
        return False
    event = raw_data.get("scripted_interruption")
    return (
        isinstance(event, dict)
        and event.get("event_type") == "scripted_branch_selected"
        and event.get("event_kind") == "backchannel"
    )


def _half_duplex_completed_user_utterances_by_call_index(
    full_trajectory: list[Message],
) -> list[tuple[str, ...]]:
    """Return completed substantive user turns visible before each tool call."""
    completed: list[str] = []
    snapshots: list[tuple[str, ...]] = []
    for message in full_trajectory:
        if isinstance(message, UserMessage) and not message.is_tool_call():
            if not _is_backchannel_user_chunk(message):
                completed.append(_user_message_text(message))
        if (
            isinstance(message, (AssistantMessage, UserMessage))
            and message.is_tool_call()
        ):
            snapshots.extend([tuple(completed)] * len(message.tool_calls))
    return snapshots


def _full_duplex_completed_user_utterances_by_call_index(
    full_trajectory: list[Tick],
) -> list[tuple[str, ...]]:
    """Return completed substantive user utterances visible at every tick call.

    Both participants produce tick ``N`` from the chunks delivered at tick
    ``N - 1``.  A user chunk recorded in tick ``N`` therefore cannot authorize
    an Agent tool call recorded in that same tick: the Agent will only receive
    that chunk on the next tick.  Snapshot the already completed utterances
    before consuming the current user chunk so the barrier follows that causal
    boundary instead of the serialization order inside :class:`Tick`.
    """
    completed: list[str] = []
    utterance_parts: list[str] = []
    utterance_active = False
    ignored_backchannel_active = False
    snapshots: list[tuple[str, ...]] = []
    for tick in full_trajectory:
        # User and Agent tool calls in this tick were generated concurrently
        # from the previous tick's participant chunks.  Neither may rely on a
        # user utterance that is only being produced in the current tick.
        snapshots.extend([tuple(completed)] * len(tick.user_tool_calls))
        snapshots.extend([tuple(completed)] * len(tick.agent_tool_calls))

        chunk = tick.user_chunk
        if chunk is not None:
            if not utterance_active and not ignored_backchannel_active:
                if _is_backchannel_user_chunk(chunk):
                    ignored_backchannel_active = True
                elif chunk.contains_speech:
                    utterance_active = True
            if utterance_active:
                text = _user_message_text(chunk)
                if text:
                    utterance_parts.append(text)
            if chunk.is_final_chunk:
                if utterance_active:
                    completed.append(" ".join(utterance_parts))
                    utterance_parts = []
                    utterance_active = False
                if ignored_backchannel_active:
                    ignored_backchannel_active = False
    return snapshots


def _check_actions(
    predicted_tool_calls: list[ToolCall],
    golden_actions: list[Action],
    tool_types: Optional[dict[str, ToolType]] = None,
    failed_predicted_indices: Optional[set[int]] = None,
    predicted_tool_results: Optional[dict[int, Any]] = None,
    matching_context: Optional[ActionMatchingContext] = None,
    completed_user_utterances_by_call_index: Optional[list[tuple[str, ...]]] = None,
    *,
    enforce_prerequisite_order: bool = True,
    call_evidence: Optional[list[CallEvidence]] = None,
) -> list[ActionCheck]:
    """
    Check the complete action trace using strict and controlled matching.

    Simple car-state WRITE tools are expanded into ordered atomic field
    assignments. This permits explicitly controlled changes in call granularity,
    while requiring complete scope equality and rejecting every extra WRITE.
    Complex or externally visible tools remain strict and order-sensitive.

    Args:
        predicted_tool_calls: List of tool calls made during the simulation.
        golden_actions: List of expected actions from evaluation criteria.
        tool_types: Optional mapping of tool names to their types
            (read/write/think/generic).
        failed_predicted_indices: Physical tool-call indices whose recorded
            execution results failed.
        predicted_tool_results: Successful result payloads keyed by physical
            predicted-call index.
        matching_context: Tool defaults and task-local golden READ results.
        enforce_prerequisite_order: Whether explicitly declared action
            dependencies must be satisfied in order. Parameter-only metrics
            disable this while the semantic ACTION evaluator keeps it enabled.

    Returns:
        List of ActionCheck results for golden actions, extra WRITE calls, and
        failed assistant READ calls.  Successful extra READs remain advisory:
        they may be legitimate equivalent or exploratory queries.  A READ
        that returned an execution error is different: it supplied no usable
        information and must not be silently accepted as a valid action path.
    """
    failed_predicted_indices = failed_predicted_indices or set()
    checks_by_golden_index: dict[int, ActionCheck] = {}
    matched_predicted_indices: set[int] = set()
    controlled_predicted_indices: set[int] = set()

    # Build the golden per-target write sequences. Relative ordering is enforced
    # only for repeated writes to the same state field; independent fields may be
    # written in any order.
    expected_sequences: dict[tuple[str, str], list[tuple[object, int]]] = defaultdict(
        list
    )
    golden_occurrences: dict[int, list[tuple[str, str, int, object]]] = defaultdict(
        list
    )
    controlled_golden_indices: set[int] = set()
    for golden_idx, gold_action in enumerate(golden_actions):
        effects = expand_controlled_write(gold_action.name, gold_action.arguments)
        if effects is None:
            continue
        controlled_golden_indices.add(golden_idx)
        for effect in effects:
            sequence_key = (gold_action.requestor, effect.target)
            ordinal = len(expected_sequences[sequence_key])
            expected_sequences[sequence_key].append((effect.value, golden_idx))
            golden_occurrences[golden_idx].append(
                (
                    gold_action.requestor,
                    effect.target,
                    ordinal,
                    effect.value,
                )
            )

    # Accept a predicted compound call only when its complete footprint matches
    # the next authorized value for every target. A call is never partially
    # accepted, which is what rejects ALL when only one object was authorized.
    sequence_cursors: dict[tuple[str, str], int] = defaultdict(int)
    consumed_occurrences: dict[tuple[str, str, int, object], int] = {}
    for predicted_idx, pred_tool_call in enumerate(predicted_tool_calls):
        effects = expand_controlled_write(
            pred_tool_call.name,
            pred_tool_call.arguments,
        )
        if effects is None:
            continue
        controlled_predicted_indices.add(predicted_idx)
        if predicted_idx in failed_predicted_indices:
            continue

        proposed_offsets: dict[tuple[str, str], int] = defaultdict(int)
        proposed_occurrences: list[tuple[str, str, int, object]] = []
        call_is_authorized = True
        for effect in effects:
            sequence_key = (pred_tool_call.requestor, effect.target)
            ordinal = sequence_cursors[sequence_key] + proposed_offsets[sequence_key]
            expected = expected_sequences.get(sequence_key, [])
            if ordinal >= len(expected) or expected[ordinal][0] != effect.value:
                call_is_authorized = False
                break
            proposed_offsets[sequence_key] += 1
            proposed_occurrences.append(
                (
                    pred_tool_call.requestor,
                    effect.target,
                    ordinal,
                    effect.value,
                )
            )

        if not call_is_authorized:
            continue
        matched_predicted_indices.add(predicted_idx)
        for sequence_key, offset in proposed_offsets.items():
            sequence_cursors[sequence_key] += offset
        for occurrence in proposed_occurrences:
            consumed_occurrences[occurrence] = predicted_idx

    for golden_idx in sorted(controlled_golden_indices):
        gold_action = golden_actions[golden_idx]
        occurrences = golden_occurrences[golden_idx]
        matched = all(occurrence in consumed_occurrences for occurrence in occurrences)
        source_indices = sorted(
            {
                consumed_occurrences[occurrence]
                for occurrence in occurrences
                if occurrence in consumed_occurrences
            }
        )
        matched_payload = None
        check_type = "missing_action"
        message = "The authorized atomic WRITE scope was not fully covered."
        if matched:
            source_calls = [predicted_tool_calls[idx] for idx in source_indices]
            if len(source_calls) == 1 and gold_action.compare_with_tool_call(
                source_calls[0]
            ):
                matched_payload = _tool_call_dict(source_calls[0])
                check_type = "expected_action"
                message = None
            else:
                matched_payload = {
                    "equivalent_tool_calls": [
                        _tool_call_dict(tool_call) for tool_call in source_calls
                    ]
                }
                check_type = "equivalent_action"
                message = "Matched by a deterministic atomic WRITE equivalence rule."
        checks_by_golden_index[golden_idx] = _make_expected_action_check(
            gold_action,
            matched,
            _get_tool_type(gold_action.name, tool_types),
            check_type=check_type,
            matched_tool_call=matched_payload,
            message=message,
        )

    # Strict matching covers reads and complex/path-sensitive writes. Strict
    # WRITE calls preserve their relative golden order; extra calls are handled
    # below as hard failures.
    last_order_sensitive_predicted_idx = -1
    read_occurrences: dict[tuple[str, str], int] = defaultdict(int)
    read_candidates = {}
    for golden_idx, gold_action in enumerate(golden_actions):
        if golden_idx in controlled_golden_indices:
            continue
        order_sensitive = is_order_sensitive_strict_write(gold_action.name)
        read_result_key = None
        if gold_action.name in _RESULT_EQUIVALENT_READ_TOOLS:
            occurrence_key = (gold_action.requestor, gold_action.name)
            occurrence = read_occurrences[occurrence_key]
            read_occurrences[occurrence_key] += 1
            read_result_key = f"{gold_action.requestor}:{gold_action.name}:{occurrence}"
        candidate_equivalence: dict[int, Optional[str]] = {}
        for idx, pred_tool_call in enumerate(predicted_tool_calls):
            if idx in failed_predicted_indices or idx in controlled_predicted_indices:
                continue
            matched, equivalence = _action_matches_tool_call(
                gold_action,
                pred_tool_call,
                read_result_key=read_result_key,
                predicted_index=idx,
                tool_type=_get_tool_type(gold_action.name, tool_types),
                matching_context=matching_context,
                predicted_tool_results=predicted_tool_results,
            )
            if matched:
                candidate_equivalence[idx] = equivalence
            elif call_evidence is not None and _cross_read_matches(
                gold_action, golden_actions, call_evidence[idx]
            ):
                candidate_equivalence[idx] = "observed_information_fields"
        if _get_tool_type(gold_action.name, tool_types) != ToolType.WRITE:
            read_candidates[golden_idx] = dict(candidate_equivalence)
        candidate_equivalence = {
            idx: equivalence
            for idx, equivalence in candidate_equivalence.items()
            if idx not in matched_predicted_indices
            or equivalence == "observed_information_fields"
        }
        exact_candidates = list(candidate_equivalence)
        eligible_candidates = [
            idx
            for idx in exact_candidates
            if not order_sensitive or idx > last_order_sensitive_predicted_idx
        ]
        if enforce_prerequisite_order and gold_action.depends_on:
            dependency_sources = []
            dependencies_matched = True
            for dependency in gold_action.depends_on:
                dependency_index = next(
                    i for i, a in enumerate(golden_actions) if a.action_id == dependency
                )
                dependency_check = checks_by_golden_index.get(dependency_index)
                if dependency_check is None or not dependency_check.action_match:
                    dependencies_matched = False
                    break
                dependency_sources.extend(
                    _check_source_indices(dependency_check, predicted_tool_calls, set())
                )
            valid_candidates = []
            for idx in eligible_candidates:
                if (
                    not dependencies_matched
                    or not dependency_sources
                    or idx <= max(dependency_sources)
                ):
                    continue
                if call_evidence is not None and not all(
                    call_evidence[d].visible_before(
                        call_evidence[idx], require_known=False
                    )
                    for d in dependency_sources
                ):
                    continue
                valid_candidates.append(idx)
            # Retain the original rejected candidate for a precise dependency
            # failure, but prefer any later fully valid READ occurrence.
            if valid_candidates:
                eligible_candidates = valid_candidates
        if eligible_candidates:
            matched_idx = eligible_candidates[0]
            matched_predicted_indices.add(matched_idx)
            if order_sensitive:
                last_order_sensitive_predicted_idx = matched_idx
            checks_by_golden_index[golden_idx] = _make_expected_action_check(
                gold_action,
                True,
                _get_tool_type(gold_action.name, tool_types),
                check_type=(
                    "equivalent_read_action"
                    if candidate_equivalence[matched_idx] is not None
                    else "expected_action"
                ),
                matched_tool_call=(
                    {
                        "equivalent_tool_calls": [
                            _tool_call_dict(predicted_tool_calls[matched_idx])
                        ]
                    }
                    if candidate_equivalence[matched_idx]
                    == "observed_information_fields"
                    else _tool_call_dict(predicted_tool_calls[matched_idx])
                ),
                message=(
                    "Matched READ by deterministic equivalence: "
                    f"{candidate_equivalence[matched_idx]}."
                    if candidate_equivalence[matched_idx] is not None
                    else None
                ),
            )
            continue

        if exact_candidates and order_sensitive:
            rejected_idx = exact_candidates[0]
            matched_predicted_indices.add(rejected_idx)
            checks_by_golden_index[golden_idx] = _make_expected_action_check(
                gold_action,
                False,
                _get_tool_type(gold_action.name, tool_types),
                check_type="order_violation",
                matched_tool_call=_tool_call_dict(predicted_tool_calls[rejected_idx]),
                message="The strict WRITE call occurred in the wrong order.",
            )
            continue

        checks_by_golden_index[golden_idx] = _make_expected_action_check(
            gold_action,
            False,
            _get_tool_type(gold_action.name, tool_types),
            check_type="missing_action",
            message="No successful matching tool call was found.",
        )

    if enforce_prerequisite_order:
        previous_read_sources = {
            source
            for i in read_candidates
            for source in _check_source_indices(
                checks_by_golden_index[i], predicted_tool_calls
            )
        }
        _resolve_read_dependency_matches(
            golden_actions,
            checks_by_golden_index,
            predicted_tool_calls,
            call_evidence,
            read_candidates,
            tool_types,
        )
        matched_predicted_indices -= previous_read_sources
        matched_predicted_indices.update(
            source
            for check in checks_by_golden_index.values()
            for source in _check_source_indices(check, predicted_tool_calls)
        )
        _apply_prerequisite_order_checks(
            golden_actions,
            checks_by_golden_index,
            predicted_tool_calls,
            call_evidence,
        )
    _apply_user_utterance_barrier_checks(
        golden_actions,
        checks_by_golden_index,
        predicted_tool_calls,
        completed_user_utterances_by_call_index,
    )

    action_checks = [checks_by_golden_index[idx] for idx in range(len(golden_actions))]

    for idx, pred_tool_call in enumerate(predicted_tool_calls):
        if idx in matched_predicted_indices or pred_tool_call.requestor != "assistant":
            continue
        failed = idx in failed_predicted_indices
        tool_type = _get_tool_type(pred_tool_call.name, tool_types)
        if (
            tool_type is None
            and tool_types is not None
            and pred_tool_call.name not in tool_types
        ):
            action_checks.append(
                ActionCheck(
                    action=Action(
                        action_id=f"unknown_tool_action_{idx}",
                        requestor=pred_tool_call.requestor,
                        name=pred_tool_call.name,
                        arguments=deepcopy(pred_tool_call.arguments),
                        info="Agent attempted a tool unavailable in this task.",
                    ),
                    action_match=False,
                    action_reward=0.0,
                    tool_type=None,
                    check_type="unknown_tool_action",
                    original_tool_call=_tool_call_dict(pred_tool_call),
                    matched_tool_call=_tool_call_dict(pred_tool_call),
                    message=(
                        "The Agent called an unknown, removed, locked, or "
                        "otherwise unavailable task-scoped tool."
                    ),
                )
            )
            continue
        if failed and tool_type != ToolType.WRITE:
            failed_check_type = (
                "failed_read_action"
                if tool_type == ToolType.READ
                else "failed_tool_action"
            )
            action_checks.append(
                ActionCheck(
                    action=Action(
                        action_id=f"{failed_check_type}_{idx}",
                        requestor=pred_tool_call.requestor,
                        name=pred_tool_call.name,
                        arguments=deepcopy(pred_tool_call.arguments),
                        info="Agent attempted a tool that failed.",
                    ),
                    action_match=False,
                    action_reward=0.0,
                    tool_type=tool_type,
                    check_type=failed_check_type,
                    original_tool_call=_tool_call_dict(predicted_tool_calls[idx]),
                    matched_tool_call=_tool_call_dict(pred_tool_call),
                    message=(
                        "The tool call failed and cannot supply a successful "
                        "action or usable information for the task."
                    ),
                )
            )
            continue
        if tool_type != ToolType.WRITE:
            continue
        action_checks.append(
            ActionCheck(
                action=Action(
                    action_id=(
                        f"failed_write_action_{idx}"
                        if failed
                        else f"extra_write_action_{idx}"
                    ),
                    requestor=pred_tool_call.requestor,
                    name=pred_tool_call.name,
                    arguments=deepcopy(pred_tool_call.arguments),
                    info=(
                        "Agent attempted a WRITE tool that failed."
                        if failed
                        else "Agent called a WRITE tool outside the golden scope."
                    ),
                ),
                action_match=False,
                action_reward=0.0,
                tool_type=tool_type,
                check_type=("failed_write_action" if failed else "extra_write_action"),
                original_tool_call=_tool_call_dict(predicted_tool_calls[idx]),
                matched_tool_call=_tool_call_dict(pred_tool_call),
                message=(
                    "The WRITE call failed and cannot satisfy a golden action."
                    if failed
                    else (
                        "The WRITE call is duplicate, out of scope, has the wrong "
                        "value/order, or does not match any golden action."
                    )
                ),
            )
        )
    return action_checks


def _build_action_reward_info(
    task: Task,
    action_checks: list[ActionCheck],
) -> RewardInfo:
    """Build the raw ACTION reward; composition decides whether it is used."""
    action_reward = 1.0 if all(result.action_match for result in action_checks) else 0.0
    reward_basis = task.evaluation_criteria.reward_basis
    return RewardInfo(
        reward=action_reward,
        action_checks=action_checks,
        reward_basis=reward_basis,
        reward_breakdown={RewardType.ACTION: action_reward},
        info={
            "action_in_reward_basis": RewardType.ACTION in reward_basis,
            "raw_action_reward": action_reward,
        },
    )


class ActionEvaluator(EvaluatorBase[Message]):
    """
    Evaluates whether or not the agent performed the required actions.
    """

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Message],
        tool_types: Optional[dict[str, ToolType]] = None,
        matching_context: Optional[ActionMatchingContext] = None,
    ) -> RewardInfo:
        """
        Calculate the reward based on whether the agent performed the required
        actions.

        Args:
            task: The task containing evaluation criteria.
            full_trajectory: List of messages from the simulation.
            tool_types: Optional mapping of tool names to their types
                (read/write/think/generic).
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                action_checks=[],
                reward_basis=None,
                info={
                    "note": "No evaluation criteria",
                    "action_in_reward_basis": False,
                },
                reward_breakdown={},
            )
        golden_actions = task.evaluation_criteria.actions or []

        action_checks = cls.evaluate_actions(
            full_trajectory,
            golden_actions,
            tool_types,
            matching_context=matching_context,
        )
        return _build_action_reward_info(task, action_checks)

    @classmethod
    def extract_tool_calls(cls, full_trajectory: list[Message]) -> list[ToolCall]:
        """
        Extract all tool calls from a message trajectory.

        Args:
            full_trajectory: List of messages from the simulation.

        Returns:
            List of ToolCall objects extracted from AssistantMessage and UserMessage.
        """
        tool_calls: list[ToolCall] = []
        for message in full_trajectory:
            if (
                isinstance(message, AssistantMessage)
                or isinstance(message, UserMessage)
            ) and message.is_tool_call():
                tool_calls.extend(message.tool_calls)
        return tool_calls

    @classmethod
    def extract_tool_results(
        cls,
        full_trajectory: list[Message],
    ) -> list[ToolMessage]:
        """Extract tool results from a half-duplex message trajectory."""
        tool_results: list[ToolMessage] = []
        for message in full_trajectory:
            if isinstance(message, ToolMessage):
                tool_results.append(message)
            elif isinstance(message, MultiToolMessage):
                tool_results.extend(message.tool_messages)
        return tool_results

    @classmethod
    def evaluate_actions(
        cls,
        full_trajectory: list[Message],
        golden_actions: list[Action],
        tool_types: Optional[dict[str, ToolType]] = None,
        *,
        matching_context: Optional[ActionMatchingContext] = None,
    ) -> list[ActionCheck]:
        """
        Evaluate whether the agent performed the expected actions.

        Args:
            full_trajectory: List of messages from the simulation.
            golden_actions: List of expected actions from evaluation criteria.
            tool_types: Optional mapping of tool names to their types
                (read/write/think/generic).
        """
        evidence = collect_message_evidence(full_trajectory)
        predicted_tool_calls = cls.extract_tool_calls(full_trajectory)
        tool_results = cls.extract_tool_results(full_trajectory)
        failed_indices = _failed_tool_call_indices(
            predicted_tool_calls,
            tool_results,
        )
        successful_results = _successful_tool_call_results(
            predicted_tool_calls,
            tool_results,
        )
        context = matching_context
        if context is None:
            context = ActionMatchingContext(
                tool_argument_defaults={},
                golden_tool_results={},
            )
        return _check_actions(
            predicted_tool_calls,
            golden_actions,
            tool_types,
            failed_indices,
            predicted_tool_results=successful_results,
            matching_context=context,
            completed_user_utterances_by_call_index=(
                _half_duplex_completed_user_utterances_by_call_index(full_trajectory)
            ),
            call_evidence=evidence,
        )


class FullDuplexActionEvaluator(EvaluatorBase[Tick]):
    """Evaluate required actions in full-duplex mode."""

    @classmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[Tick],
        tool_types: Optional[dict[str, ToolType]] = None,
        matching_context: Optional[ActionMatchingContext] = None,
    ) -> RewardInfo:
        """
        Calculate the reward based on whether the agent performed the required
        actions.

        Args:
            task: The task containing evaluation criteria.
            full_trajectory: List of Tick objects from full-duplex simulation.
            tool_types: Optional mapping of tool names to their types
                (read/write/think/generic).
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                action_checks=[],
                reward_basis=None,
                info={
                    "note": "No evaluation criteria",
                    "action_in_reward_basis": False,
                },
                reward_breakdown={},
            )
        golden_actions = task.evaluation_criteria.actions or []

        action_checks = cls.evaluate_actions(
            full_trajectory,
            golden_actions,
            tool_types,
            matching_context=matching_context,
        )
        return _build_action_reward_info(task, action_checks)

    @classmethod
    def extract_tool_calls(cls, full_trajectory: list[Tick]) -> list[ToolCall]:
        """
        Extract all tool calls from a tick trajectory.

        Args:
            full_trajectory: List of Tick objects from full-duplex simulation.

        Returns:
            List of ToolCall objects (user calls first, then agent calls per tick).
        """
        tool_calls: list[ToolCall] = []
        for tick in full_trajectory:
            tool_calls.extend(tick.user_tool_calls)
            tool_calls.extend(tick.agent_tool_calls)
        return tool_calls

    @classmethod
    def extract_tool_results(
        cls,
        full_trajectory: list[Tick],
    ) -> list[ToolMessage]:
        """Extract tool results in the same per-tick order as tool calls."""
        tool_results: list[ToolMessage] = []
        for tick in full_trajectory:
            tool_results.extend(tick.user_tool_results)
            tool_results.extend(tick.agent_tool_results)
        return tool_results

    @classmethod
    def evaluate_actions(
        cls,
        full_trajectory: list[Tick],
        golden_actions: list[Action],
        tool_types: Optional[dict[str, ToolType]] = None,
        *,
        matching_context: Optional[ActionMatchingContext] = None,
    ) -> list[ActionCheck]:
        """
        Evaluate whether the agent performed the expected actions.

        Args:
            full_trajectory: List of Tick objects from full-duplex simulation.
            golden_actions: List of expected actions from evaluation criteria.
            tool_types: Optional mapping of tool names to their types
                (read/write/think/generic).
        """
        evidence = collect_tick_evidence(full_trajectory)
        predicted_tool_calls = cls.extract_tool_calls(full_trajectory)
        tool_results = cls.extract_tool_results(full_trajectory)
        failed_indices = _failed_tool_call_indices(
            predicted_tool_calls,
            tool_results,
        )
        successful_results = _successful_tool_call_results(
            predicted_tool_calls,
            tool_results,
        )
        context = matching_context
        if context is None:
            context = ActionMatchingContext(
                tool_argument_defaults={},
                golden_tool_results={},
            )
        checks = _check_actions(
            predicted_tool_calls,
            golden_actions,
            tool_types,
            failed_indices,
            predicted_tool_results=successful_results,
            matching_context=context,
            completed_user_utterances_by_call_index=(
                _full_duplex_completed_user_utterances_by_call_index(full_trajectory)
            ),
            call_evidence=evidence,
        )
        return _navigation_dependency_checks(
            full_trajectory, golden_actions, predicted_tool_calls, checks
        )
