"""Structured navigation evidence checks (legacy module path).

No conversation text is accepted or parsed here. Actual route_ids are checked
only against task-declared route-query dependencies, before the tool call.
Spoken recommendations and route preferences belong to declared NL criteria.
"""

from tau2.evaluator.trace_evidence import EvaluationEvidenceError, decode_result


def _route_payload_error(tool, payload):
    """Validate a SUCCESS observation, not the Agent's requested arguments."""
    if not isinstance(payload, dict) or not isinstance(payload.get("routes"), list):
        return "Successful route observation lacks a valid routes list"
    for route in payload["routes"]:
        if not isinstance(route, dict) or any(
            not isinstance(route.get(key), str) or not route[key]
            for key in ("route_id", "start_id", "destination_id")
        ):
            return "Successful route observation lacks route identity fields"
        if any(
            route[key] != tool.arguments.get(key)
            for key in ("start_id", "destination_id")
        ):
            return "Successful route observation contradicts query endpoints"
    return None


def navigation_execution_error(call, evidence, *, call_tick):
    """Check route IDs using only structured, required execution evidence.

    The caller supplies only queries declared as dependencies of this action.
    Speech, names, preferences and consent timing cannot add implicit criteria.
    Missing/corrupted result evidence is distinct from a proven Agent failure.
    """
    route_ids = call.arguments.get("route_ids")
    if (
        not isinstance(route_ids, list)
        or not route_ids
        or not all(isinstance(route_id, str) and route_id for route_id in route_ids)
    ):
        return "Navigation call has no valid selected route."
    groups = {}
    unknown_delivery = set()
    malformed_groups = {}
    for observed in sorted(
        evidence,
        key=lambda e: (
            e.visible_tick if e.visible_tick is not None else -1,
            e.result_tick,
            e.call_tick,
        ),
    ):
        if (
            observed.call.name != "get_routes_from_start_to_destination"
            or not observed.successful
            or observed.result_tick >= call_tick
        ):
            continue
        if observed.visible_tick is None and observed.delivery_status == "skipped":
            continue
        if observed.visible_tick is not None and observed.visible_tick > call_tick:
            continue
        tool = observed.call
        payload = decode_result(observed.result)
        payload = payload.get("result") if isinstance(payload, dict) else None
        key = tuple(tool.arguments.get(k) for k in ("start_id", "destination_id"))
        if not all(isinstance(k, str) for k in key):
            key = ("malformed_query", tool.id)
        error = _route_payload_error(tool, payload)
        if error:
            malformed_groups[key] = error
            groups.pop(key, None)
            continue
        routes = payload["routes"]
        if observed.visible_tick is None:
            unknown_delivery.update(
                route["route_id"]
                for route in routes
                if route["route_id"] in route_ids
            )
            continue
        groups[key] = routes
        malformed_groups.pop(key, None)

    observed_ids = {
        route["route_id"] for routes in groups.values() for route in routes
    }
    for route_id in route_ids:
        if route_id in observed_ids:
            continue
        if route_id in unknown_delivery:
            raise EvaluationEvidenceError(
                "Route result delivery is unobserved before navigation execution"
            )
        if malformed_groups:
            raise EvaluationEvidenceError(next(iter(malformed_groups.values())))
        return "The selected route was not observed in a declared navigation dependency."
    return None
