"""Deterministic WRITE-action equivalence rules for the car domains.

Only tools whose complete state footprint is known and limited to simple
assignments are expanded. Complex, path-dependent, or externally visible
WRITE tools remain strict in :mod:`tau2.evaluator.evaluator_action`.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Optional

from tau2.data_model.message import ToolCall
from tau2.data_model.tasks import Action


@dataclass(frozen=True)
class AtomicWriteEffect:
    """One ordered assignment to a canonical environment field."""

    target: str
    value: Hashable


EffectExpander = Callable[[dict[str, Any]], Optional[tuple[AtomicWriteEffect, ...]]]


def _freeze_value(value: Any) -> Hashable:
    """Convert JSON-like values to deterministic, type-aware hashable values."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    if value is None:
        return ("null", None)
    if isinstance(value, list):
        return ("list", tuple(_freeze_value(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple((key, _freeze_value(item)) for key, item in sorted(value.items())),
        )
    return (type(value).__name__, repr(value))


def freeze_write_value(value: Any) -> Hashable:
    """Return the canonical value representation used by atomic WRITE effects."""
    return _freeze_value(value)


def _single_effect_expander(
    target: str,
    value_argument: str,
) -> EffectExpander:
    """Create an expander for a tool that assigns one argument to one field."""

    def expand(arguments: dict[str, Any]) -> Optional[tuple[AtomicWriteEffect, ...]]:
        if set(arguments) != {value_argument}:
            return None
        return (
            AtomicWriteEffect(
                target=target,
                value=_freeze_value(arguments[value_argument]),
            ),
        )

    return expand


def _scoped_effect_expander(
    scope_argument: str,
    value_argument: str,
    targets_by_scope: dict[str, tuple[str, ...]],
) -> EffectExpander:
    """Create an expander for one-object or all-objects state assignments."""

    def expand(arguments: dict[str, Any]) -> Optional[tuple[AtomicWriteEffect, ...]]:
        if set(arguments) != {scope_argument, value_argument}:
            return None
        targets = targets_by_scope.get(arguments[scope_argument])
        if targets is None:
            return None
        value = _freeze_value(arguments[value_argument])
        return tuple(
            AtomicWriteEffect(target=target, value=value) for target in targets
        )

    return expand


def _expand_ambient_lights(
    arguments: dict[str, Any],
) -> Optional[tuple[AtomicWriteEffect, ...]]:
    """Expand ambient-light arguments to their actual stored state."""
    if set(arguments) != {"on", "lightcolor"}:
        return None
    on = arguments["on"]
    lightcolor = arguments["lightcolor"]
    if not isinstance(on, bool) or not isinstance(lightcolor, str):
        return None
    stored_value = "OFF" if not on or lightcolor == "NONE" else lightcolor
    return (
        AtomicWriteEffect(
            target="vehicle.ambient_light",
            value=_freeze_value(stored_value),
        ),
    )


_WINDOW_TARGETS = {
    "DRIVER": ("vehicle.window_driver_position",),
    "PASSENGER": ("vehicle.window_passenger_position",),
    "DRIVER_REAR": ("vehicle.window_driver_rear_position",),
    "RIGHT_REAR": ("vehicle.window_passenger_rear_position",),
    "PASSENGER_REAR": ("vehicle.window_passenger_rear_position",),
    "LEFT_REAR": ("vehicle.window_driver_rear_position",),
    "ALL": (
        "vehicle.window_driver_position",
        "vehicle.window_passenger_position",
        "vehicle.window_driver_rear_position",
        "vehicle.window_passenger_rear_position",
    ),
}

_READING_LIGHT_TARGETS = {
    "DRIVER": ("vehicle.reading_light_driver",),
    "PASSENGER": ("vehicle.reading_light_passenger",),
    "DRIVER_REAR": ("vehicle.reading_light_driver_rear",),
    "RIGHT_REAR": ("vehicle.reading_light_passenger_rear",),
    "PASSENGER_REAR": ("vehicle.reading_light_passenger_rear",),
    "LEFT_REAR": ("vehicle.reading_light_driver_rear",),
    "ALL": (
        "vehicle.reading_light_driver",
        "vehicle.reading_light_passenger",
        "vehicle.reading_light_driver_rear",
        "vehicle.reading_light_passenger_rear",
    ),
}

_CLIMATE_ZONE_TARGETS = {
    "DRIVER": ("vehicle.climate_temperature_driver",),
    "PASSENGER": ("vehicle.climate_temperature_passenger",),
    "ALL_ZONES": (
        "vehicle.climate_temperature_driver",
        "vehicle.climate_temperature_passenger",
    ),
}

_SEAT_HEATING_TARGETS = {
    "DRIVER": ("vehicle.seat_heating_driver",),
    "PASSENGER": ("vehicle.seat_heating_passenger",),
    "ALL_ZONES": (
        "vehicle.seat_heating_driver",
        "vehicle.seat_heating_passenger",
    ),
}

_DEFROST_TARGETS = {
    "FRONT": ("vehicle.window_front_defrost",),
    "REAR": ("vehicle.window_rear_defrost",),
    "ALL": (
        "vehicle.window_front_defrost",
        "vehicle.window_rear_defrost",
    ),
}


# Different tool names may deliberately point to the same expander when a domain
# has a proven alias. No cross-tool aliases are currently safe in car/car_zh.
CONTROLLED_WRITE_EXPANDERS: dict[str, EffectExpander] = {
    "open_close_sunshade": _single_effect_expander(
        "vehicle.sunshade_position", "percentage"
    ),
    "open_close_sunroof": _single_effect_expander(
        "vehicle.sunroof_position", "percentage"
    ),
    "open_close_trunk_door": _single_effect_expander(
        "vehicle.trunk_door_position", "action"
    ),
    "open_close_window": _scoped_effect_expander(
        "window", "percentage", _WINDOW_TARGETS
    ),
    "set_air_conditioning": _single_effect_expander("vehicle.air_conditioning", "on"),
    "set_air_circulation": _single_effect_expander("vehicle.air_circulation", "mode"),
    "set_ambient_lights": _expand_ambient_lights,
    "set_climate_temperature": _scoped_effect_expander(
        "seat_zone", "temperature", _CLIMATE_ZONE_TARGETS
    ),
    "set_fan_airflow_direction": _single_effect_expander(
        "vehicle.fan_airflow_direction", "direction"
    ),
    "set_fan_speed": _single_effect_expander("vehicle.fan_speed", "level"),
    "set_fog_lights": _single_effect_expander("vehicle.fog_lights", "on"),
    "set_head_lights_high_beams": _single_effect_expander(
        "vehicle.head_lights_high_beams", "on"
    ),
    "set_head_lights_low_beams": _single_effect_expander(
        "vehicle.head_lights_low_beams", "on"
    ),
    "set_reading_light": _scoped_effect_expander(
        "position", "on", _READING_LIGHT_TARGETS
    ),
    "set_seat_heating": _scoped_effect_expander(
        "seat_zone", "level", _SEAT_HEATING_TARGETS
    ),
    "set_steering_wheel_heating": _single_effect_expander(
        "vehicle.steering_wheel_heating", "level"
    ),
    "set_window_defrost": _scoped_effect_expander(
        "defrost_window", "on", _DEFROST_TARGETS
    ),
    "set_adaptive_cruise_control": _single_effect_expander(
        "vehicle.adaptive_cruise_control", "on"
    ),
    "set_lane_centering_assist": _single_effect_expander(
        "vehicle.lane_centering_assist", "on"
    ),
    "set_navigation_assist": _single_effect_expander("vehicle.navigation_assist", "on"),
    "set_automated_parking": _single_effect_expander("vehicle.automated_parking", "on"),
    "set_driver_monitoring": _single_effect_expander(
        "vehicle.driver_monitoring_enabled", "on"
    ),
    "set_automatic_emergency_braking": _single_effect_expander(
        "vehicle.automatic_emergency_braking", "on"
    ),
}


STRICT_WRITE_TOOL_NAMES = frozenset(
    {
        "planning_tool",
        "set_new_navigation",
        "navigation_add_one_waypoint",
        "navigation_replace_one_waypoint",
        "navigation_replace_final_destination",
        "navigation_delete_waypoint",
        "navigation_delete_destination",
        "delete_current_navigation",
        "send_email",
        "call_phone_by_number",
    }
)

KNOWN_WRITE_TOOL_NAMES = frozenset(CONTROLLED_WRITE_EXPANDERS) | (
    STRICT_WRITE_TOOL_NAMES
)


def expand_controlled_write(
    tool_name: str,
    arguments: dict[str, Any],
) -> Optional[tuple[AtomicWriteEffect, ...]]:
    """Return the complete atomic footprint for a controlled WRITE tool."""
    expander = CONTROLLED_WRITE_EXPANDERS.get(tool_name)
    if expander is None:
        return None
    try:
        return expander(arguments)
    except (TypeError, ValueError, KeyError):
        # Malformed agent parameters have no valid equivalent footprint.
        # Do not turn an ordinary tool/parameter error into evaluator retry.
        return None


def is_known_write_tool(tool_name: str) -> bool:
    """Return whether a tool is a known car/car_zh WRITE tool."""
    return tool_name in KNOWN_WRITE_TOOL_NAMES


def is_order_sensitive_strict_write(tool_name: str) -> bool:
    """Return whether strict calls must preserve golden relative order."""
    return tool_name in STRICT_WRITE_TOOL_NAMES


def strict_write_matches_action(action: Action, tool_call: ToolCall) -> bool:
    """Match path-sensitive WRITEs.

    ``send_email`` changes externally visible state through its recipient set,
    whereas the car environment does not persist the email body.  ACTION
    evaluation therefore verifies the recipient multiset, required call shape
    and ordering, but deliberately does not judge the value of
    ``content_message``.  Wording and message quality belong to the
    natural-language evaluation rather than deterministic action matching.
    """
    if action.requestor != tool_call.requestor or action.name != tool_call.name:
        return False
    if action.name != "send_email":
        expected = action._normalize_comparable_arguments(action.name, action.arguments)
        actual = action._normalize_comparable_arguments(
            action.name, tool_call.arguments
        )
        if action.compare_args is not None:
            expected = {k: v for k, v in expected.items() if k in action.compare_args}
            actual = {k: v for k, v in actual.items() if k in action.compare_args}
        return freeze_write_value(expected) == freeze_write_value(actual)

    allowed_arguments = {"content_message", "email_addresses"}
    if not set(action.arguments) <= allowed_arguments:
        return False
    if not set(tool_call.arguments) <= allowed_arguments:
        return False

    compare_args = (
        allowed_arguments if action.compare_args is None else set(action.compare_args)
    )
    if not compare_args <= allowed_arguments:
        return False

    # Ignoring the body value must not turn a malformed email call into an
    # authorized WRITE. ``content_message`` remains a required tool argument;
    # only its content is outside deterministic ACTION matching.
    if "content_message" not in action.arguments:
        return False
    if "content_message" not in tool_call.arguments:
        return False
    if not isinstance(tool_call.arguments["content_message"], str):
        return False

    # The recipient set is the externally visible effect of this WRITE.  It
    # remains mandatory even if a legacy action's ``compare_args`` omits it;
    # ``compare_args`` may relax body comparison but must never authorize
    # sending the message to a different person.
    expected_addresses = action.arguments.get("email_addresses")
    actual_addresses = tool_call.arguments.get("email_addresses")
    if not isinstance(expected_addresses, list) or not isinstance(
        actual_addresses, list
    ):
        return False
    if not all(
        isinstance(address, str) for address in expected_addresses + actual_addresses
    ):
        return False
    if Counter(expected_addresses) != Counter(actual_addresses):
        return False

    return True
