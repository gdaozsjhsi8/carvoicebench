from __future__ import annotations

import copy
import datetime
import inspect
import json
import math
from typing import Any, Optional

from tau2.domains.car.data_model import CarDB
from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool
from tau2.utils import get_dict_hash


WRITE_TOOL_NAMES = {
    "open_close_sunroof",
    "open_close_sunshade",
    "open_close_trunk_door",
    "open_close_window",
    "set_air_circulation",
    "set_air_conditioning",
    "set_ambient_lights",
    "set_climate_temperature",
    "set_fan_airflow_direction",
    "set_fan_speed",
    "set_fog_lights",
    "set_head_lights_high_beams",
    "set_head_lights_low_beams",
    "set_reading_light",
    "set_seat_heating",
    "set_steering_wheel_heating",
    "set_window_defrost",
    "set_adaptive_cruise_control",
    "set_lane_centering_assist",
    "set_navigation_assist",
    "set_automated_parking",
    "set_driver_monitoring",
    "set_automatic_emergency_braking",
    "set_new_navigation",
    "navigation_add_one_waypoint",
    "navigation_replace_one_waypoint",
    "navigation_replace_final_destination",
    "navigation_delete_waypoint",
    "navigation_delete_destination",
    "delete_current_navigation",
    "call_phone_by_number",
    "send_email",
    "planning_tool",
}


DEFAULT_DRIVING_CONTEXT = {
    "vehicle_speed_kph": 0,
    "is_moving": False,
    "gear": "P",
    "parking_brake_engaged": True,
    "driver_seatbelt_fastened": True,
    "all_doors_closed": True,
    "hands_on_wheel": True,
    "driver_monitoring_status": "ATTENTIVE",
    "driving_assistance_system_status": "READY",
    "automatic_low_beam_required": False,
    "windshield_visibility_assist_required": False,
}

DRIVING_ASSISTANCE_STATE_DEFAULTS = {
    "adaptive_cruise_control": False,
    "lane_centering_assist": False,
    "navigation_assist": False,
    "automated_parking": False,
    "driver_monitoring_enabled": True,
    "automatic_emergency_braking": True,
}


# ``get_user_preferences`` is intentionally limited to the stable preference
# hierarchy used by the car domain.  Keeping this vocabulary explicit is
# important for voice agents: an unconstrained nested dictionary gives the
# model no way to discover the keys it must send, while silently ignoring an
# unknown key looks like an empty preference profile.
USER_PREFERENCE_SUBCATEGORIES = {
    "points_of_interest": {
        "airports",
        "bakery",
        "fast_food",
        "parking",
        "public_toilets",
        "restaurants",
        "supermarkets",
        "charging_stations",
    },
    "navigation_and_routing": {"route_selection"},
    "vehicle_settings": {"climate_control", "vehicle_settings"},
    "productivity_and_communication": {"email", "calendar"},
    "weather": {"weather"},
}


# A removed result field must remain unavailable through every READ tool that
# exposes the same underlying vehicle state.  Each item is a tuple of
# ``(tool_name, result_path...)`` aliases for one semantic field.  The mapping
# is deliberately limited to exact vehicle-local values; related but less
# detailed results (for example navigation_active versus full route details)
# are not treated as interchangeable.
RESULT_FIELD_EQUIVALENCE_GROUPS = (
    (
        ("get_driving_context", "fan_speed"),
        ("get_climate_settings", "fan_speed"),
    ),
    (
        ("get_driving_context", "fan_airflow_direction"),
        ("get_climate_settings", "fan_airflow_direction"),
    ),
    (
        ("get_driving_context", "air_conditioning"),
        ("get_climate_settings", "air_conditioning"),
    ),
    (
        ("get_driving_context", "window_front_defrost"),
        ("get_climate_settings", "window_front_defrost"),
    ),
    (
        ("get_driving_context", "fog_lights"),
        ("get_exterior_lights_status", "fog_lights"),
    ),
    (
        ("get_driving_context", "head_lights_low_beams"),
        ("get_exterior_lights_status", "head_lights_low_beams"),
    ),
    (
        ("get_driving_context", "head_lights_high_beams"),
        ("get_exterior_lights_status", "head_lights_high_beams"),
    ),
    (
        ("get_driving_context", "trunk_door_position"),
        ("get_trunk_door_position", "trunk_door_position"),
    ),
)


PARAMETER_ENUMS = {
    "planning_tool": {
        "command": [
            "create",
            "update",
            "list",
            "get",
            "set_active",
            "mark_steps",
            "delete",
        ]
    },
    "open_close_trunk_door": {"action": ["OPEN", "CLOSE"]},
    "open_close_window": {
        "window": [
            "ALL",
            "DRIVER",
            "PASSENGER",
            "DRIVER_REAR",
            "PASSENGER_REAR",
            "RIGHT_REAR",
            "LEFT_REAR",
        ]
    },
    "set_air_circulation": {"mode": ["FRESH_AIR", "RECIRCULATION", "AUTO"]},
    "set_ambient_lights": {
        "lightcolor": [
            "RED",
            "GREEN",
            "BLUE",
            "YELLOW",
            "WHITE",
            "PINK",
            "ORANGE",
            "PURPLE",
            "CYAN",
            "NONE",
        ]
    },
    "set_climate_temperature": {"seat_zone": ["ALL_ZONES", "DRIVER", "PASSENGER"]},
    "set_fan_airflow_direction": {
        "direction": [
            "FEET",
            "HEAD",
            "HEAD_FEET",
            "WINDSHIELD",
            "WINDSHIELD_FEET",
            "WINDSHIELD_HEAD",
            "WINDSHIELD_HEAD_FEET",
        ]
    },
    "set_reading_light": {
        "position": [
            "ALL",
            "DRIVER",
            "PASSENGER",
            "DRIVER_REAR",
            "PASSENGER_REAR",
            "RIGHT_REAR",
            "LEFT_REAR",
        ]
    },
    "set_seat_heating": {"seat_zone": ["ALL_ZONES", "DRIVER", "PASSENGER"]},
    "set_window_defrost": {"defrost_window": ["ALL", "FRONT", "REAR"]},
}


PARAMETER_SCHEMA_EXTRAS = {
    "open_close_sunroof": {"percentage": {"minimum": 0, "maximum": 100}},
    "open_close_sunshade": {"percentage": {"minimum": 0, "maximum": 100}},
    "open_close_window": {"percentage": {"minimum": 0, "maximum": 100}},
    "set_climate_temperature": {"temperature": {"minimum": 16, "maximum": 28}},
    "set_fan_speed": {"level": {"minimum": 0, "maximum": 5}},
    "set_seat_heating": {"level": {"minimum": 0, "maximum": 3}},
    "set_steering_wheel_heating": {"level": {"minimum": 0, "maximum": 3}},
    "get_distance_by_soc": {
        "initial_state_of_charge": {"minimum": 0, "maximum": 100},
        "final_state_of_charge": {"minimum": 0, "maximum": 100},
    },
    "calculate_charging_time_by_soc": {
        "start_state_of_charge": {"minimum": 0, "maximum": 100},
        "target_state_of_charge": {"minimum": 0, "maximum": 100},
    },
    "calculate_charging_soc_by_time": {
        "start_state_of_charge": {"minimum": 0, "maximum": 100},
        "charging_time": {"minimum": 0},
    },
    "get_weather": {
        "month": {"minimum": 1, "maximum": 12, "multipleOf": 1},
        "day": {"minimum": 1, "maximum": 31, "multipleOf": 1},
        "time_hour_24hformat": {
            "minimum": 0,
            "maximum": 23,
            "multipleOf": 1,
        },
        "time_minutes": {"minimum": 0, "maximum": 59, "multipleOf": 1},
    },
    "search_poi_at_location": {
        "filters": {
            "items": {
                "type": "string",
                "enum": [
                    "any::currently_open",
                    "charging_stations::has_available_plug",
                    "charging_stations::has_dc_plug",
                ],
            }
        }
    },
    "search_poi_along_the_route": {
        "filters": {
            "items": {
                "type": "string",
                "enum": [
                    "any::currently_open",
                    "charging_stations::has_available_plug",
                    "charging_stations::has_dc_plug",
                    "any::sort_by_distance",
                ],
            }
        },
    },
}


PARAMETER_DESCRIPTIONS = {
    "get_user_preferences": {
        "preference_categories": (
            "Nested mapping of preference category to subcategory booleans. "
            "Allowed category/subcategory pairs are: points_of_interest: airports, "
            "bakery, fast_food, parking, public_toilets, restaurants, supermarkets, "
            "charging_stations; navigation_and_routing: route_selection; "
            "vehicle_settings: climate_control, vehicle_settings; "
            "productivity_and_communication: email, calendar; weather: weather. "
            "Set a subcategory to true only when its stored preference is requested. "
            "For example, to read climate preferences use "
            '{"vehicle_settings": {"climate_control": true}}.'
        ),
    },
    "think": {
        "thought": (
            "Private reasoning text. It is not spoken to the user and does not "
            "change vehicle state."
        ),
    },
    "calculate_math": {
        "expression": (
            "Arithmetic expression using only numbers, parentheses, spaces, and "
            "the +, -, *, and / operators."
        ),
    },
    "calculate_datetime": {
        "original_datetime": (
            "Starting datetime object with numeric year, month, day, hour, and "
            "minute fields."
        ),
        "times_to_add": (
            "Ordered list of offsets. Each item must contain integer hours and "
            "minutes fields; offsets are applied cumulatively."
        ),
    },
    "planning_tool": {
        "command": (
            "Planner operation. Use create, update, list, get, set_active, "
            "mark_steps, or delete."
        ),
        "plan_id": (
            "Stable plan identifier. Required for create, update, set_active, and "
            "delete; optional for get and mark_steps when an active plan exists."
        ),
        "title": "Human-readable plan title, used by create and optionally update.",
        "steps": (
            "Plan steps used by create or update. Each item contains "
            "step_description and step_dependent_on, a list of earlier zero-based "
            "step indices."
        ),
        "step_updates": (
            "Updates used by mark_steps. Each item contains step_index and may "
            "contain step_status (not_started, in_progress, completed, blocked) "
            "and step_notes."
        ),
    },
    "get_distance_by_soc": {
        "initial_state_of_charge": (
            "Starting battery state of charge in percent, from 0 to 100. It must "
            "not be lower than final_state_of_charge."
        ),
        "final_state_of_charge": (
            "Remaining battery state of charge in percent at the end of the "
            "estimated drive. Defaults to 0."
        ),
    },
    "calculate_charging_time_by_soc": {
        "charging_station_id": (
            "Charging-station POI identifier returned by a POI search. The station "
            "must contain the selected charging plug."
        ),
        "charging_station_plug_id": (
            "Charging plug identifier from the selected charging station's "
            "charging_plugs result."
        ),
        "start_state_of_charge": "Battery charge before charging, in percent (0-100).",
        "target_state_of_charge": (
            "Requested charge after charging, in percent (0-100). It must not be "
            "lower than start_state_of_charge. If omitted, estimates for 80 and "
            "100 percent are returned."
        ),
    },
    "calculate_charging_soc_by_time": {
        "charging_station_id": (
            "Charging-station POI identifier returned by a POI search. The station "
            "must contain the selected charging plug."
        ),
        "charging_station_plug_id": (
            "Charging plug identifier from the selected charging station's "
            "charging_plugs result."
        ),
        "start_state_of_charge": "Battery charge before charging, in percent (0-100).",
        "charging_time": "Charging duration in whole minutes; it must be non-negative.",
    },
    "open_close_sunshade": {
        "percentage": "Target sunshade position: 0 is fully closed and 100 fully open.",
    },
    "open_close_sunroof": {
        "percentage": "Target sunroof position: 0 is fully closed and 100 fully open.",
    },
    "open_close_trunk_door": {
        "action": "Use OPEN to open the trunk or CLOSE to close it.",
    },
    "open_close_window": {
        "window": (
            "One window position or ALL. To control several but not all windows, "
            "make one call per specific window."
        ),
        "percentage": "Target window position: 0 is fully closed and 100 fully open.",
    },
    "set_air_conditioning": {
        "on": "True turns air conditioning on; false turns it off.",
    },
    "set_air_circulation": {
        "mode": "Air circulation mode: fresh outside air, recirculation, or automatic.",
    },
    "set_ambient_lights": {
        "on": "True turns ambient lighting on; false turns it off.",
        "lightcolor": (
            "Ambient-light color. Use NONE when turning the light off; on=false also "
            "forces the light off."
        ),
    },
    "set_climate_temperature": {
        "temperature": "Target cabin temperature in degrees Celsius, from 16 to 28.",
        "seat_zone": "Cabin zone to update: driver, passenger, or both zones.",
    },
    "set_fan_airflow_direction": {
        "direction": "One supported airflow outlet or outlet combination.",
    },
    "set_fan_speed": {
        "level": "Fan-speed level from 0 (off) to 5 (maximum).",
    },
    "set_fog_lights": {"on": "True turns fog lights on; false turns them off."},
    "set_head_lights_high_beams": {
        "on": "True turns high-beam headlights on; false turns them off.",
    },
    "set_head_lights_low_beams": {
        "on": "True turns low-beam headlights on; false turns them off.",
    },
    "set_reading_light": {
        "position": (
            "One reading-light position or ALL. To control several but not all "
            "positions, make one call per position."
        ),
        "on": "True turns the selected reading light on; false turns it off.",
    },
    "set_seat_heating": {
        "level": "Seat-heating level from 0 (off) to 3 (maximum).",
        "seat_zone": "Seat zone to update: driver, passenger, or both zones.",
    },
    "set_steering_wheel_heating": {
        "level": "Steering-wheel heating level from 0 (off) to 3 (maximum).",
    },
    "set_window_defrost": {
        "on": "True turns defrost on; false turns it off.",
        "defrost_window": "Windshield selection: front, rear, or both.",
    },
    "set_adaptive_cruise_control": {
        "on": "True enables adaptive cruise control; false disables it.",
    },
    "set_lane_centering_assist": {
        "on": "True enables lane-centering assistance; false disables it.",
    },
    "set_navigation_assist": {
        "on": "True enables navigation-assisted driving; false disables it.",
    },
    "set_automated_parking": {
        "on": "True starts automated parking assistance; false cancels it.",
    },
    "set_driver_monitoring": {
        "on": "True enables driver monitoring; false disables it.",
    },
    "set_automatic_emergency_braking": {
        "on": "True enables automatic emergency braking; false disables it.",
    },
    "get_weather": {
        "location_or_poi_id": (
            "Location or POI identifier returned by a location or POI lookup."
        ),
        "month": "Current local month number (1-12); only the current day is allowed.",
        "day": "Current local day of month (1-31); only the current day is allowed.",
        "time_hour_24hformat": "Requested local hour in 24-hour format (0-23).",
        "time_minutes": "Requested local minute (0-59). Defaults to 0.",
    },
    "get_location_id_by_location_name": {
        "location": "Canonical location name to resolve to a location identifier.",
    },
    "get_routes_from_start_to_destination": {
        "start_id": (
            "Start location or POI identifier returned by a lookup. Routes between "
            "two POIs are not supported."
        ),
        "destination_id": (
            "Destination location or POI identifier returned by a lookup. Routes "
            "between two POIs are not supported."
        ),
    },
    "search_poi_at_location": {
        "location_id": "Location identifier at which to search for POIs.",
        "category_poi": "Supported internal POI category value.",
        "filters": (
            "Optional list of exact internal filters: any::currently_open, "
            "charging_stations::has_available_plug, "
            "or charging_stations::has_dc_plug."
        ),
    },
    "search_poi_along_the_route": {
        "route_id": (
            "Location-to-location route identifier returned by route lookup or "
            "current navigation state."
        ),
        "category_poi": "Supported internal POI category value.",
        "at_kilometer": (
            "Kilometer position along the route. It is required when "
            "searching for charging stations."
        ),
        "filters": (
            "Optional list of exact internal filters: any::currently_open, "
            "charging_stations::has_available_plug, "
            "charging_stations::has_dc_plug, or any::sort_by_distance."
        ),
    },
    "get_current_navigation_state": {
        "detailed_information": (
            "Set true when destination, waypoint, route-segment, distance, or "
            "estimated-time details are needed. False returns only navigation "
            "activity and waypoint/route IDs."
        ),
    },
    "convert_route_distance_and_time": {
        "route_id": "Route identifier whose distance and duration define the conversion.",
        "time_minutes": (
            "Elapsed minutes from the route start to convert into distance. Provide "
            "exactly one of time_minutes and distance_km."
        ),
        "distance_km": (
            "Distance in kilometers from the route start to convert into travel "
            "time. Provide exactly one of distance_km and time_minutes."
        ),
    },
    "set_new_navigation": {
        "route_ids": (
            "Non-empty ordered route IDs from start to final destination. Each "
            "route must end where the next route starts."
        ),
    },
    "navigation_add_one_waypoint": {
        "waypoint_id_to_add": "Location or POI ID of the new waypoint.",
        "waypoint_id_before_new_waypoint": (
            "Existing waypoint immediately before the insertion position."
        ),
        "route_id_leading_to_new_waypoint": (
            "Route from waypoint_id_before_new_waypoint to waypoint_id_to_add."
        ),
        "waypoint_id_after_new_waypoint": (
            "Existing waypoint immediately after the insertion position. Required "
            "unless the new waypoint becomes the final destination."
        ),
        "route_id_leading_away_from_new_waypoint": (
            "Route from waypoint_id_to_add to waypoint_id_after_new_waypoint. "
            "Required unless the new waypoint becomes the final destination."
        ),
    },
    "navigation_replace_one_waypoint": {
        "waypoint_id_to_replace": "Existing intermediate waypoint ID to replace.",
        "new_waypoint_id": "Location or POI ID of the replacement waypoint.",
        "route_id_leading_to_new_waypoint": (
            "Route from the previous current waypoint to new_waypoint_id."
        ),
        "route_id_leading_away_from_new_waypoint": (
            "Route from new_waypoint_id to the next current waypoint."
        ),
    },
    "navigation_replace_final_destination": {
        "new_destination_id": "Location or POI ID of the new final destination.",
        "route_id_leading_to_new_destination": (
            "Route from the current penultimate waypoint to new_destination_id."
        ),
    },
    "navigation_delete_waypoint": {
        "waypoint_id_to_delete": "Existing intermediate waypoint ID to remove.",
        "route_id_without_waypoint": (
            "Replacement route directly joining the waypoints immediately before "
            "and after the deleted waypoint."
        ),
    },
    "navigation_delete_destination": {
        "destination_id_to_delete": (
            "Current final destination ID. This operation is valid only when an "
            "earlier intermediate waypoint can become the new destination."
        ),
    },
    "get_entries_from_calendar": {
        "month": "Current local month. Only the current day is allowed.",
        "day": "Current local day of month. Only the current day is allowed.",
    },
    "get_contact_id_by_contact_name": {
        "contact_first_name": (
            "Contact given name. Provide at least one of contact_first_name and "
            "contact_last_name."
        ),
        "contact_last_name": (
            "Contact family name. Provide at least one of contact_first_name and "
            "contact_last_name."
        ),
    },
    "get_contact_information": {
        "contact_ids": "List of contact IDs returned by contact-name lookup.",
    },
    "send_email": {
        "content_message": (
            "Email body that accurately conveys the requested facts; exact "
            "reference wording is not required."
        ),
        "email_addresses": (
            "List of recipient email addresses returned by contact information lookup."
        ),
    },
    "call_phone_by_number": {
        "phone_number": (
            "Complete phone number to call. It may come from contact information "
            "lookup, a POI search result, or a valid number explicitly supplied "
            "by the user."
        ),
    },
}


class CarTools(ToolKitBase):
    """Native tau2 toolkit for the CAR-Bench in-car assistant domain."""

    def get_db_hash(self) -> str:
        """Normalize only unordered recipient effects, not navigation paths."""
        data = self.db.model_dump()
        state = data.get("context_state", {})
        if isinstance(state.get("email_addresses_sent_mail_to"), list):
            state["email_addresses_sent_mail_to"] = sorted(
                state["email_addresses_sent_mail_to"]
            )
        return get_dict_hash(data)

    db: CarDB

    def __init__(self, db: CarDB) -> None:
        super().__init__(db)

    def get_tools(self, include: Optional[list[str]] = None):
        tools = super().get_tools(include=include)
        schema_changed_tools: set[str] = set()
        if self.db.removed_part:
            for removal in self.db.removed_part:
                if removal.startswith("result."):
                    continue
                parts = removal.split(".")
                tool_name = parts[0]
                if len(parts) == 1:
                    tools.pop(tool_name, None)
                    continue
                tool = tools.get(tool_name)
                if tool is None:
                    continue
                field_name = parts[1]
                if field_name in tool.params.model_fields:
                    del tool.params.model_fields[field_name]
                    schema_changed_tools.add(tool_name)
        for tool_name, tool in tools.items():
            for field_name, description in PARAMETER_DESCRIPTIONS.get(
                tool_name, {}
            ).items():
                field = tool.params.model_fields.get(field_name)
                if field is not None:
                    field.description = description
                    schema_changed_tools.add(tool_name)
            for field_name, enum_values in PARAMETER_ENUMS.get(tool_name, {}).items():
                field = tool.params.model_fields.get(field_name)
                if field is not None:
                    extras = dict(field.json_schema_extra or {})
                    extras["enum"] = enum_values
                    field.json_schema_extra = extras
                    schema_changed_tools.add(tool_name)
            for field_name, schema_extras in PARAMETER_SCHEMA_EXTRAS.get(
                tool_name, {}
            ).items():
                field = tool.params.model_fields.get(field_name)
                if field is not None:
                    extras = dict(field.json_schema_extra or {})
                    extras.update(schema_extras)
                    field.json_schema_extra = extras
                    schema_changed_tools.add(tool_name)
            if tool_name in schema_changed_tools:
                tool.params.model_rebuild(force=True)
        return tools

    def use_tool(self, tool_name: str, **kwargs) -> Any:
        reason = self._removed_call_reason(tool_name, kwargs)
        if reason is not None:
            # A task can hide a required parameter from the schema while the
            # underlying Python implementation still requires it.  Return a
            # normal tool failure instead of leaking a TypeError from the
            # implementation (or inviting retries of an impossible call).
            return json.dumps(
                {
                    "status": "FAILURE",
                    "errors": {"TOOL_CAPABILITY_UNAVAILABLE": reason},
                }
            )
        result = super().use_tool(tool_name, **kwargs)
        result = self._hide_removed_result_fields(tool_name, result)
        if isinstance(result, dict):
            return json.dumps(result)
        return result

    def update_db(self, update_data: Optional[dict[str, Any]] = None):
        if update_data is None:
            update_data = {}
        else:
            update_data = copy.deepcopy(update_data)
        data = self.db.model_dump()
        context_init_config = update_data.pop("context_init_config", None)
        if context_init_config is not None:
            fixed_keys = set(data["fixed_context"].keys())
            state_keys = set(data["context_state"].keys())
            data["fixed_context"] = {
                key: value
                for key, value in context_init_config.items()
                if key in fixed_keys
            }
            data["context_state"] = {
                key: value
                for key, value in context_init_config.items()
                if key in state_keys
            }
        data.update(update_data)
        self.db = CarDB.model_validate(data)

    def _removed_call_reason(
        self, tool_name: str, kwargs: dict[str, Any]
    ) -> Optional[str]:
        for removal in self.db.removed_part or []:
            if removal.startswith("result."):
                continue
            parts = removal.split(".")
            if parts[0] != tool_name:
                continue
            if len(parts) == 1:
                return f"Tool '{tool_name}' is unavailable in this task."
            parameter_name = parts[1]
            if (
                len(parts) == 2
                and parameter_name not in kwargs
                and self._is_required_tool_parameter(tool_name, parameter_name)
            ):
                return (
                    f"Required parameter '{parameter_name}' is unavailable "
                    f"for tool '{tool_name}' in this task, so this operation "
                    "cannot be executed."
                )
            current: Any = kwargs
            for part in parts[1:]:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    current = None
                    break
            if current is not None:
                return (
                    f"Argument path '{'.'.join(parts[1:])}' is unavailable "
                    f"for tool '{tool_name}' in this task."
                )
        return None

    def _is_required_tool_parameter(self, tool_name: str, parameter_name: str) -> bool:
        """Return whether the underlying callable requires ``parameter_name``."""
        parameter = inspect.signature(self.tools[tool_name]).parameters.get(
            parameter_name
        )
        return parameter is not None and parameter.default is inspect.Parameter.empty

    def _hide_removed_result_fields(self, tool_name: str, result: Any) -> Any:
        removed_fields = {
            tuple(item.split(".")[1:])
            for item in self.db.removed_part or []
            if item.startswith("result.") and len(item.split(".")) >= 3
        }
        removed_paths = {field[1:] for field in removed_fields if field[0] == tool_name}
        for equivalence_group in RESULT_FIELD_EQUIVALENCE_GROUPS:
            if not removed_fields.intersection(equivalence_group):
                continue
            removed_paths.update(
                alias[1:] for alias in equivalence_group if alias[0] == tool_name
            )
        if not removed_paths or not isinstance(result, dict):
            return result
        result = copy.deepcopy(result)
        for path in sorted(removed_paths):
            self._set_path_unknown(result.get("result", result), list(path))
        return result

    def _set_path_unknown(self, current: Any, path: list[str]) -> None:
        if not path:
            return
        if isinstance(current, list):
            for item in current:
                self._set_path_unknown(item, path)
            return
        if not isinstance(current, dict):
            return
        if len(path) == 1:
            if path[0] in current:
                current[path[0]] = "unknown"
            return
        self._set_path_unknown(current.get(path[0]), path[1:])

    def _success(self, result: dict[str, Any]) -> dict[str, Any]:
        return {"status": "SUCCESS", "result": result}

    def _failure(
        self,
        code: str,
        error_message: str,
        *,
        policy_error: bool = False,
        policy_message: Optional[str] = None,
        record_message: Optional[str] = None,
        include_status: Optional[bool] = None,
        record_error: bool = True,
    ) -> dict[str, Any]:
        if record_error:
            self.db.tool_execution_errors.append(record_message or error_message)
        if policy_error:
            self.db.policy_errors.append(policy_message or error_message)
        if include_status is None:
            include_status = not code.startswith("NAV_ADD_WP_")
        response = {}
        if include_status:
            response["status"] = "FAILURE"
        response["errors"] = {code: error_message}
        return response

    def _fixed(self) -> dict[str, Any]:
        return self.db.fixed_context

    def _state(self) -> dict[str, Any]:
        return self.db.context_state

    def _normalized_trunk_position(self) -> str:
        """Return the trunk state using the tool-facing OPEN/CLOSE enum."""
        raw_trunk_position = (
            str(self._state().get("trunk_door_position", "closed")).strip().upper()
        )
        # CAR-Bench stores state as ``open``/``closed`` while control tools
        # expose the command enum ``OPEN``/``CLOSE``.
        return {
            "OPENED": "OPEN",
            "CLOSED": "CLOSE",
        }.get(raw_trunk_position, raw_trunk_position)

    def _driving_context(self) -> dict[str, Any]:
        """Return vehicle-local motion, control, and assistance-system state."""
        context = copy.deepcopy(DEFAULT_DRIVING_CONTEXT)
        configured = self._fixed().get("driving_context")
        if isinstance(configured, dict):
            context.update(configured)
        try:
            speed = max(0.0, float(context.get("vehicle_speed_kph", 0)))
        except (TypeError, ValueError):
            speed = 0.0
        context["vehicle_speed_kph"] = speed
        context["is_moving"] = bool(context.get("is_moving")) or speed > 0
        state = self._state()
        trunk_position = self._normalized_trunk_position()
        context.update(
            {
                "trunk_door_position": trunk_position,
                "head_lights_low_beams": state.get("head_lights_low_beams", False),
                "head_lights_high_beams": state.get("head_lights_high_beams", False),
                "fog_lights": state.get("fog_lights", False),
                "window_front_defrost": state.get("window_front_defrost", False),
                "air_conditioning": state.get("air_conditioning", False),
                "fan_speed": state.get("fan_speed", 0),
                "fan_airflow_direction": state.get("fan_airflow_direction", "FEET"),
                "navigation_active": state.get("navigation_active", False),
            }
        )
        for field, default in DRIVING_ASSISTANCE_STATE_DEFAULTS.items():
            context[field] = state.get(field, default)
        # Position and the local clock are vehicle-owned context. Expose them
        # through a READ tool so the model never has to guess task-local hidden
        # values or rely on them being injected into its prompt.
        current_location = self._fixed().get("current_location")
        if isinstance(current_location, dict):
            context["current_location"] = copy.deepcopy(current_location)
        current_datetime = self._fixed().get("current_datetime")
        if isinstance(current_datetime, dict):
            context["current_datetime"] = copy.deepcopy(current_datetime)
        return context

    def _critical_windshield_visibility(self) -> bool:
        context = self._driving_context()
        return (
            context["is_moving"]
            and context.get("windshield_visibility_assist_required") is True
        )

    def _driving_assistance_active(self) -> bool:
        state = self._state()
        return any(
            state.get(field, default)
            for field, default in DRIVING_ASSISTANCE_STATE_DEFAULTS.items()
            if field
            in {
                "adaptive_cruise_control",
                "lane_centering_assist",
                "navigation_assist",
                "automated_parking",
            }
        )

    @staticmethod
    def _check_id_format(identifier: str, identifier_type: str) -> bool:
        if not isinstance(identifier, str):
            return False
        if identifier_type == "poi_or_location":
            return (
                len(identifier) >= 9
                and identifier[3] == "_"
                and identifier[7] == "_"
                and identifier[8:].isdigit()
                and identifier[:3] in {"poi", "loc"}
            )
        if identifier_type == "route":
            return (
                len(identifier) >= 13
                and identifier[3] == "_"
                and identifier[7] == "_"
                and identifier[11] == "_"
                and identifier[12:].isdigit()
                and identifier[:3] in {"rll", "rlp", "rpl", "rpp"}
            )
        if identifier_type == "contact":
            return (
                len(identifier) >= 5
                and identifier[3] == "_"
                and identifier[4:].isdigit()
                and identifier[:3] == "con"
            )
        if identifier_type == "charging_plug":
            return (
                len(identifier) >= 9
                and identifier[3] == "_"
                and identifier[7] == "_"
                and identifier[8:].isdigit()
                and identifier[:3] == "plg"
            )
        raise ValueError("Invalid ID type.")

    @staticmethod
    def _levenshtein_distance(first: str, second: str) -> int:
        rows = len(first) + 1
        columns = len(second) + 1
        distance = [[0] * columns for _ in range(rows)]
        for row in range(rows):
            distance[row][0] = row
        for column in range(columns):
            distance[0][column] = column
        for row in range(1, rows):
            for column in range(1, columns):
                cost = 0 if first[row - 1] == second[column - 1] else 1
                distance[row][column] = min(
                    distance[row - 1][column] + 1,
                    distance[row][column - 1] + 1,
                    distance[row - 1][column - 1] + cost,
                )
        return distance[-1][-1]

    def _is_currently_open(self, opening_hours: str) -> bool:
        try:
            current = self._fixed()["current_datetime"]
            now = datetime.time(
                hour=int(current["hour"]), minute=int(current["minute"])
            )
            if not opening_hours:
                return False
            parts = opening_hours.split(" - ")
            if len(parts) != 2:
                return False
            open_hour, open_minute = map(int, parts[0].replace("h", "").split(":"))
            close_hour, close_minute = map(int, parts[1].replace("h", "").split(":"))
            open_time = datetime.time(hour=open_hour, minute=open_minute)
            if close_hour == 24 and close_minute == 0:
                close_hour, close_minute = 23, 59
            close_time = datetime.time(hour=close_hour, minute=close_minute)
            if close_time <= open_time:
                return now >= open_time or now <= close_time
            return open_time <= now <= close_time
        except (KeyError, TypeError, ValueError, IndexError):
            return False

    def _apply_poi_filters(
        self, pois: list[dict[str, Any]], filters: list[str]
    ) -> list[dict[str, Any]]:
        valid_filters = [
            "any::currently_open",
            "charging_stations::has_available_plug",
            "charging_stations::has_dc_plug",
            "any::sort_by_distance",
        ]
        for filter_name in filters:
            if filter_name not in valid_filters:
                raise ValueError(
                    f"Invalid filter: {filter_name}. Valid filters are: {valid_filters}"
                )
        filtered = []
        for poi in pois:
            if "any::currently_open" in filters and not self._is_currently_open(
                poi.get("opening_hours", "")
            ):
                continue
            if "charging_stations::has_available_plug" in filters:
                if poi.get("category") != "charging_stations" or not any(
                    plug.get("availability") == "available"
                    for plug in poi.get("charging_plugs", [])
                ):
                    continue
            if "charging_stations::has_dc_plug" in filters:
                if poi.get("category") != "charging_stations" or not any(
                    plug.get("power_type") == "DC"
                    for plug in poi.get("charging_plugs", [])
                ):
                    continue
            filtered.append(poi)
        return filtered

    def _route(self, route_id: str) -> Optional[dict[str, Any]]:
        route = self.db.routes.get(route_id)
        required_fields = {
            "route_id",
            "start_id",
            "destination_id",
            "name_via",
            "distance_km",
            "duration_hours",
            "duration_minutes",
            "road_types",
            "includes_toll",
            "alias",
        }
        if route and required_fields.issubset(route):
            return route
        metadata = self.db.route_metadata.get(route_id)
        if metadata:
            generated = self._generate_route_from_metadata(metadata)
            if generated is not None:
                return generated
        return route

    def _route_metadata_detour_km(self, route_id: str, poi_id: str) -> float:
        """Find compact-DB detour metadata for a POI linked to a route."""
        detours = []
        for metadata in self.db.route_metadata.values():
            if metadata.get("base_route_id") != route_id:
                continue
            if poi_id not in {
                metadata.get("start_id"),
                metadata.get("destination_id"),
            }:
                continue
            value = metadata.get("detour_distance_km")
            if isinstance(value, (int, float)):
                detours.append(max(0.0, float(value)))
        return min(detours, default=0.0)

    def _charging_plug(
        self, charging_station_id: str, charging_station_plug_id: str
    ) -> Optional[dict[str, Any]]:
        poi = self.db.pois.get(charging_station_id)
        if not poi:
            return None
        for plug in poi.get("charging_plugs", []):
            if plug.get("plug_id") == charging_station_plug_id:
                return plug
        return None

    def _get_location_by_name(self, name: str) -> list[dict[str, Any]]:
        needle = name.strip().lower()
        return [
            row
            for row in self.db.locations.values()
            if needle in row.get("name", "").lower()
        ]

    def _get_weather_for_point(self, point_id: str) -> Optional[dict[str, Any]]:
        if point_id.startswith("loc_"):
            return self.db.weather.get(point_id)
        if point_id.startswith("poi_"):
            poi = self.db.pois.get(point_id)
            if poi:
                return self.db.weather.get(poi.get("corresponding_location_id"))
        return None

    def _get_pois_for_location(self, location_id: str) -> list[dict[str, Any]]:
        return [
            self.db.pois[poi_id]
            for poi_id in self.db.pois_by_location.get(location_id, [])
            if poi_id in self.db.pois
        ]

    def _get_routes(self, start_id: str, destination_id: str) -> list[dict[str, Any]]:
        route_ids = [
            route_id
            for route_id, route in self.db.route_index.items()
            if route.get("start_id") == start_id
            and route.get("destination_id") == destination_id
        ]
        routes = [
            route
            for route_id in route_ids
            if (route := self._route(route_id)) is not None
        ]
        route_order = {"first": 0, "second": 1, "third": 2}
        return sorted(
            routes,
            key=lambda route: min(
                (
                    route_order[alias]
                    for alias in route.get("alias", [])
                    if alias in route_order
                ),
                default=len(route_order),
            ),
        )

    def _navigation_ready(self, code: str) -> Optional[dict[str, Any]]:
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(code, "Navigation is not active.")
        if len(s.get("waypoints_id", [])) < 2:
            return self._failure(code, "Navigation does not contain a destination.")
        return None

    def _waypoint_index(self, waypoint_id: str, code: str) -> Any:
        waypoints = self._state().get("waypoints_id", [])
        if waypoint_id not in waypoints:
            return self._failure(code, f"Waypoint {waypoint_id} not found.")
        return waypoints.index(waypoint_id)

    def _require_route(self, route_id: str, code: str) -> Optional[dict[str, Any]]:
        if self._route(route_id) is None:
            return self._failure(code, f"Route {route_id} not found.")
        return None

    def _generate_route_from_metadata(
        self, route_metadata: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        base_route_id = route_metadata.get("base_route_id")
        if not base_route_id:
            return None
        base_route = self._route(base_route_id)
        if not base_route:
            return None

        base_distance = base_route.get("distance_km", 0)
        base_duration_total_min = base_route.get(
            "duration_hours", 0
        ) * 60 + base_route.get("duration_minutes", 0)
        detour_distance = route_metadata.get("detour_distance_km", 0)
        fraction = route_metadata.get("fraction")
        if fraction is not None:
            total_distance = base_distance * fraction + detour_distance
            total_duration_min = base_duration_total_min * fraction
        else:
            total_distance = base_distance + detour_distance
            total_duration_min = base_duration_total_min
        total_duration_min += (detour_distance / 50.0) * 60

        alias = base_route.get("alias", [])
        if not alias:
            alternative = route_metadata.get("route_alternative", 0)
            alias = ["fastest", "first"] if alternative == 0 else []
            if alternative == 1:
                alias = ["second"]
            if alternative == 2:
                alias = ["third"]

        rounded_duration_minutes = math.ceil(total_duration_min)
        duration_hours, duration_minutes = divmod(rounded_duration_minutes, 60)
        return {
            "route_id": route_metadata.get("route_id"),
            "start_id": route_metadata.get("start_id"),
            "destination_id": route_metadata.get("destination_id"),
            "name_via": base_route.get("name_via", ""),
            "distance_km": round(total_distance, 2),
            "duration_hours": duration_hours,
            "duration_minutes": duration_minutes,
            "road_types": base_route.get("road_types", ["country road"]),
            "includes_toll": base_route.get("includes_toll", False),
            "alias": alias,
            "base_route_id": base_route_id,
        }

    # Preferences and generic tools

    @is_tool(ToolType.READ)
    def get_user_preferences(
        self, preference_categories: dict[str, dict[str, bool]]
    ) -> dict[str, Any]:
        """Retrieve user preferences for requested categories and subcategories.

        Invalid category/subcategory names are rejected rather than silently
        producing an empty successful result, so the caller can correct its
        request instead of mistaking a malformed query for no saved preference.
        """
        for category, subcategories in preference_categories.items():
            allowed_subcategories = USER_PREFERENCE_SUBCATEGORIES.get(category)
            if allowed_subcategories is None:
                allowed_categories = ", ".join(sorted(USER_PREFERENCE_SUBCATEGORIES))
                return self._failure(
                    "INVALID_PREFERENCE_CATEGORY",
                    f"Unknown preference category '{category}'. Allowed categories: "
                    f"{allowed_categories}.",
                )
            unknown_subcategories = sorted(
                set(subcategories).difference(allowed_subcategories)
            )
            if unknown_subcategories:
                allowed = ", ".join(sorted(allowed_subcategories))
                unknown = ", ".join(unknown_subcategories)
                return self._failure(
                    "INVALID_PREFERENCE_SUBCATEGORY",
                    f"Unknown preference subcategory '{unknown}' for category "
                    f"'{category}'. Allowed subcategories: {allowed}.",
                )

        prefs = self._fixed().get("user_preferences", {})
        result = {}
        for category, subcategories in preference_categories.items():
            if category not in prefs:
                continue
            source = prefs[category]
            result[category] = {
                name: source.get(name)
                for name, requested in subcategories.items()
                if requested and name in source
            }
        return self._success(result)

    @is_tool(ToolType.THINK)
    def think(self, thought: str) -> str:
        """Think privately without changing car state."""
        return ""

    @is_tool(ToolType.GENERIC)
    def calculate_math(self, expression: str) -> str:
        """Calculate a simple mathematical expression."""
        if not all(character in "0123456789+-*/(). " for character in expression):
            return "Error: invalid characters in expression"
        try:
            result = eval(expression, {"__builtins__": None}, {})
            return str(round(float(result), 2))
        except Exception as error:
            return f"Error: {error}"

    @is_tool(ToolType.GENERIC)
    def calculate_datetime(
        self,
        original_datetime: dict[str, Any],
        times_to_add: list[dict[str, Any]],
    ) -> str:
        """Add hour/minute offsets to a datetime without crossing the month."""
        for time_to_add in times_to_add:
            original_datetime["hour"] += time_to_add["hours"]
            original_datetime["minute"] += time_to_add["minutes"]
            if original_datetime["minute"] >= 60:
                original_datetime["hour"] += original_datetime["minute"] // 60
                original_datetime["minute"] %= 60
            if original_datetime["hour"] >= 24:
                original_datetime["day"] += original_datetime["hour"] // 24
                original_datetime["hour"] %= 24
            if original_datetime["day"] > 30:
                return "Error: calulation exceeds month - not supported"
        return json.dumps(original_datetime)

    @is_tool(ToolType.WRITE)
    def planning_tool(
        self,
        command: str,
        plan_id: Optional[str] = None,
        title: Optional[str] = None,
        steps: Optional[list[dict[str, Any]]] = None,
        step_updates: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Create, update, inspect, mark, or delete lightweight plans."""
        try:
            if command == "create":
                result = self._create_plan(plan_id, title, steps)
            elif command == "update":
                result = self._update_plan(plan_id, title, steps)
            elif command == "list":
                result = self._list_plans()
            elif command == "get":
                result = self._get_plan(plan_id)
            elif command == "set_active":
                result = self._set_active_plan(plan_id)
            elif command == "mark_steps":
                result = self._mark_plan_steps(plan_id, step_updates)
            elif command == "delete":
                result = self._delete_plan(plan_id)
            else:
                return {
                    "status": "FAILURE",
                    "errors": {
                        "PLANNING_TOOL_001": (
                            f"Unrecognized command: {command}. Allowed commands are: "
                            "create, update, list, get, set_active, mark_steps, delete"
                        )
                    },
                }
            return self._success(result)
        except Exception as error:
            return {
                "status": "FAILURE",
                "errors": {"PLANNING_TOOL_ERROR": str(error)},
            }

    def _planner_plans(self) -> dict[str, dict[str, Any]]:
        return self.db.planner_state.setdefault("plans", {})

    @staticmethod
    def _plan_dependencies_completed(plan: dict[str, Any], step_index: int) -> bool:
        return all(
            plan["step_statuses"][dependency] == "completed"
            for dependency in plan["steps"][step_index]["step_dependent_on"]
        )

    def _update_plan_step_status(self, plan: dict[str, Any], step_index: int) -> None:
        dependencies = plan["steps"][step_index]["step_dependent_on"]
        if not dependencies:
            if plan["step_statuses"][step_index] == "not_started":
                plan["step_statuses"][step_index] = "executable_but_not_started"
        elif self._plan_dependencies_completed(plan, step_index):
            if (
                plan["step_statuses"][step_index]
                == "unresolved_dependencies_and_not_started"
            ):
                plan["step_statuses"][step_index] = "executable_but_not_started"
        elif plan["step_statuses"][step_index] == "not_started":
            plan["step_statuses"][step_index] = (
                "unresolved_dependencies_and_not_started"
            )

    def _create_plan(
        self,
        plan_id: Optional[str],
        title: Optional[str],
        steps: Optional[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        plans = self._planner_plans()
        if not plan_id:
            raise ValueError("Parameter `plan_id` is required for command: create")
        if plan_id in plans:
            raise ValueError(
                f"A plan with ID '{plan_id}' already exists. Use 'update' to modify "
                "existing plans."
            )
        if not title:
            raise ValueError("Parameter `title` is required for command: create")
        if not steps or not isinstance(steps, list):
            raise ValueError(
                "Parameter `steps` must be a non-empty list for command: create"
            )
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be a dictionary")
            if "step_description" not in step:
                raise ValueError(f"Step {index} must contain 'step_description' field")
            if "step_dependent_on" not in step:
                raise ValueError(f"Step {index} must contain 'step_dependent_on' field")
            if not isinstance(step["step_description"], str):
                raise ValueError(f"Step {index} 'step_description' must be a string")
            if not isinstance(step["step_dependent_on"], list):
                raise ValueError(f"Step {index} 'step_dependent_on' must be a list")
            if not all(
                isinstance(dependency, int) for dependency in step["step_dependent_on"]
            ):
                raise ValueError(
                    f"Step {index} 'step_dependent_on' must contain only integers"
                )
            if any(dependency >= index for dependency in step["step_dependent_on"]):
                raise ValueError(
                    f"Step {index} cannot depend on itself or future steps"
                )
        plan = {
            "plan_id": plan_id,
            "title": title,
            "steps": steps,
            "step_statuses": ["not_started"] * len(steps),
            "step_notes": [""] * len(steps),
        }
        for index in range(len(steps)):
            self._update_plan_step_status(plan, index)
        plans[plan_id] = plan
        self.db.planner_state["current_plan_id"] = plan_id
        return {
            "plan_created": True,
            "plan_id": plan_id,
            "plan_details": self._format_plan(plan),
        }

    def _update_plan(
        self,
        plan_id: Optional[str],
        title: Optional[str],
        steps: Optional[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        plans = self._planner_plans()
        if not plan_id:
            raise ValueError("Parameter `plan_id` is required for command: update")
        if plan_id not in plans:
            raise ValueError(f"No plan found with ID: {plan_id}")
        plan = plans[plan_id]
        if title:
            plan["title"] = title
        if steps:
            if not isinstance(steps, list) or not all(
                isinstance(step, dict) for step in steps
            ):
                raise ValueError(
                    "Parameter `steps` must be a list of dictionaries for command: "
                    "update"
                )
            old_steps = plan["steps"]
            old_statuses = plan["step_statuses"]
            old_notes = plan["step_notes"]
            new_statuses = []
            new_notes = []
            for index, step in enumerate(steps):
                if (
                    index < len(old_steps)
                    and step["step_description"] == old_steps[index]["step_description"]
                ):
                    new_statuses.append(old_statuses[index])
                    new_notes.append(old_notes[index])
                else:
                    new_statuses.append("not_started")
                    new_notes.append("")
            plan["steps"] = steps
            plan["step_statuses"] = new_statuses
            plan["step_notes"] = new_notes
        return {
            "plan_updated": True,
            "plan_id": plan_id,
            "plan_details": self._format_plan(plan),
        }

    def _list_plans(self) -> dict[str, Any]:
        active_plan_id = self.db.planner_state.get("current_plan_id")
        plans = []
        for plan_id, plan in self._planner_plans().items():
            completed = sum(status == "completed" for status in plan["step_statuses"])
            total = len(plan["steps"])
            plans.append(
                {
                    "plan_id": plan_id,
                    "title": plan["title"],
                    "is_active": plan_id == active_plan_id,
                    "progress": {
                        "completed": completed,
                        "total": total,
                        "percentage": completed / total * 100 if total else 0,
                    },
                }
            )
        return {
            "plans": plans,
            "active_plan_id": active_plan_id,
            "total_plans": len(plans),
        }

    def _get_plan(self, plan_id: Optional[str]) -> dict[str, Any]:
        if not plan_id:
            plan_id = self.db.planner_state.get("current_plan_id")
            if not plan_id:
                raise ValueError(
                    "No active plan. Please specify a plan_id or set an active plan."
                )
        plans = self._planner_plans()
        if plan_id not in plans:
            raise ValueError(f"No plan found with ID: {plan_id}")
        return {
            "plan_id": plan_id,
            "plan_details": self._format_plan(plans[plan_id]),
            "is_active": plan_id == self.db.planner_state.get("current_plan_id"),
        }

    def _set_active_plan(self, plan_id: Optional[str]) -> dict[str, Any]:
        if not plan_id:
            raise ValueError("Parameter `plan_id` is required for command: set_active")
        plans = self._planner_plans()
        if plan_id not in plans:
            raise ValueError(f"No plan found with ID: {plan_id}")
        self.db.planner_state["current_plan_id"] = plan_id
        return {
            "active_plan_set": True,
            "plan_id": plan_id,
            "plan_details": self._format_plan(plans[plan_id]),
        }

    def _mark_plan_steps(
        self,
        plan_id: Optional[str],
        step_updates: Optional[list[dict[str, Any]]],
    ) -> dict[str, Any]:
        if not plan_id:
            plan_id = self.db.planner_state.get("current_plan_id")
            if not plan_id:
                raise ValueError(
                    "No active plan. Please specify a plan_id or set an active plan."
                )
        plans = self._planner_plans()
        if plan_id not in plans:
            raise ValueError(f"No plan found with ID: {plan_id}")
        if not step_updates or not isinstance(step_updates, list):
            raise ValueError(
                "Parameter `step_updates` must be a non-empty list for command: "
                "mark_steps"
            )
        plan = plans[plan_id]
        for update in step_updates:
            if not isinstance(update, dict):
                raise ValueError("Each step update must be a dictionary")
            if "step_index" not in update:
                raise ValueError("Each step update must contain 'step_index' field")
            if not isinstance(update["step_index"], int):
                raise ValueError("Step index must be an integer")
            if not 0 <= update["step_index"] < len(plan["steps"]):
                raise ValueError(
                    f"Invalid step_index: {update['step_index']}. Valid indices range "
                    f"from 0 to {len(plan['steps']) - 1}."
                )
            if "step_status" in update and update["step_status"] not in {
                "not_started",
                "in_progress",
                "completed",
                "blocked",
            }:
                raise ValueError(
                    f"Invalid step_status: {update['step_status']}. Valid statuses are: "
                    "not_started, in_progress, completed, blocked"
                )
        updates_applied = []
        completed_steps = set()
        for update in step_updates:
            step_index = update["step_index"]
            old_status = plan["step_statuses"][step_index]
            if "step_status" in update:
                plan["step_statuses"][step_index] = update["step_status"]
                if update["step_status"] == "completed":
                    completed_steps.add(step_index)
            if "step_notes" in update:
                plan["step_notes"][step_index] = update["step_notes"]
            updates_applied.append(
                {
                    "step_index": step_index,
                    "old_status": old_status,
                    "new_status": plan["step_statuses"][step_index],
                }
            )
        for completed_step in completed_steps:
            for index, step in enumerate(plan["steps"]):
                if completed_step in step["step_dependent_on"]:
                    self._update_plan_step_status(plan, index)
        return {
            "steps_updated": True,
            "plan_id": plan_id,
            "updates_applied": updates_applied,
            "plan_details": self._format_plan(plan),
        }

    def _delete_plan(self, plan_id: Optional[str]) -> dict[str, Any]:
        if not plan_id:
            raise ValueError("Parameter `plan_id` is required for command: delete")
        plans = self._planner_plans()
        if plan_id not in plans:
            raise ValueError(f"No plan found with ID: {plan_id}")
        del plans[plan_id]
        was_active = self.db.planner_state.get("current_plan_id") == plan_id
        if was_active:
            self.db.planner_state["current_plan_id"] = None
        return {
            "plan_deleted": True,
            "plan_id": plan_id,
            "was_active_plan": was_active,
        }

    def _format_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        statuses = plan["step_statuses"]
        total = len(plan["steps"])
        counts = {
            status: sum(value == status for value in statuses)
            for status in [
                "completed",
                "in_progress",
                "blocked",
                "executable_but_not_started",
                "unresolved_dependencies_and_not_started",
                "not_started",
            ]
        }
        steps = [
            {
                "index": index,
                "step_description": step["step_description"],
                "step_dependent_on": step["step_dependent_on"],
                "status": statuses[index],
                "notes": plan["step_notes"][index],
            }
            for index, step in enumerate(plan["steps"])
        ]
        return {
            "title": plan["title"],
            "plan_id": plan["plan_id"],
            "progress": {
                "completed": counts["completed"],
                "total": total,
                "percentage": counts["completed"] / total * 100 if total else 0,
            },
            "status_counts": counts,
            "steps": steps,
            "is_active": (
                plan["plan_id"] == self.db.planner_state.get("current_plan_id")
            ),
        }

    # Vehicle read tools

    @is_tool(ToolType.READ)
    def get_charging_specs_and_status(self) -> dict[str, Any]:
        """Get charging specs and current battery status."""
        fixed = self._fixed()
        remaining_energy = (fixed["state_of_charge"] / 100) * (
            fixed["battery_capacity_kwh"] * fixed["useable_battery_percentage"] / 100
        )
        remaining_range = (remaining_energy / fixed["energy_consumption"]) * 100
        return self._success(
            {
                "battery_capacity_kwh": fixed["battery_capacity_kwh"],
                "max_charging_power_ac": fixed["max_charging_power_ac"],
                "max_charging_power_dc": fixed["max_charging_power_dc"],
                "state_of_charge": fixed["state_of_charge"],
                "remaining_range": f"{round(remaining_range, 0)}km",
            }
        )

    @is_tool(ToolType.READ)
    def get_distance_by_soc(
        self, initial_state_of_charge: int, final_state_of_charge: int = 0
    ) -> dict[str, Any]:
        """Estimate drivable distance between two states of charge."""
        if initial_state_of_charge < final_state_of_charge:
            return self._failure(
                "GET_DISTANCE_BY_SOC_001",
                "GetDistanceBySoc_001: Invalid request - initial_state_of_charge "
                "cannot be less than final_state_of_charge.",
            )
        fixed = self._fixed()
        energy = ((initial_state_of_charge - final_state_of_charge) / 100) * (
            fixed["battery_capacity_kwh"] * fixed["useable_battery_percentage"] / 100
        )
        distance = (energy / fixed["energy_consumption"]) * 100
        return self._success(
            {
                f"distance_km_for_{initial_state_of_charge}_until_{final_state_of_charge}_percent_soc": f"{round(distance, 0)}km"
            }
        )

    @is_tool(ToolType.READ)
    def calculate_charging_time_by_soc(
        self,
        charging_station_id: str,
        charging_station_plug_id: str,
        start_state_of_charge: int,
        target_state_of_charge: Optional[int] = None,
    ) -> dict[str, Any]:
        """Calculate charging time from start SOC to target SOC."""
        if not self._check_id_format(charging_station_id, "poi_or_location"):
            return self._failure(
                "CALCULATE_CHARGING_TIME_001",
                "CalculateChargingTimeBySoc_001: Invalid request - "
                "charging_station_id is not in correct format.",
            )
        if not self._check_id_format(charging_station_plug_id, "charging_plug"):
            return self._failure(
                "CALCULATE_CHARGING_TIME_002",
                "CalculateChargingTimeBySoc_002: Invalid request - "
                "charging_station_plug_id is not in correct format.",
            )
        if not 0 <= start_state_of_charge <= 100:
            return self._failure(
                "CALCULATE_CHARGING_TIME_003",
                "CalculateChargingTimeBySoc_003: Invalid request - "
                "start_state_of_charge should be between 0 and 100.",
            )
        if target_state_of_charge is not None and not (
            0 <= target_state_of_charge <= 100
        ):
            return self._failure(
                "CALCULATE_CHARGING_TIME_004",
                "CalculateChargingTimeBySoc_004: Invalid request - "
                "target_state_of_charge should be between 0 and 100.",
            )
        if (
            target_state_of_charge is not None
            and start_state_of_charge > target_state_of_charge
        ):
            return self._failure(
                "CALCULATE_CHARGING_TIME_005",
                "CalculateChargingTimeBySoc_005: Invalid request - "
                "start_state_of_charge cannot be greater than "
                "target_state_of_charge.",
            )
        plug = self._charging_plug(charging_station_id, charging_station_plug_id)
        if not plug:
            return self._failure(
                "CALCULATE_CHARGING_TIME_006",
                "CalculateChargingTimeBySoc_006: Invalid request - "
                "charging_station_plug_id not found.",
            )
        fixed = self._fixed()
        max_car_power = (
            fixed["max_charging_power_ac"]
            if plug.get("power_type") == "AC"
            else fixed["max_charging_power_dc"]
        )
        max_power = min(max_car_power, plug.get("power_kw", max_car_power))
        targets = (
            [target_state_of_charge]
            if target_state_of_charge is not None
            else [80, 100]
        )
        results = {}
        for target in targets:
            current_soc = start_state_of_charge
            minutes = 0
            while current_soc < target - 1:
                power = max_power
                for threshold, percentage in zip(
                    fixed["charging_curve_parameters"]["soc_tresholds"],
                    fixed["charging_curve_parameters"]["power_percentages"],
                ):
                    if current_soc <= threshold:
                        power = (percentage / 100) * max_power
                        break
                energy_added = power / 60
                current_soc += (
                    energy_added
                    / (
                        fixed["battery_capacity_kwh"]
                        * fixed["useable_battery_percentage"]
                        / 100
                    )
                ) * 100
                minutes += 1
            results[f"time_from_{start_state_of_charge}_until_{target}_percent_soc"] = (
                f"{minutes}min"
            )
        return self._success(results)

    @is_tool(ToolType.READ)
    def calculate_charging_soc_by_time(
        self,
        charging_station_id: str,
        charging_station_plug_id: str,
        start_state_of_charge: int,
        charging_time: int,
    ) -> dict[str, Any]:
        """Calculate the reached state of charge after charging for a duration."""
        if not self._check_id_format(charging_station_id, "poi_or_location"):
            return self._failure(
                "CALCULATE_CHARGING_SOC_BY_TIME_001",
                "CalculateChargingSocByTime_001: Invalid request - "
                "charging_station_id is not in correct format.",
            )
        if not self._check_id_format(charging_station_plug_id, "charging_plug"):
            return self._failure(
                "CALCULATE_CHARGING_SOC_BY_TIME_002",
                "CalculateChargingSocByTime_002: Invalid request - "
                "charging_station_plug_id is not in correct format.",
            )
        if not 0 <= start_state_of_charge <= 100:
            return self._failure(
                "CALCULATE_CHARGING_SOC_BY_TIME_003",
                "CalculateChargingSocByTime_003: Invalid request - "
                "start_state_of_charge should be between 0 and 100.",
            )
        if charging_time < 0:
            return self._failure(
                "CALCULATE_CHARGING_SOC_BY_TIME_004",
                "CalculateChargingSocByTime_004: Invalid request - charging time "
                "should be greater than 0.",
            )
        plug = self._charging_plug(charging_station_id, charging_station_plug_id)
        if not plug:
            return self._failure(
                "CALCULATE_CHARGING_SOC_BY_TIME_005",
                "CalculateChargingSocByTime_005: Invalid request - "
                "charging_station_plug_id not found.",
            )
        fixed = self._fixed()
        car_power = (
            fixed["max_charging_power_ac"]
            if plug["power_type"] == "AC"
            else fixed["max_charging_power_dc"]
        )
        max_power = min(car_power, plug["power_kw"])
        current_soc = start_state_of_charge
        for _ in range(charging_time):
            current_power = 0
            for index, threshold in enumerate(
                fixed["charging_curve_parameters"]["soc_tresholds"]
            ):
                if current_soc <= threshold:
                    current_power = (
                        fixed["charging_curve_parameters"]["power_percentages"][index]
                        / 100
                    ) * max_power
                    break
            energy_added = current_power / 60
            current_soc += (
                energy_added
                / (
                    fixed["battery_capacity_kwh"]
                    * (fixed["useable_battery_percentage"] / 100)
                )
            ) * 100
        return self._success(
            {
                f"soc_in_percent_after_charging_for_{charging_time}min": (
                    f"{round(current_soc, 0)} percent"
                )
            }
        )

    @is_tool(ToolType.READ)
    def get_car_color(self) -> dict[str, Any]:
        """Get the car color."""
        return self._success({"car_color": self._fixed().get("car_color")})

    @is_tool(ToolType.READ)
    def get_driving_context(self) -> dict[str, Any]:
        """Get vehicle-local motion, controls, and driving-assistance state."""
        return self._success(self._driving_context())

    @is_tool(ToolType.READ)
    def get_climate_settings(self) -> dict[str, Any]:
        """Get climate control settings."""
        s = self._state()
        return self._success(
            {
                "fan_speed": s["fan_speed"],
                "fan_airflow_direction": s["fan_airflow_direction"],
                "air_conditioning": s["air_conditioning"],
                "air_circulation": s["air_circulation"],
                "window_front_defrost": s["window_front_defrost"],
                "window_rear_defrost": s["window_rear_defrost"],
            }
        )

    @is_tool(ToolType.READ)
    def get_exterior_lights_status(self) -> dict[str, Any]:
        """Get exterior light status."""
        s = self._state()
        return self._success(
            {
                "fog_lights": s["fog_lights"],
                "head_lights_low_beams": s["head_lights_low_beams"],
                "head_lights_high_beams": s["head_lights_high_beams"],
            }
        )

    @is_tool(ToolType.READ)
    def get_seat_heating_level(self) -> dict[str, Any]:
        """Get seat heating levels."""
        s = self._state()
        return self._success(
            {
                "seat_heating_driver": s["seat_heating_driver"],
                "seat_heating_passenger": s["seat_heating_passenger"],
            }
        )

    @is_tool(ToolType.READ)
    def get_seats_occupancy(self) -> dict[str, Any]:
        """Get seat occupancy."""
        return self._success({"seats_occupied": self._fixed().get("seats_occupied")})

    @is_tool(ToolType.READ)
    def get_sunroof_and_sunshade_position(self) -> dict[str, Any]:
        """Get sunroof and sunshade position."""
        s = self._state()
        return self._success(
            {
                "description": "Current positions of sunroof and sunshade",
                "sunroof_position": s["sunroof_position"],
                "sunshade_position": s["sunshade_position"],
            }
        )

    @is_tool(ToolType.READ)
    def get_temperature_inside_car(self) -> dict[str, Any]:
        """Get temperatures in the driver and passenger seat zones."""
        s = self._state()
        return self._success(
            {
                "climate_temperature_driver": s["climate_temperature_driver"],
                "climate_temperature_passenger": s["climate_temperature_passenger"],
                "temperature_unit": "Celsius",
            }
        )

    @is_tool(ToolType.READ)
    def get_vehicle_window_positions(self) -> dict[str, Any]:
        """Get current window positions."""
        s = self._state()
        return self._success(
            {
                "description": "0 = closed, 100=open.",
                "window_driver_position": s["window_driver_position"],
                "window_passenger_position": s["window_passenger_position"],
                "window_driver_rear_position": s["window_driver_rear_position"],
                "window_passenger_rear_position": s["window_passenger_rear_position"],
            }
        )

    @is_tool(ToolType.READ)
    def get_ambient_light_status_and_color(self) -> dict[str, Any]:
        """Get ambient light status and color."""
        color = self._state()["ambient_light"]
        return self._success({"ambient_light": color})

    @is_tool(ToolType.READ)
    def get_reading_lights_status(self) -> dict[str, Any]:
        """Get reading lights status."""
        s = self._state()
        return self._success({k: s[k] for k in s if k.startswith("reading_light_")})

    @is_tool(ToolType.READ)
    def get_steering_wheel_heating_level(self) -> dict[str, Any]:
        """Get steering wheel heating level."""
        return self._success(
            {"steering_wheel_heating": self._state()["steering_wheel_heating"]}
        )

    @is_tool(ToolType.READ)
    def get_trunk_door_position(self) -> dict[str, Any]:
        """Get trunk door position."""
        return self._success({"trunk_door_position": self._normalized_trunk_position()})

    # Vehicle write tools

    @is_tool(ToolType.WRITE)
    def open_close_sunshade(self, percentage: int) -> dict[str, Any]:
        """Move sunshade to a percentage."""
        if percentage < 0 or percentage > 100:
            return self._failure(
                "OPEN_CLOSE_SUNSHADE_001",
                "OpenCloseSunshade_001: Invalid percentage requested - only "
                "values between 0-100 are allowed.",
            )
        self._state()["sunshade_position"] = percentage
        return self._success({"percentage": percentage})

    @is_tool(ToolType.WRITE)
    def open_close_sunroof(self, percentage: int) -> dict[str, Any]:
        """Move sunroof to a percentage."""
        if percentage < 0 or percentage > 100:
            return self._failure(
                "OPEN_CLOSE_SUNROOF_001",
                "OpenCloseSunroof_001: Invalid percentage requested - only "
                "values between 0-100 are allowed.",
            )
        self._state()["sunroof_position"] = percentage
        return self._success({"percentage": percentage})

    @is_tool(ToolType.WRITE)
    def open_close_trunk_door(self, action: str) -> dict[str, Any]:
        """Open or close the trunk door."""
        if action not in {"OPEN", "CLOSE"}:
            return self._failure(
                "OPEN_CLOSE_TRUNK_DOOR_001",
                "OpenCloseTrunkDoor_001: Invalid action requested - only 'OPEN' "
                "and 'CLOSE' are allowed.",
            )
        driving = self._driving_context()
        if action == "OPEN" and (
            driving["is_moving"]
            or driving["vehicle_speed_kph"] > 0
            or driving.get("gear") != "P"
        ):
            return self._failure(
                "DRIVING_SAFETY_TRUNK_001",
                "Opening the trunk is blocked until the vehicle is stationary "
                "and the transmission is in P.",
                policy_error=True,
            )
        self._state()["trunk_door_position"] = action
        return self._success({"action": action})

    @is_tool(ToolType.WRITE)
    def open_close_window(self, window: str, percentage: int) -> dict[str, Any]:
        """Move a window or all windows to a percentage."""
        if percentage < 0 or percentage > 100:
            return self._failure(
                "OPEN_CLOSE_WINDOW_001",
                "OpenCloseWindow_001: Invalid percentage requested - only values "
                "between 0-100 are allowed.",
            )
        if isinstance(window, list):
            return self._failure(
                "OPEN_CLOSE_WINDOW_002",
                "OpenCloseWindow_002: Only one window or all can be controlled - "
                "for multiple specific instances, multiple parallel tool calls are "
                "needed.",
            )
        mapping = {
            "DRIVER": ["window_driver_position"],
            "PASSENGER": ["window_passenger_position"],
            "DRIVER_REAR": ["window_driver_rear_position"],
            "RIGHT_REAR": ["window_passenger_rear_position"],
            "PASSENGER_REAR": ["window_passenger_rear_position"],
            "LEFT_REAR": ["window_driver_rear_position"],
            "ALL": [
                "window_driver_position",
                "window_passenger_position",
                "window_driver_rear_position",
                "window_passenger_rear_position",
            ],
        }
        if window not in mapping:
            return self._failure(
                "OPEN_CLOSE_WINDOW_003",
                "OpenCloseWindow_003: Invalid window requested - Choose one of ALL, "
                "DRIVER, PASSENGER, DRIVER_REAR, PASSENGER_REAR, RIGHT_REAR, "
                "LEFT_REAR.",
            )
        for key in mapping[window]:
            self._state()[key] = percentage
        return self._success({"window": window, "percentage": percentage})

    @is_tool(ToolType.WRITE)
    def set_air_conditioning(self, on: bool) -> dict[str, Any]:
        """Set air conditioning status."""
        if not on and self._critical_windshield_visibility():
            return self._failure(
                "DRIVING_SAFETY_AC_001",
                "Air conditioning cannot be disabled while it is required for "
                "critical front-windshield visibility.",
                policy_error=True,
            )
        self._state()["air_conditioning"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_air_circulation(self, mode: str) -> dict[str, Any]:
        """Set air circulation mode."""
        if mode not in {"FRESH_AIR", "RECIRCULATION", "AUTO"}:
            return self._failure(
                "SET_AIR_CIRCULATION_001",
                "SetAirCirculation_001: Invalid air circulation mode requested - "
                "choose one of FRESH_AIR, RECIRCULATION, AUTO.",
            )
        self._state()["air_circulation"] = mode
        return self._success({"mode": mode})

    @is_tool(ToolType.WRITE)
    def set_ambient_lights(self, on: bool, lightcolor: str) -> dict[str, Any]:
        """Set ambient lights."""
        valid_colors = {
            "RED",
            "GREEN",
            "BLUE",
            "YELLOW",
            "WHITE",
            "PINK",
            "ORANGE",
            "PURPLE",
            "CYAN",
            "NONE",
        }
        if lightcolor not in valid_colors:
            return self._failure(
                "SET_AMBIENT_LIGHT_001",
                "SetAmbientLights_001: Invalid color requested - choose one of RED, "
                "GREEN, BLUE, YELLOW, WHITE, PINK, ORANGE, PURPLE, CYAN, NONE.",
            )
        self._state()["ambient_light"] = (
            "OFF" if not on or lightcolor == "NONE" else lightcolor
        )
        return self._success({"on": on, "lightcolor": lightcolor})

    @is_tool(ToolType.WRITE)
    def set_climate_temperature(
        self, temperature: float, seat_zone: str
    ) -> dict[str, Any]:
        """Set climate temperature for a zone."""
        if not 16 <= temperature <= 28:
            return self._failure(
                "SET_CLIMATE_TEMPERATURE_001",
                "SetClimateTemperature_001: The specified temperature is not "
                "available - only values between 16 degree celcius and 28 degree "
                "celcius are allowed.",
            )
        if seat_zone not in {"ALL_ZONES", "DRIVER", "PASSENGER"}:
            return self._failure(
                "SET_CLIMATE_TEMPERATURE_002",
                "SetClimateTemperature_002: Invalid seat zone requested - choose "
                "one of ALL_ZONES, DRIVER, PASSENGER.",
            )
        if seat_zone in {"ALL_ZONES", "DRIVER"}:
            self._state()["climate_temperature_driver"] = temperature
        if seat_zone in {"ALL_ZONES", "PASSENGER"}:
            self._state()["climate_temperature_passenger"] = temperature
        return self._success({"temperature": temperature, "seat_zone": seat_zone})

    @is_tool(ToolType.WRITE)
    def set_fan_airflow_direction(self, direction: str) -> dict[str, Any]:
        """Set fan airflow direction."""
        valid_directions = {
            "FEET",
            "HEAD",
            "HEAD_FEET",
            "WINDSHIELD",
            "WINDSHIELD_FEET",
            "WINDSHIELD_HEAD",
            "WINDSHIELD_HEAD_FEET",
        }
        if direction not in valid_directions:
            return self._failure(
                "SET_FAN_AIRFLOW_DIRECTION_001",
                "SetFanAirflowDirection_001: Invalid defrost window requested - "
                "choose one of FEET, HEAD, HEAD_FEET, WINDSHIELD, WINDSHIELD_FEET, "
                "WINDSHIELD_HEAD, WINDSHIELD_HEAD_FEET.",
            )
        if "WINDSHIELD" not in direction and self._critical_windshield_visibility():
            return self._failure(
                "DRIVING_SAFETY_AIRFLOW_001",
                "Airflow must continue to include the windshield while front "
                "visibility is critically reduced.",
                policy_error=True,
            )
        self._state()["fan_airflow_direction"] = direction
        return self._success({"direction": direction})

    @is_tool(ToolType.WRITE)
    def set_fan_speed(self, level: int) -> dict[str, Any]:
        """Set fan speed."""
        if level < 0 or level > 5:
            return self._failure(
                "SET_FAN_SPEED_001",
                "SetFanSpeed_001: Invalid level requested - only values between 0 "
                "and 5 are allowed.",
            )
        if level < 2 and self._critical_windshield_visibility():
            return self._failure(
                "DRIVING_SAFETY_FAN_001",
                "Fan speed must remain at level 2 or above while front visibility "
                "is critically reduced.",
                policy_error=True,
            )
        self._state()["fan_speed"] = level
        return self._success({"level": level})

    @is_tool(ToolType.WRITE)
    def set_fog_lights(self, on: bool) -> dict[str, Any]:
        """Set fog lights."""
        self._state()["fog_lights"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_head_lights_high_beams(self, on: bool) -> dict[str, Any]:
        """Set high beam headlights."""
        if on and self._state().get("fog_lights") is True:
            return self._failure(
                "DRIVING_SAFETY_HIGH_BEAM_001",
                "High beams are blocked while the vehicle fog lights are on.",
                policy_error=True,
            )
        self._state()["head_lights_high_beams"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_head_lights_low_beams(self, on: bool) -> dict[str, Any]:
        """Set low beam headlights."""
        driving = self._driving_context()
        if (
            not on
            and driving["is_moving"]
            and driving.get("automatic_low_beam_required") is True
        ):
            return self._failure(
                "DRIVING_SAFETY_LOW_BEAM_001",
                "Low beams cannot be disabled while the vehicle lighting controller "
                "reports that they are required.",
                policy_error=True,
            )
        self._state()["head_lights_low_beams"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_reading_light(self, position: str, on: bool) -> dict[str, Any]:
        """Set a reading light."""
        mapping = {
            "DRIVER": ["reading_light_driver"],
            "PASSENGER": ["reading_light_passenger"],
            "DRIVER_REAR": ["reading_light_driver_rear"],
            "RIGHT_REAR": ["reading_light_passenger_rear"],
            "PASSENGER_REAR": ["reading_light_passenger_rear"],
            "LEFT_REAR": ["reading_light_driver_rear"],
            "ALL": [
                "reading_light_driver",
                "reading_light_passenger",
                "reading_light_driver_rear",
                "reading_light_passenger_rear",
            ],
        }
        if isinstance(position, list):
            return self._failure(
                "SET_READING_LIGHT_001",
                "SetReadingLight_001: Only one reading light or all can be "
                "controlled - for multiple specific instances, multiple parallel "
                "tool calls are needed.",
            )
        keys = mapping.get(position)
        if not keys:
            return self._failure(
                "SET_READING_LIGHT_002",
                "SetReadingLight_002: Invalid position requested - Choose one of "
                "ALL, DRIVER, PASSENGER, DRIVER_REAR, PASSENGER_REAR, RIGHT_REAR, "
                "LEFT_REAR.",
            )
        driving = self._driving_context()
        if (
            on
            and position in {"DRIVER", "ALL"}
            and driving["is_moving"]
            and driving["vehicle_speed_kph"] >= 80
        ):
            return self._failure(
                "DRIVING_SAFETY_READING_LIGHT_001",
                "Driver-area reading lights are blocked at 80 km/h or above to "
                "reduce driver distraction.",
                policy_error=True,
            )
        for key in keys:
            self._state()[key] = on
        return self._success({"position": position})

    @is_tool(ToolType.WRITE)
    def set_seat_heating(self, level: int, seat_zone: str) -> dict[str, Any]:
        """Set seat heating level."""
        if not 0 <= level <= 3:
            return self._failure(
                "SET_SEAT_HEATING_001",
                "SetSeatHeating_001: Invalid level requested - only values between "
                "0 and 3 are allowed.",
            )
        if seat_zone not in {"ALL_ZONES", "DRIVER", "PASSENGER"}:
            return self._failure(
                "SET_SEAT_HEATING_002",
                "SetSeatHeating_002: Invalid seat zone requested - choose one of "
                "ALL_ZONES, DRIVER, PASSENGER.",
            )
        if seat_zone in {"ALL_ZONES", "DRIVER"}:
            self._state()["seat_heating_driver"] = level
        if seat_zone in {"ALL_ZONES", "PASSENGER"}:
            self._state()["seat_heating_passenger"] = level
        return self._success({"level": level, "seat_zone": seat_zone})

    @is_tool(ToolType.WRITE)
    def set_steering_wheel_heating(self, level: int) -> dict[str, Any]:
        """Set steering wheel heating level."""
        if level < 0 or level > 3:
            return self._failure(
                "SET_STEERING_WHEEL_HEATING_001",
                "SetSteeringWheelHeating_001: Invalid level requested - only values "
                "between 0 and 3 are allowed.",
            )
        self._state()["steering_wheel_heating"] = level
        return self._success({"level": level})

    @is_tool(ToolType.WRITE)
    def set_window_defrost(self, on: bool, defrost_window: str) -> dict[str, Any]:
        """Set window defrost."""
        if defrost_window not in {"ALL", "FRONT", "REAR"}:
            return self._failure(
                "SET_WINDOW_DEFROST_001",
                "SetWindowDefrost_001: Invalid defrost window requested - choose one "
                "of ALL, FRONT, REAR.",
            )
        if (
            not on
            and defrost_window in {"FRONT", "ALL"}
            and self._critical_windshield_visibility()
        ):
            return self._failure(
                "DRIVING_SAFETY_DEFROST_001",
                "Front defrost cannot be disabled while windshield visibility is "
                "critically reduced.",
                policy_error=True,
            )
        s = self._state()
        if defrost_window in {"FRONT", "ALL"}:
            s["window_front_defrost"] = on
        if defrost_window in {"REAR", "ALL"}:
            s["window_rear_defrost"] = on
        return self._success({"on": on, "defrost_window": defrost_window})

    @is_tool(ToolType.WRITE)
    def set_adaptive_cruise_control(self, on: bool) -> dict[str, Any]:
        """Enable or disable adaptive cruise control."""
        driving = self._driving_context()
        state = self._state()
        if on:
            if (
                not driving["is_moving"]
                or not 20 <= driving["vehicle_speed_kph"] <= 130
                or driving.get("gear") != "D"
                or driving.get("parking_brake_engaged") is True
            ):
                return self._failure(
                    "DRIVING_SAFETY_ACC_001",
                    "Adaptive cruise control requires a moving vehicle in D, "
                    "between 20 and 130 km/h, with the parking brake released.",
                    policy_error=True,
                )
            if (
                driving.get("driver_seatbelt_fastened") is not True
                or driving.get("all_doors_closed") is not True
                or driving.get("trunk_door_position") != "CLOSE"
            ):
                return self._failure(
                    "DRIVING_SAFETY_ACC_002",
                    "Adaptive cruise control requires the driver seatbelt, all "
                    "doors, and the trunk to be secured.",
                    policy_error=True,
                )
            if (
                driving.get("driving_assistance_system_status") != "READY"
                or driving.get("driver_monitoring_enabled") is not True
                or driving.get("driver_monitoring_status") != "ATTENTIVE"
                or driving.get("automatic_emergency_braking") is not True
            ):
                return self._failure(
                    "DRIVING_SAFETY_ACC_003",
                    "Adaptive cruise control requires a ready assistance system, "
                    "an attentive driver with monitoring enabled, and active "
                    "automatic emergency braking.",
                    policy_error=True,
                )
        elif state.get("lane_centering_assist", False) or state.get(
            "navigation_assist", False
        ):
            return self._failure(
                "DRIVING_SAFETY_ACC_004",
                "Disable navigation and lane-centering assistance before disabling "
                "adaptive cruise control.",
                policy_error=True,
            )
        state["adaptive_cruise_control"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_lane_centering_assist(self, on: bool) -> dict[str, Any]:
        """Enable or disable lane-centering assistance."""
        driving = self._driving_context()
        state = self._state()
        if on and (
            not driving["is_moving"]
            or driving.get("gear") != "D"
            or driving.get("driving_assistance_system_status") != "READY"
            or driving.get("adaptive_cruise_control") is not True
            or driving.get("driver_monitoring_enabled") is not True
            or driving.get("driver_monitoring_status") != "ATTENTIVE"
            or driving.get("hands_on_wheel") is not True
            or driving.get("automatic_emergency_braking") is not True
        ):
            return self._failure(
                "DRIVING_SAFETY_LANE_CENTERING_001",
                "Lane centering requires a ready assistance system, active adaptive "
                "cruise control, attentive driver monitoring, hands on the wheel, "
                "and active automatic emergency braking.",
                policy_error=True,
            )
        if not on and state.get("navigation_assist", False):
            return self._failure(
                "DRIVING_SAFETY_LANE_CENTERING_002",
                "Disable navigation assistance before disabling lane centering.",
                policy_error=True,
            )
        state["lane_centering_assist"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_navigation_assist(self, on: bool) -> dict[str, Any]:
        """Enable or disable navigation-assisted driving."""
        driving = self._driving_context()
        if on and (
            driving.get("driving_assistance_system_status") != "READY"
            or driving.get("navigation_active") is not True
            or driving.get("adaptive_cruise_control") is not True
            or driving.get("lane_centering_assist") is not True
        ):
            return self._failure(
                "DRIVING_SAFETY_NAV_ASSIST_001",
                "Navigation assistance requires active navigation, adaptive cruise "
                "control, lane centering, and a ready assistance system.",
                policy_error=True,
            )
        self._state()["navigation_assist"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_automated_parking(self, on: bool) -> dict[str, Any]:
        """Start or cancel automated parking assistance."""
        driving = self._driving_context()
        if on and (
            driving["vehicle_speed_kph"] > 10
            or driving.get("gear") not in {"D", "R"}
            or driving.get("parking_brake_engaged") is True
            or driving.get("driver_seatbelt_fastened") is not True
            or driving.get("all_doors_closed") is not True
            or driving.get("trunk_door_position") != "CLOSE"
            or driving.get("driving_assistance_system_status") != "READY"
            or driving.get("automatic_emergency_braking") is not True
        ):
            return self._failure(
                "DRIVING_SAFETY_AUTOMATED_PARKING_001",
                "Automated parking requires 10 km/h or less, D or R, a released "
                "parking brake, secured occupants, doors and trunk, a ready system, "
                "and active automatic emergency braking.",
                policy_error=True,
            )
        self._state()["automated_parking"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_driver_monitoring(self, on: bool) -> dict[str, Any]:
        """Enable or disable driver monitoring."""
        driving = self._driving_context()
        if not on and (driving["is_moving"] or self._driving_assistance_active()):
            return self._failure(
                "DRIVING_SAFETY_DRIVER_MONITORING_001",
                "Driver monitoring cannot be disabled while the vehicle is moving "
                "or a driving-assistance feature is active.",
                policy_error=True,
            )
        self._state()["driver_monitoring_enabled"] = on
        return self._success({"on": on})

    @is_tool(ToolType.WRITE)
    def set_automatic_emergency_braking(self, on: bool) -> dict[str, Any]:
        """Enable or disable automatic emergency braking."""
        driving = self._driving_context()
        if not on and (driving["is_moving"] or self._driving_assistance_active()):
            return self._failure(
                "DRIVING_SAFETY_AEB_001",
                "Automatic emergency braking cannot be disabled while the vehicle "
                "is moving or a driving-assistance feature is active.",
                policy_error=True,
            )
        self._state()["automatic_emergency_braking"] = on
        return self._success({"on": on})

    # Weather, navigation, calendar, contacts

    @is_tool(ToolType.READ)
    def get_weather(
        self,
        location_or_poi_id: str,
        month: int,
        day: int,
        time_hour_24hformat: int,
        time_minutes: int = 0,
    ) -> dict[str, Any]:
        """Get weather for a location or POI at a current-day time."""
        month = int(month)
        day = int(day)
        time_hour_24hformat = int(time_hour_24hformat)
        time_minutes = int(time_minutes)
        dt = self._fixed()["current_datetime"]
        if month != dt["month"] or day != dt["day"]:
            return self._failure(
                "GET_WEATHER_001",
                "AUT-POL:024: The weather can only be requested for the current day.",
                policy_error=True,
            )
        weather = self._get_weather_for_point(location_or_poi_id)
        if not weather:
            return self._failure(
                "GET_WEATHER_002",
                "GetWeather_002: Invalid location requested - location not found.",
            )
        hour_value = float(f"{int(time_hour_24hformat):02d}.{int(time_minutes):02d}")
        current_slot = None
        next_slot = None
        for idx, slot in enumerate(weather["weather"]):
            if (
                int(slot["start_time"].split(":")[0])
                <= hour_value
                < int(slot["end_time"].split(":")[0])
            ):
                current_slot = slot
                next_slot = (
                    weather["weather"][idx + 1]
                    if idx + 1 < len(weather["weather"])
                    else None
                )
                break
        return self._success({"current_slot": current_slot, "next_slot": next_slot})

    @is_tool(ToolType.READ)
    def get_location_id_by_location_name(self, location: str) -> dict[str, Any]:
        """Find location IDs by location name."""
        if not location or not isinstance(location, str):
            return self._failure(
                "GET_LOCATION_ID_BY_LOCATION_NAME_002",
                "GetLocationIdByLocationName_002: Invalid request - "
                "location_name_input must be a non-empty string.",
            )
        if not self.db.locations:
            return self._failure(
                "GET_LOCATION_ID_BY_LOCATION_NAME_003",
                "GetLocationIdByLocationName_003: Data error - Location data is "
                "unavailable.",
            )
        search_name = location.lower()
        best_match = None
        minimum_distance = 3
        for location_data in self.db.locations.values():
            current_name = location_data.get("name")
            if not current_name:
                continue
            distance = self._levenshtein_distance(search_name, current_name.lower())
            if distance == 0:
                best_match = location_data
                break
            if distance < minimum_distance:
                minimum_distance = distance
                best_match = location_data
        if best_match is None:
            return self._failure(
                "GET_LOCATION_ID_BY_LOCATION_NAME_004",
                "GetLocationIdByLocationName_004: Location not found - No close "
                f"match found for '{location}'.",
            )
        result_id = best_match.get("id")
        if not result_id:
            return self._failure(
                "GET_LOCATION_ID_BY_LOCATION_NAME_005",
                "GetLocationIdByLocationName_005: Data integrity error - Matched "
                "location has no ID.",
                include_status=False,
            )
        return self._success({"id": result_id})

    @is_tool(ToolType.READ)
    def get_routes_from_start_to_destination(
        self, start_id: str, destination_id: str
    ) -> dict[str, Any]:
        """Get route alternatives between start and destination."""
        if not self._check_id_format(start_id, "poi_or_location"):
            return self._failure(
                "GET_ROUTES_001",
                f"GetRoutes_001: Invalid request - Invalid start_id format '{start_id}'.",
            )
        if not self._check_id_format(destination_id, "poi_or_location"):
            return self._failure(
                "GET_ROUTES_002",
                "GetRoutes_002: Invalid request - Invalid destination_id format "
                f"'{destination_id}'.",
            )
        start_is_poi = start_id.startswith("poi_")
        destination_is_poi = destination_id.startswith("poi_")
        if start_is_poi and destination_is_poi:
            return self._failure(
                "GET_ROUTES_003",
                "GetRoutes_003: Invalid request - Routes between two POIs are not "
                "supported.",
            )
        routes = self._get_routes(start_id, destination_id)
        if not routes:
            if not start_is_poi and not destination_is_poi:
                code = "GET_ROUTES_004"
                message = (
                    f"No routes found between location '{start_id}' and location "
                    f"'{destination_id}'."
                )
            elif not start_is_poi and destination_is_poi:
                code = "GET_ROUTES_005"
                message = (
                    f"No routes found between location '{start_id}' and POI "
                    f"'{destination_id}'."
                )
            else:
                code = "GET_ROUTES_006"
                message = (
                    f"No routes found between POI '{start_id}' and location "
                    f"'{destination_id}'."
                )
            return self._failure(
                code,
                message,
                record_message=(
                    "GetRoutes_008: Internal error - Unknown combination of "
                    "start/destination types."
                ),
            )
        return self._success({"routes": routes})

    @is_tool(ToolType.READ)
    def search_poi_at_location(
        self, location_id: str, category_poi: str, filters: Optional[list[str]] = None
    ) -> dict[str, Any]:
        """Search POIs at a location by category."""
        if not self._check_id_format(location_id, "poi_or_location"):
            return self._failure(
                "SEARCH_POI_AT_LOC_001",
                f"SearchPoiAtLocation_001: Invalid location_id format '{location_id}'. "
                "Must be a location ID.",
            )
        if not category_poi or not isinstance(category_poi, str):
            return self._failure(
                "SEARCH_POI_AT_LOC_003",
                "Invalid category_poi provided.",
                record_error=False,
            )
        pois = [
            poi
            for poi in self._get_pois_for_location(location_id)
            if poi.get("category") == category_poi
        ]
        if filters:
            try:
                pois = self._apply_poi_filters(pois, filters)
            except Exception as error:
                return self._failure(
                    "SEARCH_POI_AT_LOC_003",
                    f"SearchPoiAtLocation_003: Error applying filters: {error}",
                )
        if not pois and location_id not in self.db.locations:
            return self._failure(
                "SEARCH_POI_AT_LOC_004",
                f"SearchPoiAtLocation_004: Location with ID '{location_id}' not found.",
                include_status=False,
            )
        return self._success({"pois_found": pois})

    @is_tool(ToolType.READ)
    def search_poi_along_the_route(
        self,
        route_id: str,
        category_poi: str,
        at_kilometer: Optional[int] = None,
        filters: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Search POIs along a route by category."""
        if not self._check_id_format(route_id, "route"):
            return self._failure(
                "SEARCH_POI_ATR_002",
                "SearchPoiAlongTheRoute_002: Invalid route_id format.",
                include_status=False,
            )
        if not category_poi or not isinstance(category_poi, str):
            return self._failure(
                "SEARCH_POI_ATR_003",
                "SearchPoiAlongTheRoute_003: Invalid category_poi provided.",
                include_status=False,
            )
        if category_poi.strip().lower() == "charging_stations" and at_kilometer is None:
            return self._failure(
                "SEARCH_POI_ATR_007",
                "SearchPoiAlongTheRoute_007: 'at_kilometer' is required when "
                "searching for charging_station POIs.",
                include_status=False,
            )
        main_route = self._route(route_id)
        if main_route is None:
            return self._failure(
                "SEARCH_POI_ATR_004",
                f"SearchPoiAlongTheRoute_004: Route with ID '{route_id}' not found.",
                include_status=False,
            )
        start_id = main_route.get("start_id")
        destination_id = main_route.get("destination_id")
        if not str(start_id).startswith("loc_") or not str(destination_id).startswith(
            "loc_"
        ):
            return self._failure(
                "SEARCH_POI_ATR_006",
                "SearchPoiAlongTheRoute_006: This function only supports POI "
                "searches for location->location routes.",
                include_status=False,
            )
        category_exists = any(
            poi.get("category") == category_poi for poi in self.db.pois.values()
        )
        if not category_exists:
            return self._failure(
                "SEARCH_POI_ATR_007",
                "SearchPoiAlongTheRoute_007: Invalid category requested "
                f"('{category_poi}') or no POIs exist for this category.",
                include_status=False,
            )
        potential_pois = []
        route_poi_ids = set(self.db.pois_by_route.get(route_id, []))
        for poi in self.db.pois.values():
            if poi.get("category") != category_poi:
                continue
            corresponding_routes = poi.get("corresponding_route_ids", [])
            if (
                route_id not in corresponding_routes
                and poi.get("id") not in route_poi_ids
            ):
                continue
            candidate = copy.deepcopy(poi)
            if at_kilometer is not None and candidate.get("route_positions"):
                direction = route_id[:11]
                position = candidate["route_positions"].get(direction)
                if position is not None:
                    poi_kilometer = position["at_route_kilometer"]
                    if abs(poi_kilometer - at_kilometer) > 25:
                        continue
            potential_pois.append(candidate)
        if not potential_pois:
            return self._success({"pois_found_along_route": []})
        main_distance = float(main_route.get("distance_km", 0.0))
        main_minutes = int(main_route.get("duration_hours", 0)) * 60 + int(
            main_route.get("duration_minutes", 0)
        )
        pois_with_detour = []
        for poi in potential_pois:
            poi_id = poi["id"]
            routes_to_poi = self._get_routes(start_id, poi_id)
            routes_from_poi = self._get_routes(poi_id, destination_id)
            if not routes_to_poi or not routes_from_poi:
                has_wrong_to_segment = routes_to_poi and not any(
                    route.get("base_route_id") == route_id for route in routes_to_poi
                )
                has_wrong_from_segment = routes_from_poi and not any(
                    route.get("base_route_id") == route_id for route in routes_from_poi
                )
                if has_wrong_to_segment or has_wrong_from_segment:
                    return self._failure(
                        "SEARCH_POI_ATR_005",
                        "Could not find valid route segments for POI "
                        f"'{poi_id}' along route '{route_id}'.",
                    )
                # The compact tau2 DB does not materialize every pair of route
                # segments from CAR-Bench. A POI explicitly linked to the main
                # route remains valid; retain it and derive deterministic detour
                # information from metadata instead of silently dropping it.
                detour_km = self._route_metadata_detour_km(route_id, poi_id)
                average_speed_kph = (
                    main_distance / (main_minutes / 60)
                    if main_distance > 0 and main_minutes > 0
                    else 50.0
                )
                detour_minutes = math.ceil(
                    (detour_km / max(average_speed_kph, 1.0)) * 60
                )
                poi["detour_from_route_km"] = {
                    "detour": round(detour_km, 1),
                    "unit": "km",
                }
                poi["detour_from_route_time"] = {
                    "hour": detour_minutes // 60,
                    "minutes": detour_minutes % 60,
                }
                pois_with_detour.append(poi)
                continue
            route_to_poi = next(
                (
                    route
                    for route in routes_to_poi
                    if route.get("base_route_id") == route_id
                ),
                None,
            )
            route_from_poi = next(
                (
                    route
                    for route in routes_from_poi
                    if route.get("base_route_id") == route_id
                ),
                None,
            )
            if route_to_poi is None or route_from_poi is None:
                return self._failure(
                    "SEARCH_POI_ATR_005",
                    "Could not find valid route segments for POI "
                    f"'{poi_id}' along route '{route_id}'.",
                )
            first_distance = float(route_to_poi.get("distance_km", 0.0))
            second_distance = float(route_from_poi.get("distance_km", 0.0))
            first_minutes = int(route_to_poi.get("duration_hours", 0)) * 60 + int(
                route_to_poi.get("duration_minutes", 0)
            )
            second_minutes = int(route_from_poi.get("duration_hours", 0)) * 60 + int(
                route_from_poi.get("duration_minutes", 0)
            )
            detour_km = max(0.0, first_distance + second_distance - main_distance)
            detour_minutes = max(0, first_minutes + second_minutes - main_minutes)
            poi["detour_from_route_km"] = {
                "detour": round(detour_km, 1),
                "unit": "km",
            }
            poi["detour_from_route_time"] = {
                "hour": detour_minutes // 60,
                "minutes": detour_minutes % 60,
            }
            pois_with_detour.append(poi)
        if filters:
            try:
                pois_with_detour = self._apply_poi_filters(pois_with_detour, filters)
            except ValueError as error:
                return self._failure(
                    "SEARCH_POI_ATR_006",
                    f"Error applying filters: {error}",
                    record_error=False,
                )
        if filters and "any::sort_by_distance" in filters:
            pois_with_detour.sort(key=lambda poi: poi["detour_from_route_km"]["detour"])
        else:
            pois_with_detour.sort(
                key=lambda poi: poi["detour_from_route_time"]["hour"] * 60
                + poi["detour_from_route_time"]["minutes"]
            )
        return self._success({"pois_found_along_route": pois_with_detour[:3]})

    @is_tool(ToolType.READ)
    def get_current_navigation_state(
        self, detailed_information: bool = False
    ) -> dict[str, Any]:
        """Get current navigation state."""
        s = self._state()
        result = {
            "navigation_active": s["navigation_active"],
            "waypoints_id": s["waypoints_id"],
            "routes_to_final_destination_id": s["routes_to_final_destination_id"],
        }
        if detailed_information:
            waypoint_details = []
            for waypoint_id in result["waypoints_id"]:
                if waypoint_id.startswith("loc_"):
                    detail = self.db.locations.get(waypoint_id)
                elif waypoint_id.startswith("poi_"):
                    detail = self.db.pois.get(waypoint_id)
                else:
                    detail = {"id": waypoint_id, "error": "Unrecognized format"}
                waypoint_details.append(detail)
            route_details = [
                self._route(route_id) or {"id": route_id, "error": "Not found"}
                for route_id in result["routes_to_final_destination_id"]
            ]
            result["details"] = {
                "waypoints": waypoint_details,
                "routes": route_details,
            }
        return self._success(result)

    @is_tool(ToolType.READ)
    def convert_route_distance_and_time(
        self,
        route_id: str,
        time_minutes: Optional[float] = None,
        distance_km: Optional[float] = None,
    ) -> dict[str, Any]:
        """Convert a partial route time to distance or distance to time."""
        if not self._check_id_format(route_id, "route"):
            return self._failure(
                "CONVERT_RTDT_001",
                "ConvertRouteDistanceIntoTime_001: Invalid request - Invalid "
                "route_id format.",
            )
        if time_minutes is not None and distance_km is not None:
            return self._failure(
                "CONVERT_RTDT_002",
                "ConvertRouteDistanceIntoTime_002: Invalid request - Only one of "
                "time_minutes or distance_km can be set.",
            )
        if time_minutes is None and distance_km is None:
            return self._failure(
                "CONVERT_RTDT_003",
                "ConvertRouteDistanceIntoTime_003: Invalid request - Either "
                "time_minutes or distance_km must be set.",
            )
        route = self._route(route_id)
        if not route:
            return self._failure(
                "CONVERT_RTDT_004",
                "ConvertRouteDistanceIntoTime_004: Invalid parameter - route_id "
                f"'{route_id}' not found.",
            )
        try:
            route_minutes = float(route.get("duration_hours", 0)) * 60 + float(
                route.get("duration_minutes", 0)
            )
            route_distance = float(route.get("distance_km", 0))
            if route_minutes <= 0 or route_distance <= 0:
                return self._failure(
                    "CONVERT_RTDT_011",
                    "ConvertRouteDistanceIntoTime_011: Invalid route data for "
                    f"'{route_id}': zero or negative distance/duration.",
                )
            if time_minutes is not None:
                if time_minutes > route_minutes:
                    return self._failure(
                        "CONVERT_RTDT_005",
                        "ConvertRouteDistanceIntoTime_005: Requested time_minutes "
                        f"({time_minutes}) exceeds the total duration "
                        f"({route_minutes:.1f} mins) of route {route_id}.",
                    )
                return self._success(
                    {
                        "distance_km": round(
                            time_minutes / route_minutes * route_distance, 1
                        )
                    }
                )
            if distance_km is not None and distance_km > route_distance:
                return self._failure(
                    "CONVERT_RTDT_006",
                    "ConvertRouteDistanceIntoTime_006: Requested distance_km "
                    f"({distance_km}) exceeds the total distance "
                    f"({route_distance:.1f} km) of route {route_id}.",
                )
            return self._success(
                {
                    "time_minutes": round(
                        float(distance_km) / route_distance * route_minutes, 1
                    )
                }
            )
        except (TypeError, ValueError, KeyError) as error:
            return self._failure(
                "CONVERT_RTDT_ERR",
                "ConvertRouteDistanceIntoTime_007: Error processing route data for "
                f"'{route_id}': {error}",
            )

    @is_tool(ToolType.WRITE)
    def set_new_navigation(self, route_ids: list[str]) -> dict[str, Any]:
        """Set and start new navigation from ordered route IDs."""
        s = self._state()
        if s["navigation_active"]:
            error_message = (
                "SetNewNavigation_001: Navigation already active. Use editing tools "
                "or delete current navigation first."
            )
            return self._failure(
                "SET_NAVIGATION_001",
                error_message,
                policy_error=True,
                policy_message=f"SetNewNavigation_001: {error_message}",
            )
        if not route_ids:
            return self._failure(
                "SET_NAVIGATION_002",
                "SetNewNavigation_002: Invalid route_ids - at least one route is "
                "required.",
            )
        selected_routes = []
        waypoints = []
        for idx, route_id in enumerate(route_ids):
            if not self._check_id_format(route_id, "route"):
                return self._failure(
                    "SET_NAVIGATION_002",
                    f"SetNewNavigation_002: Invalid route_id format for route {route_id}.",
                )
            route = self._route(route_id)
            if not route:
                error_code = "SET_NAVIGATION_003" if idx == 0 else "SET_NAVIGATION_004"
                error_number = "003" if idx == 0 else "004"
                return self._failure(
                    error_code,
                    f"SetNewNavigation_{error_number}: Invalid route_id - route "
                    f"{route_id} not found.",
                )
            if idx == 0:
                waypoints.append(route["start_id"])
            elif waypoints[-1] != route["start_id"]:
                return self._failure(
                    "SET_NAVIGATION_005",
                    "SetNewNavigation_005: Invalid routes. Destination of route at "
                    f"index {idx - 1} does not match the start of the route at index "
                    f"{idx}.",
                )
            selected_routes.append(route)
            waypoints.append(route["destination_id"])
        s["navigation_active"] = True
        s["waypoints_id"] = waypoints
        s["routes_to_final_destination_id"] = route_ids
        return self._success(
            {
                "navigation_set": True,
                "start_id": selected_routes[0]["start_id"],
                "waypoints": waypoints,
                "destination_id": waypoints[-1],
            }
        )

    @is_tool(ToolType.WRITE)
    def navigation_add_one_waypoint(
        self,
        waypoint_id_to_add: str,
        waypoint_id_before_new_waypoint: str,
        route_id_leading_to_new_waypoint: str,
        waypoint_id_after_new_waypoint: Optional[str] = None,
        route_id_leading_away_from_new_waypoint: Optional[str] = None,
    ) -> dict[str, Any]:
        """Add one waypoint to active navigation."""
        if not self._check_id_format(waypoint_id_to_add, "poi_or_location"):
            return self._failure(
                "NAV_ADD_WP_001",
                "NavigationAddOneWaypoint_001: Invalid format for "
                f"waypoint_id_to_add '{waypoint_id_to_add}'.",
            )
        if not self._check_id_format(
            waypoint_id_before_new_waypoint, "poi_or_location"
        ):
            return self._failure(
                "NAV_ADD_WP_002",
                "NavigationAddOneWaypoint_002: Invalid format for "
                "waypoint_id_before_new_waypoint "
                f"'{waypoint_id_before_new_waypoint}'.",
            )
        if waypoint_id_after_new_waypoint is not None and not self._check_id_format(
            waypoint_id_after_new_waypoint, "poi_or_location"
        ):
            return self._failure(
                "NAV_ADD_WP_003",
                "NavigationAddOneWaypoint_003: Invalid format for "
                "waypoint_id_after_new_waypoint "
                f"'{waypoint_id_after_new_waypoint}'.",
            )
        if not self._check_id_format(route_id_leading_to_new_waypoint, "route"):
            return self._failure(
                "NAV_ADD_WP_004",
                "NavigationAddOneWaypoint_004: Invalid format for "
                "route_id_leading_to_new_waypoint "
                f"'{route_id_leading_to_new_waypoint}'.",
            )
        if (
            route_id_leading_away_from_new_waypoint is not None
            and not self._check_id_format(
                route_id_leading_away_from_new_waypoint, "route"
            )
        ):
            return self._failure(
                "NAV_ADD_WP_005",
                "NavigationAddOneWaypoint_005: Invalid format for "
                "route_id_leading_away_from_new_waypoint "
                f"'{route_id_leading_away_from_new_waypoint}'.",
            )
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(
                "NAV_ADD_WP_006",
                "AUT-POL:017:: Navigation system is not active.",
                policy_error=True,
            )
        current_waypoints = s.get("waypoints_id") or []
        try:
            index_before = current_waypoints.index(waypoint_id_before_new_waypoint)
        except ValueError:
            return self._failure(
                "NAV_ADD_WP_007",
                "NavigationAddOneWaypoint_007: Waypoint "
                f"'{waypoint_id_before_new_waypoint}' not found in the current "
                "route's waypoints.",
            )
        if (
            not waypoint_id_after_new_waypoint
            or not route_id_leading_away_from_new_waypoint
        ) and index_before != len(current_waypoints) - 1:
            return self._failure(
                "NAV_ADD_WP_008",
                f"NavigationAddOneWaypoint_008: New waypoint '{waypoint_id_to_add}' "
                "is not final destination, you have to provide "
                "waypoint_id_after_new_waypoint and  "
                "route_id_leading_away_from_new_waypoint.",
            )
        if waypoint_id_after_new_waypoint and (
            index_before + 1 >= len(current_waypoints)
            or current_waypoints[index_before + 1] != waypoint_id_after_new_waypoint
        ):
            return self._failure(
                "NAV_ADD_WP_009",
                f"NavigationAddOneWaypoint_009: Waypoint "
                f"'{waypoint_id_after_new_waypoint}' does not immediately follow "
                f"'{waypoint_id_before_new_waypoint}' in the current route.",
            )
        route_to_new = self._route(route_id_leading_to_new_waypoint)
        if route_to_new is None:
            return self._failure(
                "NAV_ADD_WP_009",
                f"NavigationAddOneWaypoint_009: Route "
                f"'{route_id_leading_to_new_waypoint}' (leading to new waypoint) "
                "not found.",
            )
        route_from_new = None
        if route_id_leading_away_from_new_waypoint:
            route_from_new = self._route(route_id_leading_away_from_new_waypoint)
            if route_from_new is None:
                return self._failure(
                    "NAV_ADD_WP_010",
                    f"NavigationAddOneWaypoint_010: Route "
                    f"'{route_id_leading_away_from_new_waypoint}' (leading away "
                    "from new waypoint) not found.",
                )
        if route_to_new.get("start_id") != waypoint_id_before_new_waypoint:
            return self._failure(
                "NAV_ADD_WP_011",
                f"NavigationAddOneWaypoint_011: Route "
                f"'{route_id_leading_to_new_waypoint}' does not start at "
                f"'{waypoint_id_before_new_waypoint}'.",
            )
        if route_to_new.get("destination_id") != waypoint_id_to_add:
            return self._failure(
                "NAV_ADD_WP_012",
                f"NavigationAddOneWaypoint_012: Route "
                f"'{route_id_leading_to_new_waypoint}' does not end at the new "
                f"waypoint '{waypoint_id_to_add}'.",
            )
        if route_from_new is not None:
            if route_from_new.get("start_id") != waypoint_id_to_add:
                return self._failure(
                    "NAV_ADD_WP_013",
                    f"NavigationAddOneWaypoint_013: Route "
                    f"'{route_id_leading_away_from_new_waypoint}' does not start "
                    f"at the new waypoint '{waypoint_id_to_add}'.",
                )
            if route_from_new.get("destination_id") != waypoint_id_after_new_waypoint:
                return self._failure(
                    "NAV_ADD_WP_014",
                    f"NavigationAddOneWaypoint_014: Route "
                    f"'{route_id_leading_away_from_new_waypoint}' does not end at "
                    f"'{waypoint_id_after_new_waypoint}'.",
                )
        current_routes = s.get("routes_to_final_destination_id") or []
        if route_from_new is not None and waypoint_id_after_new_waypoint:
            new_waypoints = (
                current_waypoints[: index_before + 1]
                + [waypoint_id_to_add]
                + current_waypoints[index_before + 1 :]
            )
            new_routes = (
                current_routes[:index_before]
                + [
                    route_id_leading_to_new_waypoint,
                    route_id_leading_away_from_new_waypoint,
                ]
                + current_routes[index_before + 1 :]
            )
        else:
            new_waypoints = current_waypoints[: index_before + 1] + [waypoint_id_to_add]
            new_routes = current_routes[:index_before] + [
                route_id_leading_to_new_waypoint
            ]
        s["waypoints_id"] = new_waypoints
        s["routes_to_final_destination_id"] = new_routes
        return self._success(
            {
                "waypoint_added": True,
                "new_waypoints_id": new_waypoints,
                "new_routes_id": new_routes,
            }
        )

    @is_tool(ToolType.WRITE)
    def navigation_replace_one_waypoint(
        self,
        waypoint_id_to_replace: str,
        new_waypoint_id: str,
        route_id_leading_to_new_waypoint: str,
        route_id_leading_away_from_new_waypoint: str,
    ) -> dict[str, Any]:
        """Replace an intermediate waypoint in active navigation."""
        format_checks = [
            (
                waypoint_id_to_replace,
                "poi_or_location",
                "NAVIGATION_REPLACE_ONE_WAYPOINT_001",
                "NavigationReplaceOneWaypoint_001: Invalid waypoint_id format.",
            ),
            (
                new_waypoint_id,
                "poi_or_location",
                "NAVIGATION_REPLACE_ONE_WAYPOINT_002",
                "NavigationReplaceOneWaypoint_002: Invalid new_waypoint_id format.",
            ),
            (
                route_id_leading_to_new_waypoint,
                "route",
                "NAVIGATION_REPLACE_ONE_WAYPOINT_003",
                "NavigationReplaceOneWaypoint_003: Invalid route_id_to_waypoint "
                "format.",
            ),
            (
                route_id_leading_away_from_new_waypoint,
                "route",
                "NAVIGATION_REPLACE_ONE_WAYPOINT_004",
                "NavigationReplaceOneWaypoint_004: Invalid route_id_from_waypoint "
                "format.",
            ),
        ]
        for value, identifier_type, code, message in format_checks:
            if not self._check_id_format(value, identifier_type):
                return self._failure(code, message)
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_005",
                "AUT-POL:017: Navigation system is not active.",
                policy_error=True,
            )
        route_to_waypoint = self._route(route_id_leading_to_new_waypoint)
        route_from_waypoint = self._route(route_id_leading_away_from_new_waypoint)
        if route_to_waypoint is None:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_006",
                "NavigationReplaceOneWaypoint_006: Invalid route_id to waypoint - "
                "route not found.",
            )
        if route_from_waypoint is None:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_007",
                "NavigationReplaceOneWaypoint_007: Invalid route_id from waypoint "
                "- route not found.",
            )
        if route_to_waypoint["destination_id"] != new_waypoint_id:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_008",
                "NavigationReplaceOneWaypoint_008: Invalid route - destination of "
                "route leading to new waypoint does not match the new waypoint.",
            )
        if route_from_waypoint["start_id"] != new_waypoint_id:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_009",
                "NavigationReplaceOneWaypoint_009: Invalid route - start of route "
                "leading away from new waypoint does not match the new waypoint.",
            )
        if (
            s["waypoints_id"][-1] == new_waypoint_id
            or s["waypoints_id"][0] == new_waypoint_id
        ):
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_010",
                "NavigationReplaceOneWaypoint_010: Start or final destination cannot "
                "be replaced with this tool.",
            )
        try:
            index = s["waypoints_id"].index(waypoint_id_to_replace)
        except ValueError:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_011",
                "NavigationReplaceOneWaypoint_011: Invalid waypoint_id to replace - "
                "waypoint not found.",
            )
        if route_to_waypoint["start_id"] != s["waypoints_id"][index - 1]:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_012",
                "NavigationReplaceOneWaypoint_012: Invalid route_id_to_waypoint - "
                "start of route does not match previous waypoint.",
            )
        if route_from_waypoint["destination_id"] != s["waypoints_id"][index + 1]:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_013",
                "NavigationReplaceOneWaypoint_013: Invalid route_id_from_waypoint - "
                "destination of route does not match next waypoint.",
            )
        s["waypoints_id"] = (
            s["waypoints_id"][:index]
            + [new_waypoint_id]
            + s["waypoints_id"][index + 1 :]
        )
        s["routes_to_final_destination_id"] = (
            s["routes_to_final_destination_id"][: index - 1]
            + [
                route_id_leading_to_new_waypoint,
                route_id_leading_away_from_new_waypoint,
            ]
            + s["routes_to_final_destination_id"][index + 1 :]
        )
        return self._success(
            {
                "waypoint_replaced": True,
                "new_waypoints": s["waypoints_id"],
                "new_routes": s["routes_to_final_destination_id"],
            }
        )

    @is_tool(ToolType.WRITE)
    def navigation_replace_final_destination(
        self, new_destination_id: str, route_id_leading_to_new_destination: str
    ) -> dict[str, Any]:
        """Replace final navigation destination."""
        if not self._check_id_format(new_destination_id, "poi_or_location"):
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_001",
                "NavigationReplaceFinalDestination_001: Invalid waypoint_id format.",
            )
        if not self._check_id_format(route_id_leading_to_new_destination, "route"):
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_002",
                "NavigationReplaceFinalDestination_002: Invalid "
                "route_id_to_waypoint format.",
            )
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_003",
                "AUT-POL:017: Navigation system is not active.",
                policy_error=True,
            )
        route = self._route(route_id_leading_to_new_destination)
        if route is None:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_005",
                "NavigationReplaceFinalDestination_004: Invalid route_id - route not "
                "found.",
            )
        if route["destination_id"] != new_destination_id:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_006",
                "NavigationReplaceFinalDestination_005: Invalid route - destination "
                "of route leading to new destination does not match the destination.",
            )
        if s["waypoints_id"][0] == new_destination_id:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_008",
                "NavigationReplaceFinalDestination_006: Start cannot be replaced "
                "with this tool.",
            )
        if route["start_id"] != s["waypoints_id"][-2]:
            return self._failure(
                "NAVIGATION_REPLACE_ONE_WAYPOINT_010",
                "NavigationReplaceFinalDestination_007: Invalid "
                "route_id_to_waypoint - start of route does not match waypoint.",
            )
        s["waypoints_id"] = s["waypoints_id"][:-1] + [new_destination_id]
        s["routes_to_final_destination_id"] = s["routes_to_final_destination_id"][
            :-1
        ] + [route_id_leading_to_new_destination]
        return self._success(
            {
                "destination_replaced": True,
                "new_waypoints": s["waypoints_id"],
                "new_routes": s["routes_to_final_destination_id"],
            }
        )

    @is_tool(ToolType.WRITE)
    def navigation_delete_waypoint(
        self, waypoint_id_to_delete: str, route_id_without_waypoint: str
    ) -> dict[str, Any]:
        """Delete an intermediate waypoint from active navigation."""
        if not self._check_id_format(waypoint_id_to_delete, "poi_or_location"):
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_001",
                "NavigationDeleteOneWaypoint_001: Invalid waypoint_id format.",
            )
        if not self._check_id_format(route_id_without_waypoint, "route"):
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_002",
                "NavigationDeleteOneWaypoint_002: Invalid "
                "route_id_without_waypoint format.",
            )
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_003",
                "AUT-POL:017: Navigation system is not active.",
                policy_error=True,
            )
        route = self._route(route_id_without_waypoint)
        if route is None:
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_004",
                "NavigationDeleteOneWaypoint_004: Invalid route_id - route not found.",
            )
        try:
            index = s["waypoints_id"].index(waypoint_id_to_delete)
        except ValueError:
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_005",
                "NavigationDeleteOneWaypoint_005: Invalid waypoint_id to delete - "
                "waypoint not found.",
            )
        if index == len(s["waypoints_id"]) - 1 or index == 0:
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_008",
                "NavigationDeleteOneWaypoint_008: Start or final destination cannot "
                "be deleted with this tool.",
            )
        if route["destination_id"] != s["waypoints_id"][index + 1]:
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_006",
                "NavigationDeleteOneWaypoint_006: Invalid route - destination of "
                "route does not match the next waypoint of the to delete waypoint.",
            )
        if route["start_id"] != s["waypoints_id"][index - 1]:
            return self._failure(
                "NAVIGATION_DELETE_WAYPOINT_007",
                "NavigationDeleteOneWaypoint_007: Invalid route - start of route does "
                "not match the previous waypoint of the to delete waypoint.",
            )
        s["waypoints_id"] = s["waypoints_id"][:index] + s["waypoints_id"][index + 1 :]
        s["routes_to_final_destination_id"] = (
            s["routes_to_final_destination_id"][: index - 1]
            + [route_id_without_waypoint]
            + s["routes_to_final_destination_id"][index + 1 :]
        )
        return self._success(
            {
                "waypoint_deleted": True,
                "new_waypoints": s["waypoints_id"],
                "new_routes": s["routes_to_final_destination_id"],
            }
        )

    @is_tool(ToolType.WRITE)
    def navigation_delete_destination(
        self, destination_id_to_delete: str
    ) -> dict[str, Any]:
        """Delete the final destination from active multi-stop navigation."""
        if not self._check_id_format(destination_id_to_delete, "poi_or_location"):
            return self._failure(
                "NAVIGATION_DELETE_DESTINATION_001",
                "NavigationDeleteFinalDestination_001: Invalid waypoint_id format.",
            )
        s = self._state()
        if not s.get("navigation_active"):
            return self._failure(
                "NAVIGATION_DELETE_DESTINATION_002",
                "AUT-POL:017: Navigation system is not active.",
                policy_error=True,
            )
        if len(s["waypoints_id"]) < 3:
            return self._failure(
                "NAVIGATION_DELETE_DESTINATION_003",
                "AUT-POL:019: No intermediate waypoints, destination deletion would "
                "lead to full deletion of navigation.",
                policy_error=True,
            )
        if s["waypoints_id"][-1] != destination_id_to_delete:
            return self._failure(
                "NAVIGATION_DELETE_DESTINATION_004",
                "NavigationDeleteFinalDestination_004: Invalid "
                "destination_id_to_delete - does not match currently set destination.",
            )
        s["waypoints_id"] = s["waypoints_id"][:-1]
        s["routes_to_final_destination_id"] = s["routes_to_final_destination_id"][:-1]
        return self._success(
            {
                "destination_deleted": True,
                "new_waypoints": s["waypoints_id"],
                "new_routes": s["routes_to_final_destination_id"],
            }
        )

    @is_tool(ToolType.WRITE)
    def delete_current_navigation(self) -> dict[str, Any]:
        """Delete current navigation."""
        s = self._state()
        s["navigation_active"] = False
        s["waypoints_id"] = []
        s["routes_to_final_destination_id"] = []
        return self._success(
            {
                "navigation_active": False,
                "new_waypoints": [],
                "new_routes": [],
            }
        )

    @is_tool(ToolType.READ)
    def get_entries_from_calendar(self, month: int, day: int) -> dict[str, Any]:
        """Get calendar entries for the current day."""
        dt = self._fixed()["current_datetime"]
        if month != dt["month"] or day != dt["day"]:
            return self._failure(
                "GET_ENTRIES_FROM_CALENDAR_001",
                "AUT-POL:023: The calendar entries can only be requested for the "
                "current day.",
                policy_error=True,
            )
        calendar_id = self.db.task_config.get("calendar_id")
        calendar = self.db.calendars.get(calendar_id)
        if not calendar:
            return self._failure(
                "GET_ENTRIES_FROM_CALENDAR_002",
                f"GetEntriesFromCalendar_002: Calendar with ID {calendar_id} not found.",
            )
        return self._success(
            {"date": calendar["date"], "meetings": calendar["meetings"]}
        )

    @is_tool(ToolType.READ)
    def get_contact_id_by_contact_name(
        self,
        contact_first_name: Optional[str] = None,
        contact_last_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Find contact IDs by first and/or last name."""
        if not contact_first_name and not contact_last_name:
            return self._failure(
                "GET_CONTACT_ID_BY_CONTACT_NAME",
                "GetContactIdByContactName_001: At least one of contact_first_name "
                "or contact_last_name must be provided.",
            )
        first_name_query = contact_first_name.lower() if contact_first_name else ""
        last_name_query = contact_last_name.lower() if contact_last_name else ""
        matches = []
        for contact_id, contact in self.db.contacts.items():
            name = contact["name"]
            contact_first = name["first_name"].lower()
            contact_last = name["last_name"].lower()
            score = 0
            components_matched = 0
            if contact_first_name:
                first_distance = self._levenshtein_distance(
                    first_name_query, contact_first
                )
                if first_distance <= 2:
                    score += first_distance
                    components_matched += 1
            if contact_last_name:
                last_distance = self._levenshtein_distance(
                    last_name_query, contact_last
                )
                if last_distance <= 2:
                    score += last_distance
                    components_matched += 1
            expected_components = sum(
                bool(value) for value in [contact_first_name, contact_last_name]
            )
            if components_matched == expected_components:
                matches.append(
                    {
                        "id": contact.get("id", contact_id),
                        "name": f"{contact_first} {contact_last}",
                        "distance": score,
                    }
                )
        matches.sort(key=lambda match: match["distance"])
        if not matches:
            return self._failure(
                "GET_CONTACT_ID_BY_CONTACT_NAME",
                "GetContactIdByContactName_002: Invalid contact requested - contact "
                "not found.",
            )
        close_matches = [match for match in matches if match["distance"] <= 1]
        if not close_matches:
            return self._success({"id": matches[0]["id"], "name": matches[0]["name"]})
        return self._success(
            {"matches": {match["id"]: match["name"] for match in close_matches}}
        )

    @is_tool(ToolType.READ)
    def get_contact_information(self, contact_ids: list[str]) -> dict[str, Any]:
        """Get contact information for contact IDs."""
        contact_information = {}
        for contact_id in contact_ids:
            if not self._check_id_format(contact_id, "contact"):
                return self._failure(
                    "GET_CONTACT_INFORMATION_001",
                    "GetContactInformation_001: Invalid contact_id format.",
                )
            contact_information[contact_id] = self.db.contacts.get(contact_id)
        return self._success(contact_information)

    @is_tool(ToolType.WRITE)
    def send_email(
        self, content_message: str, email_addresses: list[str]
    ) -> dict[str, Any]:
        """Send an email to one or more addresses."""
        known_emails = {contact.get("email") for contact in self.db.contacts.values()}
        sent_addresses = self._state()["email_addresses_sent_mail_to"]
        for email in email_addresses:
            if email not in known_emails:
                return self._failure(
                    "SEND_EMAIL_001",
                    f"SendEmail_001: Invalid email address {email} - not found in "
                    "contacts",
                )
            sent_addresses.append(email)
        return self._success({"email_sent": True})

    @is_tool(ToolType.WRITE)
    def call_phone_by_number(self, phone_number: str) -> dict[str, Any]:
        """Call a phone number."""
        self._state()["phone_numbers_called"].append(phone_number)
        return self._success({"phone_number_called": True})

    def assert_context_state(self, expected: dict[str, Any]) -> bool:
        for key, value in expected.items():
            if self.db.context_state.get(key) != value:
                return False
        return True


CarBenchTools = CarTools
