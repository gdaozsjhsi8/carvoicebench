"""Read-only car/car_zh tool-result contracts shared by runtime and evaluators.

An absent failure marker does not prove success. Preserve the original payload,
including ordinary tool errors; this module never repairs arguments or retries.
"""

import json
from enum import Enum
from math import isfinite
from typing import Any


class ToolResultStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    UNKNOWN = "unknown"


def decode_tool_result(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


def classify_tool_result(
    tool_name: str | None, content: Any, *, error: bool = False
) -> ToolResultStatus:
    """Distinguish execution failure, proven success and insufficient evidence.

    Car tools normally return a SUCCESS/result-dict envelope. The exceptions
    are think's empty return, calculate_math's finite numeric text and
    calculate_datetime's JSON object with finite numeric time fields. Only the
    two calculators use the known ``Error:`` string contract; quoted/body text
    in other tools is not an error.
    A standardized envelope is also accepted for explicitly recorded results.
    Unknown/nonterminal/malformed output is not a normal Agent failure.
    """
    if error:
        return ToolResultStatus.FAILURE
    value = decode_tool_result(content)
    if isinstance(value, dict):
        status = str(value.get("status", "")).upper()
        if status == "FAILURE" or ("errors" in value and status != "SUCCESS"):
            return ToolResultStatus.FAILURE
        if status == "SUCCESS":
            return (
                ToolResultStatus.SUCCESS
                if isinstance(value.get("result"), dict)
                else ToolResultStatus.UNKNOWN
            )
        if "status" in value:
            return ToolResultStatus.UNKNOWN

    if tool_name in {"calculate_math", "calculate_datetime"} and isinstance(value, str):
        if value.strip().startswith("Error:"):
            return ToolResultStatus.FAILURE
    if tool_name == "think" and (value is None or value == ""):
        return ToolResultStatus.SUCCESS
    if tool_name == "calculate_math" and not isinstance(value, bool):
        if isinstance(value, (str, int, float)):
            try:
                if isfinite(float(value)):
                    return ToolResultStatus.SUCCESS
            except (ValueError, OverflowError):
                pass
    if tool_name == "calculate_datetime" and isinstance(value, dict):
        # The public datetime fields are numeric, not integer-only. The tool
        # preserves floats such as 12.0, so accepting its completed result must
        # not coerce the payload or add hidden argument/range requirements.
        # Python ints are finite without conversion (even beyond float range).
        fields = (value.get(key) for key in ("day", "hour", "minute"))
        if all(
            type(field) is int or (type(field) is float and isfinite(field))
            for field in fields
        ):
            return ToolResultStatus.SUCCESS
    return ToolResultStatus.UNKNOWN
