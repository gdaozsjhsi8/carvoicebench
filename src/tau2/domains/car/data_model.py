from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from tau2.domains.car.utils import CAR_DB_PATH
from tau2.environment.db import DB


class CarDB(DB):
    """State container for the car voice assistant domain.

    CAR-Bench source tasks are converted into this tau2-native DB shape so
    tau2's DB-hash evaluator can compare predicted and golden end states
    without importing the original CAR-Bench runtime.
    """

    fixed_context: Dict[str, Any] = Field(default_factory=dict)
    context_state: Dict[str, Any] = Field(default_factory=dict)
    task_config: Dict[str, Any] = Field(default_factory=dict)
    planner_state: Dict[str, Any] = Field(default_factory=dict)
    locations: Dict[str, Any] = Field(default_factory=dict)
    weather: Dict[str, Any] = Field(default_factory=dict)
    contacts: Dict[str, Any] = Field(default_factory=dict)
    calendars: Dict[str, Any] = Field(default_factory=dict)
    pois: Dict[str, Any] = Field(default_factory=dict)
    pois_by_location: Dict[str, List[str]] = Field(default_factory=dict)
    pois_by_route: Dict[str, List[str]] = Field(default_factory=dict)
    routes: Dict[str, Any] = Field(default_factory=dict)
    route_index: Dict[str, Any] = Field(default_factory=dict)
    route_metadata: Dict[str, Any] = Field(default_factory=dict)
    mock_data_manifest: Dict[str, Any] = Field(default_factory=dict)
    localized_labels: Dict[str, Any] = Field(default_factory=dict)
    tool_execution_errors: List[str] = Field(default_factory=list)
    policy_errors: List[str] = Field(default_factory=list)
    end_conversation_failures: List[Dict[str, Any]] = Field(default_factory=list)
    removed_part: Optional[List[str]] = None

    def get_statistics(self) -> dict[str, Any]:
        return {
            "num_context_state_fields": len(self.context_state),
            "num_fixed_context_fields": len(self.fixed_context),
            "num_locations": len(self.locations),
            "num_routes": len(self.routes),
            "num_pois": len(self.pois),
            "num_contacts": len(self.contacts),
            "num_calendars": len(self.calendars),
        }


def get_db() -> CarDB:
    return CarDB.load(CAR_DB_PATH)
