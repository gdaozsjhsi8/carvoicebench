from pathlib import Path
from typing import Optional

from tau2.data_model.tasks import Task
from tau2.domains.car.data_model import CarDB
from tau2.domains.car_zh.tools import CarZhTools
from tau2.domains.car_zh.utils import (
    CAR_ZH_DB_PATH,
    CAR_ZH_POLICY_PATH,
    CAR_ZH_TASK_SET_PATH,
)
from tau2.environment.environment import Environment
from tau2.utils import load_file


def get_environment(
    db: Optional[CarDB] = None,
    solo_mode: bool = False,
) -> Environment:
    if solo_mode:
        raise ValueError("Car Chinese domain does not support solo mode")
    if db is None:
        db = CarDB.load(CAR_ZH_DB_PATH)
    tools = CarZhTools(db)
    with open(CAR_ZH_POLICY_PATH, "r", encoding="utf-8") as fp:
        policy = fp.read()
    return Environment(domain_name="car_zh", policy=policy, tools=tools)


def get_tasks(task_split_name: Optional[str] = "base") -> list[Task]:
    raw_tasks = load_file(CAR_ZH_TASK_SET_PATH)
    if task_split_name is None:
        # Explicitly requesting no split means validating the complete set.
        return [Task.model_validate(task) for task in raw_tasks]

    # Filter raw records before Pydantic validation. The runner applies the
    # optional --task-ids filter after this loader returns, so validating the
    # whole JSON file would let an unrelated malformed task block a targeted
    # split or single-task run.
    task_splits = get_tasks_split()
    if task_split_name not in task_splits:
        raise ValueError(
            f"Invalid task split name: {task_split_name}. Valid splits are: {task_splits.keys()}"
        )
    allowed_ids = set(task_splits[task_split_name])
    selected_raw_tasks = [
        task for task in raw_tasks if task.get("id") in allowed_ids
    ]
    return [Task.model_validate(task) for task in selected_raw_tasks]


def get_tasks_split() -> dict[str, list[str]]:
    split_file = (
        Path(CAR_ZH_TASK_SET_PATH).parent
        / f"split_{Path(CAR_ZH_TASK_SET_PATH).stem}.json"
    )
    return load_file(split_file)
