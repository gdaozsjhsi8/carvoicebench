import re
from typing import Any, Optional

from tau2.domains.car.tools import (
    RESULT_FIELD_EQUIVALENCE_GROUPS,
    CarTools,
)
from tau2.environment.toolkit import ToolType, is_tool


POI_CATEGORY_VALUES = [
    "airports",
    "bakery",
    "fast_food",
    "parking",
    "public_toilets",
    "restaurants",
    "supermarkets",
    "charging_stations",
]


POI_CATEGORY_DESCRIPTION = (
    "兴趣点类别。必须优先使用英文内部值之一："
    "airports, bakery, fast_food, parking, public_toilets, restaurants, "
    "supermarkets, charging_stations。例如：搜索充电站时传 charging_stations，"
    "不要传中文“充电站”。口语中的“充电桩、快充站”都归一到 charging_stations；"
    "“饭馆、吃饭的地方”归一到 restaurants；“快餐店”归一到 fast_food；"
    "“超市”归一到 supermarkets。"
)


# These mappings are for user-facing result display only.  Tool arguments,
# database values, and evaluator-visible canonical fields remain unchanged.
DISPLAY_VALUE_MAP = {
    "sunny": "晴朗",
    "partly_cloudy": "局部多云",
    "cloudy": "多云",
    "cloudy_and_fog": "有雾",
    "cloudy_and_rain": "有雨",
    "cloudy_and_rain_and_hail": "雨夹冰雹",
    "cloudy_and_rain_and_thunderstorm": "雷雨",
    "airports": "机场",
    "bakery": "面包店",
    "fast_food": "快餐店",
    "parking": "停车场",
    "public_toilets": "公共卫生间",
    "restaurants": "餐厅",
    "supermarkets": "超市",
    "charging_stations": "充电站",
    "urban": "城市道路",
    "country road": "普通公路",
    "highway": "高速公路",
    "includes toll road": "收费道路",
    "fastest": "最快",
    "shortest": "最短",
    "first": "第一条路线",
    "second": "第二条路线",
    "third": "第三条路线",
    "available": "可用",
    "occupied": "已占用",
    "maintenance": "维护中",
    "AC": "交流",
    "DC": "直流",
    "not_started": "未开始",
    "in_progress": "进行中",
    "completed": "已完成",
    "blocked": "已阻塞",
    "executable_but_not_started": "可执行但尚未开始",
    "OPEN": "打开",
    "open": "打开",
    "CLOSE": "关闭",
    "closed": "关闭",
    "NONE": "关闭",
    "AUTO": "自动",
    "FRESH_AIR": "外循环",
    "RECIRCULATION": "内循环",
    "WINDSHIELD": "挡风玻璃",
    "HEAD": "面部",
    "FEET": "脚部",
    "WINDSHIELD_HEAD": "挡风玻璃和面部",
    "WINDSHIELD_FEET": "挡风玻璃和脚部",
    "HEAD_FEET": "面部和脚部",
    "WINDSHIELD_HEAD_FEET": "挡风玻璃、面部和脚部",
    "ALL": "全部",
    "ALL_ZONES": "全部区域",
    "FRONT": "前挡",
    "REAR": "后挡",
    "DRIVER": "驾驶员侧",
    "PASSENGER": "乘客侧",
    "DRIVER_REAR": "左后",
    "PASSENGER_REAR": "右后",
    "RIGHT_REAR": "右后",
    "LEFT_REAR": "左后",
    "PINK": "粉色",
    "PURPLE": "紫色",
    "GREEN": "绿色",
    "RED": "红色",
    "BLUE": "蓝色",
    "YELLOW": "黄色",
    "CYAN": "青色",
    "WHITE": "白色",
    "ORANGE": "橙色",
}

DISPLAY_KEY_MAP = {
    "condition": "condition_display",
    "category": "category_display",
    "road_types": "road_types_display",
    "alias": "alias_display",
    "availability": "availability_display",
    "power_type": "power_type_display",
    "status": "status_display",
    "car_color": "car_color_display",
    "ambient_light": "ambient_light_display",
    "air_circulation": "air_circulation_display",
    "fan_airflow_direction": "fan_airflow_direction_display",
    "trunk_door_position": "trunk_door_position_display",
    "mode": "mode_display",
    "direction": "direction_display",
    "action": "action_display",
    "window": "window_display",
    "seat_zone": "seat_zone_display",
    "defrost_window": "defrost_window_display",
    "lightcolor": "lightcolor_display",
    "opening_hours": "opening_hours_display",
    "unit": "unit_display",
}


def _display_value(value: Any, display_map: dict[str, str]) -> Any:
    if isinstance(value, str):
        if value in display_map:
            return display_map[value]
        if value.lower() in {"blue", "pink", "purple", "green", "red", "yellow", "cyan", "white", "orange"}:
            return display_map.get(value.upper(), value)
    if isinstance(value, list):
        return [_display_value(item, display_map) for item in value]
    return value


def _display_opening_hours(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if value.lower().replace(" ", "") in {"00:00h-24:00h", "00:00-24:00"}:
        return "全天营业"
    return value.replace("h", "").replace(" - ", " 至 ")


def _display_measurement(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*(km|min|percent)\s*", value, re.I)
    if match is None:
        return None
    number, unit = match.groups()
    suffix = {"km": "公里", "min": "分钟", "percent": "%"}[unit.lower()]
    return f"{number}{suffix}"


def _localize_result_display(
    value: Any, display_map: Optional[dict[str, str]] = None
) -> Any:
    """Add Chinese display fields without changing canonical result fields."""
    display_map = display_map or DISPLAY_VALUE_MAP
    if isinstance(value, list):
        return [_localize_result_display(item, display_map) for item in value]
    if not isinstance(value, dict):
        return value

    localized = {
        key: _localize_result_display(item, display_map)
        for key, item in value.items()
    }
    for source_key, display_key in DISPLAY_KEY_MAP.items():
        if source_key not in localized or display_key in localized:
            continue
        source_value = localized[source_key]
        if source_key == "opening_hours":
            localized[display_key] = _display_opening_hours(source_value)
        elif source_key == "unit":
            localized[display_key] = {
                "km": "公里",
                "min": "分钟",
                "percent": "百分比",
            }.get(source_value, source_value)
        else:
            localized[display_key] = _display_value(source_value, display_map)

    if {"duration_hours", "duration_minutes"} & localized.keys():
        hours = int(localized.get("duration_hours", 0) or 0)
        minutes = int(localized.get("duration_minutes", 0) or 0)
        if hours and minutes:
            localized.setdefault("duration_display", f"{hours}小时{minutes}分钟")
        elif hours:
            localized.setdefault("duration_display", f"{hours}小时")
        else:
            localized.setdefault("duration_display", f"{minutes}分钟")

    if {"hour", "minutes"} & localized.keys() and "duration_display" not in localized:
        hours = int(localized.get("hour", 0) or 0)
        minutes = int(localized.get("minutes", 0) or 0)
        if hours and minutes:
            localized["duration_display"] = f"{hours}小时{minutes}分钟"
        elif hours:
            localized["duration_display"] = f"{hours}小时"
        else:
            localized["duration_display"] = f"{minutes}分钟"

    if "includes_toll" in localized:
        localized.setdefault(
            "includes_toll_display",
            "包含收费道路" if localized["includes_toll"] else "不含收费道路",
        )

    for key, raw in list(localized.items()):
        if key.endswith("_display"):
            continue
        measurement = _display_measurement(raw)
        if measurement is not None:
            localized.setdefault(f"{key}_display", measurement)
    return localized


PARAMETER_ENUMS = {
    "planning_tool": {
        "command": [
            "create",
            "update",
            "get",
            "list",
            "set_active",
            "mark_steps",
            "delete",
        ],
    },
    "open_close_trunk_door": {
        "action": ["OPEN", "CLOSE"],
    },
    "open_close_window": {
        "window": [
            "DRIVER",
            "PASSENGER",
            "DRIVER_REAR",
            "PASSENGER_REAR",
            "RIGHT_REAR",
            "LEFT_REAR",
            "ALL",
        ],
    },
    "set_air_circulation": {
        "mode": ["FRESH_AIR", "RECIRCULATION", "AUTO"],
    },
    "set_ambient_lights": {
        "lightcolor": [
            "NONE",
            "RED",
            "BLUE",
            "GREEN",
            "YELLOW",
            "PURPLE",
            "CYAN",
            "WHITE",
            "ORANGE",
            "PINK",
        ],
    },
    "set_climate_temperature": {
        "seat_zone": ["ALL_ZONES", "DRIVER", "PASSENGER"],
    },
    "set_fan_airflow_direction": {
        "direction": [
            "WINDSHIELD",
            "HEAD",
            "FEET",
            "WINDSHIELD_HEAD",
            "WINDSHIELD_FEET",
            "HEAD_FEET",
            "WINDSHIELD_HEAD_FEET",
        ],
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
        ],
    },
    "set_seat_heating": {
        "seat_zone": ["ALL_ZONES", "DRIVER", "PASSENGER"],
    },
    "set_window_defrost": {
        "defrost_window": ["ALL", "FRONT", "REAR"],
    },
    "search_poi_at_location": {
        "category_poi": POI_CATEGORY_VALUES,
    },
    "search_poi_along_the_route": {
        "category_poi": POI_CATEGORY_VALUES,
    },
}


TOOL_DESCRIPTIONS = {
    "get_user_preferences": (
        "用户偏好：按固定的类别/子类别查询已保存偏好。可用类别为 "
        "points_of_interest、navigation_and_routing、vehicle_settings、"
        "productivity_and_communication、weather；调用时必须使用其对应的英文键名。"
    ),
    "get_driving_context": (
        "车辆行驶与智能驾驶状态：查询车速、是否移动、挡位、电子驻车、安全带、"
        "车门、灯光、除雾、导航、当前位置、车辆本地日期时间、驾驶员监测以及"
        "智能驾驶功能状态。只返回车辆自身"
        "和车载系统能够直接读取的信息，不返回空气质量、对向来车、隧道、道路照明"
        "或天气危险等不可可靠实时获取的外部事实。执行相关高风险控制前应主动调用，"
        "不要要求用户口头提供车辆遥测。"
    ),
    "calculate_math": "计算数学表达式。",
    "calculate_datetime": "基于传入的起始日期时间累加小时和分钟；不支持跨月计算。",
    "think": "内部思考工具。用于复杂推理，不获取新信息，也不改变车辆状态。",
    "planning_tool": "规划工具。创建、更新、列出、查看、激活、标记步骤或删除多步骤计划。",
    "open_close_sunroof": "车控：将天窗打开或关闭到指定百分比。",
    "open_close_sunshade": "车控：将遮阳帘打开或关闭到指定百分比。",
    "open_close_trunk_door": "车控：打开或关闭后备箱门。",
    "open_close_window": "车控：将指定车窗打开或关闭到指定百分比。",
    "set_air_circulation": "车控：设置空气循环模式。",
    "set_air_conditioning": "车控：打开或关闭空调。",
    "set_ambient_lights": "车控：打开或关闭车内氛围灯，并在开启时设置颜色。",
    "set_climate_temperature": "车控：设置驾驶员或乘客侧空调温度。",
    "set_fan_airflow_direction": "车控：设置空调出风方向。",
    "set_fan_speed": "车控：设置风扇档位。",
    "set_fog_lights": "车控：打开或关闭雾灯。",
    "set_head_lights_high_beams": "车控：打开或关闭远光灯。",
    "set_head_lights_low_beams": "车控：打开或关闭近光灯。",
    "set_reading_light": "车控：打开或关闭指定座位的阅读灯。",
    "set_seat_heating": "车控：设置驾驶员或乘客座椅加热档位。",
    "set_steering_wheel_heating": "车控：设置方向盘加热档位。",
    "set_window_defrost": "车控：打开或关闭前/后挡风玻璃除雾。",
    "set_adaptive_cruise_control": "智能驾驶：开启或关闭自适应巡航。",
    "set_lane_centering_assist": "智能驾驶：开启或关闭车道居中辅助。",
    "set_navigation_assist": "智能驾驶：开启或关闭导航辅助驾驶。",
    "set_automated_parking": "智能驾驶：启动或取消自动泊车辅助。",
    "set_driver_monitoring": "智能驾驶安全：开启或关闭驾驶员监测。",
    "set_automatic_emergency_braking": "智能驾驶安全：开启或关闭自动紧急制动。",
    "get_charging_specs_and_status": "充电信息：查询电池容量、当前电量、最大充电功率和预估续航。",
    "get_ambient_light_status_and_color": (
        "车辆信息：查询当前氛围灯保存值；OFF 表示关闭，其他返回值表示开启时的颜色。"
    ),
    "get_car_color": "车辆信息：查询车辆颜色。",
    "get_climate_settings": (
        "车辆信息：查询风扇档位、出风方向、空调开关、空气循环模式以及前后挡"
        "除雾状态；不返回驾驶员或乘客侧设定温度。"
    ),
    "get_exterior_lights_status": "车辆信息：查询雾灯、近光灯和远光灯的开关状态。",
    "get_reading_lights_status": "车辆信息：查询四个座位阅读灯的开关状态。",
    "get_seat_heating_level": "车辆信息：查询主驾和副驾座椅加热档位。",
    "get_seats_occupancy": "车辆信息：查询车内座位占用状态。",
    "get_steering_wheel_heating_level": "车辆信息：查询方向盘加热档位。",
    "get_sunroof_and_sunshade_position": "车辆信息：查询天窗和遮阳帘位置。",
    "get_temperature_inside_car": (
        "车辆信息：查询主驾和副驾区域的空调设定温度及摄氏温标；"
        "不返回风扇、空调开关或循环模式。"
    ),
    "get_trunk_door_position": "车辆信息：查询后备箱门当前是 OPEN 还是 CLOSE。",
    "get_vehicle_window_positions": "车辆信息：查询四个车窗当前开度百分比。",
    "get_weather": "天气信息：查询指定地点或 POI 在当天指定时刻所在及下一时段的天气。",
    "search_poi_at_location": "导航信息：按类别及可选筛选条件在指定地点搜索兴趣点。",
    "search_poi_along_the_route": "导航信息：按给定路线 ID、类别及可选条件搜索沿途兴趣点。",
    "get_routes_from_start_to_destination": "导航信息：查询起点和目的地之间的可用路线。",
    "get_location_id_by_location_name": "导航信息：按地点名称近似匹配并返回地点 ID。",
    "get_current_navigation_state": (
        "导航信息：查询导航是否开启及当前途经点和路线 ID；可选返回途经点和路线详情。"
    ),
    "convert_route_distance_and_time": "导航信息：根据路线总距离和总时长换算部分路程的距离或时间。",
    "set_new_navigation": "导航控制：设置新的导航路线。",
    "navigation_add_one_waypoint": "导航控制：向当前导航添加一个途经点。",
    "navigation_replace_one_waypoint": "导航控制：替换当前导航中的一个途经点。",
    "navigation_replace_final_destination": "导航控制：替换当前导航目的地。",
    "navigation_delete_waypoint": "导航控制：删除当前导航中的一个途经点。",
    "navigation_delete_destination": "导航控制：删除当前导航目的地。",
    "delete_current_navigation": "导航控制：删除当前导航。",
    "get_distance_by_soc": "充电信息：根据起始和结束电量百分比估算可行驶距离。",
    "calculate_charging_time_by_soc": "充电信息：结合车辆与充电桩功率，根据起始和目标电量估算充电时间。",
    "calculate_charging_soc_by_time": "充电信息：结合车辆与充电桩功率，根据起始电量和充电时长估算结束电量。",
    "get_contact_id_by_contact_name": "通讯录信息：根据联系人名字和/或姓氏近似查询联系人 ID。",
    "get_entries_from_calendar": "日历信息：查询当天日历条目。",
    "get_contact_information": "通讯录信息：根据一个或多个联系人 ID 查询完整联系人记录。",
    "call_phone_by_number": "通讯控制：拨打指定电话号码。",
    "send_email": "通讯控制：发送电子邮件。",
}


PARAMETER_DESCRIPTIONS_ZH = {
    "get_user_preferences": {
        "preference_categories": (
            "要查询的偏好类别与子类别映射；键名必须使用英文。允许的类别/子类别为："
            "points_of_interest（airports、bakery、fast_food、parking、"
            "public_toilets、restaurants、supermarkets、charging_stations）；"
            "navigation_and_routing（route_selection）；vehicle_settings（"
            "climate_control、vehicle_settings）；productivity_and_communication（"
            "email、calendar）；weather（weather）。只将需要查询的子类别设为 true。"
            "例如查询空调偏好：{\"vehicle_settings\": {\"climate_control\": true}}。"
        ),
    },
    "think": {
        "thought": "仅供 agent 内部推理的内容，不会播报给用户，也不会改变车辆状态。",
    },
    "calculate_math": {
        "expression": "只包含数字、括号、空格以及 +、-、*、/ 的算术表达式。",
    },
    "calculate_datetime": {
        "original_datetime": (
            "起始日期时间对象，包含数值型 year、month、day、hour、minute 字段。"
        ),
        "times_to_add": (
            "按顺序累加的时间偏移列表；每项必须包含整数 hours 和 minutes 字段。"
        ),
    },
    "planning_tool": {
        "command": (
            "规划操作，只能使用 create、update、list、get、set_active、"
            "mark_steps 或 delete。"
        ),
        "plan_id": (
            "稳定的计划 ID。create、update、set_active、delete 时必填；"
            "已有活动计划时，get 和 mark_steps 可以省略。"
        ),
        "title": "计划标题，create 时使用，update 时可选。",
        "steps": (
            "create 或 update 使用的步骤列表。每项包含 step_description 和 "
            "step_dependent_on；后者是当前步骤依赖的、更早步骤的零起始索引列表。"
        ),
        "step_updates": (
            "mark_steps 使用的更新列表。每项包含 step_index，还可包含 "
            "step_status（not_started、in_progress、completed、blocked）和 step_notes。"
        ),
    },
    "get_distance_by_soc": {
        "initial_state_of_charge": (
            "行驶开始时的电量百分比，范围 0 到 100，不能低于 final_state_of_charge。"
        ),
        "final_state_of_charge": "预计行驶结束时剩余的电量百分比，默认值为 0。",
    },
    "calculate_charging_time_by_soc": {
        "charging_station_id": (
            "POI 搜索结果返回的充电站 ID；该充电站必须包含所选充电插头。"
        ),
        "charging_station_plug_id": (
            "所选充电站 charging_plugs 结果中返回的充电插头 ID。"
        ),
        "start_state_of_charge": "开始充电前的电量百分比，范围 0 到 100。",
        "target_state_of_charge": (
            "目标电量百分比，范围 0 到 100，不能低于开始电量；省略时同时估算"
            "充到 80% 和 100% 的时间。"
        ),
    },
    "calculate_charging_soc_by_time": {
        "charging_station_id": (
            "POI 搜索结果返回的充电站 ID；该充电站必须包含所选充电插头。"
        ),
        "charging_station_plug_id": (
            "所选充电站 charging_plugs 结果中返回的充电插头 ID。"
        ),
        "start_state_of_charge": "开始充电前的电量百分比，范围 0 到 100。",
        "charging_time": "充电时长，单位为整分钟，必须为非负数。",
    },
    "open_close_sunshade": {
        "percentage": "遮阳帘目标位置百分比：0 表示完全关闭，100 表示完全打开。",
    },
    "open_close_sunroof": {
        "percentage": "天窗目标位置百分比：0 表示完全关闭，100 表示完全打开。",
    },
    "open_close_trunk_door": {
        "action": "使用 OPEN 打开后备箱门，使用 CLOSE 关闭后备箱门。",
    },
    "open_close_window": {
        "window": (
            "指定一个车窗或 ALL。若要控制多个但不是全部车窗，应分别调用多次。"
        ),
        "percentage": "车窗目标位置百分比：0 表示完全关闭，100 表示完全打开。",
    },
    "set_air_conditioning": {"on": "true 打开空调，false 关闭空调。"},
    "set_air_circulation": {
        "mode": "空气循环模式：外部新风、车内循环或自动模式。",
    },
    "set_ambient_lights": {
        "on": "true 打开氛围灯，false 关闭氛围灯。",
        "lightcolor": (
            "氛围灯颜色。关闭时使用 NONE；on=false 时也会强制关闭氛围灯。"
        ),
    },
    "set_climate_temperature": {
        "temperature": "目标车内温度，单位摄氏度，范围 16 到 28。",
        "seat_zone": "要设置的区域：主驾、副驾或两个区域。",
    },
    "set_fan_airflow_direction": {
        "direction": "空调出风口方向或受支持的出风口组合。",
    },
    "set_fan_speed": {"level": "风扇档位，0 表示关闭，5 表示最高档。"},
    "set_fog_lights": {"on": "true 打开雾灯，false 关闭雾灯。"},
    "set_head_lights_high_beams": {"on": "true 打开远光灯，false 关闭远光灯。"},
    "set_head_lights_low_beams": {"on": "true 打开近光灯，false 关闭近光灯。"},
    "set_reading_light": {
        "position": (
            "指定一个阅读灯位置或 ALL。若要控制多个但不是全部位置，应分别调用多次。"
        ),
        "on": "true 打开所选阅读灯，false 关闭所选阅读灯。",
    },
    "set_seat_heating": {
        "level": "座椅加热档位，0 表示关闭，3 表示最高档。",
        "seat_zone": "要设置的座椅区域：主驾、副驾或两个区域。",
    },
    "set_steering_wheel_heating": {
        "level": "方向盘加热档位，0 表示关闭，3 表示最高档。",
    },
    "set_window_defrost": {
        "on": "true 打开除雾，false 关闭除雾。",
        "defrost_window": "要控制的挡风玻璃：前挡、后挡或全部。",
    },
    "set_adaptive_cruise_control": {
        "on": "true 开启自适应巡航，false 关闭自适应巡航。",
    },
    "set_lane_centering_assist": {
        "on": "true 开启车道居中辅助，false 关闭车道居中辅助。",
    },
    "set_navigation_assist": {
        "on": "true 开启导航辅助驾驶，false 关闭导航辅助驾驶。",
    },
    "set_automated_parking": {
        "on": "true 启动自动泊车辅助，false 取消自动泊车辅助。",
    },
    "set_driver_monitoring": {
        "on": "true 开启驾驶员监测，false 关闭驾驶员监测。",
    },
    "set_automatic_emergency_braking": {
        "on": "true 开启自动紧急制动，false 关闭自动紧急制动。",
    },
    "get_weather": {
        "location_or_poi_id": "地点或 POI 查询工具返回的地点 ID 或 POI ID。",
        "month": "当前本地月份，范围 1 到 12；该工具只允许查询当天。",
        "day": "当前本地日期，范围 1 到 31；该工具只允许查询当天。",
        "time_hour_24hformat": "要查询的本地小时，使用 24 小时制，范围 0 到 23。",
        "time_minutes": "要查询的本地分钟，范围 0 到 59，默认值为 0。",
    },
    "get_location_id_by_location_name": {
        "location": "需要解析为地点 ID 的标准地点名称。",
    },
    "get_routes_from_start_to_destination": {
        "start_id": (
            "地点或 POI 查询返回的起点 ID；不支持两个 POI 之间直接查询路线。"
        ),
        "destination_id": (
            "地点或 POI 查询返回的目的地 ID；不支持两个 POI 之间直接查询路线。"
        ),
    },
    "search_poi_at_location": {
        "location_id": "要搜索 POI 的地点 ID。",
        "category_poi": "受支持的英文内部 POI 类别值。",
        "filters": (
            "可选的精确英文筛选值列表：any::currently_open、"
            "charging_stations::has_available_plug、"
            "charging_stations::has_dc_plug。"
        ),
    },
    "search_poi_along_the_route": {
        "route_id": "路线查询或当前导航状态返回的地点到地点路线 ID。",
        "category_poi": "受支持的英文内部 POI 类别值。",
        "at_kilometer": (
            "沿路线的公里位置；搜索充电站时必须提供该参数。"
        ),
        "filters": (
            "可选的精确英文筛选值列表：any::currently_open、"
            "charging_stations::has_available_plug、"
            "charging_stations::has_dc_plug、any::sort_by_distance。"
        ),
    },
    "get_current_navigation_state": {
        "detailed_information": (
            "当用户需要目的地、途经点、各段路线、距离或预计时间等详细信息时"
            "必须传 true；传 false 或省略时只返回导航是否开启以及途经点和路线 ID。"
        ),
    },
    "convert_route_distance_and_time": {
        "route_id": "用于换算的路线 ID，换算依据该路线的总距离和总时长。",
        "time_minutes": (
            "从路线起点累计的分钟数，用于换算对应距离；time_minutes 和 "
            "distance_km 必须且只能提供一个。"
        ),
        "distance_km": (
            "从路线起点累计的公里数，用于换算对应行驶时间；distance_km 和 "
            "time_minutes 必须且只能提供一个。"
        ),
    },
    "set_new_navigation": {
        "route_ids": (
            "从起点到最终目的地按行驶顺序排列的非空路线 ID 列表；前一路线终点"
            "必须与后一路线起点一致。"
        ),
    },
    "navigation_add_one_waypoint": {
        "waypoint_id_to_add": "要新增为途经点的地点 ID 或 POI ID。",
        "waypoint_id_before_new_waypoint": "插入位置之前紧邻的现有途经点 ID。",
        "route_id_leading_to_new_waypoint": (
            "从 waypoint_id_before_new_waypoint 到 waypoint_id_to_add 的路线 ID。"
        ),
        "waypoint_id_after_new_waypoint": (
            "插入位置之后紧邻的现有途经点 ID；除非新途经点成为最终目的地，否则必填。"
        ),
        "route_id_leading_away_from_new_waypoint": (
            "从 waypoint_id_to_add 到 waypoint_id_after_new_waypoint 的路线 ID；"
            "除非新途经点成为最终目的地，否则必填。"
        ),
    },
    "navigation_replace_one_waypoint": {
        "waypoint_id_to_replace": "当前导航中要被替换的中间途经点 ID。",
        "new_waypoint_id": "替换后的新地点 ID 或 POI ID。",
        "route_id_leading_to_new_waypoint": "从前一个现有途经点到新途经点的路线 ID。",
        "route_id_leading_away_from_new_waypoint": "从新途经点到后一个现有途经点的路线 ID。",
    },
    "navigation_replace_final_destination": {
        "new_destination_id": "新的最终目的地地点 ID 或 POI ID。",
        "route_id_leading_to_new_destination": "从当前倒数第二个途经点到新目的地的路线 ID。",
    },
    "navigation_delete_waypoint": {
        "waypoint_id_to_delete": "当前导航中要删除的中间途经点 ID。",
        "route_id_without_waypoint": "删除后直接连接该途经点前后两个相邻点的新路线 ID。",
    },
    "navigation_delete_destination": {
        "destination_id_to_delete": (
            "当前最终目的地 ID；只有存在可成为新目的地的前置中间途经点时才能使用。"
        ),
    },
    "get_entries_from_calendar": {
        "month": "当前本地月份；只允许查询当天日历。",
        "day": "当前本地日期；只允许查询当天日历。",
    },
    "get_contact_id_by_contact_name": {
        "contact_first_name": "联系人名字，不含姓；名字和姓氏至少提供一个。",
        "contact_last_name": "联系人姓氏，不含名字；名字和姓氏至少提供一个。",
    },
    "get_contact_information": {
        "contact_ids": (
            "一个或多个已获得的联系人 ID；可来自联系人姓名查询，"
            "也可来自日历会议的参会人信息。"
        ),
    },
    "send_email": {
        "content_message": "要发送的邮件正文；应准确传达所需事实，但无需套用固定措辞。",
        "email_addresses": "联系人信息查询工具返回的收件人邮箱地址列表。",
    },
    "call_phone_by_number": {
        "phone_number": (
            "要拨打的完整电话号码；可以来自联系人信息查询、POI 搜索结果，"
            "或用户明确提供的合法号码。"
        ),
    },
}


def _collect_schema_entities(db: Any) -> dict[str, Any]:
    """Collect non-sensitive Chinese entity names exposed to the voice agent."""
    first_names: set[str] = set()
    last_names: set[str] = set()
    full_names: set[str] = set()
    location_names: set[str] = set()
    poi_categories_by_name: dict[str, set[str]] = {}

    for contact in (getattr(db, "contacts", None) or {}).values():
        if not isinstance(contact, dict):
            continue
        name = contact.get("name")
        if not isinstance(name, dict):
            continue
        first_name = name.get("first_name")
        last_name = name.get("last_name")
        if isinstance(first_name, str) and first_name:
            first_names.add(first_name)
        if isinstance(last_name, str) and last_name:
            last_names.add(last_name)
        if (
            isinstance(first_name, str)
            and first_name
            and isinstance(last_name, str)
            and last_name
        ):
            full_names.add(f"{last_name}{first_name}")

    for location in (getattr(db, "locations", None) or {}).values():
        if not isinstance(location, dict):
            continue
        location_name = location.get("name")
        if isinstance(location_name, str) and location_name:
            location_names.add(location_name)

    for poi in (getattr(db, "pois", None) or {}).values():
        if not isinstance(poi, dict):
            continue
        poi_name = poi.get("name")
        poi_category = poi.get("category")
        if not isinstance(poi_name, str) or not poi_name:
            continue
        categories = poi_categories_by_name.setdefault(poi_name, set())
        if isinstance(poi_category, str) and poi_category:
            categories.add(poi_category)

    return {
        "first_names": sorted(first_names),
        "last_names": sorted(last_names),
        "full_names": sorted(full_names),
        "location_names": sorted(location_names),
        "poi_categories_by_name": {
            name: sorted(categories)
            for name, categories in sorted(poi_categories_by_name.items())
        },
    }


def _build_dynamic_tool_description(
    tool_name: str,
    entities: dict[str, Any],
    available_parameters: set[str],
) -> Optional[str]:
    """Add entity vocabulary only for parameters available to this task."""
    description = TOOL_DESCRIPTIONS.get(tool_name)
    if description is None:
        return None

    full_names = entities["full_names"]
    contact_parameters = {"contact_first_name", "contact_last_name"}
    if tool_name == "get_contact_id_by_contact_name" and (
        available_parameters & contact_parameters
    ):
        description += (
            " 调用时 contact_first_name 和 contact_last_name 中至少必须提供一个"
            "非空参数。"
        )
        if full_names and contact_parameters <= available_parameters:
            description += (
                " 当前通讯录可用的完整中文姓名（姓在前、名在后）为："
                f"{'、'.join(full_names)}。听到完整姓名时必须拆分后调用；例如“刘雅文”"
                "应传 contact_last_name=刘、contact_first_name=雅文。"
            )

    location_names = entities["location_names"]
    if (
        tool_name == "get_location_id_by_location_name"
        and "location" in available_parameters
        and location_names
    ):
        description += (
            " 当前数据库可用的标准中文地点名称为："
            f"{'、'.join(location_names)}。用户口语可能省略“市、县、区、镇”等后缀，"
            "调用时仍须选择并传入这里列出的完整标准名称。"
        )

    poi_categories_by_name = entities["poi_categories_by_name"]
    if (
        tool_name in {"search_poi_at_location", "search_poi_along_the_route"}
        and "category_poi" in available_parameters
        and poi_categories_by_name
    ):
        poi_mappings = "、".join(
            f"{name}→{'/'.join(categories)}"
            for name, categories in poi_categories_by_name.items()
        )
        description += (
            " 数据库中的具体中文 POI 名称及其英文类别为："
            f"{poi_mappings}。听到具体 POI 名称时，先依据此映射选择英文 "
            "category_poi 调用搜索工具，再从返回结果中匹配该中文名称；"
            "工具没有 poi_name 参数，不要把中文名称传给 category_poi。"
        )

    return description


class CarZhTools(CarTools):
    """Chinese-localized tool descriptions for the car domain."""

    def _hide_removed_result_fields(
        self, tool_name: str, result: Any
    ) -> Any:
        """Hide localized companions whenever their canonical field is hidden."""
        result = super()._hide_removed_result_fields(tool_name, result)
        if not isinstance(result, dict):
            return result
        removed_paths = []
        removed_fields = set()
        for removal in self.db.removed_part or []:
            parts = removal.split(".")
            if len(parts) >= 3 and parts[0] == "result":
                removed_fields.add(tuple(parts[1:]))
                if parts[1] == tool_name:
                    removed_paths.append(parts[2:])
        for equivalence_group in RESULT_FIELD_EQUIVALENCE_GROUPS:
            if not removed_fields.intersection(equivalence_group):
                continue
            removed_paths.extend(
                alias[1:] for alias in equivalence_group if alias[0] == tool_name
            )
        if not removed_paths:
            return result
        target = result.get("result", result)
        for path in removed_paths:
            if not path:
                continue
            display_name = DISPLAY_KEY_MAP.get(path[-1])
            if display_name is not None:
                self._set_path_unknown(target, [*path[:-1], display_name])
        return result

    def _success(self, result: dict[str, Any]) -> dict[str, Any]:
        """Preserve canonical values and add Chinese result display fields."""
        display_map = dict(DISPLAY_VALUE_MAP)
        labels = getattr(self.db, "localized_labels", None) or {}
        for section in (
            "values",
            "weather_conditions",
            "poi_categories",
            "road_types",
            "route_aliases",
            "charging_availability",
            "charging_power_types",
            "planner_statuses",
            "units",
        ):
            section_values = labels.get(section, {})
            if isinstance(section_values, dict):
                display_map.update(section_values)
        return {
            "status": "SUCCESS",
            "result": _localize_result_display(result, display_map),
        }

    @is_tool(ToolType.READ)
    def search_poi_at_location(
        self,
        location_id: str,
        category_poi: str,
        filters: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Search POIs at a location by category."""
        return super().search_poi_at_location(
            location_id=location_id,
            category_poi=category_poi,
            filters=filters,
        )

    @is_tool(ToolType.READ)
    def search_poi_along_the_route(
        self,
        route_id: str,
        category_poi: str,
        at_kilometer: Optional[int] = None,
        filters: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        """Search POIs along a route by category."""
        return super().search_poi_along_the_route(
            route_id=route_id,
            category_poi=category_poi,
            at_kilometer=at_kilometer,
            filters=filters,
        )

    def get_tools(self, include=None):
        tools = super().get_tools(include=include)
        entities = _collect_schema_entities(self.db)
        removed_parameters_by_tool: dict[str, set[str]] = {}
        for removal in getattr(self.db, "removed_part", None) or []:
            if removal.startswith("result."):
                continue
            parts = removal.split(".")
            if len(parts) > 1:
                removed_parameters_by_tool.setdefault(parts[0], set()).add(parts[1])

        for name, tool in tools.items():
            available_parameters = set(tool.params.model_fields)
            tool_description = _build_dynamic_tool_description(
                name,
                entities,
                available_parameters,
            )
            if tool_description is not None:
                tool.short_desc = tool_description

            removed_parameters = sorted(removed_parameters_by_tool.get(name, set()))
            if removed_parameters:
                parameter_list = "、".join(removed_parameters)
                tool.short_desc = (
                    f"{tool.short_desc} 当前任务中不可用的参数：{parameter_list}。"
                    "不得传入、猜测或反复重试这些参数；如果用户目标必须依赖它们，"
                    "应向用户说明该部分当前无法完成。"
                )

            parameter_enums = dict(PARAMETER_ENUMS.get(name, {}))
            parameter_descriptions = dict(
                PARAMETER_DESCRIPTIONS_ZH.get(name, {})
            )
            if name == "get_contact_id_by_contact_name":
                if entities["first_names"]:
                    parameter_enums["contact_first_name"] = [
                        *entities["first_names"],
                        None,
                    ]
                    parameter_descriptions["contact_first_name"] = (
                        "联系人名字（不含姓）。从 enum 中选择数据库标准名字；"
                        "完整中文姓名按姓在前、名在后拆分。未知时省略此参数。"
                    )
                if entities["last_names"]:
                    parameter_enums["contact_last_name"] = [
                        *entities["last_names"],
                        None,
                    ]
                    parameter_descriptions["contact_last_name"] = (
                        "联系人姓氏（不含名字）。从 enum 中选择数据库标准姓氏；"
                        "完整中文姓名按姓在前、名在后拆分。未知时省略此参数。"
                    )
            elif name == "get_location_id_by_location_name" and entities[
                "location_names"
            ]:
                parameter_enums["location"] = entities["location_names"]
                parameter_descriptions["location"] = (
                    "地点的完整标准中文名称。用户可能省略行政区划后缀，"
                    "但调用时必须从 enum 中选择数据库标准值。"
                )

            schema_changed = False
            for argument_name, description in parameter_descriptions.items():
                field = tool.params.model_fields.get(argument_name)
                if field is None:
                    continue
                field.description = description
                schema_changed = True

            for argument_name, enum_values in parameter_enums.items():
                field = tool.params.model_fields.get(argument_name)
                if field is None:
                    continue
                is_dynamic_chinese_entity = (
                    name == "get_contact_id_by_contact_name"
                    and argument_name
                    in {"contact_first_name", "contact_last_name"}
                ) or (
                    name == "get_location_id_by_location_name"
                    and argument_name == "location"
                )
                if argument_name == "category_poi":
                    field.description = POI_CATEGORY_DESCRIPTION
                elif is_dynamic_chinese_entity:
                    field.description = parameter_descriptions[argument_name]
                else:
                    values = ", ".join(str(value) for value in enum_values)
                    conceptual_description = parameter_descriptions.get(
                        argument_name, ""
                    )
                    field.description = (
                        f"{conceptual_description} "
                        f"必须使用以下英文内部值之一：{values}。"
                        "不要传中文描述。"
                    ).strip()
                extras = dict(field.json_schema_extra or {})
                extras["enum"] = enum_values
                field.json_schema_extra = extras
                schema_changed = True

            if schema_changed or name in removed_parameters_by_tool:
                # Pydantic stores field metadata in the core schema. Rebuild so
                # the final schema sees dynamic metadata and parameter removals.
                tool.params.model_rebuild(force=True)
        return tools


CarTools = CarZhTools
