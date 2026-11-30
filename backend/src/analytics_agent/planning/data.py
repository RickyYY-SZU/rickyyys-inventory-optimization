from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from analytics_agent.config import settings

_DEMAND_FILES = {
    "train": "demand_train.csv",
    "validation": "demand_validation.csv",
    "forecast_actual": "demand_forecast_actual.csv",
}
_SCENARIOS = {"actual", "sim"}


def planning_data_dir(scenario: str = "actual") -> Path:
    if scenario not in _SCENARIOS:
        raise ValueError(f"未知规划场景：{scenario}。可选：actual, sim")
    configured_value = (
        settings.planning_sim_data_dir if scenario == "sim" else settings.planning_data_dir
    )
    configured = Path(configured_value).expanduser()
    if configured.is_absolute():
        return configured
    repo_root = Path(__file__).resolve().parents[4]
    return (repo_root / configured).resolve()


def dataset_available(scenario: str = "actual") -> bool:
    root = planning_data_dir(scenario)
    return all((root / filename).exists() for filename in _DEMAND_FILES.values()) and all(
        (root / filename).exists()
        for filename in (
            "inventory_snapshot.csv",
            "warehouse_capacity.csv",
            "planning_assumptions.csv",
        )
    )


def _read_csv(filename: str, scenario: str = "actual") -> list[dict[str, str]]:
    path = planning_data_dir(scenario) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Planning dataset file is missing: {path}. "
            "Run `python data-planning/build_planning_dataset.py` first."
        )
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _as_int(row: dict[str, str], key: str) -> int:
    return int(float(row.get(key, "0") or 0))


def _as_float(row: dict[str, str], key: str) -> float:
    return float(row.get(key, "0") or 0)


def load_demand_split(split: str, scenario: str = "actual") -> list[dict[str, Any]]:
    if split not in _DEMAND_FILES:
        raise ValueError(f"Unknown demand split: {split}")
    rows: list[dict[str, Any]] = []
    for row in _read_csv(_DEMAND_FILES[split], scenario):
        rows.append(
            {
                **row,
                "demand_units": _as_int(row, "demand_units"),
                "order_count": _as_int(row, "order_count"),
            }
        )
    return rows


def load_inventory(scenario: str = "actual") -> list[dict[str, Any]]:
    rows = []
    for row in _read_csv("inventory_snapshot.csv", scenario):
        rows.append(
            {
                **row,
                "on_hand_units": _as_int(row, "on_hand_units"),
                "reserved_units": _as_int(row, "reserved_units"),
                "available_units": _as_int(row, "available_units"),
                "reorder_threshold_units": _as_int(row, "reorder_threshold_units"),
            }
        )
    return rows


def load_capacity(scenario: str = "actual") -> list[dict[str, Any]]:
    rows = []
    for row in _read_csv("warehouse_capacity.csv", scenario):
        rows.append(
            {
                **row,
                "source_capacity_value": _as_int(row, "source_capacity_value"),
                "target_initial_utilization": _as_float(row, "target_initial_utilization"),
                "model_capacity_units": _as_int(row, "model_capacity_units"),
            }
        )
    return rows


def load_assumptions(scenario: str = "actual") -> list[dict[str, Any]]:
    rows = []
    float_fields = (
        "avg_retail_price",
        "unit_purchase_cost",
        "holding_cost_per_unit_week",
        "stockout_cost_per_unit",
        "fixed_order_cost",
        "service_level",
        "z_score",
    )
    int_fields = ("moq_units", "lead_time_weeks")
    for row in _read_csv("planning_assumptions.csv", scenario):
        parsed: dict[str, Any] = dict(row)
        for key in float_fields:
            parsed[key] = _as_float(row, key)
        for key in int_fields:
            parsed[key] = _as_int(row, key)
        rows.append(parsed)
    return rows


def _tokens(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    raw = value.split(",") if isinstance(value, str) else list(value)
    return [str(item).strip() for item in raw if str(item).strip()]


def resolve_categories(
    value: str | Iterable[str] | None,
    scenario: str = "actual",
) -> list[str]:
    rows = _read_csv(_DEMAND_FILES["train"], scenario)
    categories = {row["category"]: row["category_name_zh"] for row in rows}
    requested = _tokens(value)
    if not requested or any(token.lower() in {"all", "*", "全部"} for token in requested):
        return sorted(categories)

    selected: list[str] = []
    for token in requested:
        lowered = token.lower()
        exact = [
            category
            for category, name_zh in categories.items()
            if lowered == category.lower() or token == name_zh
        ]
        matches = exact or [
            category
            for category, name_zh in categories.items()
            if lowered in category.lower() or token in name_zh
        ]
        if len(matches) != 1:
            available = ", ".join(
                f"{category} ({name_zh})" for category, name_zh in sorted(categories.items())
            )
            raise ValueError(f"无法唯一匹配品类“{token}”。可选：{available}")
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected


def resolve_warehouses(
    value: str | Iterable[str] | None,
    scenario: str = "actual",
) -> list[str]:
    rows = _read_csv(_DEMAND_FILES["train"], scenario)
    warehouses: dict[str, dict[str, str]] = {}
    for row in rows:
        warehouses.setdefault(
            row["warehouse_id"],
            {
                "name": row["warehouse_name"],
                "city": row["city"],
            },
        )
    requested = _tokens(value)
    if not requested or any(token.lower() in {"all", "*", "全部"} for token in requested):
        return sorted(warehouses)

    selected: list[str] = []
    for token in requested:
        lowered = token.lower()
        exact = [
            warehouse_id
            for warehouse_id, info in warehouses.items()
            if lowered == warehouse_id.lower()
            or lowered == info["name"].lower()
            or lowered == info["city"].lower()
        ]
        matches = exact or [
            warehouse_id
            for warehouse_id, info in warehouses.items()
            if lowered in info["name"].lower() or lowered in info["city"].lower()
        ]
        if len(matches) != 1:
            available = ", ".join(
                sorted(f"{info['name']} ({info['city']})" for info in warehouses.values())
            )
            raise ValueError(f"无法唯一匹配仓库“{token}”。可选：{available}")
        if matches[0] not in selected:
            selected.append(matches[0])
    return selected


def filter_rows(
    rows: list[dict[str, Any]],
    categories: list[str],
    warehouse_ids: list[str],
) -> list[dict[str, Any]]:
    category_set = set(categories)
    warehouse_set = set(warehouse_ids)
    return [
        row
        for row in rows
        if row["category"] in category_set and row["warehouse_id"] in warehouse_set
    ]


def dataset_summary(scenario: str = "actual") -> dict[str, Any]:
    train = load_demand_split("train", scenario)
    validation = load_demand_split("validation", scenario)
    forecast = load_demand_split("forecast_actual", scenario)
    return {
        "available": dataset_available(scenario),
        "scenario": scenario,
        "data_dir": str(planning_data_dir(scenario)),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "forecast_actual_rows": len(forecast),
        "categories": sorted({row["category"] for row in train}),
        "warehouses": sorted({row["warehouse_name"] for row in train}),
    }
