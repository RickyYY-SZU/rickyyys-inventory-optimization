"""Build a coherent simulated inventory scenario from the order-derived demand.

The demand files remain the real historical order aggregation. Only the starting
inventory and capacity are simulated so replenishment optimization can be tested.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data-planning"
OUTPUT_DIR = Path(__file__).resolve().parent

INITIAL_COVERAGE_WEEKS = 2.0
PLANNING_HORIZON_WEEKS = 4
LEAD_TIME_WEEKS = 1
CAPACITY_EXTRA_WEEKS = 2
SERVICE_Z_SCORE = 1.6449


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    required = (
        "demand_train.csv",
        "demand_validation.csv",
        "demand_forecast_input.csv",
        "demand_forecast_actual.csv",
        "planning_assumptions.csv",
    )
    for filename in required:
        if not (BASE_DIR / filename).exists():
            raise FileNotFoundError(f"Missing base planning file: {BASE_DIR / filename}")

    for filename in (
        "demand_train.csv",
        "demand_validation.csv",
        "demand_forecast_input.csv",
        "demand_forecast_actual.csv",
        "planning_assumptions.csv",
    ):
        shutil.copy2(BASE_DIR / filename, OUTPUT_DIR / filename)

    validation_rows = read_csv(BASE_DIR / "demand_validation.csv")
    recent_by_series: dict[tuple[str, str], list[int]] = defaultdict(list)
    metadata: dict[tuple[str, str], dict[str, str]] = {}
    for row in validation_rows:
        key = (row["category"], row["warehouse_id"])
        recent_by_series[key].append(int(row["demand_units"]))
        metadata[key] = row

    inventory_rows = []
    weekly_average_by_warehouse: dict[str, float] = defaultdict(float)
    initial_by_warehouse: dict[str, int] = defaultdict(int)
    for key, values in sorted(recent_by_series.items()):
        avg_weekly = statistics.fmean(values)
        demand_std = statistics.pstdev(values) if len(values) > 1 else 0.0
        safety_stock = math.ceil(SERVICE_Z_SCORE * demand_std)
        available = math.ceil(avg_weekly * INITIAL_COVERAGE_WEEKS) + safety_stock
        reorder_threshold = math.ceil(
            avg_weekly * (LEAD_TIME_WEEKS + INITIAL_COVERAGE_WEEKS) + safety_stock
        )
        category, warehouse_id = key
        row = metadata[key]
        inventory_rows.append(
            {
                "category": category,
                "category_name_zh": row["category_name_zh"],
                "warehouse_id": warehouse_id,
                "warehouse_name": row["warehouse_name"],
                "on_hand_units": available,
                "reserved_units": 0,
                "available_units": available,
                "reorder_threshold_units": reorder_threshold,
                "latest_restock_date": "2024-03-31",
            }
        )
        initial_by_warehouse[warehouse_id] += available
        weekly_average_by_warehouse[warehouse_id] += avg_weekly

    write_csv(
        OUTPUT_DIR / "inventory_snapshot.csv",
        inventory_rows,
        (
            "category",
            "category_name_zh",
            "warehouse_id",
            "warehouse_name",
            "on_hand_units",
            "reserved_units",
            "available_units",
            "reorder_threshold_units",
            "latest_restock_date",
        ),
    )

    warehouse_meta = {
        row["warehouse_id"]: row
        for row in read_csv(BASE_DIR / "warehouse_capacity.csv")
    }
    warehouse_rows = []
    for warehouse_id, initial in sorted(initial_by_warehouse.items()):
        weekly_average = weekly_average_by_warehouse[warehouse_id]
        capacity = math.ceil(
            initial
            + weekly_average
            * (PLANNING_HORIZON_WEEKS + LEAD_TIME_WEEKS + CAPACITY_EXTRA_WEEKS)
        )
        base_meta = warehouse_meta[warehouse_id]
        warehouse_rows.append(
            {
                "warehouse_id": warehouse_id,
                "warehouse_name": base_meta["warehouse_name"],
                "city": base_meta["city"],
                "country": base_meta["country"],
                "source_capacity_value": capacity,
                "source_capacity_uom": "pieces",
                "target_initial_utilization": round(initial / capacity, 4),
                "model_capacity_units": capacity,
                "capacity_basis": "simulated_from_order_derived_demand",
            }
        )

    write_csv(
        OUTPUT_DIR / "warehouse_capacity.csv",
        warehouse_rows,
        (
            "warehouse_id",
            "warehouse_name",
            "city",
            "country",
            "source_capacity_value",
            "source_capacity_uom",
            "target_initial_utilization",
            "model_capacity_units",
            "capacity_basis",
        ),
    )

    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scenario": "simulated_inventory_from_order_demand",
        "demand_source": "data-planning order-derived weekly demand",
        "source_database": "data/demo/fiction-retail.db",
        "inventory_design": {
            "initial_coverage_weeks": INITIAL_COVERAGE_WEEKS,
            "safety_stock_rule": "ceil(1.6449 * stdev(last 13 weekly demand values))",
            "reserved_units": 0,
            "capacity_rule": (
                "initial inventory + average weekly demand * "
                "(planning horizon + lead time + extra weeks)"
            ),
            "planning_horizon_weeks": PLANNING_HORIZON_WEEKS,
            "lead_time_weeks": LEAD_TIME_WEEKS,
            "capacity_extra_weeks": CAPACITY_EXTRA_WEEKS,
        },
        "series_count": len(inventory_rows),
        "warehouse_count": len(warehouse_rows),
        "notice": (
            "Only inventory and capacity are simulated. Demand history and costs "
            "remain the compact order-derived planning dataset."
        ),
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "series": len(inventory_rows),
                "warehouses": len(warehouse_rows),
                "output": str(OUTPUT_DIR),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
