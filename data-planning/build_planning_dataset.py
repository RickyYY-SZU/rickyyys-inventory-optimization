"""Build a compact weekly demand and inventory-planning dataset.

The source is the demo Fiction Retail SQLite database. The generated files
aggregate delivered demand to category x warehouse x week so the dataset is
small enough for ETS forecasting and integer programming experiments.
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = Path(__file__).resolve().parent
SOURCE_DB = ROOT / "data" / "demo" / "fiction-retail.db"

WEEK_START = date(2023, 1, 2)
TRAIN_END = date(2023, 12, 31)
VALIDATION_END = date(2024, 3, 31)
FORECAST_END = date(2024, 4, 28)

SELECTED_CATEGORIES = (
    "apparel",
    "electronics",
    "home_goods",
    "books",
    "beauty",
    "food",
)

CATEGORY_NAMES_ZH = {
    "apparel": "服装",
    "electronics": "电子产品",
    "home_goods": "家居用品",
    "books": "图书",
    "beauty": "美妆",
    "food": "食品",
}

SELECTED_WAREHOUSE_IDS = (
    "9a7f238f-ff0a-4a46-9bc5-b76c045f34f7",  # Dallas
    "414c90e8-1f79-4fac-aa23-cea655b18828",  # Newark
    "675870cd-1868-4277-aeba-578addec8838",  # Chicago
    "17c4e490-aea6-450e-8341-edd09cb436b7",  # London
    "ab993ac2-3403-4413-88ca-adf00cee0973",  # Munich
)

SERVICE_LEVEL = 0.95
Z_SCORE_95 = 1.6449
TARGET_INITIAL_UTILIZATION = 0.80

DEMAND_FIELDS = (
    "week_start",
    "category",
    "category_name_zh",
    "warehouse_id",
    "warehouse_name",
    "city",
    "country",
    "demand_units",
    "order_count",
)

FORECAST_INPUT_FIELDS = (
    "week_start",
    "category",
    "category_name_zh",
    "warehouse_id",
    "warehouse_name",
    "city",
    "country",
)


def week_starts(start: date, end: date) -> list[date]:
    if start.weekday() != 0:
        raise ValueError("WEEK_START must be a Monday")
    if end.weekday() != 6:
        raise ValueError("FORECAST_END must be a Sunday")
    count = ((end - start).days // 7) + 1
    weeks = [start + timedelta(weeks=i) for i in range(count)]
    if weeks[-1] + timedelta(days=6) != end:
        raise ValueError("FORECAST_END must be the Sunday of a complete week")
    return weeks


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def placeholders(values: tuple[str, ...]) -> str:
    return ",".join("?" for _ in values)


def main() -> None:
    if not SOURCE_DB.exists():
        raise FileNotFoundError(f"Source database not found: {SOURCE_DB}")

    weeks = week_starts(WEEK_START, FORECAST_END)
    if len(weeks) != 69:
        raise ValueError(f"Expected 69 complete weeks, got {len(weeks)}")

    connection = sqlite3.connect(SOURCE_DB)
    connection.row_factory = sqlite3.Row

    warehouse_rows = connection.execute(
        f"""
        SELECT warehouse_id, name, city, country, capacity_units
        FROM warehouses
        WHERE warehouse_id IN ({placeholders(SELECTED_WAREHOUSE_IDS)})
        ORDER BY name
        """,
        SELECTED_WAREHOUSE_IDS,
    ).fetchall()
    warehouses = {row["warehouse_id"]: dict(row) for row in warehouse_rows}
    if set(warehouses) != set(SELECTED_WAREHOUSE_IDS):
        raise ValueError("One or more selected warehouses are missing from the source database")

    category_rows = connection.execute(
        f"""
        SELECT category, AVG(price) AS avg_retail_price
        FROM products
        WHERE category IN ({placeholders(SELECTED_CATEGORIES)})
        GROUP BY category
        """,
        SELECTED_CATEGORIES,
    ).fetchall()
    category_prices = {
        row["category"]: float(row["avg_retail_price"]) for row in category_rows
    }
    if set(category_prices) != set(SELECTED_CATEGORIES):
        raise ValueError("One or more selected categories are missing from products")

    demand_query = f"""
        SELECT
            date(o.order_date) AS order_day,
            p.category,
            s.warehouse_id,
            SUM(oi.quantity) AS demand_units,
            COUNT(DISTINCT o.order_id) AS order_count
        FROM orders o
        JOIN shipments s ON s.order_id = o.order_id
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products p ON p.product_id = oi.product_id
        WHERE o.order_status = 'delivered'
          AND date(o.order_date) BETWEEN ? AND ?
          AND p.category IN ({placeholders(SELECTED_CATEGORIES)})
          AND s.warehouse_id IN ({placeholders(SELECTED_WAREHOUSE_IDS)})
        GROUP BY date(o.order_date), p.category, s.warehouse_id
    """
    demand_parameters = (
        WEEK_START.isoformat(),
        FORECAST_END.isoformat(),
        *SELECTED_CATEGORIES,
        *SELECTED_WAREHOUSE_IDS,
    )

    daily_demand: dict[tuple[date, str, str], tuple[int, int]] = {}
    for row in connection.execute(demand_query, demand_parameters):
        order_day = date.fromisoformat(row["order_day"])
        week_start = order_day - timedelta(days=order_day.weekday())
        key = (week_start, row["category"], row["warehouse_id"])
        previous_units, previous_orders = daily_demand.get(key, (0, 0))
        daily_demand[key] = (
            previous_units + int(row["demand_units"]),
            previous_orders + int(row["order_count"]),
        )

    all_demand_rows: list[dict] = []
    for category in SELECTED_CATEGORIES:
        for warehouse_id in SELECTED_WAREHOUSE_IDS:
            warehouse = warehouses[warehouse_id]
            for week_start in weeks:
                demand_units, order_count = daily_demand.get(
                    (week_start, category, warehouse_id), (0, 0)
                )
                all_demand_rows.append(
                    {
                        "week_start": week_start.isoformat(),
                        "category": category,
                        "category_name_zh": CATEGORY_NAMES_ZH[category],
                        "warehouse_id": warehouse_id,
                        "warehouse_name": warehouse["name"],
                        "city": warehouse["city"],
                        "country": warehouse["country"],
                        "demand_units": demand_units,
                        "order_count": order_count,
                    }
                )

    train_rows = [
        row for row in all_demand_rows
        if date.fromisoformat(row["week_start"]) <= TRAIN_END
    ]
    validation_rows = [
        row for row in all_demand_rows
        if TRAIN_END < date.fromisoformat(row["week_start"]) <= VALIDATION_END
    ]
    forecast_actual_rows = [
        row for row in all_demand_rows
        if VALIDATION_END < date.fromisoformat(row["week_start"]) <= FORECAST_END
    ]
    forecast_input_rows = [
        {field: row[field] for field in FORECAST_INPUT_FIELDS}
        for row in forecast_actual_rows
    ]

    expected_series = len(SELECTED_CATEGORIES) * len(SELECTED_WAREHOUSE_IDS)
    expected_rows = expected_series * len(weeks)
    expected_train = expected_series * 52
    expected_validation = expected_series * 13
    expected_forecast = expected_series * 4
    actual_counts = {
        "all": len(all_demand_rows),
        "train": len(train_rows),
        "validation": len(validation_rows),
        "forecast": len(forecast_actual_rows),
    }
    expected_counts = {
        "all": expected_rows,
        "train": expected_train,
        "validation": expected_validation,
        "forecast": expected_forecast,
    }
    if actual_counts != expected_counts:
        raise ValueError(f"Unexpected row counts: {actual_counts} != {expected_counts}")

    keys = [
        (row["week_start"], row["category"], row["warehouse_id"])
        for row in all_demand_rows
    ]
    duplicate_keys = [key for key, count in Counter(keys).items() if count > 1]
    if duplicate_keys:
        raise ValueError(f"Duplicate demand keys found: {duplicate_keys[:5]}")
    if any(int(row["demand_units"]) < 0 for row in all_demand_rows):
        raise ValueError("Demand cannot be negative")

    inventory_query = f"""
        SELECT
            p.category,
            i.warehouse_id,
            SUM(i.quantity_on_hand) AS on_hand_units,
            SUM(i.reserved_quantity) AS reserved_units,
            SUM(i.reorder_threshold) AS reorder_threshold_units,
            MAX(i.last_restocked_date) AS latest_restock_date
        FROM inventory i
        JOIN products p ON p.product_id = i.product_id
        WHERE p.category IN ({placeholders(SELECTED_CATEGORIES)})
          AND i.warehouse_id IN ({placeholders(SELECTED_WAREHOUSE_IDS)})
        GROUP BY p.category, i.warehouse_id
    """
    inventory_rows: list[dict] = []
    for row in connection.execute(
        inventory_query,
        (*SELECTED_CATEGORIES, *SELECTED_WAREHOUSE_IDS),
    ):
        on_hand = int(row["on_hand_units"] or 0)
        reserved = int(row["reserved_units"] or 0)
        inventory_rows.append(
            {
                "category": row["category"],
                "category_name_zh": CATEGORY_NAMES_ZH[row["category"]],
                "warehouse_id": row["warehouse_id"],
                "warehouse_name": warehouses[row["warehouse_id"]]["name"],
                "on_hand_units": on_hand,
                "reserved_units": reserved,
                "available_units": on_hand - reserved,
                "reorder_threshold_units": int(row["reorder_threshold_units"] or 0),
                "latest_restock_date": row["latest_restock_date"] or "",
            }
        )
    inventory_rows.sort(key=lambda row: (row["category"], row["warehouse_name"]))
    if len(inventory_rows) != expected_series:
        raise ValueError(
            f"Expected {expected_series} inventory rows, got {len(inventory_rows)}"
        )

    planning_assumptions: list[dict] = []
    for category in SELECTED_CATEGORIES:
        retail_price = category_prices[category]
        purchase_cost = retail_price * 0.60
        for warehouse_id in SELECTED_WAREHOUSE_IDS:
            planning_assumptions.append(
                {
                    "category": category,
                    "category_name_zh": CATEGORY_NAMES_ZH[category],
                    "warehouse_id": warehouse_id,
                    "warehouse_name": warehouses[warehouse_id]["name"],
                    "avg_retail_price": round(retail_price, 2),
                    "unit_purchase_cost": round(purchase_cost, 2),
                    "holding_cost_per_unit_week": round(purchase_cost * 0.0025, 4),
                    "stockout_cost_per_unit": round(purchase_cost * 2.0, 2),
                    "fixed_order_cost": 100.00,
                    "moq_units": 10,
                    "lead_time_weeks": 1,
                    "service_level": SERVICE_LEVEL,
                    "z_score": Z_SCORE_95,
                }
            )
    planning_assumptions.sort(
        key=lambda row: (row["category"], row["warehouse_name"])
    )

    on_hand_by_warehouse: dict[str, int] = {}
    for row in inventory_rows:
        on_hand_by_warehouse[row["warehouse_id"]] = (
            on_hand_by_warehouse.get(row["warehouse_id"], 0)
            + int(row["on_hand_units"])
        )

    warehouse_output = []
    for warehouse_id in SELECTED_WAREHOUSE_IDS:
        source_capacity = int(warehouses[warehouse_id]["capacity_units"])
        calibrated_capacity = math.ceil(
            on_hand_by_warehouse[warehouse_id] / TARGET_INITIAL_UTILIZATION
        )
        warehouse_output.append(
            {
                "warehouse_id": warehouse_id,
                "warehouse_name": warehouses[warehouse_id]["name"],
                "city": warehouses[warehouse_id]["city"],
                "country": warehouses[warehouse_id]["country"],
                "source_capacity_value": source_capacity,
                "source_capacity_uom": "unknown",
                "target_initial_utilization": TARGET_INITIAL_UTILIZATION,
                "model_capacity_units": calibrated_capacity,
                "capacity_basis": "calibrated_from_selected_inventory_snapshot",
            }
        )
    warehouse_output.sort(key=lambda row: row["warehouse_name"])

    write_csv(DATASET_DIR / "demand_train.csv", train_rows, DEMAND_FIELDS)
    write_csv(
        DATASET_DIR / "demand_validation.csv",
        validation_rows,
        DEMAND_FIELDS,
    )
    write_csv(
        DATASET_DIR / "demand_forecast_input.csv",
        forecast_input_rows,
        FORECAST_INPUT_FIELDS,
    )
    write_csv(
        DATASET_DIR / "demand_forecast_actual.csv",
        forecast_actual_rows,
        DEMAND_FIELDS,
    )
    write_csv(
        DATASET_DIR / "inventory_snapshot.csv",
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
    write_csv(
        DATASET_DIR / "warehouse_capacity.csv",
        warehouse_output,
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
    write_csv(
        DATASET_DIR / "planning_assumptions.csv",
        planning_assumptions,
        (
            "category",
            "category_name_zh",
            "warehouse_id",
            "warehouse_name",
            "avg_retail_price",
            "unit_purchase_cost",
            "holding_cost_per_unit_week",
            "stockout_cost_per_unit",
            "fixed_order_cost",
            "moq_units",
            "lead_time_weeks",
            "service_level",
            "z_score",
        ),
    )

    nonzero_rows = sum(1 for row in all_demand_rows if row["demand_units"] > 0)
    manifest = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "generator": "data-planning/build_planning_dataset.py",
        "scenario": "actual_inventory",
        "source_database": "data/demo/fiction-retail.db",
        "grain": "category x warehouse x complete ISO-style Monday week",
        "demand_definition": "SUM(order_items.quantity) for delivered orders",
        "week_start": WEEK_START.isoformat(),
        "week_end": FORECAST_END.isoformat(),
        "week_count": len(weeks),
        "series_count": expected_series,
        "selected_categories": list(SELECTED_CATEGORIES),
        "selected_warehouses": [
            {
                "warehouse_id": row["warehouse_id"],
                "warehouse_name": row["warehouse_name"],
                "city": row["city"],
                "country": row["country"],
            }
            for row in warehouse_output
        ],
        "splits": {
            "train": {
                "start": WEEK_START.isoformat(),
                "end": TRAIN_END.isoformat(),
                "weeks": 52,
                "rows": len(train_rows),
            },
            "validation": {
                "start": (TRAIN_END + timedelta(days=1)).isoformat(),
                "end": VALIDATION_END.isoformat(),
                "weeks": 13,
                "rows": len(validation_rows),
            },
            "forecast": {
                "start": (VALIDATION_END + timedelta(days=1)).isoformat(),
                "end": FORECAST_END.isoformat(),
                "weeks": 4,
                "rows": len(forecast_actual_rows),
            },
        },
        "non_zero_demand_rows": nonzero_rows,
        "non_zero_demand_pct": round(nonzero_rows / len(all_demand_rows) * 100, 2),
        "planning_assumptions": {
            "purchase_cost_rule": "60% of category average retail price",
            "weekly_holding_rate": "0.25% of unit purchase cost",
            "stockout_cost_rule": "2x unit purchase cost",
            "fixed_order_cost": 100.0,
            "moq_units": 10,
            "lead_time_weeks": 1,
            "service_level": SERVICE_LEVEL,
            "z_score": Z_SCORE_95,
        },
        "capacity_model": {
            "source_capacity_uom": "unknown",
            "source_capacity_used_for_constraint": False,
            "target_initial_utilization": TARGET_INITIAL_UTILIZATION,
            "basis": (
                "model_capacity_units is calibrated from the selected-category "
                "on-hand inventory snapshot so optimization uses one unit basis"
            ),
        },
    }
    (DATASET_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(actual_counts, ensure_ascii=False))
    print(f"series={expected_series}, weeks={len(weeks)}")
    print(f"non_zero_demand={nonzero_rows}/{len(all_demand_rows)}")
    print(f"output={DATASET_DIR}")


if __name__ == "__main__":
    main()
