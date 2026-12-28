"""Build a compact M5 planning scenario in the analytics-agent CSV schema."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path(__file__).resolve().parents[1] / "m5-raw"
EXTRACTED_DIR = RAW_DIR / "extracted"
OUTPUT_DIR = Path(__file__).resolve().parent / "data"
M5_SOURCE_COMMIT = "33090f331d6ea4dd69714bb46a3c438fa4a9883d"
TRAIN_WEEKS = 217
VALIDATION_WEEKS = 52
TEST_WEEKS = 4
INITIAL_COVERAGE_WEEKS = 2.0
SERVICE_LEVEL = 0.95
Z_SCORE = 1.6449


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    calendar = pd.read_csv(RAW_DIR / "calendar.csv", dtype={"d": str})
    calendar["d_num"] = calendar["d"].str.removeprefix("d_").astype(int)

    sales_path = EXTRACTED_DIR / "sales_train_validation.csv"
    probe = pd.read_csv(sales_path, nrows=1)
    day_columns = [column for column in probe.columns if column.startswith("d_")]
    dtypes = {
        "id": "string",
        "item_id": "string",
        "dept_id": "string",
        "cat_id": "string",
        "store_id": "string",
        "state_id": "string",
        **{column: "uint16" for column in day_columns},
    }
    sales = pd.read_csv(sales_path, dtype=dtypes)

    completed_days = (len(day_columns) // 7) * 7
    complete_weeks = completed_days // 7
    expected_complete_weeks = TRAIN_WEEKS + VALIDATION_WEEKS + TEST_WEEKS
    if complete_weeks != expected_complete_weeks:
        raise ValueError(
            f"Expected {expected_complete_weeks} complete weeks, found {complete_weeks}"
        )
    day_columns = day_columns[:completed_days]

    calendar_subset = calendar[calendar["d_num"] <= completed_days].copy()
    calendar_subset["_week_id"] = calendar_subset["wm_yr_wk"].astype(int)
    week_groups = list(
        calendar_subset.groupby("_week_id", sort=True)
    )
    if any(len(group) != 7 for _, group in week_groups):
        raise ValueError("M5 calendar contains an incomplete week in the selected range")
    week_starts = [str(group["date"].iloc[0]) for _, group in week_groups]

    # The department/store subset must be selected without seeing validation or test sales.
    training_day_columns = day_columns[: TRAIN_WEEKS * 7]
    total_units = sales[training_day_columns].sum(axis=1)
    top_departments = (
        sales.assign(_total_units=total_units)
        .groupby("dept_id")["_total_units"]
        .sum()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )
    top_stores = (
        sales.assign(_total_units=total_units)
        .groupby("store_id")["_total_units"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )
    selected = sales[
        sales["dept_id"].isin(top_departments) & sales["store_id"].isin(top_stores)
    ].reset_index(drop=True)
    if len(selected) < 100:
        raise ValueError("Unexpectedly small M5 selection")

    daily_values = selected[day_columns].to_numpy(dtype=np.uint16)
    grouped_days = daily_values.reshape(len(selected), complete_weeks, 7)
    weekly_units_by_item = grouped_days.sum(axis=2, dtype=np.int32)
    weekly_active_item_days = (grouped_days > 0).sum(axis=2, dtype=np.int16)

    grouped_units: dict[tuple[str, str], np.ndarray] = {}
    grouped_activity: dict[tuple[str, str], np.ndarray] = {}
    for (department, store), indexes in selected.groupby(
        ["dept_id", "store_id"], sort=True
    ).groups.items():
        positions = np.fromiter(indexes, dtype=np.int64)
        grouped_units[(department, store)] = weekly_units_by_item[positions].sum(axis=0)
        grouped_activity[(department, store)] = weekly_active_item_days[positions].sum(
            axis=0
        )

    if len(grouped_units) != 30:
        raise ValueError(f"Expected 30 M5 series, found {len(grouped_units)}")

    demand_fields = [
        "week_start",
        "category",
        "category_name_zh",
        "warehouse_id",
        "warehouse_name",
        "city",
        "country",
        "demand_units",
        "order_count",
    ]
    demand_rows: list[dict[str, object]] = []
    train_rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    forecast_rows: list[dict[str, object]] = []
    forecast_input_rows: list[dict[str, object]] = []
    series_records: list[dict[str, object]] = []
    for (department, store), values in sorted(grouped_units.items()):
        activity = grouped_activity[(department, store)]
        state = str(
            selected.loc[
                (selected["dept_id"] == department) & (selected["store_id"] == store),
                "state_id",
            ].iloc[0]
        )
        for week_index, week_start in enumerate(week_starts):
            base_row = {
                "week_start": week_start,
                "category": department,
                "category_name_zh": department,
                "warehouse_id": store,
                "warehouse_name": f"M5 Store {store}",
                "city": state,
                "country": "USA",
            }
            demand_row = {
                **base_row,
                "demand_units": int(values[week_index]),
                "order_count": int(activity[week_index]),
            }
            demand_rows.append(demand_row)
            if week_index < TRAIN_WEEKS:
                train_rows.append(demand_row)
            elif week_index < TRAIN_WEEKS + VALIDATION_WEEKS:
                validation_rows.append(demand_row)
            else:
                forecast_rows.append(demand_row)
            if week_index >= TRAIN_WEEKS + VALIDATION_WEEKS:
                forecast_input_rows.append(base_row)
        series_records.append(
            {
                "category": department,
                "warehouse_id": store,
                "state": state,
                "values": values,
            }
        )

    demand_frame = pd.DataFrame(demand_rows, columns=demand_fields)
    train_frame = pd.DataFrame(train_rows, columns=demand_fields)
    validation_frame = pd.DataFrame(validation_rows, columns=demand_fields)
    forecast_frame = pd.DataFrame(forecast_rows, columns=demand_fields)
    input_frame = pd.DataFrame(forecast_input_rows)

    demand_frame.to_csv(OUTPUT_DIR / "demand_full.csv", index=False, encoding="utf-8-sig")
    train_frame.to_csv(OUTPUT_DIR / "demand_train.csv", index=False, encoding="utf-8-sig")
    validation_frame.to_csv(
        OUTPUT_DIR / "demand_validation.csv", index=False, encoding="utf-8-sig"
    )
    input_frame.to_csv(
        OUTPUT_DIR / "demand_forecast_input.csv", index=False, encoding="utf-8-sig"
    )
    forecast_frame.to_csv(
        OUTPUT_DIR / "demand_forecast_actual.csv", index=False, encoding="utf-8-sig"
    )

    selected_items = selected[["item_id", "dept_id"]].drop_duplicates()
    selected_item_ids = set(selected_items["item_id"].astype(str))
    last_known_week = int(week_groups[TRAIN_WEEKS + VALIDATION_WEEKS - 1][0])
    price_sums: dict[tuple[str, str], float] = {}
    price_counts: dict[tuple[str, str], int] = {}
    for prices in pd.read_csv(
        EXTRACTED_DIR / "sell_prices.csv",
        usecols=["store_id", "item_id", "wm_yr_wk", "sell_price"],
        dtype={
            "store_id": "string",
            "item_id": "string",
            "wm_yr_wk": "int64",
            "sell_price": "float32",
        },
        chunksize=500_000,
    ):
        prices = prices[
            prices["store_id"].isin(top_stores)
            & prices["item_id"].isin(selected_item_ids)
            & (prices["wm_yr_wk"] <= last_known_week)
        ]
        if prices.empty:
            continue
        prices = prices.merge(selected_items, on="item_id", how="left")
        grouped = prices.groupby(["dept_id", "store_id"])["sell_price"].agg(["sum", "count"])
        for (department, store), row in grouped.iterrows():
            key = (str(department), str(store))
            price_sums[key] = price_sums.get(key, 0.0) + float(row["sum"])
            price_counts[key] = price_counts.get(key, 0) + int(row["count"])

    inventory_rows: list[dict[str, object]] = []
    assumption_rows: list[dict[str, object]] = []
    warehouse_totals: dict[str, dict[str, float]] = {}
    for record in series_records:
        department = str(record["category"])
        store = str(record["warehouse_id"])
        state = str(record["state"])
        values = np.asarray(record["values"], dtype=np.float64)
        trailing_13 = values[-17:-TEST_WEEKS]
        weekly_mean = float(trailing_13.mean())
        safety_stock = math.ceil(Z_SCORE * float(trailing_13.std(ddof=1)))
        initial_inventory = max(1, math.ceil(INITIAL_COVERAGE_WEEKS * weekly_mean) + safety_stock)
        key = (department, store)
        average_price = price_sums[key] / max(price_counts[key], 1)
        average_price = round(max(0.25, average_price), 2)
        purchase_cost = round(average_price * 0.60, 2)
        holding_cost = round(average_price * 0.0015, 4)
        stockout_cost = round(average_price * 1.20, 2)

        inventory_rows.append(
            {
                "category": department,
                "category_name_zh": department,
                "warehouse_id": store,
                "warehouse_name": f"M5 Store {store}",
                "on_hand_units": initial_inventory,
                "reserved_units": 0,
                "available_units": initial_inventory,
                "reorder_threshold_units": math.ceil(weekly_mean),
                "latest_restock_date": week_starts[
                    TRAIN_WEEKS + VALIDATION_WEEKS - 1
                ],
            }
        )
        assumption_rows.append(
            {
                "category": department,
                "category_name_zh": department,
                "warehouse_id": store,
                "warehouse_name": f"M5 Store {store}",
                "avg_retail_price": average_price,
                "unit_purchase_cost": purchase_cost,
                "holding_cost_per_unit_week": holding_cost,
                "stockout_cost_per_unit": stockout_cost,
                "fixed_order_cost": 100.0,
                "moq_units": 10,
                "lead_time_weeks": 1,
                "service_level": SERVICE_LEVEL,
                "z_score": Z_SCORE,
            }
        )
        totals = warehouse_totals.setdefault(store, {"initial": 0.0, "weekly_mean": 0.0})
        totals["initial"] += initial_inventory
        totals["weekly_mean"] += weekly_mean

    pd.DataFrame(inventory_rows).to_csv(
        OUTPUT_DIR / "inventory_snapshot.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(assumption_rows).to_csv(
        OUTPUT_DIR / "planning_assumptions.csv", index=False, encoding="utf-8-sig"
    )

    capacity_rows = []
    for store, totals in sorted(warehouse_totals.items()):
        capacity = math.ceil(totals["initial"] + totals["weekly_mean"] * (TEST_WEEKS + 1 + 2))
        capacity_rows.append(
            {
                "warehouse_id": store,
                "warehouse_name": f"M5 Store {store}",
                "city": next(
                    str(record["state"])
                    for record in series_records
                    if str(record["warehouse_id"]) == store
                ),
                "country": "USA",
                "source_capacity_value": capacity,
                "source_capacity_uom": "units",
                "target_initial_utilization": round(totals["initial"] / capacity, 4),
                "model_capacity_units": capacity,
                "capacity_basis": "m5_history_plus_documented_simulation_assumptions",
            }
        )
    pd.DataFrame(capacity_rows).to_csv(
        OUTPUT_DIR / "warehouse_capacity.csv", index=False, encoding="utf-8-sig"
    )

    manifest = {
        "generated_at_utc": "2026-12-28T00:00:00+00:00",
        "scenario": "simulated_inventory_from_m5_walmart_demand",
        "demand_source": "M5 Forecasting Accuracy weekly department x store sales",
        "source_repository": (
            "https://github.com/martinwaugh-hash/"
            "marketing-impact-on-forecast-accuracy"
        ),
        "source_commit": M5_SOURCE_COMMIT,
        "source_database": "M5 calendar.csv + sales_train_validation.csv + sell_prices.csv",
        "selected_departments": top_departments,
        "selected_stores": top_stores,
        "series_count": len(series_records),
        "warehouse_count": len(top_stores),
        "weekly_observations": complete_weeks,
        "train_weeks": TRAIN_WEEKS,
        "validation_weeks": VALIDATION_WEEKS,
        "test_weeks": TEST_WEEKS,
        "first_week": week_starts[0],
        "last_week": week_starts[-1],
        "inventory_design": {
            "initial_coverage_weeks": INITIAL_COVERAGE_WEEKS,
            "safety_stock_rule": "ceil(1.6449 * stdev(last 13 complete weekly demand values))",
            "lead_time_weeks": 1,
            "moq_units": 10,
            "service_level": SERVICE_LEVEL,
            "capacity_rule": "initial inventory + average weekly demand * (4 test + lead + 2 safety weeks)",
        },
        "notice": (
            "Demand and prices come from the M5 Walmart dataset. Inventory, costs, MOQ, "
            "lead time and capacity are explicit simulated planning assumptions."
        ),
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("output", OUTPUT_DIR)
    print("train_weeks", TRAIN_WEEKS, "validation_weeks", VALIDATION_WEEKS, "test_weeks", TEST_WEEKS)
    print("series", len(series_records))
    print("departments", top_departments)
    print("stores", top_stores)
    print("test_start", week_starts[TRAIN_WEEKS + VALIDATION_WEEKS], "test_end", week_starts[-1])
    print("train_rows", len(train_frame), "validation_rows", len(validation_frame), "test_rows", len(forecast_frame))
    print("initial_inventory_total", sum(row["on_hand_units"] for row in inventory_rows))
    print("capacity_total", sum(row["model_capacity_units"] for row in capacity_rows))


if __name__ == "__main__":
    main()
