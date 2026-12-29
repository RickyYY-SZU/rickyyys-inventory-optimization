"""Final engineering inventory scenarios using the frozen V2.1 forecast and CP-SAT.

No forecasting model is trained here.  The only optimizer is the existing
deterministic CP-SAT function from the frozen V2.1 inventory module.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = Path(__file__).resolve().parent
RETAIL = ROOT / "retail_stocks"
PANEL = RETAIL / "prepared" / "weekly_panel.parquet"
PREDICTIONS = (
    ROOT
    / "v21"
    / "retail_stocks"
    / "probability_v21_predictions.parquet"
)
V21_INVENTORY = ROOT / "v21" / "retail_stocks"
sys.path.insert(0, str(V21_INVENTORY))
from run_inventory_closed_loop_v21 import (  # noqa: E402
    project_policy,
    raw_classical_orders,
    solve_cp_sat,
)

SEED = 42
HORIZON = 4
LEAD_TIME = 1
MOQ = 5
HOLDING_RATE = 0.01
SHORTAGE_MULTIPLIER = 2.0
STORES = 3
PAIRS_PER_STORE = 12

# These parameters are fixed before looking at the results.
SCENARIOS = {
    "normal_inventory": {
        "initial_forecast_weeks": 2.0,
        "capacity_extra_forecast_weeks": 4.0,
        "budget_scale": 1.25,
        "evaluation_demand": "observed_weeks_43_46",
    },
    "low_inventory": {
        "initial_forecast_weeks": 0.5,
        "capacity_extra_forecast_weeks": 4.0,
        "budget_scale": 1.25,
        "evaluation_demand": "observed_weeks_43_46",
    },
    "high_inventory": {
        "initial_forecast_weeks": 4.0,
        "capacity_extra_forecast_weeks": 4.0,
        "budget_scale": 1.25,
        "evaluation_demand": "observed_weeks_43_46",
    },
    "budget_constrained": {
        "initial_forecast_weeks": 2.0,
        "capacity_extra_forecast_weeks": 4.0,
        "budget_mode": "one_cheapest_product_moq_per_store",
        "evaluation_demand": "observed_weeks_43_46",
    },
    "capacity_constrained": {
        "initial_forecast_weeks": 2.0,
        "capacity_mode": "existing_initial_inventory_only",
        "budget_scale": 1.25,
        "evaluation_demand": "observed_weeks_43_46",
    },
    "demand_surge_50pct": {
        "initial_forecast_weeks": 2.0,
        "capacity_extra_forecast_weeks": 4.0,
        "budget_scale": 1.25,
        "evaluation_demand": "independent_simulated_1p5x_forecast",
        "surge_multiplier": 1.5,
    },
}


def clean(value):
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def round_half_up(values):
    return np.floor(np.asarray(values, dtype=float) + 0.5).astype(int)


def allocate_initial_inventory(weekly_forecast, store_for_item, weeks):
    """Allocate a store-level target proportionally with largest remainders."""
    initial = np.zeros(len(weekly_forecast), dtype=int)
    for store in sorted(set(store_for_item)):
        indices = [
            idx
            for idx, item_store in enumerate(store_for_item)
            if item_store == store
        ]
        rates = weekly_forecast[indices].astype(float)
        target = int(math.floor(float(rates.sum()) * weeks + 0.5))
        if target <= 0 or rates.sum() <= 0:
            continue
        raw = rates / rates.sum() * target
        units = np.floor(raw).astype(int)
        remaining = target - int(units.sum())
        remainders = raw - units
        order = np.argsort(-remainders, kind="stable")
        for position in order[:remaining]:
            units[position] += 1
        for position, item_index in enumerate(indices):
            initial[item_index] = units[position]
    return initial


def load_selected_data():
    if not PANEL.exists():
        raise FileNotFoundError(
            f"{PANEL} is missing. Restore the raw Retail Stocks data and run "
            "benchmarks/retail_stocks/build_panel.py before this frozen experiment."
        )
    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL}')").fetchdf()
    predictions = con.execute(
        f"""
        select store_id, product_no, horizon, conditional_mean
        from read_parquet('{PREDICTIONS}')
        where origin_week = 42
        """
    ).fetchdf()

    known31 = (
        panel[panel["week_index"].between(31, 42)]
        .groupby(["store_id", "product_no"])[
            "target_gross_units_uncensored"
        ]
        .count()
        .rename("known31_42")
        .reset_index()
    )
    known43 = (
        panel[panel["week_index"].between(43, 46)]
        .groupby(["store_id", "product_no"])[
            "target_gross_units_uncensored"
        ]
        .count()
        .rename("known43_46")
        .reset_index()
    )
    training = (
        panel[panel["week_index"].between(13, 42)]
        .groupby(["store_id", "product_no"])[
            "target_gross_units_uncensored"
        ]
        .sum()
        .rename("training_units")
        .reset_index()
    )
    eligibility = (
        training.merge(known31, on=["store_id", "product_no"])
        .merge(known43, on=["store_id", "product_no"])
    )
    store_ranking = (
        eligibility[eligibility["known31_42"] == 12]
        .groupby("store_id", as_index=False)
        .agg(
            eligible_pairs=("product_no", "nunique"),
            training_units=("training_units", "sum"),
        )
        .query("eligible_pairs >= 8")
        .sort_values(
            ["training_units", "store_id"], ascending=[False, True]
        )
    )
    selected_stores = store_ranking.head(STORES)["store_id"].tolist()
    selected = (
        eligibility[
            eligibility["store_id"].isin(selected_stores)
            & (eligibility["known31_42"] == 12)
            & (eligibility["known43_46"] == 4)
        ]
        # Ranking uses only training demand.  Weeks 43-46 are an inventory
        # coverage mask so missing observed demand is never called zero.
        .sort_values(
            ["store_id", "training_units", "product_no"],
            ascending=[True, False, True],
        )
        .groupby("store_id", group_keys=False)
        .head(PAIRS_PER_STORE)
        .sort_values(["store_id", "product_no"])
        .reset_index(drop=True)
    )

    forecast = np.zeros((len(selected), HORIZON), dtype=float)
    index = {
        (row.store_id, row.product_no): idx
        for idx, row in selected.iterrows()
    }
    for row in predictions.itertuples(index=False):
        key = (row.store_id, row.product_no)
        if key in index:
            forecast[index[key], int(row.horizon) - 1] = float(
                row.conditional_mean
            )
    if not np.isfinite(forecast).all():
        raise ValueError("Frozen prediction coverage is incomplete")

    actual = np.zeros((len(selected), HORIZON), dtype=int)
    selected_panel = panel.merge(
        selected[["store_id", "product_no"]],
        on=["store_id", "product_no"],
        how="inner",
    )
    actual_pivot = (
        selected_panel[selected_panel["week_index"].between(43, 46)]
        .pivot(
            index=["store_id", "product_no"],
            columns="week_index",
            values="target_gross_units_uncensored",
        )
        .reindex(
            pd.MultiIndex.from_frame(
                selected[["store_id", "product_no"]]
            ),
            columns=range(43, 47),
        )
        .to_numpy(dtype=float)
    )
    actual[:] = actual_pivot.astype(int)

    cost_rows = (
        selected_panel[selected_panel["week_index"].between(13, 42)]
        .groupby(["store_id", "product_no"], as_index=False)
        .agg(
            unit_cost=("avg_unit_cost_price", "median"),
            unit_price=("avg_unit_selling_price", "median"),
        )
        .set_index(["store_id", "product_no"])
        .reindex(
            pd.MultiIndex.from_frame(
                selected[["store_id", "product_no"]]
            )
        )
        .reset_index()
    )
    selected = selected.merge(
        cost_rows, on=["store_id", "product_no"], how="left", validate="one_to_one"
    )
    selected["unit_cost"] = (
        selected["unit_cost"]
        .fillna(selected["unit_cost"].median())
        .clip(lower=0.01)
    )
    selected["unit_price"] = (
        selected["unit_price"]
        .fillna(selected["unit_price"].median())
        .clip(lower=0.01)
    )
    return {
        "pairs": selected,
        "forecast": forecast,
        "actual": actual,
        "selected_stores": selected_stores,
        "store_ranking": store_ranking.head(10),
    }


def scenario_environment(data, name, parameters):
    pairs = data["pairs"]
    forecast = data["forecast"]
    unit_cost = pairs["unit_cost"].to_numpy(dtype=float)
    holding = unit_cost * HOLDING_RATE
    shortage = unit_cost * SHORTAGE_MULTIPLIER
    store_for_item = pairs["store_id"].tolist()
    stores = sorted(set(store_for_item))
    # Mean of the four frozen weekly predictions is the item's weekly rate.
    weekly_forecast = forecast.mean(axis=1)

    initial = allocate_initial_inventory(
        weekly_forecast,
        store_for_item,
        parameters["initial_forecast_weeks"],
    )
    capacity = {}
    budget = {}
    for store in stores:
        mask = pairs["store_id"].to_numpy() == store
        initial_total = int(initial[mask].sum())
        store_weekly_forecast = float(weekly_forecast[mask].sum())
        if parameters.get("capacity_mode") == "existing_initial_inventory_only":
            capacity[store] = max(1, initial_total)
        else:
            capacity[store] = max(
                10,
                int(
                    math.ceil(
                        (
                            initial_total
                            + store_weekly_forecast
                            * parameters["capacity_extra_forecast_weeks"]
                        )
                        / 10
                    )
                    * 10
                ),
            )
        if parameters.get("budget_mode") == "one_cheapest_product_moq_per_store":
            budget[store] = float(
                math.ceil(float(unit_cost[mask].min()) * MOQ)
            )
        else:
            needed_cost = float(
                np.sum(
                    unit_cost[mask]
                    * np.maximum(
                        MOQ,
                        np.ceil(forecast[mask].sum(axis=1)).astype(int),
                    )
                )
            )
            budget[store] = max(
                50.0,
                math.ceil(
                    needed_cost * parameters["budget_scale"] / 50.0
                )
                * 50.0,
            )
    deterministic_demand = round_half_up(forecast)[None, :, :]
    if parameters["evaluation_demand"] == "independent_simulated_1p5x_forecast":
        evaluation_demand = round_half_up(
            forecast * parameters["surge_multiplier"]
        )[None, :, :]
    else:
        evaluation_demand = data["actual"][None, :, :]
    return {
        "initial": initial,
        "capacity": capacity,
        "budget": budget,
        "unit_cost": unit_cost,
        "holding": holding,
        "shortage": shortage,
        "stores": stores,
        "store_for_item": store_for_item,
        "deterministic_demand": deterministic_demand,
        "evaluation_demand": evaluation_demand,
    }


def plan_cp_sat(data, env):
    started = time.perf_counter()
    orders, metadata = solve_cp_sat(
        scenarios=env["deterministic_demand"],
        initial=env["initial"],
        unit_cost=env["unit_cost"],
        holding_cost=env["holding"],
        shortage_cost=env["shortage"],
        capacity=env["capacity"],
        budget=env["budget"],
        store_for_item=env["store_for_item"],
        pairs=data["pairs"],
        # The supplementary model uses economic shortage cost rather than an
        # additional hard service constraint, matching the requested scope.
        service_level=0.0,
        risk_weight=0.0,
        lead_time=LEAD_TIME,
        moq=MOQ,
        time_limit=20.0,
    )
    elapsed = time.perf_counter() - started
    if orders is None:
        raise RuntimeError(f"Deterministic CP-SAT failed: {metadata}")
    return orders, {**metadata, "planning_wall_time_seconds": clean(elapsed)}


def plan_base_stock(data, env):
    started = time.perf_counter()
    _, raw_base_stock = raw_classical_orders(
        data["forecast"],
        env["deterministic_demand"],
        env["initial"],
        env["shortage"],
        env["holding"],
    )
    # Worst-case zero sales is a non-leaky capacity guarantee: for nonnegative
    # demand, it bounds the maximum possible ending stock under arrivals.
    projection_scenarios = np.concatenate(
        [env["deterministic_demand"], np.zeros_like(env["deterministic_demand"])],
        axis=0,
    )
    orders, metadata = project_policy(
        raw_base_stock,
        scenarios=projection_scenarios,
        initial=env["initial"],
        unit_cost=env["unit_cost"],
        capacity=env["capacity"],
        budget=env["budget"],
        store_for_item=env["store_for_item"],
        lead_time=LEAD_TIME,
        moq=MOQ,
    )
    elapsed = time.perf_counter() - started
    return orders, {**metadata, "planning_wall_time_seconds": clean(elapsed)}


def evaluate_plan(
    orders,
    demand,
    initial,
    unit_cost,
    holding,
    shortage,
    capacity,
    budget,
    store_for_item,
):
    demand = demand[0]
    item_count, horizon = demand.shape
    inventory = initial.astype(int).copy()
    purchase_cost = 0.0
    holding_cost = 0.0
    shortage_cost = 0.0
    sold_units = 0
    demand_units = 0
    capacity_violation = 0
    budget_violation = 0.0
    moq_violation = 0
    average_inventory = 0.0
    for period in range(horizon):
        arrivals = (
            orders[:, period - LEAD_TIME]
            if period >= LEAD_TIME
            else np.zeros(item_count, dtype=int)
        )
        period_orders = orders[:, period]
        purchase_cost += float(np.sum(period_orders * unit_cost))
        if period + LEAD_TIME < horizon:
            moq_violation += int(
                np.sum((period_orders > 0) & (period_orders < MOQ))
            )
            for store in sorted(set(store_for_item)):
                items = [
                    idx
                    for idx in range(item_count)
                    if store_for_item[idx] == store
                ]
                spend = float(
                    np.sum(period_orders[items] * unit_cost[items])
                )
                budget_violation += max(0.0, spend - budget[store])
        available = inventory + arrivals
        sold = np.minimum(available, demand[:, period])
        lost = demand[:, period] - sold
        inventory = available - sold
        demand_units += int(demand[:, period].sum())
        sold_units += int(sold.sum())
        holding_cost += float(np.sum(inventory * holding))
        shortage_cost += float(np.sum(lost * shortage))
        average_inventory += float(inventory.mean())
        for store in sorted(set(store_for_item)):
            items = [
                idx
                for idx in range(item_count)
                if store_for_item[idx] == store
            ]
            capacity_violation += max(
                0, int(inventory[items].sum()) - capacity[store]
            )
    total_cost = purchase_cost + holding_cost + shortage_cost
    return {
        "total_cost": clean(total_cost),
        "purchase_cost": clean(purchase_cost),
        "holding_cost": clean(holding_cost),
        "shortage_cost": clean(shortage_cost),
        "fill_rate": clean(sold_units / max(1, demand_units)),
        "order_units": int(orders.sum()),
        "capacity_violation_units": int(capacity_violation),
        "budget_violation_cost": clean(budget_violation),
        "moq_violation_lines": int(moq_violation),
        "average_inventory": clean(average_inventory / horizon),
    }


def main():
    data = load_selected_data()
    results = {
        scenario: {}
        for scenario in SCENARIOS
    }
    metadata = {}
    plan_rows = []
    evaluation_label = {}
    for scenario_name, parameters in SCENARIOS.items():
        env = scenario_environment(data, scenario_name, parameters)
        cp_orders, cp_meta = plan_cp_sat(data, env)
        base_orders, base_meta = plan_base_stock(data, env)
        no_reorder = np.zeros_like(cp_orders)
        methods = {
            "Deterministic_CP_SAT": (cp_orders, cp_meta),
            "Constrained_BaseStock": (base_orders, base_meta),
            "No_Reorder": (
                no_reorder,
                {
                    "status": "DIAGNOSTIC_REFERENCE",
                    "planning_wall_time_seconds": 0.0,
                },
            ),
        }
        for method, (orders, method_meta) in methods.items():
            metrics = evaluate_plan(
                orders,
                env["evaluation_demand"],
                env["initial"],
                env["unit_cost"],
                env["holding"],
                env["shortage"],
                env["capacity"],
                env["budget"],
                env["store_for_item"],
            )
            results[scenario_name][method] = {
                **metrics,
                "solver_status": method_meta.get(
                    "status",
                    method_meta.get("feasible", False),
                ),
                "solve_time_seconds": method_meta[
                    "planning_wall_time_seconds"
                ],
            }
            for item_index, row in data["pairs"].iterrows():
                for period in range(HORIZON):
                    plan_rows.append(
                        {
                            "scenario": scenario_name,
                            "method": method,
                            "store_id": row["store_id"],
                            "product_no": row["product_no"],
                            "period": period + 1,
                            "order_units": int(orders[item_index, period]),
                        }
                    )
        metadata[scenario_name] = {
            "parameters": parameters,
            "initial_inventory_units": int(env["initial"].sum()),
            "capacity_by_store": env["capacity"],
            "budget_by_store": env["budget"],
            "forecast_demand_units": int(
                env["deterministic_demand"].sum()
            ),
            "evaluation_demand_units": int(env["evaluation_demand"].sum()),
            "cp_sat_model": cp_meta,
            "base_stock_projection": base_meta,
        }
        evaluation_label[scenario_name] = parameters["evaluation_demand"]

    validation = {
        "all_cp_sat_optimal": all(
            results[scenario]["Deterministic_CP_SAT"]["solver_status"]
            in {"OPTIMAL", "FEASIBLE"}
            for scenario in SCENARIOS
        ),
        "all_capacity_budget_moq_violations_zero": all(
            metrics["capacity_violation_units"] == 0
            and metrics["budget_violation_cost"] == 0
            and metrics["moq_violation_lines"] == 0
            for scenario_results in results.values()
            for metrics in scenario_results.values()
        ),
        "forecast_models_retrained": False,
        "fixed_random_seed": SEED,
    }
    if not all(
        validation[key]
        for key in (
            "all_cp_sat_optimal",
            "all_capacity_budget_moq_violations_zero",
        )
    ):
        raise AssertionError(f"Inventory scenario validation failed: {validation}")

    result = {
        "version": "v2.1-final-inventory-supplement",
        "seed": SEED,
        "algorithm_boundary": (
            "No model is trained or tuned. Deterministic CP-SAT and Base-stock "
            "call the frozen V2.1 implementations. CVaR remains historical only."
        ),
        "selection": {
            "stores": data["selected_stores"],
            "pair_count": len(data["pairs"]),
            "rule": (
                "Top 3 stores by weeks 13-42 demand; up to 12 products per store "
                "ranked by training demand among pairs with complete inventory "
                "coverage in weeks 31-42 and 43-46."
            ),
            "store_ranking_top10": data["store_ranking"].to_dict(
                orient="records"
            ),
        },
        "fixed_parameters": {
            "forecast_source": (
                "benchmarks/v21/retail_stocks/probability_v21_predictions.parquet "
                "(conditional_mean, origin_week=42)"
            ),
            "horizon_weeks": HORIZON,
            "lead_time_weeks": LEAD_TIME,
            "moq_units": MOQ,
            "holding_cost_rate": HOLDING_RATE,
            "shortage_cost_multiplier": SHORTAGE_MULTIPLIER,
            "demand_rounding": "floor(forecast + 0.5)",
            "random_seed": SEED,
        },
        "scenarios": SCENARIOS,
        "evaluation_data": evaluation_label,
        "results": results,
        "scenario_metadata": metadata,
        "validation": validation,
        "data_boundaries": {
            "observed_evaluation": (
                "Uncensored Retail Stocks targets in weeks 43-46. These weeks "
                "were inspected in V2/V2.1 and are not a fresh blind test."
            ),
            "demand_surge": (
                "Independent simulated evaluation demand = round(1.5 × frozen "
                "forecast). It is a forecast-bias stress test, not observed sales."
            ),
            "simulated_inventory": (
                "Initial inventory and capacities are scenario assumptions derived "
                "from the frozen forecast. Costs come from training medians; "
                "holding and shortage costs are simulated assumptions."
            ),
        },
    }
    (OUT / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(plan_rows).to_csv(
        OUT / "plan_samples.csv", index=False, encoding="utf-8-sig"
    )
    metric_rows = []
    for scenario, methods in results.items():
        for method, metrics in methods.items():
            metric_rows.append(
                {"scenario": scenario, "method": method, **metrics}
            )
    pd.DataFrame(metric_rows).to_csv(
        OUT / "scenario_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
