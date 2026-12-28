"""Compare deterministic and risk-aware inventory policies on the same M5 scenario."""

from __future__ import annotations

import copy
import json
import math
import os
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
os.environ["PLANNING_DATA_DIR"] = str(DATA_DIR)
os.environ["PLANNING_SIM_DATA_DIR"] = str(DATA_DIR)

from analytics_agent.planning.data import (  # noqa: E402
    load_assumptions,
    load_capacity,
    load_demand_split,
    load_inventory,
)
from analytics_agent.planning.optimization import optimize_inventory  # noqa: E402
from analytics_agent.planning.probabilistic import probability_forecast  # noqa: E402
from analytics_agent.planning.stochastic import make_scenarios, risk_optimize  # noqa: E402


def orders_from_baseline(result: dict) -> dict[tuple[str, str], list[int]]:
    grouped: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for row in result["plan"]:
        grouped[(row["category"], row["warehouse_id"])].append(
            (row["week_start"], int(row["order_units"]))
        )
    return {
        key: [value for _, value in sorted(values)]
        for key, values in grouped.items()
    }


def orders_from_risk(result: dict) -> dict[tuple[str, str], list[int]]:
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for row in result.get("orders", []):
        grouped[(row["category"], row["warehouse_id"])].append(
            (int(row["week"]), int(row["order_units"]))
        )
    return {
        key: [value for _, value in sorted(values)]
        for key, values in grouped.items()
    }


def evaluate_policy(
    orders: dict[tuple[str, str], list[int]],
    demands: dict[tuple[str, str], list[int]],
    initial: dict[tuple[str, str], int],
    assumptions: dict[tuple[str, str], dict],
    capacity: dict[str, int],
    other_stock: dict[str, int],
) -> dict:
    inventory = dict(initial)
    horizon = len(next(iter(demands.values())))
    occupancy: dict[tuple[int, str], int] = defaultdict(int)
    totals = {
        "demand": 0,
        "lost": 0,
        "purchase_cost": 0.0,
        "fixed_order_cost": 0.0,
        "holding_cost": 0.0,
        "stockout_cost": 0.0,
        "order_units": 0,
        "order_events": 0,
        "capacity_violation_units": 0,
        "stockout_weeks": 0,
    }
    per_series: dict[tuple[str, str], dict[str, int]] = {}
    for key, demand_values in demands.items():
        assumption = assumptions[key]
        lead = int(assumption["lead_time_weeks"])
        series_lost = 0
        series_demand = 0
        series_stockout_weeks = 0
        for t, demand in enumerate(demand_values):
            order_units = orders[key][t]
            arrival = orders[key][t - lead] if t >= lead else 0
            available = inventory[key] + arrival
            lost = max(0, demand - available)
            inventory[key] = max(0, available - demand)
            occupancy[(t, key[1])] += inventory[key]
            totals["demand"] += demand
            totals["lost"] += lost
            totals["order_units"] += order_units
            totals["purchase_cost"] += order_units * float(assumption["unit_purchase_cost"])
            if order_units:
                totals["fixed_order_cost"] += float(assumption["fixed_order_cost"])
                totals["order_events"] += 1
            totals["holding_cost"] += inventory[key] * float(
                assumption["holding_cost_per_unit_week"]
            )
            totals["stockout_cost"] += lost * float(assumption["stockout_cost_per_unit"])
            if lost:
                totals["stockout_weeks"] += 1
            series_lost += lost
            series_demand += demand
            series_stockout_weeks += int(lost > 0)
        per_series[key] = {
            "demand": series_demand,
            "lost": series_lost,
            "fill_rate": 1 - series_lost / max(1, series_demand),
            "stockout_weeks": series_stockout_weeks,
        }
    for warehouse in capacity:
        for week in range(horizon):
            totals["capacity_violation_units"] += max(
                0,
                occupancy[(week, warehouse)]
                + other_stock.get(warehouse, 0)
                - capacity[warehouse],
            )
    total_cost = (
        totals["purchase_cost"]
        + totals["fixed_order_cost"]
        + totals["holding_cost"]
        + totals["stockout_cost"]
    )
    totals["fill_rate"] = 1 - totals["lost"] / max(1, totals["demand"])
    totals["minimum_series_fill_rate"] = min(
        row["fill_rate"] for row in per_series.values()
    )
    totals["total_cost"] = total_cost
    totals["per_series"] = per_series
    return totals


def demand_dict(rows: list[dict]) -> dict[tuple[str, str], list[int]]:
    grouped: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for row in rows:
        grouped[(row["category"], row["warehouse_id"])].append(
            (row["week_start"], int(row["demand_units"]))
        )
    return {
        key: [value for _, value in sorted(values)]
        for key, values in grouped.items()
    }


def common_scenario_metrics(
    plans: dict[str, dict[tuple[str, str], list[int]]],
    scenarios: list[dict[tuple[str, str], list[int]]],
    initial: dict[tuple[str, str], int],
    assumptions: dict[tuple[str, str], dict],
    capacity: dict[str, int],
    other_stock: dict[str, int],
) -> dict:
    output = {}
    for policy, orders in plans.items():
        metrics = [
            evaluate_policy(orders, demand, initial, assumptions, capacity, other_stock)
            for demand in scenarios
        ]
        costs = sorted(item["total_cost"] for item in metrics)
        cvar_index = max(0, math.ceil(0.9 * len(costs)) - 1)
        cvar_90 = costs[cvar_index] + (
            sum(max(0, cost - costs[cvar_index]) for cost in costs)
            / (0.1 * len(costs))
        )
        output[policy] = {
            "scenario_count": len(metrics),
            "mean_cost": sum(costs) / len(costs),
            "worst_cost": max(costs),
            "empirical_cvar_90": cvar_90,
            "mean_lost_units": sum(item["lost"] for item in metrics) / len(metrics),
            "mean_fill_rate": sum(item["fill_rate"] for item in metrics) / len(metrics),
            "worst_fill_rate": min(item["fill_rate"] for item in metrics),
            "mean_required_order_units": sum(item["order_units"] for item in metrics)
            / len(metrics),
        }
    return output


def round_numbers(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_numbers(item) for item in value]
    return value


def main() -> None:
    baseline = optimize_inventory(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        target_weeks_of_supply=8,
        scenario="sim",
        time_limit_seconds=60,
    )
    upgrade_forecast = probability_forecast(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        scenario="sim",
    )
    risk = risk_optimize(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        scenario="sim",
        scenario_count=8,
        risk_weight=0.5,
        time_limit_seconds=60,
        seed=42,
    )

    if baseline.get("status") not in {"OPTIMAL", "FEASIBLE"}:
        raise RuntimeError(f"Baseline optimization failed: {baseline}")
    if risk.get("status") not in {"OPTIMAL", "FEASIBLE"}:
        result = {
            "baseline": {
                key: value
                for key, value in baseline.items()
                if key in {"status", "objective_cost", "operating_cost", "scenario"}
            },
            "risk_aware": risk,
            "comparison_possible": False,
        }
        (ROOT / "optimization_comparison.json").write_text(
            json.dumps(round_numbers(result), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(round_numbers(result), ensure_ascii=False, indent=2))
        return

    baseline_orders = orders_from_baseline(baseline)
    risk_orders = orders_from_risk(risk)
    inventory_rows = load_inventory("sim")
    assumption_rows = load_assumptions("sim")
    capacity_rows = load_capacity("sim")
    initial = {
        (row["category"], row["warehouse_id"]): int(row["available_units"])
        for row in inventory_rows
    }
    assumptions = {
        (row["category"], row["warehouse_id"]): row for row in assumption_rows
    }
    capacity = {
        row["warehouse_id"]: int(row["model_capacity_units"]) for row in capacity_rows
    }
    other_stock = defaultdict(int)
    selected_warehouses = set(capacity)
    for row in inventory_rows:
        if row["category"] not in {key[0] for key in initial}:
            continue
        other_stock[row["warehouse_id"]] += max(
            0, int(row["on_hand_units"]) - int(row["available_units"])
        )

    actual_demand = demand_dict(load_demand_split("forecast_actual", "sim"))
    normalized_scenarios = [
        {
            (category, warehouse): values
            for (category, warehouse), values in scenario.items()
        }
        for scenario in make_scenarios(upgrade_forecast, count=8, seed=42)
    ]
    resampled_scenarios = [
        {
            (category, warehouse): values
            for (category, warehouse), values in scenario.items()
        }
        for scenario in make_scenarios(upgrade_forecast, count=8, seed=43)
    ]
    plans = {"baseline_deterministic": baseline_orders, "risk_aware": risk_orders}

    actual_metrics = {
        name: evaluate_policy(
            orders,
            actual_demand,
            initial,
            assumptions,
            capacity,
            other_stock,
        )
        for name, orders in plans.items()
    }
    optimization_scenarios = common_scenario_metrics(
        plans,
        normalized_scenarios,
        initial,
        assumptions,
        capacity,
        other_stock,
    )
    resampled = common_scenario_metrics(
        plans,
        resampled_scenarios,
        initial,
        assumptions,
        capacity,
        other_stock,
    )

    result = {
        "protocol": {
            "dataset": "M5 Forecasting Accuracy (Walmart)",
            "horizon_weeks": 4,
            "test_period": "2016-03-26 to 2016-04-16",
            "series": 30,
            "service_level": 0.95,
            "lead_time_weeks": 1,
            "moq_units": 10,
            "risk_weight": 0.5,
            "scenario_count": 8,
        },
        "solver": {
            "baseline_status": baseline["status"],
            "baseline_planning_seconds_limit": 60,
            "risk_status": risk["status"],
            "risk_planning_seconds_limit": 60,
        },
        "realized_test_metrics": actual_metrics,
        "optimization_scenarios": optimization_scenarios,
        "resampled_scenarios": resampled,
        "risk_optimizer_reported": {
            "expected_cost": risk.get("expected_cost"),
            "empirical_cvar_90": risk.get("empirical_cvar_90"),
            "verification": risk.get("verification"),
        },
        "caveat": (
            "The test comparison uses realized M5 demand. The risk policy is optimized on "
            "the simulated optimization scenarios, so those scenarios are not independent; "
            "resampled scenarios reuse the same finite calibration pool."
        ),
    }

    # Keep the large per-series detail out of the published report while writing it for audit.
    audit = copy.deepcopy(result)
    for section in (
        "realized_test_metrics",
    ):
        for policy in audit[section]:
            audit[section][policy].pop("per_series", None)
    target = ROOT / "optimization_comparison.json"
    target.write_text(
        json.dumps(round_numbers(audit), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(round_numbers(audit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
