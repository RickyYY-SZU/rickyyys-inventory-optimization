"""V2.1 fair inventory closed-loop experiments across multiple stores.

Two ablations share common evaluation demand:
  1. Fixed improved forecast: compare deterministic/stochastic/CVaR CP-SAT and
     constrained Newsvendor/Base-stock policies.
  2. Fixed CVaR optimizer: compare Mean4, TSB and improved LightGBM probability.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RETAIL = WORKSPACE_ROOT / "benchmarks" / "retail_stocks"
PANEL = (RETAIL / "prepared" / "weekly_panel.parquet").as_posix()
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from run_demand_models_v21 import intermittent_forecasts  # noqa: E402

SEED = 42
HORIZON = 4
LEAD_TIME = 1
MOQ = 5
SERVICE_LEVEL = 0.90
CVAR_ALPHA = 0.10
RISK_WEIGHT = 0.50
STOCKOUT_MULTIPLIER = 2.0
HOLDING_RATE = 0.01
PAIRS_PER_STORE = 12
STORES = 3
OPT_SCENARIOS = 24
EVAL_SCENARIOS = 60


def clean(value):
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def tail_cvar(values, alpha=CVAR_ALPHA):
    values = np.sort(np.asarray(values, float))
    count = max(1, math.ceil(alpha * len(values)))
    return float(values[-count:].mean())


def empirical_quantile(values, ratio):
    values = np.sort(np.asarray(values, float))
    index = min(
        max(math.ceil(ratio * len(values)) - 1, 0), len(values) - 1
    )
    return float(values[index])


def load_experiment_data():
    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL}')").fetchdf()
    pair_stats = (
        panel.groupby(["store_id", "product_no"], as_index=False)
        .agg(
            train_known=(
                "target_gross_units_uncensored",
                lambda values: 0,
            ),
        )
        .drop(columns=["train_known"])
    )
    known31 = (
        panel[panel["week_index"].between(31, 42)]
        .groupby(["store_id", "product_no"])["target_gross_units_uncensored"]
        .count()
        .rename("known31_42")
        .reset_index()
    )
    known43 = (
        panel[panel["week_index"].between(43, 46)]
        .groupby(["store_id", "product_no"])["target_gross_units_uncensored"]
        .count()
        .rename("known43_46")
        .reset_index()
    )
    training_demand = (
        panel[panel["week_index"].between(13, 42)]
        .groupby(["store_id", "product_no"])["target_gross_units_uncensored"]
        .sum()
        .rename("training_demand")
        .reset_index()
    )
    ending_inventory = (
        panel[panel["week_index"] == 42][
            ["store_id", "product_no", "ending_clean_qty_on_hand"]
        ]
        .groupby(["store_id", "product_no"], as_index=False)
        .agg(ending_clean_qty_on_hand=("ending_clean_qty_on_hand", "last"))
    )
    base = (
        pair_stats.merge(known31, on=["store_id", "product_no"])
        .merge(known43, on=["store_id", "product_no"])
        .merge(training_demand, on=["store_id", "product_no"])
        .merge(ending_inventory, on=["store_id", "product_no"], how="left")
    )
    base["ending_clean_qty_on_hand"] = (
        base["ending_clean_qty_on_hand"].fillna(0).clip(lower=0)
    )
    training_pairs = base[base["known31_42"] == 12]
    store_scores = (
        training_pairs.groupby("store_id", as_index=False)
        .agg(
            eligible_pairs=("product_no", "nunique"),
            training_demand=("training_demand", "sum"),
        )
        .query("eligible_pairs >= 8")
        .sort_values(
            ["training_demand", "store_id"], ascending=[False, True]
        )
    )
    selected_stores = store_scores.head(STORES)["store_id"].tolist()
    selected = base[
        base["store_id"].isin(selected_stores)
        & (base["known31_42"] == 12)
        & (base["known43_46"] == 4)
    ].copy()
    selected["_training_need_ratio"] = selected["training_demand"] / selected[
        "ending_clean_qty_on_hand"
    ].clip(lower=1)
    selected = selected.sort_values(
        ["store_id", "_training_need_ratio", "product_no"],
        ascending=[True, False, True],
    )
    selected = selected.groupby("store_id", group_keys=False).head(
        PAIRS_PER_STORE
    )
    selected_keys = selected[["store_id", "product_no"]]

    selected_panel = panel.merge(
        selected_keys, on=["store_id", "product_no"], how="inner"
    ).sort_values(["store_id", "product_no", "week_index"])
    demand = (
        selected_panel.pivot(
            index=["store_id", "product_no"],
            columns="week_index",
            values="target_gross_units_uncensored",
        )
        .reindex(
            pd.MultiIndex.from_frame(
                selected[["store_id", "product_no"]]
            ),
            columns=range(1, 47),
        )
        .to_numpy(float)
    )
    training_cost = (
        selected_panel[selected_panel["week_index"].between(13, 42)]
        .groupby(["store_id", "product_no"], as_index=False)
        .agg(
            unit_cost=("avg_unit_cost_price", "median"),
            unit_price=("avg_unit_selling_price", "median"),
        )
        .set_index(["store_id", "product_no"])
        .reindex(
            pd.MultiIndex.from_frame(selected[["store_id", "product_no"]])
        )
        .reset_index()
    )
    selected = selected.merge(
        training_cost,
        on=["store_id", "product_no"],
        how="left",
        validate="one_to_one",
    )
    selected["unit_cost"] = selected["unit_cost"].fillna(
        selected["unit_cost"].median()
    ).clip(lower=0.01)
    selected["unit_price"] = selected["unit_price"].fillna(
        selected["unit_price"].median()
    ).clip(lower=0.01)
    selected["initial_inventory"] = (
        selected["ending_clean_qty_on_hand"]
        .fillna(0)
        .clip(lower=0)
        .round()
        .astype(int)
    )
    return {
        "panel": selected_panel,
        "pairs": selected.reset_index(drop=True),
        "demand": demand,
        "store_scores": store_scores.head(10),
        "selected_stores": selected_stores,
    }


def scenario_kernel(pairs, demand):
    recent = demand[:, 29:42]
    recent_mean = np.nanmean(recent, axis=1)
    recent_mean = np.where(np.isfinite(recent_mean), recent_mean, 0.0)
    base_ratios = []
    for start in range(13, 28):
        block = demand[:, start - 1 : start + HORIZON - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.divide(
                block,
                recent_mean[:, None],
                out=np.ones_like(block),
                where=recent_mean[:, None] > 0,
            )
        ratio = np.where(np.isfinite(block), ratio, 1.0)
        ratio = np.where(
            (recent_mean[:, None] == 0) & (block == 0), 1.0, ratio
        )
        ratio = np.where(
            (recent_mean[:, None] == 0) & (block > 0), 3.0, ratio
        )
        base_ratios.append(np.clip(ratio, 0, 3))
    rng = np.random.default_rng(1042)
    selected = rng.integers(0, len(base_ratios), size=OPT_SCENARIOS)
    return np.stack([base_ratios[index] for index in selected], axis=0)


def evaluation_scenarios(pairs, demand):
    bases = [
        demand[:, start - 1 : start + HORIZON - 1]
        for start in range(31, 40)
    ]
    rng = np.random.default_rng(2042)
    selected = rng.integers(0, len(bases), size=EVAL_SCENARIOS)
    return np.stack([bases[index] for index in selected], axis=0).astype(int)


def build_forecasts(data, probability_path):
    demand = data["demand"]
    pairs = data["pairs"]
    con = duckdb.connect()
    probability = con.execute(
        f"select * from read_parquet('{probability_path.as_posix()}') "
        "where origin_week = 42"
    ).fetchdf()
    index_map = {
        (row.store_id, row.product_no): index
        for index, row in pairs.iterrows()
    }
    lgbm = np.zeros((len(pairs), HORIZON), dtype=float)
    for row in probability.itertuples(index=False):
        key = (row.store_id, row.product_no)
        if key in index_map:
            lgbm[index_map[key], int(row.horizon) - 1] = float(
                row.conditional_mean
            )
    mean4 = np.zeros(len(pairs), dtype=float)
    tsb = np.zeros(len(pairs), dtype=float)
    for index in range(len(pairs)):
        history = demand[index, :42]
        observed = history[np.isfinite(history)]
        mean4[index] = float(observed[-4:].mean()) if len(observed) else 0.0
        tsb[index] = intermittent_forecasts(history)["TSB"]
    return {
        "Mean4": np.repeat(mean4[:, None], HORIZON, axis=1),
        "Intermittent_TSB": np.repeat(tsb[:, None], HORIZON, axis=1),
        "LightGBM_Tweedie_Probability": lgbm,
    }


def forecast_scenarios(point_forecast, kernel):
    return np.maximum(
        0,
        np.rint(point_forecast[None, :, :] * kernel),
    ).astype(int)


def solve_cp_sat(
    *,
    scenarios,
    initial,
    unit_cost,
    holding_cost,
    shortage_cost,
    capacity,
    budget,
    store_for_item,
    pairs,
    service_level,
    risk_weight,
    lead_time,
    moq,
    time_limit=20.0,
):
    scenario_count, item_count, horizon = scenarios.shape
    stores = sorted(set(store_for_item))
    decision_periods = list(range(max(0, horizon - lead_time)))
    max_total = scenarios.sum(axis=2).max(axis=0)
    bounds = np.maximum(10, np.ceil(max_total).astype(int) + moq)
    cost_cents = np.rint(unit_cost * 100).astype(int)
    hold_cents = np.rint(holding_cost * 100).astype(int)
    short_cents = np.rint(shortage_cost * 100).astype(int)

    model = cp_model.CpModel()
    order = {}
    active = {}
    purchase_terms = []
    for item in range(item_count):
        for period in decision_periods:
            q = model.new_int_var(0, int(bounds[item]), f"q_{item}_{period}")
            flag = model.new_bool_var(f"on_{item}_{period}")
            model.add(q >= moq * flag)
            model.add(q <= int(bounds[item]) * flag)
            order[item, period] = q
            active[item, period] = flag
            purchase_terms.append(
                int(cost_cents[item]) * q + 0
            )
    for store, store_index in zip(stores, range(len(stores))):
        items = [
            item
            for item in range(item_count)
            if store_for_item[item] == store
        ]
        for period in decision_periods:
            model.add(
                sum(
                    int(cost_cents[item]) * order[item, period]
                    for item in items
                )
                <= int(round(budget[store] * 100))
            )

    costs = []
    guards = {}
    max_scenario_cost = int(
        sum(
            cost_cents
            * (initial + max_total + bounds * min(lead_time, horizon))
            + short_cents * max_total
            + hold_cents
            * (initial + horizon * bounds + horizon * max_total)
        )
        * (scenario_count + 2)
        + 1000
    )
    for scenario_index, demand in enumerate(scenarios):
        ending = {}
        lost = {}
        terms = list(purchase_terms)
        for item in range(item_count):
            ending[item] = []
            lost[item] = []
            for period in range(horizon):
                previous = (
                    int(initial[item])
                    if period == 0
                    else ending[item][period - 1]
                )
                arrival = (
                    order[item, period - lead_time]
                    if period - lead_time in decision_periods
                    else 0
                )
                available = previous + arrival
                value = int(demand[item, period])
                stock = model.new_int_var(
                    0,
                    int(initial[item] + horizon * bounds[item] + max_total.sum()),
                    f"i_{scenario_index}_{item}_{period}",
                )
                shortage = model.new_int_var(
                    0, value, f"l_{scenario_index}_{item}_{period}"
                )
                model.add(shortage >= value - available)
                model.add(stock == available - value + shortage)
                ending[item].append(stock)
                lost[item].append(shortage)
                terms.extend(
                    [
                        int(hold_cents[item]) * stock,
                        int(short_cents[item]) * shortage,
                    ]
                )
        for store in stores:
            items = [
                item
                for item in range(item_count)
                if store_for_item[item] == store
            ]
            for period in range(horizon):
                model.add(
                    sum(ending[item][period] for item in items)
                    <= int(capacity[store])
                )
            if service_level > 0:
                flag = model.new_bool_var(f"service_{scenario_index}_{store}")
                guards[flag.index] = f"service store={store} scenario={scenario_index}"
                store_demand = sum(
                    int(demand[item, period])
                    for item in items
                    for period in range(horizon)
                )
                allowed_lost = math.floor(
                    (1.0 - service_level) * store_demand + 1e-9
                )
                model.add(
                    sum(
                        lost[item][period]
                        for item in items
                        for period in range(horizon)
                    )
                    <= allowed_lost
                ).only_enforce_if(flag)
                model.add_assumption(flag)
        cost = model.new_int_var(
            0, max_scenario_cost, f"cost_{scenario_index}"
        )
        model.add(cost == sum(terms))
        costs.append(cost)

    if risk_weight > 0 and scenario_count > 1:
        eta = model.new_int_var(0, max_scenario_cost, "eta90")
        excess = []
        for index, cost in enumerate(costs):
            value = model.new_int_var(
                0, max_scenario_cost, f"excess_{index}"
            )
            model.add(value >= cost - eta)
            excess.append(value)
        rw = round(risk_weight * 100)
        model.minimize(
            100 * sum(costs)
            + rw * scenario_count * eta
            + 10 * rw * sum(excess)
        )
    else:
        model.minimize(sum(costs))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = SEED
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        conflict = (
            solver.sufficient_assumptions_for_infeasibility()
            if status == cp_model.INFEASIBLE
            else []
        )
        return None, {
            "status": solver.status_name(status),
            "conflict_core": [guards.get(index, str(index)) for index in conflict],
        }
    orders = np.zeros((item_count, horizon), dtype=int)
    for item in range(item_count):
        for period in decision_periods:
            orders[item, period] = solver.value(order[item, period])
    return orders, {
        "status": solver.status_name(status),
        "wall_time_seconds": clean(solver.wall_time),
        "objective_scaled": clean(solver.objective_value),
    }


def project_policy(
    raw,
    *,
    scenarios,
    initial,
    unit_cost,
    capacity,
    budget,
    store_for_item,
    lead_time,
    moq,
):
    """Project an unconstrained policy onto the same MOQ/budget/capacity set."""
    scenario_count, item_count, horizon = scenarios.shape
    decision_periods = list(range(max(0, horizon - lead_time)))
    max_total = scenarios.sum(axis=2).max(axis=0)
    bounds = np.maximum(10, np.ceil(max_total).astype(int) + moq)
    model = cp_model.CpModel()
    order = {}
    deviation = []
    for item in range(item_count):
        for period in decision_periods:
            q = model.new_int_var(0, int(bounds[item]), f"p_{item}_{period}")
            flag = model.new_bool_var(f"p_on_{item}_{period}")
            model.add(q >= moq * flag)
            model.add(q <= int(bounds[item]) * flag)
            order[item, period] = q
            target = int(max(0, round(raw[item, period])))
            diff = model.new_int_var(0, int(bounds[item]) + target, f"d_{item}_{period}")
            model.add_abs_equality(diff, q - target)
            deviation.append(diff)
    stores = sorted(set(store_for_item))
    for store in stores:
        items = [i for i in range(item_count) if store_for_item[i] == store]
        for period in decision_periods:
            model.add(
                sum(
                    int(round(unit_cost[item] * 100)) * order[item, period]
                    for item in items
                )
                <= int(round(budget[store] * 100))
            )
    for scenario in range(scenario_count):
        ending = {}
        for item in range(item_count):
            ending[item] = []
            for period in range(horizon):
                previous = (
                    int(initial[item])
                    if period == 0
                    else ending[item][period - 1]
                )
                arrival = (
                    order[item, period - lead_time]
                    if period - lead_time in decision_periods
                    else 0
                )
                available = previous + arrival
                value = int(scenarios[scenario, item, period])
                stock = model.new_int_var(
                    0,
                    int(initial[item] + horizon * bounds[item]),
                    f"pe_{scenario}_{item}_{period}",
                )
                shortage = model.new_int_var(
                    0, value, f"pl_{scenario}_{item}_{period}"
                )
                model.add(shortage >= value - available)
                model.add(stock == available - value + shortage)
                ending[item].append(stock)
        for store in stores:
            items = [i for i in range(item_count) if store_for_item[i] == store]
            for period in range(horizon):
                model.add(
                    sum(ending[item][period] for item in items)
                    <= int(capacity[store])
                )
    model.minimize(sum(deviation))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = SEED
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return np.zeros((item_count, horizon), dtype=int), {
            "status": solver.status_name(status),
            "feasible": False,
        }
    quotas = np.zeros((item_count, horizon), dtype=int)
    for item in range(item_count):
        for period in decision_periods:
            quotas[item, period] = solver.value(order[item, period])
    return quotas, {
        "status": solver.status_name(status),
        "feasible": True,
        "deviation": int(round(solver.objective_value)),
    }


def simulate(
    orders,
    scenarios,
    initial,
    unit_cost,
    holding_cost,
    shortage_cost,
    capacity,
    budget,
    store_for_item,
    moq,
    lead_time,
):
    scenario_count, item_count, horizon = scenarios.shape
    store_capacity_violation = 0
    budget_violation = 0.0
    moq_violation_lines = 0
    costs = []
    fill_rates = []
    cycle_success = []
    lost_units = 0
    demand_units = 0
    average_inventory = []
    for scenario in range(scenario_count):
        inventory = initial.astype(int).copy()
        total_cost = 0.0
        scenario_lost = 0
        scenario_demand = 0
        inventory_sum = 0
        for period in range(horizon):
            arrivals = (
                orders[:, period - lead_time]
                if period >= lead_time
                else np.zeros(item_count, dtype=int)
            )
            current_orders = orders[:, period]
            total_cost += float(np.sum(current_orders * unit_cost))
            if period + lead_time < horizon:
                for store in sorted(set(store_for_item)):
                    items = [
                        i
                        for i in range(item_count)
                        if store_for_item[i] == store
                    ]
                    spend = float(
                        np.sum(current_orders[items] * unit_cost[items])
                    )
                    budget_violation += max(0.0, spend - budget[store])
                moq_violation_lines += int(
                    np.sum((current_orders > 0) & (current_orders < moq))
                )
            available = inventory + arrivals
            demand = scenarios[scenario, :, period]
            sold = np.minimum(available, demand)
            lost = demand - sold
            inventory = available - sold
            scenario_lost += int(lost.sum())
            scenario_demand += int(demand.sum())
            cycle_success.extend((lost == 0).astype(int).tolist())
            inventory_sum += int(inventory.sum())
            total_cost += float(np.sum(inventory * holding_cost))
            total_cost += float(np.sum(lost * shortage_cost))
            for store in sorted(set(store_for_item)):
                items = [
                    i
                    for i in range(item_count)
                    if store_for_item[i] == store
                ]
                store_capacity_violation += max(
                    0, int(inventory[items].sum()) - int(capacity[store])
                )
        costs.append(total_cost)
        lost_units += scenario_lost
        demand_units += scenario_demand
        fill_rates.append(1 - scenario_lost / max(1, scenario_demand))
        average_inventory.append(inventory_sum / horizon)
    return {
        "scenarios": scenario_count,
        "mean_scenario_fill_rate": clean(np.mean(fill_rates)),
        "aggregate_volume_fill_rate": clean(
            1 - lost_units / max(1, demand_units)
        ),
        "item_week_cycle_service_level": clean(np.mean(cycle_success)),
        "expected_cost": clean(np.mean(costs)),
        "cvar_90_cost": clean(tail_cvar(costs)),
        "lost_units": clean(lost_units / scenario_count),
        "capacity_violation_units": clean(
            store_capacity_violation / scenario_count
        ),
        "budget_violation_cost": clean(budget_violation / scenario_count),
        "moq_violation_lines": clean(moq_violation_lines / scenario_count),
        "average_inventory": clean(np.mean(average_inventory)),
    }


def raw_classical_orders(
    point_forecast,
    optimization_scenarios,
    initial,
    shortage_cost,
    holding_cost,
):
    item_count, horizon = point_forecast.shape
    critical = shortage_cost / (
        shortage_cost + horizon * holding_cost
    )
    newsvendor = np.zeros((item_count, horizon), dtype=int)
    base_stock = np.zeros((item_count, horizon), dtype=int)
    total = optimization_scenarios.sum(axis=2)
    lead_review = optimization_scenarios[:, :, : min(2, horizon)].sum(axis=2)
    for item in range(item_count):
        newsvendor[item, 0] = math.ceil(
            empirical_quantile(total[:, item], critical[item])
        )
        level = math.ceil(
            empirical_quantile(lead_review[:, item], critical[item])
        )
        position = float(initial[item])
        for period in range(max(0, horizon - LEAD_TIME)):
            quantity = max(0, math.ceil(level - position))
            base_stock[item, period] = quantity
            position += quantity - float(point_forecast[item, period])
    return newsvendor, base_stock


def run_configuration(
    data,
    forecasts,
    kernel,
    evaluation,
    actual,
    *,
    service_level,
    stockout_multiplier,
    holding_rate,
    capacity_scale,
    lead_time,
    moq,
):
    pairs = data["pairs"]
    item_count = len(pairs)
    initial = pairs["initial_inventory"].to_numpy(int)
    unit_cost = pairs["unit_cost"].to_numpy(float)
    holding = unit_cost * holding_rate
    shortage = unit_cost * stockout_multiplier
    store_for_item = pairs["store_id"].tolist()
    stores = sorted(set(store_for_item))
    recent_mean = np.nanmean(data["demand"][:, 29:42], axis=1)
    capacity = {}
    budget = {}
    for store in stores:
        mask = pairs["store_id"].to_numpy() == store
        initial_total = initial[mask].sum()
        expected = float(np.sum(np.maximum(0, recent_mean[mask])))
        capacity[store] = max(
            10,
            int(
                math.ceil(
                    (initial_total + expected * (HORIZON + lead_time + 2))
                    * capacity_scale
                    / 10
                )
                * 10
            ),
        )
        maximum_units = float(
            np.sum(
                np.maximum(
                    moq,
                    np.ceil(
                        forecasts["LightGBM_Tweedie_Probability"][mask].sum(axis=1)
                    ),
                )
            )
        )
        spend = float(np.sum(unit_cost[mask])) / mask.sum() * maximum_units * 0.60
        budget[store] = max(100.0, math.ceil(spend / 100) * 100.0)

    output = {
        "assumptions": {
            "stores": stores,
            "item_count": item_count,
            "horizon_weeks": HORIZON,
            "lead_time_weeks": lead_time,
            "moq_units": moq,
            "service_level": service_level,
            "shortage_multiplier": stockout_multiplier,
            "holding_rate": holding_rate,
            "capacity_scale": capacity_scale,
            "capacity": capacity,
            "budget_per_ordering_period": budget,
            "optimization_scenarios": OPT_SCENARIOS,
            "evaluation_scenarios": EVAL_SCENARIOS,
            "initial_inventory_basis": "observed clean week-42 Retail Stocks quantity",
            "costs_and_constraints": (
                "Holding, shortage, MOQ, budget, capacity, and lead time are "
                "explicit simulated assumptions; unit cost/price use training medians."
            ),
        },
        "optimizers_fixed_forecast": {},
        "forecasters_fixed_optimizer": {},
    }

    improved = forecasts["LightGBM_Tweedie_Probability"]
    improved_scenarios = forecast_scenarios(improved, kernel)
    # Fixed forecast: compare optimizers.
    for name, scenario_input, risk in (
        ("Deterministic_CP_SAT", np.rint(improved)[None, :, :].astype(int), 0.0),
        ("Stochastic_CP_SAT", improved_scenarios, 0.0),
        ("Stochastic_CP_SAT_CVaR", improved_scenarios, RISK_WEIGHT),
    ):
        order, solver = solve_cp_sat(
            scenarios=scenario_input,
            initial=initial,
            unit_cost=unit_cost,
            holding_cost=holding,
            shortage_cost=shortage,
            capacity=capacity,
            budget=budget,
            store_for_item=store_for_item,
            pairs=pairs,
            service_level=service_level,
            risk_weight=risk,
            lead_time=lead_time,
            moq=moq,
        )
        if order is not None:
            evaluation_metrics = simulate(
                order,
                evaluation,
                initial,
                unit_cost,
                holding,
                shortage,
                capacity,
                budget,
                store_for_item,
                moq,
                lead_time,
            )
            actual_metrics = simulate(
                order,
                actual,
                initial,
                unit_cost,
                holding,
                shortage,
                capacity,
                budget,
                store_for_item,
                moq,
                lead_time,
            )
        else:
            evaluation_metrics = None
            actual_metrics = None
        output["optimizers_fixed_forecast"][name] = {
            "solver": solver,
            "orders": order.tolist() if order is not None else None,
            "evaluation_scenarios": evaluation_metrics,
            "actual_observation_43_46": actual_metrics,
        }

    # Fixed CVaR optimizer: compare forecast inputs.
    for forecast_name, point in forecasts.items():
        scenarios = forecast_scenarios(point, kernel)
        order, solver = solve_cp_sat(
            scenarios=scenarios,
            initial=initial,
            unit_cost=unit_cost,
            holding_cost=holding,
            shortage_cost=shortage,
            capacity=capacity,
            budget=budget,
            store_for_item=store_for_item,
            pairs=pairs,
            service_level=service_level,
            risk_weight=RISK_WEIGHT,
            lead_time=lead_time,
            moq=moq,
        )
        metrics_output = (
            {
                "evaluation_scenarios": simulate(
                    order,
                    evaluation,
                    initial,
                    unit_cost,
                    holding,
                    shortage,
                    capacity,
                    budget,
                    store_for_item,
                    moq,
                    lead_time,
                ),
                "actual_observation_43_46": simulate(
                    order,
                    actual,
                    initial,
                    unit_cost,
                    holding,
                    shortage,
                    capacity,
                    budget,
                    store_for_item,
                    moq,
                    lead_time,
                ),
            }
            if order is not None
            else {}
        )
        output["forecasters_fixed_optimizer"][forecast_name] = {
            "solver": solver,
            "orders": order.tolist() if order is not None else None,
            **metrics_output,
        }

    # Feasible classical policies use the improved forecast and are projected
    # onto the same MOQ/budget/capacity constraints.
    newsvendor_raw, base_raw = raw_classical_orders(
        improved,
        improved_scenarios,
        initial,
        shortage,
        holding,
    )
    for name, raw in (
        ("Constrained_Newsvendor", newsvendor_raw),
        ("Constrained_BaseStock", base_raw),
    ):
        quotas, projection = project_policy(
            raw,
            scenarios=evaluation,
            initial=initial,
            unit_cost=unit_cost,
            capacity=capacity,
            budget=budget,
            store_for_item=store_for_item,
            lead_time=lead_time,
            moq=moq,
        )
        output["optimizers_fixed_forecast"][name] = {
            "projection": projection,
            "raw_orders": raw.tolist(),
            "orders": quotas.tolist(),
            "evaluation_scenarios": simulate(
                quotas,
                evaluation,
                initial,
                unit_cost,
                holding,
                shortage,
                capacity,
                budget,
                store_for_item,
                moq,
                lead_time,
            ),
            "actual_observation_43_46": simulate(
                quotas,
                actual,
                initial,
                unit_cost,
                holding,
                shortage,
                capacity,
                budget,
                store_for_item,
                moq,
                lead_time,
            ),
        }
    return output


def main():
    data = load_experiment_data()
    probability_path = OUT / "probability_v21_predictions.parquet"
    forecasts = build_forecasts(data, probability_path)
    kernel = scenario_kernel(data["pairs"], data["demand"])
    evaluation = evaluation_scenarios(data["pairs"], data["demand"])
    actual = data["demand"][:, 42:46][None, :, :].astype(int)
    baseline = run_configuration(
        data,
        forecasts,
        kernel,
        evaluation,
        actual,
        service_level=SERVICE_LEVEL,
        stockout_multiplier=STOCKOUT_MULTIPLIER,
        holding_rate=HOLDING_RATE,
        capacity_scale=1.0,
        lead_time=LEAD_TIME,
        moq=MOQ,
    )
    sensitivities = {}
    settings = {
        "high_stockout_cost_x4": {
            "stockout_multiplier": 4.0,
            "holding_rate": HOLDING_RATE,
            "capacity_scale": 1.0,
            "service_level": SERVICE_LEVEL,
            "lead_time": LEAD_TIME,
            "moq": MOQ,
        },
        "high_holding_cost_x2": {
            "stockout_multiplier": STOCKOUT_MULTIPLIER,
            "holding_rate": 0.02,
            "capacity_scale": 1.0,
            "service_level": SERVICE_LEVEL,
            "lead_time": LEAD_TIME,
            "moq": MOQ,
        },
        "service_level_0p95": {
            "stockout_multiplier": STOCKOUT_MULTIPLIER,
            "holding_rate": HOLDING_RATE,
            "capacity_scale": 1.0,
            "service_level": 0.95,
            "lead_time": LEAD_TIME,
            "moq": MOQ,
        },
        "capacity_stress_0p9": {
            "stockout_multiplier": STOCKOUT_MULTIPLIER,
            "holding_rate": HOLDING_RATE,
            "capacity_scale": 0.9,
            "service_level": SERVICE_LEVEL,
            "lead_time": LEAD_TIME,
            "moq": MOQ,
        },
        "lead_time_2_weeks": {
            "stockout_multiplier": STOCKOUT_MULTIPLIER,
            "holding_rate": HOLDING_RATE,
            "capacity_scale": 1.0,
            "service_level": SERVICE_LEVEL,
            "lead_time": 2,
            "moq": MOQ,
        },
        "moq_1_unit": {
            "stockout_multiplier": STOCKOUT_MULTIPLIER,
            "holding_rate": HOLDING_RATE,
            "capacity_scale": 1.0,
            "service_level": SERVICE_LEVEL,
            "lead_time": LEAD_TIME,
            "moq": 1,
        },
    }
    for name, setting in settings.items():
        sensitivities[name] = run_configuration(
            data,
            forecasts,
            kernel,
            evaluation,
            actual,
            **setting,
        )
    result = {
        "seed": SEED,
        "version": "2.1",
        "selection": {
            "store_and_pair_rule": (
                "Choose the top 3 stores by weeks 13-42 demand among stores with "
                ">=8 pairs having complete uncensored weeks 31-42; then take up to "
                "12 product IDs per store ranked by training demand / week-42 "
                "inventory, among pairs that also have uncensored weeks 43-46. "
                "Week 43-46 is used only as an inventory-coverage mask, never to "
                "rank demand or forecast difficulty."
            ),
            "stores": data["selected_stores"],
            "pair_count": len(data["pairs"]),
            "store_scores_top10": data["store_scores"].to_dict(orient="records"),
            "selection_bias": (
                "Pairs lacking full holds-out inventory coverage are excluded; "
                "this is an exogeneity/inventory-availability selection and is not randomized."
            ),
        },
        "scenario_design": {
            "common_evaluation": (
                "60 bootstrapped four-week blocks drawn from observed uncensored "
                "weeks 31-42; identical across every optimizer and forecaster."
            ),
            "forecast_optimization": (
                "24 correlated residual-ratio blocks from weeks 13-28 applied to "
                "each forecaster's point prediction; residual kernel is shared."
            ),
            "actual_observation": (
                "Single observed trajectory weeks 43-46 for selected pairs, labeled "
                "retrospective/censored; not a latent-demand estimate."
            ),
            "evaluation_seed": 2042,
            "optimization_seed": 1042,
        },
        "baseline": baseline,
        "sensitivity": sensitivities,
        "metric_distinction": {
            "mean_scenario_fill_rate": "Mean of per-scenario units-filled ratios.",
            "aggregate_volume_fill_rate": "Total units sold divided by total demand across scenarios.",
            "item_week_cycle_service_level": (
                "Share of item-week demand cycles with zero lost units; distinct "
                "from prediction interval coverage."
            ),
        },
    }
    (OUT / "inventory_closed_loop_v21_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plan_rows = []
    for group, labels in (
        ("fixed_forecast", baseline["optimizers_fixed_forecast"]),
        ("fixed_optimizer", baseline["forecasters_fixed_optimizer"]),
    ):
        for policy, payload in labels.items():
            orders = payload.get("orders")
            if not orders:
                continue
            for item_index, row in enumerate(orders):
                for period, quantity in enumerate(row):
                    plan_rows.append(
                        {
                            "ablation_group": group,
                            "policy": policy,
                            "store_id": data["pairs"].iloc[item_index]["store_id"],
                            "product_no": data["pairs"].iloc[item_index]["product_no"],
                            "period": period + 1,
                            "order_units": quantity,
                        }
                    )
    pd.DataFrame(plan_rows).to_csv(
        OUT / "inventory_v21_orders.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        json.dumps(
            {
                "selection": result["selection"],
                "baseline_optimizers": {
                    name: item["evaluation_scenarios"]
                    for name, item in baseline[
                        "optimizers_fixed_forecast"
                    ].items()
                },
                "baseline_forecasters": {
                    name: item.get("evaluation_scenarios")
                    for name, item in baseline[
                        "forecasters_fixed_optimizer"
                    ].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
