"""Inventory policy comparison with shared store constraints.

Retail Stocks contains real inventory quantities but not ordering costs, MOQ,
lead time, store capacity, or budgets.  Every such value below is an explicitly
labelled simulation assumption.  Demand scenarios are correlated four-week blocks
from training history; optimization and independent evaluation use disjoint
calendar blocks and random seeds.

Implemented policies:
  * Newsvendor single-cycle initial order
  * weekly-review Base-stock
  * Deterministic CP-SAT
  * Stochastic CP-SAT (expected cost)
  * Stochastic CP-SAT + CVaR
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


ROOT = Path(__file__).resolve().parent
PANEL_PATH = (ROOT / "prepared" / "weekly_panel.parquet").as_posix()
SEED = 42
HORIZON = 4
LEAD_TIME = 2
MOQ = 5
CVAR_ALPHA = 0.10
CVAR_LAMBDA = 0.50
INITIAL_STOCKOUT_MULTIPLIER = 2.0
INITIAL_HOLDING_RATE = 0.01
INITIAL_CAPACITY_SCALE = 1.0
OPTIMIZATION_SCENARIOS = 24
EVALUATION_SCENARIOS = 80
HISTORY_WEEKS = list(range(13, 43))
FORECAST_WEEKS = list(range(30, 43))
OPTIMIZATION_BASE_STARTS = [13, 16, 19, 22, 25, 28]
EVALUATION_BASE_STARTS = [31, 34, 37]


def clean_number(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def empirical_critical_quantile(values: np.ndarray, critical_ratio: float) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    index = min(max(int(math.ceil(critical_ratio * len(values))) - 1, 0), len(values) - 1)
    return float(values[index])


def tail_cvar(costs: np.ndarray, alpha: float) -> float:
    costs = np.sort(np.asarray(costs, dtype=float))
    tail_count = max(1, int(math.ceil(alpha * len(costs))))
    return float(costs[-tail_count:].mean())


def build_data():
    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL_PATH}')").fetchdf()

    # Store selection uses only weeks <= 42 and the declared high-coverage cohort.
    eligibility = (
        panel[
            (panel["coverage_ge_90"] == 1)
            & panel["week_index"].between(13, 42)
            & panel["target_gross_units_uncensored"].notna()
        ]
        .groupby(["store_id", "product_no"], as_index=False)
        .agg(
            known_weeks=("target_gross_units_uncensored", "size"),
            training_demand=("target_gross_units_uncensored", "sum"),
        )
    )
    end_inventory = (
        panel[panel["week_index"] == 42][
            ["store_id", "product_no", "ending_clean_qty_on_hand"]
        ]
        .groupby(["store_id", "product_no"], as_index=False)
        .agg(ending_inventory=("ending_clean_qty_on_hand", "sum"))
    )
    eligibility = eligibility.merge(
        end_inventory,
        on=["store_id", "product_no"],
        how="left",
        validate="one_to_one",
    )
    eligibility["ending_inventory"] = eligibility["ending_inventory"].fillna(0).clip(
        lower=0
    )
    store_scores = (
        eligibility[eligibility["known_weeks"] >= 25]
        .groupby("store_id", as_index=False)
        .agg(
            pairs=("product_no", "nunique"),
            training_demand=("training_demand", "sum"),
            ending_inventory=("ending_inventory", "sum"),
        )
    )
    store_scores["training_demand_to_inventory"] = store_scores[
        "training_demand"
    ] / store_scores["ending_inventory"].clip(lower=1)
    eligible_stores = store_scores[store_scores["pairs"] >= 20].sort_values(
        ["training_demand_to_inventory", "store_id"], ascending=[False, True]
    )
    selected_store = str(eligible_stores.iloc[0]["store_id"])
    selected_pairs = sorted(
        eligibility.loc[
            (eligibility["store_id"] == selected_store)
            & (eligibility["known_weeks"] >= 25),
            "product_no",
        ].unique()
    )
    selected = panel[
        (panel["store_id"] == selected_store)
        & panel["product_no"].isin(selected_pairs)
        & panel["week_index"].between(1, 46)
    ].copy()

    demand_pivot = (
        selected.pivot(
            index="product_no", columns="week_index", values="target_gross_units_uncensored"
        )
        .reindex(index=selected_pairs, columns=range(1, 47))
    )
    demand = demand_pivot.to_numpy(dtype=float)
    forecast_mean = np.nanmean(demand[:, 29:42], axis=1)
    historical = demand[:, 12:42]

    # Synthetic costs and initial inventory are real data where available.
    static = (
        selected.sort_values(["product_no", "week_index"])
        .groupby("product_no", as_index=False)
        .agg(
            average_unit_cost=("avg_unit_cost_price", "median"),
            average_selling_price=("avg_unit_selling_price", "median"),
            last_clean_inventory=("ending_clean_qty_on_hand", "last"),
            description=("product_description", "first"),
            category=("product_category", "first"),
        )
        .set_index("product_no")
        .reindex(selected_pairs)
    )
    dataset_cost_median = float(
        selected["avg_unit_cost_price"].dropna().clip(lower=0.01).median()
    )
    dataset_price_median = float(
        selected["avg_unit_selling_price"].dropna().clip(lower=0.01).median()
    )
    unit_cost = (
        static["average_unit_cost"].fillna(dataset_cost_median).clip(lower=0.01).to_numpy()
    )
    unit_price = (
        static["average_selling_price"]
        .fillna(dataset_price_median)
        .clip(lower=0.01)
        .to_numpy()
    )
    unit_price = np.maximum(unit_price, unit_cost)
    initial_inventory = (
        static["last_clean_inventory"].fillna(0).clip(lower=0).round().astype(int).to_numpy()
    )
    return {
        "store_id": selected_store,
        "products": selected_pairs,
        "demand": demand,
        "forecast_mean": forecast_mean,
        "historical": historical,
        "unit_cost": unit_cost,
        "unit_price": unit_price,
        "initial_inventory": initial_inventory,
        "static": static.reset_index(),
        "store_scores": store_scores.sort_values(
            ["training_demand_to_inventory", "store_id"],
            ascending=[False, True],
        ),
    }


def make_scenario_pool(
    data: dict, starts: list[int], count: int, seed: int
) -> np.ndarray:
    forecast_mean = data["forecast_mean"]
    demand = data["demand"]
    ratios_by_start = []
    for start in starts:
        block = demand[:, start - 1 : start - 1 + HORIZON]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.divide(
                block,
                forecast_mean[:, None],
                out=np.ones_like(block, dtype=float),
                where=forecast_mean[:, None] > 0,
            )
        # Missing history remains unknown. A ratio of 1 is a scenario-generation
        # expectation, not an observed zero-demand label.
        ratio = np.where(np.isfinite(block), ratio, 1.0)
        ratio = np.where((forecast_mean[:, None] == 0) & (block == 0), 1.0, ratio)
        ratio = np.where((forecast_mean[:, None] == 0) & (block > 0), 3.0, ratio)
        ratios_by_start.append(np.clip(ratio, 0.0, 3.0))
    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(starts), size=count)
    scenarios = []
    for index in chosen:
        ratios = ratios_by_start[int(index)]
        simulated = np.rint(forecast_mean[:, None] * ratios).astype(int)
        scenarios.append(np.clip(simulated, 0, None))
    return np.stack(scenarios, axis=0)


def cost_parameters(data: dict, config: dict):
    unit_cost = data["unit_cost"]
    holding = unit_cost * config["holding_rate"]
    shortage = unit_cost * config["stockout_multiplier"]
    return unit_cost, holding, shortage


def solve_cpsat(
    scenarios: np.ndarray,
    initial_inventory: np.ndarray,
    unit_cost: np.ndarray,
    holding_cost: np.ndarray,
    shortage_cost: np.ndarray,
    capacity: int,
    budget_cents: int,
    moq: int,
    *,
    risk_averse: bool,
    cvar_lambda: float,
    alpha: float,
    time_limit: float,
) -> tuple[np.ndarray, dict]:
    scenario_count, item_count, horizon = scenarios.shape
    # Monetary inputs are replicated as integer cents, preserving cent precision.
    cost_cents = np.maximum(1, np.rint(unit_cost * 100)).astype(int)
    holding_cents = np.maximum(0, np.rint(holding_cost * 100)).astype(int)
    shortage_cents = np.maximum(0, np.rint(shortage_cost * 100)).astype(int)
    # Maximum four-week cumulative demand for each item across scenarios.
    max_scenario_total = scenarios.sum(axis=2).max(axis=0)
    max_order = np.maximum(10, np.ceil(max_scenario_total).astype(int) + moq)
    max_scenario_cost = int(
        np.sum(
            cost_cents
            * (
                np.maximum(initial_inventory, 0)
                + max_order * min(LEAD_TIME, horizon)
                + max_scenario_total
            )
            + shortage_cents * max_scenario_total
            + holding_cents * (max_order * min(LEAD_TIME, horizon) + max_scenario_total)
        )
    )
    cost_upper = max(100_000, max_scenario_cost * (scenario_count + 2))

    model = cp_model.CpModel()
    decision_periods = list(range(min(LEAD_TIME, horizon)))
    order = {}
    binary = {}
    for item in range(item_count):
        for period in decision_periods:
            order[item, period] = model.NewIntVar(
                0, int(max_order[item]), f"order_{item}_{period}"
            )
            binary[item, period] = model.NewBoolVar(f"order_on_{item}_{period}")
            model.Add(order[item, period] >= moq * binary[item, period])
            model.Add(order[item, period] <= int(max_order[item]) * binary[item, period])

    inventory = {}
    stockout = {}
    for scenario in range(scenario_count):
        for item in range(item_count):
            for period in range(horizon):
                demand = int(scenarios[scenario, item, period])
                stockout[scenario, item, period] = model.NewIntVar(
                    0, demand, f"stockout_{scenario}_{item}_{period}"
                )
                upper_inventory = int(
                    capacity + max(forecast_scenario := scenarios[scenario, item, :].sum(), max_order[item])
                )
                # forecast_scenario is the pair's cumulative scenario demand;
                # using it in the domain does not alter the constraint set.
                _ = forecast_scenario
                inventory[scenario, item, period] = model.NewIntVar(
                    0, upper_inventory, f"inventory_{scenario}_{item}_{period}"
                )
                arrival_period = period - LEAD_TIME
                arrival = (
                    order[item, arrival_period]
                    if arrival_period in decision_periods
                    else 0
                )
                previous = (
                    int(initial_inventory[item])
                    if period == 0
                    else inventory[scenario, item, period - 1]
                )
                available = previous + arrival
                model.Add(
                    stockout[scenario, item, period] >= demand - available
                )
                model.Add(
                    inventory[scenario, item, period]
                    == available - demand + stockout[scenario, item, period]
                )
        for period in range(horizon):
            model.Add(
                sum(inventory[scenario, item, period] for item in range(item_count))
                <= capacity
            )
    for period in decision_periods:
        model.Add(
            sum(
                int(cost_cents[item]) * order[item, period]
                for item in range(item_count)
            )
            <= int(budget_cents)
        )

    scenario_costs = []
    for scenario in range(scenario_count):
        purchase = sum(
            int(cost_cents[item]) * order[item, period]
            for item in range(item_count)
            for period in decision_periods
        )
        operation = sum(
            int(holding_cents[item]) * inventory[scenario, item, period]
            + int(shortage_cents[item]) * stockout[scenario, item, period]
            for item in range(item_count)
            for period in range(horizon)
        )
        scenario_costs.append(purchase + operation)

    if risk_averse:
        if not 0.0 <= cvar_lambda <= 1.0:
            raise ValueError("cvar_lambda must be within [0, 1]")
        eta = model.NewIntVar(0, cost_upper, "cvar_var")
        excess = []
        for scenario, scenario_cost in enumerate(scenario_costs):
            variable = model.NewIntVar(0, cost_upper, f"cvar_excess_{scenario}")
            model.Add(variable >= scenario_cost - eta)
            excess.append(variable)
        expected_weight = int(round((1.0 - cvar_lambda) * 100))
        var_weight = int(round(cvar_lambda * 100 * scenario_count))
        excess_weight = int(round(cvar_lambda * 100 / alpha))
        objective = (
            expected_weight * sum(scenario_costs)
            + var_weight * eta
            + excess_weight * sum(excess)
        )
    else:
        objective = sum(scenario_costs)
    model.Minimize(objective)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = SEED
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed with status {solver.StatusName(status)}")
    orders = np.zeros((item_count, horizon), dtype=int)
    for item in range(item_count):
        for period in decision_periods:
            orders[item, period] = solver.Value(order[item, period])
    metadata = {
        "status": solver.StatusName(status),
        "objective_scaled": int(round(solver.ObjectiveValue())),
        "best_bound_scaled": clean_number(solver.BestObjectiveBound()),
        "wall_time_seconds": clean_number(solver.WallTime()),
        "model_variables": int(len(model.Proto().variables)),
        "model_constraints": int(len(model.Proto().constraints)),
    }
    return orders, metadata


def evaluate_fixed_orders(
    orders: np.ndarray,
    scenarios: np.ndarray,
    initial_inventory: np.ndarray,
    unit_cost: np.ndarray,
    holding_cost: np.ndarray,
    shortage_cost: np.ndarray,
    capacity: int,
    budget: float,
    moq: int,
) -> dict:
    scenario_count, item_count, horizon = scenarios.shape
    results = []
    for scenario in range(scenario_count):
        inventory = initial_inventory.astype(int).copy()
        purchase_cost = 0.0
        holding_total = 0.0
        shortage_total_cost = 0.0
        sold_total = 0
        demand_total = 0
        stockout_total = 0
        inventory_total = 0
        capacity_violation_units = 0
        budget_violation = 0.0
        moq_violation_lines = 0
        for period in range(horizon):
            arrivals = orders[:, period - LEAD_TIME] if period >= LEAD_TIME else 0
            current_orders = orders[:, period]
            purchase_cost += float(np.sum(current_orders * unit_cost))
            if period < LEAD_TIME:
                budget_violation += max(
                    0.0, float(np.sum(current_orders * unit_cost)) - budget
                )
                moq_violation_lines += int(
                    np.sum((current_orders > 0) & (current_orders < moq))
                )
            available = inventory + arrivals
            demand = scenarios[scenario, :, period]
            sold = np.minimum(available, demand)
            stockout = demand - sold
            inventory = available - sold
            demand_total += int(demand.sum())
            sold_total += int(sold.sum())
            stockout_total += int(stockout.sum())
            inventory_total += int(inventory.sum())
            holding_total += float(np.sum(inventory * holding_cost))
            shortage_total_cost += float(np.sum(stockout * shortage_cost))
            capacity_violation_units += max(0, int(inventory.sum()) - capacity)
        total_cost = purchase_cost + holding_total + shortage_total_cost
        results.append(
            {
                "total_cost": total_cost,
                "purchase_cost": purchase_cost,
                "holding_cost": holding_total,
                "shortage_cost": shortage_total_cost,
                "demand_units": demand_total,
                "sold_units": sold_total,
                "stockout_units": stockout_total,
                "fill_rate": 1.0 - stockout_total / demand_total if demand_total else 1.0,
                "average_inventory": inventory_total / horizon,
                "capacity_violation_units": capacity_violation_units,
                "budget_violation": budget_violation,
                "moq_violation_lines": moq_violation_lines,
            }
        )
    return summarize_simulations(results)


def summarize_simulations(results: list[dict]) -> dict:
    keys = [
        "total_cost",
        "purchase_cost",
        "holding_cost",
        "shortage_cost",
        "demand_units",
        "sold_units",
        "stockout_units",
        "fill_rate",
        "average_inventory",
        "capacity_violation_units",
        "budget_violation",
        "moq_violation_lines",
    ]
    costs = np.array([row["total_cost"] for row in results], dtype=float)
    summary = {
        "scenarios": len(results),
        "cvar_10_total_cost": clean_number(tail_cvar(costs, CVAR_ALPHA)),
        "max_total_cost": clean_number(costs.max()),
    }
    for key in keys:
        summary[key] = clean_number(np.mean([row[key] for row in results]))
    return summary


def evaluate_base_stock(
    base_stock_levels: np.ndarray,
    scenarios: np.ndarray,
    initial_inventory: np.ndarray,
    unit_cost: np.ndarray,
    holding_cost: np.ndarray,
    shortage_cost: np.ndarray,
    capacity: int,
    budget: float,
    moq: int,
) -> dict:
    scenario_count, item_count, horizon = scenarios.shape
    results = []
    for scenario in range(scenario_count):
        orders = np.zeros((item_count, horizon), dtype=int)
        inventory = initial_inventory.astype(int).copy()
        # At t0, order up to S using inventory position without pipeline inventory.
        orders[:, 0] = np.maximum(
            0, np.ceil(base_stock_levels - initial_inventory).astype(int)
        )
        purchase_cost = 0.0
        holding_total = 0.0
        shortage_total_cost = 0.0
        sold_total = 0
        demand_total = 0
        stockout_total = 0
        inventory_total = 0
        capacity_violation_units = 0
        budget_violation = 0.0
        moq_violation_lines = 0
        for period in range(horizon):
            if period == 1:
                # Weekly review after observing week-0 demand.
                position = (
                    initial_inventory
                    - scenarios[scenario, :, 0]
                    + orders[:, 0]
                )
                orders[:, 1] = np.maximum(
                    0, np.ceil(base_stock_levels - position).astype(int)
                )
            arrivals = orders[:, period - LEAD_TIME] if period >= LEAD_TIME else 0
            current_orders = orders[:, period]
            purchase_cost += float(np.sum(current_orders * unit_cost))
            if period < LEAD_TIME:
                budget_violation += max(
                    0.0, float(np.sum(current_orders * unit_cost)) - budget
                )
                moq_violation_lines += int(
                    np.sum((current_orders > 0) & (current_orders < moq))
                )
            available = inventory + arrivals
            demand = scenarios[scenario, :, period]
            sold = np.minimum(available, demand)
            stockout = demand - sold
            inventory = available - sold
            demand_total += int(demand.sum())
            sold_total += int(sold.sum())
            stockout_total += int(stockout.sum())
            inventory_total += int(inventory.sum())
            holding_total += float(np.sum(inventory * holding_cost))
            shortage_total_cost += float(np.sum(stockout * shortage_cost))
            capacity_violation_units += max(0, int(inventory.sum()) - capacity)
        results.append(
            {
                "total_cost": purchase_cost + holding_total + shortage_total_cost,
                "purchase_cost": purchase_cost,
                "holding_cost": holding_total,
                "shortage_cost": shortage_total_cost,
                "demand_units": demand_total,
                "sold_units": sold_total,
                "stockout_units": stockout_total,
                "fill_rate": 1.0 - stockout_total / demand_total if demand_total else 1.0,
                "average_inventory": inventory_total / horizon,
                "capacity_violation_units": capacity_violation_units,
                "budget_violation": budget_violation,
                "moq_violation_lines": moq_violation_lines,
            }
        )
    return summarize_simulations(results)


def run_configuration(
    data: dict,
    optimization_scenarios: np.ndarray,
    evaluation_scenarios: np.ndarray,
    *,
    stockout_multiplier: float,
    holding_rate: float,
    capacity_scale: float,
    cvar_lambda: float,
    moq: int,
    solve_base_models: bool,
) -> tuple[dict, pd.DataFrame]:
    unit_cost, holding_cost, shortage_cost = cost_parameters(
        data,
        {
            "stockout_multiplier": stockout_multiplier,
            "holding_rate": holding_rate,
        },
    )
    forecast_mean = data["forecast_mean"]
    initial_inventory = data["initial_inventory"]
    # Newsvendor uses the item-specific critical ratio.
    item_critical_ratio = shortage_cost / (
        shortage_cost + HORIZON * holding_cost
    )
    baseline_capacity = int(
        math.ceil(
            max(
                float(
                    initial_inventory.sum()
                    + np.ceil(
                        np.max(optimization_scenarios.sum(axis=2), axis=0).sum()
                    )
                ),
                50.0,
            )
            / 10.0
        )
        * 10
    )
    capacity = max(
        moq,
        int(math.ceil((baseline_capacity * capacity_scale) / 10.0) * 10),
    )
    baseline_budget = float(
        np.sum(
            unit_cost
            * np.maximum(
                moq,
                np.ceil(
                    np.max(optimization_scenarios.sum(axis=2), axis=0)
                ).astype(int),
            )
        )
    )
    budget = float(math.ceil((0.50 * baseline_budget) / 100.0) * 100)
    budget_cents = int(round(budget * 100))

    demand_4_total = optimization_scenarios.sum(axis=2)
    demand_3_total = optimization_scenarios[:, :, :3].sum(axis=2)
    newsvendor = np.zeros((len(data["products"]), HORIZON), dtype=int)
    base_stock = np.zeros(len(data["products"]), dtype=float)
    for item in range(len(data["products"])):
        newsvendor[item, 0] = int(
            math.ceil(
                empirical_critical_quantile(
                    demand_4_total[:, item], float(item_critical_ratio[item])
                )
            )
        )
        base_stock[item] = empirical_critical_quantile(
            demand_3_total[:, item], float(item_critical_ratio[item])
        )

    policies = {}
    policies["Newsvendor"] = evaluate_fixed_orders(
        newsvendor,
        evaluation_scenarios,
        initial_inventory,
        unit_cost,
        holding_cost,
        shortage_cost,
        capacity,
        budget,
        moq,
    )
    policies["Base_stock"] = evaluate_base_stock(
        base_stock,
        evaluation_scenarios,
        initial_inventory,
        unit_cost,
        holding_cost,
        shortage_cost,
        capacity,
        budget,
        moq,
    )

    orders = {"Newsvendor": newsvendor.copy()}
    metadata = {}
    if solve_base_models:
        deterministic_demand = np.rint(forecast_mean)[None, :, None].repeat(
            HORIZON, axis=2
        )
        deterministic_orders, deterministic_meta = solve_cpsat(
            deterministic_demand.astype(int),
            initial_inventory,
            unit_cost,
            holding_cost,
            shortage_cost,
            capacity,
            budget_cents,
            moq,
            risk_averse=False,
            cvar_lambda=0.0,
            alpha=CVAR_ALPHA,
            time_limit=45.0,
        )
        stochastic_orders, stochastic_meta = solve_cpsat(
            optimization_scenarios,
            initial_inventory,
            unit_cost,
            holding_cost,
            shortage_cost,
            capacity,
            budget_cents,
            moq,
            risk_averse=False,
            cvar_lambda=0.0,
            alpha=CVAR_ALPHA,
            time_limit=45.0,
        )
        risk_orders, risk_meta = solve_cpsat(
            optimization_scenarios,
            initial_inventory,
            unit_cost,
            holding_cost,
            shortage_cost,
            capacity,
            budget_cents,
            moq,
            risk_averse=True,
            cvar_lambda=cvar_lambda,
            alpha=CVAR_ALPHA,
            time_limit=45.0,
        )
        metadata = {
            "Deterministic_CP_SAT": deterministic_meta,
            "Stochastic_CP_SAT": stochastic_meta,
            "Stochastic_CP_SAT_CVaR": risk_meta,
        }
        for name, quota in (
            ("Deterministic_CP_SAT", deterministic_orders),
            ("Stochastic_CP_SAT", stochastic_orders),
            ("Stochastic_CP_SAT_CVaR", risk_orders),
        ):
            orders[name] = quota
            policies[name] = evaluate_fixed_orders(
                quota,
                evaluation_scenarios,
                initial_inventory,
                unit_cost,
                holding_cost,
                shortage_cost,
                capacity,
                budget,
                moq,
            )

    assumptions = {
        "store_id": data["store_id"],
        "product_count": len(data["products"]),
        "horizon_weeks": HORIZON,
        "lead_time_weeks": LEAD_TIME,
        "moq_units": moq,
        "capacity_units": capacity,
        "capacity_scale": capacity_scale,
        "baseline_capacity_units": baseline_capacity,
        "budget_per_order_period": budget,
        "holding_rate_per_unit_cost_per_week": holding_rate,
        "stockout_cost_multiplier_of_unit_cost": stockout_multiplier,
        "cvar_alpha": CVAR_ALPHA,
        "cvar_lambda": cvar_lambda,
        "risk_objective": "(1-lambda) * E[cost] + lambda * CVaR_0.10(cost)",
        "forecast_input": (
            "Pair-specific mean of uncensored weeks 30-42; shared by every strategy."
        ),
        "scenario_generation": (
            "Correlated four-week historical ratio blocks. Missing history within a "
            "block is a scenario-generator mean expectation, never an observed zero."
        ),
    }
    return {"assumptions": assumptions, "policies": policies, "solver_metadata": metadata}, pd.DataFrame(
        [
            {
                "policy": policy,
                "product_no": product,
                "period": period,
                "order_units": int(orders[policy][index, period]),
            }
            for policy in orders
            for index, product in enumerate(data["products"])
            for period in range(HORIZON)
        ]
    )


def main() -> None:
    np.random.seed(SEED)
    data = build_data()
    optimization_scenarios = make_scenario_pool(
        data, OPTIMIZATION_BASE_STARTS, OPTIMIZATION_SCENARIOS, seed=1042
    )
    evaluation_scenarios = make_scenario_pool(
        data, EVALUATION_BASE_STARTS, EVALUATION_SCENARIOS, seed=2042
    )
    baseline, orders_frame = run_configuration(
        data,
        optimization_scenarios,
        evaluation_scenarios,
        stockout_multiplier=INITIAL_STOCKOUT_MULTIPLIER,
        holding_rate=INITIAL_HOLDING_RATE,
        capacity_scale=INITIAL_CAPACITY_SCALE,
        cvar_lambda=CVAR_LAMBDA,
        moq=MOQ,
        solve_base_models=True,
    )

    sensitivity = {}
    settings = {
        "high_stockout_cost": {
            "stockout_multiplier": 4.0,
            "holding_rate": 0.01,
            "capacity_scale": 1.0,
            "cvar_lambda": 0.5,
            "moq": MOQ,
        },
        "high_holding_cost": {
            "stockout_multiplier": 2.0,
            "holding_rate": 0.02,
            "capacity_scale": 1.0,
            "cvar_lambda": 0.5,
            "moq": MOQ,
        },
        "higher_risk_weight": {
            "stockout_multiplier": 2.0,
            "holding_rate": 0.01,
            "capacity_scale": 1.0,
            "cvar_lambda": 0.75,
            "moq": MOQ,
        },
        "capacity_stress_90pct": {
            "stockout_multiplier": 2.0,
            "holding_rate": 0.01,
            "capacity_scale": 0.9,
            "cvar_lambda": 0.5,
            "moq": MOQ,
        },
        "moq_1_units": {
            "stockout_multiplier": 2.0,
            "holding_rate": 0.01,
            "capacity_scale": 1.0,
            "cvar_lambda": 0.5,
            "moq": 1,
        },
    }
    for name, setting in settings.items():
        result, _ = run_configuration(
            data,
            optimization_scenarios,
            evaluation_scenarios,
            solve_base_models=True,
            **setting,
        )
        sensitivity[name] = result

    scenario_records = []
    for policy, values in baseline["policies"].items():
        for metric, value in values.items():
            scenario_records.append(
                {"policy": policy, "metric": metric, "value": value}
            )
    pd.DataFrame(scenario_records).to_csv(
        ROOT / "inventory_strategy_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    orders_frame.head(3000).to_csv(
        ROOT / "inventory_order_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result = {
        "seed": SEED,
        "selection": {
            "store_rule": (
                "Among stores with >=20 eligible high-inventory-coverage pairs (>=25 "
                "known training weeks), choose the highest training demand-to-ending-inventory "
                "turnover ratio; ties resolve by store_id. Uses weeks 13-42 only."
            ),
            "selected_store": data["store_id"],
            "eligible_pairs": len(data["products"]),
            "pair_rule": (
                "coverage >=90% in the first 18 weeks and at least 25 known uncensored "
                "target weeks in weeks 13-42; no test-period demand filter"
            ),
            "store_scores_top10": data["store_scores"].head(10).to_dict(
                orient="records"
            ),
        },
        "scenario_design": {
            "optimization": {
                "base_blocks": OPTIMIZATION_BASE_STARTS,
                "sample_count": OPTIMIZATION_SCENARIOS,
                "seed": 1042,
            },
            "evaluation": {
                "base_blocks": EVALUATION_BASE_STARTS,
                "sample_count": EVALUATION_SCENARIOS,
                "seed": 2042,
            },
            "independence": (
                "Evaluation draws from weeks 31-42 blocks only; optimization draws "
                "from weeks 13-28 blocks only. Evaluation thresholds are independent "
                "of test sales, but both are simulated distributions rather than observed demand labels."
            ),
        },
        "baseline": baseline,
        "sensitivity": sensitivity,
        "limitations": [
            "Lead time, MOQ, budget, capacity, holding and shortage costs are simulation assumptions.",
            "The Retail Stocks data are sparse and stockout-censored; simulated demand is not a ground-truth demand series.",
            "CP-SAT orders at weeks 0 and 1 are common across scenarios. They do not adapt to later outcomes, avoiding future-information leakage.",
            "Base-stock adapts week-1 ordering only to observed week-0 demand; CP-SAT uses fixed scenario-independent planned orders.",
        ],
    }
    (ROOT / "inventory_strategy_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "selection": result["selection"],
                "baseline": baseline,
                "sensitivity": {
                    name: result["sensitivity"][name]["policies"][
                        "Stochastic_CP_SAT_CVaR"
                    ]
                    for name in result["sensitivity"]
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
