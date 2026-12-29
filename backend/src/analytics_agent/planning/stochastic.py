"""Shared open-loop orders, scenario-specific inventory, integer CVaR, explicit hard constraints."""

import math
import random
from collections import defaultdict
from typing import Any

from analytics_agent.planning.data import load_assumptions, load_capacity, load_inventory
from analytics_agent.planning.lineage import dataset_identity
from analytics_agent.planning.probabilistic import probability_forecast


def make_scenarios(forecast, count=8, seed=42):
    if not 2 <= count <= 30:
        raise ValueError("scenario_count must be 2–30")
    rng = random.Random(seed)
    rows = defaultdict(list)
    for r in forecast["rows"]:
        rows[(r["category"], r["warehouse_id"])].append(r["forecast_units"])
    meta = {(r["category"], r["warehouse_id"]): r for r in forecast["series"]}
    output = []
    for _ in range(count):
        demand = {}
        # Common historical origin preserves cross-series dependence where paths align.
        fraction = rng.random()
        for key, base in rows.items():
            m = meta[key]
            paths = [p for p in m["normalized_residual_paths"] if len(p) >= len(base)]
            if not paths:
                raise ValueError(
                    "Not enough complete calibration residual paths for scenario generation"
                )
            path = paths[min(len(paths) - 1, int(fraction * len(paths)))]
            demand[key] = [max(0, round(v + e * m["residual_scale"])) for v, e in zip(base, path)]
        output.append(demand)
    return output


def simulate(orders, demands, initial, assumptions, capacity, other):
    totals = {"demand": 0, "lost": 0, "cost": 0.0, "capacity_violation_units": 0}
    per_series = {k: [0, 0] for k in demands}
    inventory = dict(initial)
    horizon = len(next(iter(demands.values())))
    for t in range(horizon):
        occupancy = defaultdict(int, other)
        for key, demand in demands.items():
            a = assumptions[key]
            lead = int(a["lead_time_weeks"])
            q = orders[key][t]
            arrival = orders[key][t - lead] if t >= lead else 0
            available = inventory[key] + arrival
            lost = max(0, demand[t] - available)
            inventory[key] = max(0, available - demand[t])
            occupancy[key[1]] += inventory[key]
            totals["demand"] += demand[t]
            totals["lost"] += lost
            per_series[key][0] += demand[t]
            per_series[key][1] += lost
            totals["cost"] += (
                q * a["unit_purchase_cost"]
                + (a["fixed_order_cost"] if q else 0)
                + inventory[key] * a["holding_cost_per_unit_week"]
                + lost * a["stockout_cost_per_unit"]
            )
        totals["capacity_violation_units"] += sum(
            max(0, v - capacity[w]) for w, v in occupancy.items()
        )
    totals["fill_rate"] = 1 - totals["lost"] / max(1, totals["demand"])
    totals["minimum_series_fill_rate"] = min(
        1 - lost / max(1, demand) for demand, lost in per_series.values()
    )
    return totals


def risk_optimize(
    category="",
    warehouse="",
    horizon_weeks=4,
    service_level=0.95,
    scenario="sim",
    scenario_count=8,
    risk_weight=0.5,
    time_limit_seconds=15.0,
    seed=42,
):
    from ortools.sat.python import cp_model

    if not 0 <= risk_weight <= 5:
        raise ValueError("risk_weight must be 0–5")
    f = probability_forecast(category, warehouse, horizon_weeks, service_level, scenario)
    if scenario_count == 1:
        point = defaultdict(list)
        for row in f["rows"]:
            point[(row["category"], row["warehouse_id"])].append(row["forecast_units"])
        ds = [dict(point)]
        risk_weight = 0.0
    else:
        ds = make_scenarios(f, scenario_count, seed)
    keys = sorted(ds[0])
    h = int(horizon_weeks)
    inv = {(r["category"], r["warehouse_id"]): r for r in load_inventory(scenario)}
    assumptions = {(r["category"], r["warehouse_id"]): r for r in load_assumptions(scenario)}
    capacity = {r["warehouse_id"]: r["model_capacity_units"] for r in load_capacity(scenario)}
    initial = {k: inv[k]["available_units"] for k in keys}
    other: dict[str, int] = defaultdict(int)
    for k, r in inv.items():
        if k not in keys and k[1] in {x[1] for x in keys}:
            other[k[1]] += r["on_hand_units"]
        elif k in keys:
            other[k[1]] += max(0, r["on_hand_units"] - r["available_units"])
    model = cp_model.CpModel()
    orders = {}
    purchase = []
    guards = {}
    bounds = {}
    scale = 100
    for k in keys:
        a = assumptions[k]
        moq = max(1, a["moq_units"])
        lead = max(0, a["lead_time_weeks"])
        bound = max(moq, max(sum(s[k]) for s in ds) + moq)
        bounds[k] = bound
        orders[k] = [model.new_int_var(0, bound, f"q_{k}_{t}") for t in range(h)]
        for t, q in enumerate(orders[k]):
            active = model.new_bool_var(f"active_{k}_{t}")
            model.add(q <= bound * active)
            model.add(q >= moq * active)
            if t + lead >= h:
                model.add(q == 0)
            purchase.append(
                round(a["unit_purchase_cost"] * scale) * q
                + round(a["fixed_order_cost"] * scale) * active
            )
    costs = []
    max_cost = 0
    for k in keys:
        a = assumptions[k]
        b = bounds[k]
        d = max(sum(s[k]) for s in ds)
        max_cost += (
            h
            * (
                round(a["unit_purchase_cost"] * scale) * b
                + round(a["fixed_order_cost"] * scale)
                + round(a["holding_cost_per_unit_week"] * scale) * (initial[k] + h * b)
            )
            + round(a["stockout_cost_per_unit"] * scale) * d
        )
    max_cost = max(1, max_cost)
    for i, demand in enumerate(ds):
        end: dict[tuple[str, str], list[Any]] = {}
        terms = list(purchase)
        for k in keys:
            a = assumptions[k]
            lead = max(0, a["lead_time_weeks"])
            lost = []
            end[k] = []
            for t, d in enumerate(demand[k]):
                stock = model.new_int_var(0, initial[k] + h * bounds[k], f"i_{i}_{k}_{t}")
                shortage = model.new_int_var(0, d, f"l_{i}_{k}_{t}")
                prev = initial[k] if t == 0 else end[k][-1]
                arrival = orders[k][t - lead] if t >= lead else 0
                model.add(stock == prev + arrival - d + shortage)
                # Lost sales occur only when stock is exhausted.
                no_stock = model.new_bool_var(f"no_stock_{i}_{k}_{t}")
                model.add(stock == 0).only_enforce_if(no_stock)
                model.add(shortage == 0).only_enforce_if(no_stock.Not())
                end[k].append(stock)
                lost.append(shortage)
                terms.extend(
                    [
                        round(a["holding_cost_per_unit_week"] * scale) * stock,
                        round(a["stockout_cost_per_unit"] * scale) * shortage,
                    ]
                )
            flag = model.new_bool_var(f"service_{i}_{k}")
            model.add_assumption(flag)
            guards[flag.Index()] = f"service_level scenario={i} series={k}"
            model.add(
                sum(lost) <= math.floor((1 - service_level) * sum(demand[k]) + 1e-9)
            ).only_enforce_if(flag)
        for w in sorted({k[1] for k in keys}):
            flag = model.new_bool_var(f"capacity_{i}_{w}")
            model.add_assumption(flag)
            guards[flag.Index()] = f"end_inventory_capacity scenario={i} warehouse={w}"
            for t in range(h):
                model.add(
                    sum(end[k][t] for k in keys if k[1] == w) + other[w] <= capacity[w]
                ).only_enforce_if(flag)
        cost = model.new_int_var(0, max_cost, f"cost_{i}")
        model.add(cost == sum(terms))
        costs.append(cost)
    # alpha=.90, equal probabilities; scale objective to integer coefficients.
    eta = model.new_int_var(0, max_cost, "var90")
    excess = []
    for i, c in enumerate(costs):
        z = model.new_int_var(0, max_cost, f"excess_{i}")
        model.add(z >= c - eta)
        excess.append(z)
    rw = round(risk_weight * 100)
    n = len(ds)
    model.minimize(100 * sum(costs) + rw * n * eta + 10 * rw * sum(excess))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = min(60, max(1, time_limit_seconds))
    solver.parameters.num_search_workers = 1
    status = solver.solve(model)
    name = solver.status_name(status)
    base = {
        "method": "scenario_cp_sat_cvar" if n > 1 else "deterministic_cp_sat_hard_constraints",
        "scenario": scenario,
        "lineage": dataset_identity(scenario),
        "status": name,
        "scenario_count": n,
        "risk_weight": risk_weight,
        "cvar_alpha": 0.9,
        "service_level": service_level,
        "horizon_weeks": h,
    }
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        core = (
            solver.sufficient_assumptions_for_infeasibility()
            if status == cp_model.INFEASIBLE
            else []
        )
        return {
            **base,
            "error": "No verified feasible plan; hard constraints unchanged.",
            "conflict_core": [guards.get(x, str(x)) for x in core],
            "replanning_options": [
                "request more time",
                "review conflict with user; change only explicitly approved constraints",
            ],
        }
    quantities = {k: [solver.value(v) for v in orders[k]] for k in keys}
    checks = [simulate(quantities, d, initial, assumptions, capacity, other) for d in ds]
    if any(
        c["capacity_violation_units"] or c["minimum_series_fill_rate"] + 1e-9 < service_level
        for c in checks
    ):
        return {
            **base,
            "status": "VERIFICATION_FAILED",
            "error": "Independent simulation rejected solution",
        }
    validation = [
        simulate(quantities, d, initial, assumptions, capacity, other)
        for d in make_scenarios(f, max(2, scenario_count), seed + 1)
    ]
    losses = sorted(c["cost"] for c in checks)
    eta_value = losses[max(0, math.ceil(0.9 * n) - 1)]
    empirical_cvar = eta_value + 10 * sum(max(0, c - eta_value) for c in losses) / n
    return {
        **base,
        "expected_cost": sum(losses) / n,
        "empirical_cvar_90": empirical_cvar,
        "orders": [
            {"category": k[0], "warehouse_id": k[1], "week": t + 1, "order_units": v}
            for k in keys
            for t, v in enumerate(quantities[k])
        ],
        "scenario_metrics": checks,
        "resampled_scenario_metrics": validation,
        "verification": "passed_on_optimization_scenarios",
        "caveat": "Open-loop shared orders; validation resamples calibration paths, not an independent future test. Capacity is end-of-week, other stock is held constant.",
    }
