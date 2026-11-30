from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from analytics_agent.planning.data import (
    load_assumptions,
    load_capacity,
    load_inventory,
)
from analytics_agent.planning.forecast import forecast_demand


def optimize_inventory(
    category: str | list[str] | None = None,
    warehouse: str | list[str] | None = None,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    target_weeks_of_supply: int = 8,
    scenario: str = "sim",
    time_limit_seconds: float = 10.0,
) -> dict[str, Any]:
    from ortools.sat.python import cp_model

    forecast = forecast_demand(
        category=category,
        warehouse=warehouse,
        horizon_weeks=horizon_weeks,
        service_level=service_level,
        scenario=scenario,
    )
    horizon = int(forecast["horizon_weeks"])
    target_weeks = max(1, min(int(target_weeks_of_supply), 52))
    forecast_rows = forecast["rows"]

    forecast_by_series: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in forecast_rows:
        forecast_by_series[(row["category"], row["warehouse_id"])].append(row)
    for rows in forecast_by_series.values():
        rows.sort(key=lambda row: row["week_start"])

    inventory_by_series = {
        (row["category"], row["warehouse_id"]): row for row in load_inventory(scenario)
    }
    assumptions_by_series = {
        (row["category"], row["warehouse_id"]): row for row in load_assumptions(scenario)
    }
    capacity_rows = load_capacity(scenario)
    capacity_by_warehouse = {
        row["warehouse_id"]: int(row["model_capacity_units"]) for row in capacity_rows
    }
    capacity_metadata = {
        row["warehouse_id"]: {
            "source_capacity_value": int(row["source_capacity_value"]),
            "source_capacity_uom": row["source_capacity_uom"],
            "target_initial_utilization": float(row["target_initial_utilization"]),
            "model_capacity_units": int(row["model_capacity_units"]),
            "capacity_basis": row["capacity_basis"],
        }
        for row in capacity_rows
    }

    selected_warehouses = sorted({key[1] for key in forecast_by_series})
    inventory_health: list[dict[str, Any]] = []
    for key, rows in sorted(forecast_by_series.items()):
        inventory_row = inventory_by_series.get(key)
        if inventory_row is None:
            continue
        total_forecast = sum(int(row["forecast_units"]) for row in rows)
        weekly_demand = total_forecast / horizon
        available = max(0, int(inventory_row["available_units"]))
        safety_stock = max(int(row.get("safety_stock_units", 0)) for row in rows)
        target_inventory = math.ceil(weekly_demand * target_weeks + safety_stock)
        excess_units = max(0, available - target_inventory)
        coverage_weeks = round(available / weekly_demand, 2) if weekly_demand > 0 else None
        if coverage_weeks is None:
            status = "无预测需求"
            action = "检查需求口径和数据质量，不应仅凭零需求继续补货。"
        elif coverage_weeks >= target_weeks * 3:
            status = "严重过剩"
            action = "暂停补货，停止追加采购，优先制定促销、清货或跨仓调剂方案。"
        elif coverage_weeks >= target_weeks * 1.5:
            status = "过剩"
            action = "暂停常规补货，评估促销去化和采购计划下调。"
        elif coverage_weeks >= target_weeks * 0.5:
            status = "合理"
            action = "维持当前库存策略并按预测检查补货。"
        else:
            status = "不足"
            action = "按 OR-Tools 补货计划下单，并关注提前期。"
        inventory_health.append(
            {
                "category": key[0],
                "category_name_zh": rows[0]["category_name_zh"],
                "warehouse_id": key[1],
                "warehouse_name": rows[0]["warehouse_name"],
                "available_units": available,
                "forecast_units": total_forecast,
                "weekly_demand_units": round(weekly_demand, 2),
                "coverage_weeks": coverage_weeks,
                "target_weeks_of_supply": target_weeks,
                "target_inventory_units": target_inventory,
                "excess_inventory_units": excess_units,
                "status": status,
                "suggested_action": action,
            }
        )

    capacity_warnings: list[str] = []
    for warehouse_id in selected_warehouses:
        initial_total = sum(
            int(inventory_by_series[key]["available_units"])
            for key in forecast_by_series
            if key[1] == warehouse_id and key in inventory_by_series
        )
        if initial_total > capacity_by_warehouse[warehouse_id]:
            capacity_warnings.append(
                f"仓库 {warehouse_id} 的期初可用库存 {initial_total} "
                f"超过容量 {capacity_by_warehouse[warehouse_id]}；"
                "模型将允许临时超容并计入高额惩罚。"
            )

    model = cp_model.CpModel()
    scale = 1000
    objective_terms: list[Any] = []
    series_vars: dict[tuple[str, str], dict[str, list]] = {}
    capacity_excess_vars: dict[str, list] = {}
    capacity_penalty = round(
        max(
            float(assumptions_by_series[key]["stockout_cost_per_unit"])
            for key in forecast_by_series
        )
    )

    for key, rows in sorted(forecast_by_series.items()):
        inventory_row = inventory_by_series.get(key)
        assumptions = assumptions_by_series.get(key)
        if inventory_row is None or assumptions is None:
            raise ValueError(f"缺少 {key[0]} / {key[1]} 的库存或规划假设")

        demand = [max(0, int(row["forecast_units"])) for row in rows]
        safety_stock = max(int(row.get("safety_stock_units", 0)) for row in rows)
        moq = max(1, int(assumptions["moq_units"]))
        lead_time = max(0, int(assumptions["lead_time_weeks"]))
        max_order = max(
            moq,
            math.ceil(sum(demand) + safety_stock * horizon + moq),
        )
        capacity = capacity_by_warehouse[key[1]]
        initial_inventory = max(0, int(inventory_row["available_units"]))
        inventory_upper = max(capacity, initial_inventory + max_order)

        order_vars = [
            model.new_int_var(0, max_order, f"order_{key[0]}_{key[1]}_{t}") for t in range(horizon)
        ]
        inventory_vars = [
            model.new_int_var(0, inventory_upper, f"inventory_{key[0]}_{key[1]}_{t}")
            for t in range(horizon)
        ]
        lost_vars = [
            model.new_int_var(0, demand[t], f"lost_{key[0]}_{key[1]}_{t}") for t in range(horizon)
        ]
        order_active = [
            model.new_bool_var(f"order_active_{key[0]}_{key[1]}_{t}") for t in range(horizon)
        ]

        for t in range(horizon):
            start_inventory = initial_inventory if t == 0 else inventory_vars[t - 1]
            arrival = order_vars[t - lead_time] if t >= lead_time else 0
            model.add(inventory_vars[t] == start_inventory + arrival - demand[t] + lost_vars[t])
            model.add(order_vars[t] <= max_order * order_active[t])
            model.add(order_vars[t] >= moq * order_active[t])

        total_demand = sum(demand)
        max_lost = math.floor((1.0 - service_level) * total_demand)
        model.add(sum(lost_vars) <= max_lost)

        purchase = round(float(assumptions["unit_purchase_cost"]) * scale)
        holding = round(float(assumptions["holding_cost_per_unit_week"]) * scale)
        stockout = round(float(assumptions["stockout_cost_per_unit"]) * scale)
        fixed = round(float(assumptions["fixed_order_cost"]) * scale)
        objective_terms.extend(
            purchase * order_vars[t]
            + holding * inventory_vars[t]
            + stockout * lost_vars[t]
            + fixed * order_active[t]
            for t in range(horizon)
        )
        series_vars[key] = {
            "order": order_vars,
            "inventory": inventory_vars,
            "lost": lost_vars,
            "active": order_active,
            "forecast_rows": rows,
        }

    for warehouse_id in selected_warehouses:
        capacity = capacity_by_warehouse[warehouse_id]
        excess_vars = [
            model.new_int_var(
                0,
                sum(
                    max(
                        capacity_by_warehouse[warehouse_id],
                        int(inventory_by_series[key]["available_units"])
                        + math.ceil(
                            sum(int(row["forecast_units"]) for row in forecast_by_series[key])
                            + 1000
                        ),
                    )
                    for key in forecast_by_series
                    if key[1] == warehouse_id
                ),
                f"capacity_excess_{warehouse_id}_{t}",
            )
            for t in range(horizon)
        ]
        capacity_excess_vars[warehouse_id] = excess_vars
        for t in range(horizon):
            model.add(
                sum(
                    series_vars[key]["inventory"][t]
                    for key in series_vars
                    if key[1] == warehouse_id
                )
                <= capacity + excess_vars[t]
            )
            objective_terms.append(round(capacity_penalty * 2.0 * scale) * excess_vars[t])

    model.minimize(sum(objective_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1.0, min(time_limit_seconds, 60.0))
    solver.parameters.num_search_workers = 8
    solver_status = solver.solve(model)
    status_name = solver.status_name(solver_status)
    if solver_status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "status": status_name,
            "error": "OR-Tools 未找到可行的库存补货方案",
            "horizon_weeks": horizon,
            "service_level": service_level,
        }

    plan_rows: list[dict[str, Any]] = []
    series_summary: list[dict[str, Any]] = []
    purchase_cost_total = 0.0
    holding_cost_total = 0.0
    stockout_cost_total = 0.0
    fixed_order_cost_total = 0.0
    for key, variables in sorted(series_vars.items()):
        rows = variables["forecast_rows"]
        assumptions = assumptions_by_series[key]
        order_total = 0
        lost_total = 0
        ending_inventory = 0
        for t, row in enumerate(rows):
            order_units = int(solver.value(variables["order"][t]))
            ending_units = int(solver.value(variables["inventory"][t]))
            lost_units = int(solver.value(variables["lost"][t]))
            order_total += order_units
            lost_total += lost_units
            ending_inventory = ending_units
            purchase_cost_total += order_units * float(assumptions["unit_purchase_cost"])
            holding_cost_total += ending_units * float(assumptions["holding_cost_per_unit_week"])
            stockout_cost_total += lost_units * float(assumptions["stockout_cost_per_unit"])
            if order_units > 0:
                fixed_order_cost_total += float(assumptions["fixed_order_cost"])
            plan_rows.append(
                {
                    "week_start": row["week_start"],
                    "category": key[0],
                    "category_name_zh": row["category_name_zh"],
                    "warehouse_id": key[1],
                    "warehouse_name": row["warehouse_name"],
                    "forecast_units": row["forecast_units"],
                    "safety_stock_units": row["safety_stock_units"],
                    "order_units": order_units,
                    "ending_inventory_units": ending_units,
                    "lost_sales_units": lost_units,
                }
            )
        series_summary.append(
            {
                "category": key[0],
                "warehouse_id": key[1],
                "forecast_units": sum(int(row["forecast_units"]) for row in rows),
                "order_units": order_total,
                "lost_sales_units": lost_total,
                "ending_inventory_units": ending_inventory,
            }
        )

    weekly_summary = []
    for week_start in sorted({row["week_start"] for row in plan_rows}):
        rows_for_week = [row for row in plan_rows if row["week_start"] == week_start]
        weekly_summary.append(
            {
                "week_start": week_start,
                "forecast_units": sum(row["forecast_units"] for row in rows_for_week),
                "order_units": sum(row["order_units"] for row in rows_for_week),
                "lost_sales_units": sum(row["lost_sales_units"] for row in rows_for_week),
                "ending_inventory_units": sum(
                    row["ending_inventory_units"] for row in rows_for_week
                ),
                "capacity_excess_units": sum(
                    int(solver.value(capacity_excess_vars[warehouse_id][t]))
                    for warehouse_id in selected_warehouses
                    for t, week in enumerate(sorted({row["week_start"] for row in plan_rows}))
                    if week == week_start
                ),
            }
        )

    capacity_penalty_cost = sum(
        int(solver.value(capacity_excess_vars[warehouse_id][t])) * capacity_penalty * 2.0
        for warehouse_id in selected_warehouses
        for t in range(horizon)
    )
    operating_cost = (
        purchase_cost_total + holding_cost_total + stockout_cost_total + fixed_order_cost_total
    )
    total_available = sum(row["available_units"] for row in inventory_health)
    total_forecast = sum(row["forecast_units"] for row in inventory_health)
    total_excess = sum(row["excess_inventory_units"] for row in inventory_health)
    aggregate_coverage = (
        round(total_available / (total_forecast / horizon), 2) if total_forecast > 0 else None
    )
    return {
        "method": "ortools_cp_sat",
        "scenario": scenario,
        "status": status_name,
        "objective_cost": round(solver.objective_value / scale, 2),
        "operating_cost": round(operating_cost, 2),
        "cost_breakdown": {
            "purchase_cost": round(purchase_cost_total, 2),
            "holding_cost": round(holding_cost_total, 2),
            "stockout_cost": round(stockout_cost_total, 2),
            "fixed_order_cost": round(fixed_order_cost_total, 2),
            "capacity_penalty_cost": round(capacity_penalty_cost, 2),
        },
        "horizon_weeks": horizon,
        "service_level": service_level,
        "target_weeks_of_supply": target_weeks,
        "series_count": len(series_summary),
        "forecast_method": forecast["method"],
        "inventory_health_summary": {
            "available_units": total_available,
            "forecast_units": total_forecast,
            "coverage_weeks": aggregate_coverage,
            "target_weeks_of_supply": target_weeks,
            "excess_inventory_units": total_excess,
            "status_counts": {
                status: sum(1 for row in inventory_health if row["status"] == status)
                for status in sorted({row["status"] for row in inventory_health})
            },
        },
        "inventory_health": inventory_health,
        "liquidation_schedule_available": False,
        "liquidation_caveat": (
            "当前数据集没有促销弹性、清货售价、报废成本和促销执行能力，"
            "因此工具只计算超出目标库存的数量和建议方向，不伪造清货时间表。"
        ),
        "capacity_warnings": capacity_warnings,
        "capacity_model": {
            warehouse_id: capacity_metadata[warehouse_id] for warehouse_id in selected_warehouses
        },
        "series_summary": series_summary,
        "weekly_summary": weekly_summary,
        "plan": plan_rows,
    }
