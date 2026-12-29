from __future__ import annotations

import asyncio

import orjson
from langchain_core.tools import BaseTool, tool

from analytics_agent.planning.data import dataset_available
from analytics_agent.planning.global_planning import (
    global_catalog as _global_catalog,
)
from analytics_agent.planning.global_planning import (
    global_sku_forecast as _global_sku_forecast,
)
from analytics_agent.planning.global_planning import (
    global_sku_replenish as _global_sku_replenish,
)
from analytics_agent.planning.lineage import require_actual_inventory
from analytics_agent.planning.optimization import optimize_inventory as _optimize_inventory
from analytics_agent.planning.probabilistic import probability_forecast as _forecast_demand
from analytics_agent.planning.stochastic import risk_optimize


def _json(data: dict) -> str:
    return orjson.dumps(data, option=orjson.OPT_SORT_KEYS).decode()


def _dataset_error(scenario: str) -> str | None:
    if dataset_available(scenario):
        return None
    return (
        f"规划场景 {scenario!r} 不可用。请先运行对应的数据生成脚本，并检查 PLANNING_DATA_DIR 配置。"
    )


@tool
async def forecast_demand(
    category: str = "",
    warehouse: str = "",
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    scenario: str = "actual",
) -> str:
    """Forecast weekly demand with rolling model selection and calibrated intervals.

    Use this for future demand questions, forecast charts, or as the first step
    of inventory planning. Categories can be English IDs or Chinese names.
    Warehouses can be IDs, full names, city names, or comma-separated values.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        horizon_weeks: forecast horizon from 1 to 12 weeks.
        service_level: nominal two-sided prediction interval coverage, e.g. 0.95.
        scenario: actual or sim. See lineage for the actual declared inventory kind; demand history can be shared.
    """
    if error := _dataset_error(scenario):
        return _json({"error": error})
    try:
        result = await asyncio.to_thread(
            _forecast_demand,
            category,
            warehouse,
            horizon_weeks,
            service_level,
            scenario,
        )
        return _json(result)
    except Exception as exc:
        return _json({"error": f"需求预测失败：{exc}"})


@tool
async def optimize_inventory(
    category: str = "",
    warehouse: str = "",
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    target_weeks_of_supply: int = 8,
    mode: str = "auto",
    risk_weight: float = 0.5,
) -> str:
    """Create a simulated integer weekly replenishment plan with Google OR-Tools.

    This tool always uses the low simulated inventory scenario so replenishment
    decisions are visible. It first forecasts demand with the selected ETS
    route, then solves the primary deterministic CP-SAT inventory model with
    lead time, MOQ, warehouse capacity, holding, purchase, stockout, and
    fixed-order costs. Stochastic CVaR is retained only as an explicit
    historical mode. Use this for generic replenishment, inventory
    optimization, simulation, purchase quantities, or stockout tests. For
    real/current inventory health, use analyze_inventory_health instead.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        horizon_weeks: planning horizon from 1 to 12 weeks.
        service_level: minimum service level, e.g. 0.95.
        target_weeks_of_supply: healthy target inventory coverage, default 8 weeks.
        mode: deterministic by default (auto); explicit stochastic is historical CVaR.
        risk_weight: CVaR objective weight, 0 to 5.
    """
    if error := _dataset_error("sim"):
        return _json({"error": error})
    try:
        if mode not in {"auto", "deterministic", "stochastic"}:
            raise ValueError("Unknown optimization mode")
        if mode == "auto":
            mode = "deterministic"
        result = await asyncio.to_thread(
            risk_optimize,
            category,
            warehouse,
            horizon_weeks,
            service_level,
            "sim",
            scenario_count=8 if mode == "stochastic" else 1,
            risk_weight=risk_weight if mode == "stochastic" else 0.0,
        )
        result["routing_mode"] = mode
        result["target_weeks_of_supply"] = target_weeks_of_supply
        result["target_coverage_note"] = (
            "Target weeks is advisory; service and modeled end-of-week capacity are hard constraints."
        )
        return _json(result)
    except Exception as exc:
        return _json({"error": f"库存优化失败：{exc}"})


@tool
async def analyze_inventory_health(
    category: str = "",
    warehouse: str = "",
    target_weeks_of_supply: int = 8,
) -> str:
    """Assess the real/current inventory snapshot without implying replenishment.

    Use this only when the user explicitly asks about current/real inventory,
    excess stock, coverage weeks, stock health, or whether replenishment should
    stop. Generic requests for an optimization or simulation must use
    optimize_inventory instead.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        target_weeks_of_supply: healthy target coverage, default 8 weeks.
    """
    if error := _dataset_error("actual"):
        return _json({"error": error})
    try:
        lineage = require_actual_inventory()
        result = await asyncio.to_thread(
            _optimize_inventory,
            category=category,
            warehouse=warehouse,
            horizon_weeks=4,
            service_level=0.95,
            target_weeks_of_supply=target_weeks_of_supply,
            scenario="actual",
            time_limit_seconds=3,
        )
        return _json(
            {
                "scenario": "actual",
                "lineage": lineage,
                "method": result.get("method"),
                "status": result.get("status"),
                "target_weeks_of_supply": result.get("target_weeks_of_supply"),
                "inventory_health_summary": result.get("inventory_health_summary"),
                "inventory_health": result.get("inventory_health"),
                "capacity_warnings": result.get("capacity_warnings", []),
            }
        )
    except Exception as exc:
        return _json({"error": f"库存健康分析失败：{exc}"})


@tool
async def sku_demand_forecast(
    product_id: str,
    store_id: str,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
) -> str:
    """Forecast one M5 SKU-store through the frozen unified final route.

    Use this when the user supplies an item/product ID and store ID. The
    response reports the selected point model, validation selection basis,
    calibrated interval method, forecast rows and benchmark boundary. The
    route currently selects ETS with residual Conformal intervals; no model is
    retrained at request time. M5 has no inventory quantity, so this tool
    returns demand only.

    Args:
        product_id: M5 item ID, for example FOODS_1_001.
        store_id: M5 store ID, for example WI_2 or CA_1.
        horizon_weeks: Direct horizon from 1 to 4 weeks.
        service_level: Calibrated interval level, currently 0.90 or 0.95.
    """
    try:
        result = await asyncio.to_thread(
            _global_sku_forecast,
            product_id,
            store_id,
            horizon_weeks,
            service_level,
        )
        return _json(result)
    except Exception as exc:
        return _json({"error": f"Global SKU forecast failed: {exc}"})


@tool
async def sku_inventory_plan(
    product_id: str,
    store_id: str,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    risk_weight: float = 0.5,
    mode: str = "auto",
    scenario_count: int = 12,
    initial_inventory_units: int = -1,
    budget: float = -1.0,
) -> str:
    """Run the final SKU forecast and deterministic constrained CP-SAT plan.

    M5 provides observed demand and price only. Inventory, procurement cost,
    holding/stockout costs, MOQ, lead time, capacity, and budget are returned
    as explicit simulation assumptions in every result. The default initial
    inventory is simulated from the rounded-up first-week point forecast.
    ``auto`` routes to the final deterministic CP-SAT path. Stochastic CVaR
    remains available only when explicitly requested as a historical path.

    Args:
        product_id: M5 item ID in the frozen global subset.
        store_id: M5 store ID.
        horizon_weeks: Planning horizon from 1 to 4 weeks.
        service_level: Hard modeled service level, 0.90 or 0.95.
        risk_weight: Historical CVaR weight from 0 to 5; ignored by default deterministic mode.
        mode: auto, deterministic, or stochastic.
        scenario_count: 2-30 optimization scenarios in stochastic mode.
        initial_inventory_units: simulated starting stock; -1 uses the default rule.
        budget: simulated purchase budget; -1 uses the documented automatic rule.
    """
    try:
        result = await asyncio.to_thread(
            _global_sku_replenish,
            product_id=product_id,
            store_id=store_id,
            horizon_weeks=horizon_weeks,
            service_level=service_level,
            risk_weight=risk_weight,
            mode=mode,
            scenario_count=scenario_count,
            initial_inventory_units=initial_inventory_units,
            budget=budget,
        )
        return _json(result)
    except Exception as exc:
        return _json({"error": f"Global SKU inventory planning failed: {exc}"})


@tool
async def global_sku_catalog() -> str:
    """Return metadata and example product-store pairs for the frozen M5 model."""
    try:
        result = await asyncio.to_thread(_global_catalog)
        return _json(result)
    except Exception as exc:
        return _json({"error": f"Global SKU catalog failed: {exc}"})


def get_planning_tools() -> list[BaseTool]:
    return [
        forecast_demand,
        optimize_inventory,
        analyze_inventory_health,
        sku_demand_forecast,
        sku_inventory_plan,
        global_sku_catalog,
    ]
