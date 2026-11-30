from __future__ import annotations

import asyncio

import orjson
from langchain_core.tools import BaseTool, tool

from analytics_agent.planning.data import dataset_available
from analytics_agent.planning.forecast import forecast_demand as _forecast_demand
from analytics_agent.planning.optimization import optimize_inventory as _optimize_inventory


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
    """Forecast weekly demand with Statsmodels ETS.

    Use this for future demand questions, forecast charts, or as the first step
    of inventory planning. Categories can be English IDs or Chinese names.
    Warehouses can be IDs, full names, city names, or comma-separated values.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        horizon_weeks: forecast horizon from 1 to 12 weeks.
        service_level: target service level used for safety stock, e.g. 0.95.
        scenario: actual or sim. Demand is the same; sim targets the simulated inventory set.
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
) -> str:
    """Create a simulated integer weekly replenishment plan with Google OR-Tools.

    This tool always uses the low simulated inventory scenario so replenishment
    decisions are visible. It first forecasts demand with ETS, then solves a
    CP-SAT inventory model with lead time, MOQ, warehouse capacity, holding,
    purchase, stockout, and fixed-order costs. Use it for generic replenishment,
    inventory optimization, simulation, purchase quantities, or stockout tests.
    For real/current inventory health, use analyze_inventory_health instead.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        horizon_weeks: planning horizon from 1 to 12 weeks.
        service_level: minimum service level, e.g. 0.95.
        target_weeks_of_supply: healthy target inventory coverage, default 8 weeks.
    """
    if error := _dataset_error("sim"):
        return _json({"error": error})
    try:
        result = await asyncio.to_thread(
            _optimize_inventory,
            category=category,
            warehouse=warehouse,
            horizon_weeks=horizon_weeks,
            service_level=service_level,
            target_weeks_of_supply=target_weeks_of_supply,
            scenario="sim",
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


def get_planning_tools() -> list[BaseTool]:
    return [forecast_demand, optimize_inventory, analyze_inventory_health]
