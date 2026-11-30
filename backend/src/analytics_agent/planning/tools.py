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
    scenario: str = "sim",
) -> str:
    """Create an integer weekly replenishment plan with Google OR-Tools.

    This tool first forecasts demand with ETS, then solves a CP-SAT inventory
    model with lead time, MOQ, warehouse capacity, holding, purchase, stockout,
    and fixed-order costs. Use it when the user asks for replenishment,
    inventory optimization, purchase quantities, or stockout reduction.

    Args:
        category: category ID/name, comma-separated list, or blank for all.
        warehouse: warehouse ID/name/city, comma-separated list, or blank for all.
        horizon_weeks: planning horizon from 1 to 12 weeks.
        service_level: minimum service level, e.g. 0.95.
        target_weeks_of_supply: healthy target inventory coverage, default 8 weeks.
        scenario: actual for real inventory, sim for the simulated replenishment scenario.
    """
    if error := _dataset_error(scenario):
        return _json({"error": error})
    try:
        result = await asyncio.to_thread(
            _optimize_inventory,
            category=category,
            warehouse=warehouse,
            horizon_weeks=horizon_weeks,
            service_level=service_level,
            target_weeks_of_supply=target_weeks_of_supply,
            scenario=scenario,
        )
        return _json(result)
    except Exception as exc:
        return _json({"error": f"库存优化失败：{exc}"})


def get_planning_tools() -> list[BaseTool]:
    return [forecast_demand, optimize_inventory]
