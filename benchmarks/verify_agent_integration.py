"""Run compatibility tests and one real SKU forecast -> replenishment chain."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from analytics_agent.planning.global_planning import (
    global_catalog,
    global_sku_forecast,
    global_sku_replenish,
)
from analytics_agent.planning.tools import get_planning_tools


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


async def tool_chain():
    tools = {tool.name: tool for tool in get_planning_tools()}
    sample = global_catalog()["products_sample"][0]
    product_id, store_id = sample["product_id"], sample["store_id"]
    forecast = json.loads(
        await tools["sku_demand_forecast"].ainvoke(
            {
                "product_id": product_id,
                "store_id": store_id,
                "horizon_weeks": 4,
                "service_level": 0.95,
            }
        )
    )
    plan = json.loads(
        await tools["sku_inventory_plan"].ainvoke(
            {
                "product_id": product_id,
                "store_id": store_id,
                "horizon_weeks": 4,
                "service_level": 0.95,
                "mode": "stochastic",
                "scenario_count": 12,
            }
        )
    )
    return product_id, store_id, forecast, plan


def main() -> None:
    def run_tests(arguments):
        command = [sys.executable, "-m", "pytest", *arguments, "-q"]
        completed = subprocess.run(
            command,
            cwd=PROJECT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return {
            "command": " ".join(command),
            "return_code": completed.returncode,
            "output": completed.stdout.strip(),
        }

    targeted_tests = run_tests(
        [
            "tests/unit/test_planning.py",
            "tests/unit/test_global_planning.py",
        ]
    )
    full_unit_tests = run_tests(["tests/unit"])
    product_id, store_id, forecast, plan = asyncio.run(tool_chain())
    catalog = global_catalog()
    service_90 = global_sku_forecast(
        product_id, store_id, horizon_weeks=2, service_level=0.90
    )
    infeasible = global_sku_replenish(
        product_id,
        store_id,
        horizon_weeks=2,
        service_level=0.95,
        mode="deterministic",
        initial_inventory_units=0,
        budget=0,
    )
    result = {
        "passed": targeted_tests["return_code"] == 0
        and full_unit_tests["return_code"] == 0
        and "error" not in forecast
        and plan.get("status") in {"OPTIMAL", "FEASIBLE"}
        and plan.get("verification", {}).get("status") == "passed"
        and catalog.get("model_version") == "2.1.0-benchmark"
        and service_90.get("interval_nominal_coverage") == 0.90
        and infeasible.get("status") == "INFEASIBLE"
        and bool(infeasible.get("conflict_core"))
        and plan.get("deployment_scope", {}).get(
            "not_for_production_purchase"
        )
        is True,
        "pytest": targeted_tests,
        "full_unit_pytest": full_unit_tests,
        "compatibility": {
            "existing_tools_preserved": {
                "forecast_demand",
                "optimize_inventory",
                "analyze_inventory_health",
            }.issubset({tool.name for tool in get_planning_tools()}),
            "new_tools": [
                "sku_demand_forecast",
                "sku_inventory_plan",
                "global_sku_catalog",
            ],
        },
        "v21_model_management": {
            "model_version": catalog.get("model_version"),
            "data_time_range": catalog.get("data_time_range"),
            "deployment_scope": catalog.get("deployment_scope"),
            "service_level_90_nominal": service_90.get(
                "interval_nominal_coverage"
            ),
            "infeasible_status": infeasible.get("status"),
            "infeasible_conflict_core": infeasible.get("conflict_core"),
            "infeasible_replanning_options": infeasible.get(
                "replanning_options"
            ),
        },
        "end_to_end_tool_chain": {
            "input": {"product_id": product_id, "store_id": store_id},
            "forecast_method": forecast.get("method"),
            "forecast_rows": forecast.get("rows", []),
            "risk_route": forecast.get("risk_route"),
            "solver_status": plan.get("status"),
            "routing_mode": plan.get("routing_mode"),
            "plan": plan.get("plan", []),
            "assumptions": plan.get("assumptions", {}),
            "inventory_basis": plan.get("inventory_basis"),
            "verification": plan.get("verification"),
            "optimization_scenarios": plan.get("optimization_scenarios"),
            "independent_resampled_scenarios": plan.get(
                "independent_resampled_scenarios"
            ),
        },
    }
    (ROOT / "AGENT_INTEGRATION_CHECKS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
