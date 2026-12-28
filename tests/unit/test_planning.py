from analytics_agent.planning.data import (
    dataset_available,
    dataset_summary,
    load_capacity,
    load_inventory,
    resolve_categories,
    resolve_warehouses,
)
from analytics_agent.planning.forecast import forecast_demand
from analytics_agent.planning.optimization import optimize_inventory
from analytics_agent.planning.tools import get_planning_tools


def test_planning_dataset_and_filter_resolution() -> None:
    assert dataset_available("actual")
    assert dataset_available("sim")
    summary = dataset_summary()
    assert summary["train_rows"] == 1560
    assert summary["validation_rows"] == 390
    assert resolve_categories("服装") == ["apparel"]
    assert len(resolve_warehouses("Dallas")) == 1
    capacities = {row["warehouse_id"]: row for row in load_capacity()}
    inventory = load_inventory()
    on_hand_by_warehouse: dict[str, int] = {}
    for row in inventory:
        on_hand_by_warehouse[row["warehouse_id"]] = (
            on_hand_by_warehouse.get(row["warehouse_id"], 0) + row["on_hand_units"]
        )
    for warehouse_id, capacity in capacities.items():
        assert capacity["source_capacity_uom"] in {"unknown", "pieces"}
        assert capacity["model_capacity_units"] >= on_hand_by_warehouse[warehouse_id]
    simulated_inventory = load_inventory("sim")
    assert sum(row["available_units"] for row in simulated_inventory) == sum(
        row["available_units"] for row in inventory
    )
    assert {tool.name for tool in get_planning_tools()} == {
        "forecast_demand",
        "optimize_inventory",
        "analyze_inventory_health",
        "sku_demand_forecast",
        "sku_inventory_plan",
        "global_sku_catalog",
    }


def test_statsmodels_ets_forecast() -> None:
    result = forecast_demand(
        category="apparel",
        warehouse="Dallas",
        horizon_weeks=2,
        service_level=0.95,
    )
    assert result["method"] == "statsmodels_ets"
    assert result["series_count"] == 1
    assert len(result["rows"]) == 2
    assert all(row["forecast_units"] >= 0 for row in result["rows"])
    assert result["series"][0]["selected_model"] in {
        "ses",
        "holt_additive",
        "holt_damped",
    }


def test_ortools_inventory_optimization() -> None:
    result = optimize_inventory(
        category="apparel",
        warehouse="Dallas",
        horizon_weeks=2,
        service_level=0.95,
        target_weeks_of_supply=8,
        scenario="sim",
        time_limit_seconds=3,
    )
    assert result["method"] == "ortools_cp_sat"
    assert result["scenario"] == "sim"
    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert len(result["plan"]) == 2
    assert result["capacity_warnings"] == []
    assert result["cost_breakdown"]["capacity_penalty_cost"] == 0
    assert result["inventory_health"][0]["status"] == "不足"
    assert sum(row["order_units"] for row in result["plan"]) > 0
    assert result["liquidation_schedule_available"] is False
