import json

import pytest
from analytics_agent.planning.global_planning import (
    global_catalog,
    global_sku_forecast,
    global_sku_replenish,
)
from analytics_agent.planning.tools import get_planning_tools


def first_product_pair() -> tuple[str, str]:
    sample = global_catalog()["products_sample"][0]
    return sample["product_id"], sample["store_id"]


def test_global_artifact_is_verified_and_old_tools_remain_available() -> None:
    catalog = global_catalog()
    assert catalog["model_version"] == "2.1.0-benchmark"
    assert catalog["final_route_version"] == "final-simplified-freeze"
    assert catalog["selected_model"] == "ETS"
    assert catalog["interval_method"] == "Validation residual Conformal"
    assert catalog["selection_basis"].startswith("ETS has the lowest")
    assert catalog["data_time_range"]["observed_start"] == "2011-01-29"
    assert catalog["data_time_range"]["observed_end"] == "2016-04-16"
    assert catalog["deployment_scope"]["not_for_production_purchase"] is True
    assert catalog["series_count"] == 1750
    assert len(catalog["stores"]) == 10
    assert len(catalog["departments"]) == 7
    assert {
        "forecast_demand",
        "optimize_inventory",
        "sku_demand_forecast",
        "sku_inventory_plan",
    }.issubset({tool.name for tool in get_planning_tools()})


def test_global_sku_forecast_uses_final_route_and_calibrated_interval() -> None:
    product_id, store_id = first_product_pair()
    result = global_sku_forecast(product_id, store_id, horizon_weeks=4, service_level=0.95)
    assert result["method"] == "m5_final_selected_point_model_residual_conformal"
    assert result["model_name"] == "ETS"
    assert result["route_version"] == "final-simplified-freeze"
    assert result["scenario"] == "m5_sku_store"
    assert result["inventory_kind"] == "not_available_in_m5"
    assert result["model_version"] == "2.1.0-benchmark"
    assert result["deployment_scope"]["not_for_production_purchase"] is True
    assert result["series_count"] == 1
    assert len(result["rows"]) == 4
    assert result["series"][0]["selected_model"] == "ETS"
    assert result["series"][0]["interval_model"] == "validation_residual_conformal"
    assert result["series"][0]["ets_spec"] in {
        "ses",
        "holt_additive",
        "holt_damped",
    }
    assert "validation_metrics" in result
    assert result["selection_basis"].startswith("ETS has the lowest")
    for row in result["rows"]:
        assert row["forecast_mean"] >= 0
        assert 0 <= row["lower_units"] <= row["upper_units"]
        assert row["interval_lower"] <= row["interval_upper"]


def test_global_forecast_supports_both_calibrated_service_levels() -> None:
    product_id, store_id = first_product_pair()
    for service_level in (0.90, 0.95):
        result = global_sku_forecast(
            product_id,
            store_id,
            horizon_weeks=2,
            service_level=service_level,
        )
        assert result["interval_nominal_coverage"] == service_level
        assert all(row["lower_units"] <= row["upper_units"] for row in result["rows"])
    with pytest.raises(ValueError):
        global_sku_forecast(
            product_id,
            store_id,
            horizon_weeks=2,
            service_level=0.80,
        )


def test_global_sku_replenishment_is_end_to_end_and_constraint_verified() -> None:
    product_id, store_id = first_product_pair()
    result = global_sku_replenish(
        product_id,
        store_id,
        horizon_weeks=4,
        time_limit_seconds=5,
    )
    assert result["status"] in {"OPTIMAL", "FEASIBLE"}
    assert result["scenario"] == "m5_sku_store_simulated_inventory"
    assert result["routing_mode"] == "deterministic"
    assert result["model_name"] == "ETS"
    assert result["inventory_kind"] == "simulated"
    assert result["forecast"]["method"] == "m5_final_selected_point_model_residual_conformal"
    assert len(result["plan"]) == 4
    assert sum(row["order_units"] for row in result["plan"]) > 0
    assert result["verification"]["status"] == "passed"
    assert result["verification"]["budget_violation_cost"] == 0
    assert result["verification"]["moq_violation_lines"] == 0
    assert result["verification"]["lead_time_violation_units"] == 0
    assert result["assumptions"]["moq_units"] == 10
    assert result["assumptions"]["lead_time_weeks"] == 1
    assert result["assumptions"]["production_status"].startswith(
        "historical benchmark demonstration only"
    )
    assert result["deployment_scope"]["not_for_production_purchase"] is True
    assert "M5 has no inventory" in result["inventory_basis"]
    assert "simulation assumptions" in result["assumptions"]["note"]


def test_explicit_stochastic_mode_keeps_historical_cqr_path() -> None:
    product_id, store_id = first_product_pair()
    result = global_sku_replenish(
        product_id,
        store_id,
        mode="stochastic",
        scenario_count=8,
        time_limit_seconds=5,
    )
    assert result["routing_mode"] == "stochastic"
    assert result["forecast_role"] == "historical_legacy_cqr_for_explicit_stochastic_mode"
    assert result["forecast"]["method"] == "global_lightgbm_tweedie_quantile_cqr"


def test_global_sku_replenishment_returns_actionable_infeasible_diagnostics() -> None:
    product_id, store_id = first_product_pair()
    result = global_sku_replenish(
        product_id,
        store_id,
        horizon_weeks=2,
        service_level=0.95,
        mode="deterministic",
        initial_inventory_units=0,
        budget=0,
    )
    assert result["status"] == "INFEASIBLE"
    assert result["error"].startswith("No verified feasible plan")
    assert result["conflict_core"]
    assert result["replanning_options"]


@pytest.mark.asyncio
async def test_global_planning_tools_complete_a_json_chain() -> None:
    tools = {tool.name: tool for tool in get_planning_tools()}
    product_id, store_id = first_product_pair()
    forecast_payload = json.loads(
        await tools["sku_demand_forecast"].ainvoke(
            {
                "product_id": product_id,
                "store_id": store_id,
                "horizon_weeks": 4,
                "service_level": 0.95,
            }
        )
    )
    plan_payload = json.loads(
        await tools["sku_inventory_plan"].ainvoke(
            {
                "product_id": product_id,
                "store_id": store_id,
                "mode": "deterministic",
                "horizon_weeks": 4,
            }
        )
    )
    assert "error" not in forecast_payload
    assert "error" not in plan_payload
    assert plan_payload["forecast"]["series"][0]["product_id"] == product_id
    assert plan_payload["forecast"]["model_name"] == "ETS"
    assert plan_payload["status"] in {"OPTIMAL", "FEASIBLE"}
    assert plan_payload["conformal_interval_bound_check"]["capacity_violation_units"] == 0
