import asyncio

import pytest
from analytics_agent.agent.dag_runtime import Checkpoint, Plan, execute, validate, verify_artifacts
from analytics_agent.planning.lineage import dataset_identity, require_actual_inventory
from analytics_agent.planning.probabilistic import conformal_radius, probability_forecast
from analytics_agent.planning.stochastic import make_scenarios, simulate


def test_dag_cycle():
    p = Plan.model_validate(
        {
            "tasks": [
                {"id": "a", "tool": "read", "depends_on": ["b"]},
                {"id": "b", "tool": "read", "depends_on": ["a"]},
            ]
        }
    )
    with pytest.raises(ValueError, match="cycle"):
        validate(p, {"read": None})


def test_dag_checkpoint_reference_and_replan(tmp_path):
    calls = []

    async def read(args):
        calls.append(args)
        return {"value": args.get("x", 5)}

    async def fail(args):
        raise ValueError("broken")

    tools = {"read": read, "fail": fail}
    plan = Plan.model_validate(
        {
            "tasks": [
                {"id": "a", "tool": "read"},
                {"id": "b", "tool": "fail"},
                {
                    "id": "c",
                    "tool": "read",
                    "depends_on": ["a", "b"],
                    "args": {"x": {"$ref": "a.value"}},
                },
            ]
        }
    )
    cp = Checkpoint(tmp_path, "run")
    artifacts, errors = asyncio.run(execute(plan, tools, cp, {}))
    assert "a" in artifacts and errors["c"].startswith("SKIPPED")
    revised = Plan.model_validate(
        {
            "tasks": [
                {"id": "a", "tool": "read"},
                {
                    "id": "c",
                    "tool": "read",
                    "depends_on": ["a"],
                    "args": {"x": {"$ref": "a.value"}},
                },
            ]
        }
    )
    a, e = asyncio.run(execute(revised, tools, cp, {}, prior=(plan, artifacts)))
    assert not e and a["c"]["payload"]["value"] == 5 and len(calls) == 2
    a, e = asyncio.run(execute(revised, tools, cp, {}))
    assert len(calls) == 2 and not verify_artifacts(a)
    a["a"]["payload"]["value"] = 99
    assert verify_artifacts(a)


def test_lineage_fails_closed():
    assert dataset_identity("actual")["inventory_kind"] == "simulated"
    with pytest.raises(ValueError):
        require_actual_inventory()


def test_conformal_order_statistic():
    assert conformal_radius([1, 2, 3, 4], 0.8) == 4
    assert conformal_radius([1, 2], 0.95) is None


def test_seasonal_prediction_and_rolling_origins():
    from analytics_agent.planning.probabilistic import _selection_origins, predict

    values = [float(i) for i in range(1, 105)]
    assert predict(values, "seasonal_naive", 4) == [53.0, 54.0, 55.0, 56.0]
    origins = _selection_origins(217, 4)
    assert origins[0] == 104 and origins[-1] == 213 and len(origins) >= 8


def test_probability_and_scenarios():
    f = probability_forecast("apparel", "Dallas", 4)
    assert f["series_count"] == 1 and len(f["rows"]) == 4
    assert all(r["lower_units"] <= r["forecast_units"] <= r["upper_units"] for r in f["rows"])
    assert make_scenarios(f, 4, 12) == make_scenarios(f, 4, 12)


def test_simulation_lead_time_and_capacity():
    k = ("a", "w")
    assumptions = {
        k: {
            "lead_time_weeks": 1,
            "unit_purchase_cost": 1,
            "fixed_order_cost": 2,
            "holding_cost_per_unit_week": 1,
            "stockout_cost_per_unit": 4,
        }
    }
    r = simulate({k: [10, 0]}, {k: [5, 10]}, {k: 3}, assumptions, {"w": 9}, {"w": 0})
    assert r["lost"] == 2 and r["demand"] == 15 and r["capacity_violation_units"] == 0


def test_sql_ast_guard():
    pytest.importorskip("sqlglot")
    from analytics_agent.engines.sqlalchemy.sql_guard import readonly_sql

    assert "LIMIT 10" in readonly_sql("select * from products", "sqlite", 10).upper()
    for q in [
        "delete from products",
        "select 1; drop table products",
        "select load_extension('x')",
        "with x as (select 1) delete from products",
    ]:
        with pytest.raises(ValueError):
            readonly_sql(q, "sqlite", 10)


def test_risk_optimizer():
    pytest.importorskip("ortools")
    from analytics_agent.planning.stochastic import risk_optimize

    r = risk_optimize("apparel", "Dallas", 2, 0.8, scenario_count=3, time_limit_seconds=5)
    assert r["status"] in {"OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN"}
    if r["status"] in {"OPTIMAL", "FEASIBLE"}:
        assert r["verification"] == "passed_on_optimization_scenarios"


def test_evidence_chart_uses_exact_rows(tmp_path):
    from analytics_agent.agent.dag_runtime import evidence_chart

    rows = [
        {"week_start": "2024-04-01", "forecast_units": 10},
        {"week_start": "2024-04-08", "forecast_units": 15},
    ]

    async def read(args):
        return {"rows": rows}

    plan = Plan.model_validate({"tasks": [{"id": "f", "tool": "forecast"}]})
    arts, err = asyncio.run(execute(plan, {"forecast": read}, Checkpoint(tmp_path, "chart"), {}))
    assert not err
    chart = evidence_chart(arts)
    assert chart["vega_lite_spec"]["data"]["values"] == rows


def test_parallel_branches(tmp_path):
    async def scenario():
        entered = set()
        release = asyncio.Event()

        async def worker(args):
            entered.add(args["x"])
            if len(entered) == 2:
                release.set()
            await asyncio.wait_for(release.wait(), timeout=1)
            return {"x": args["x"]}

        plan = Plan.model_validate(
            {
                "tasks": [
                    {"id": "a", "tool": "work", "args": {"x": 1}},
                    {"id": "b", "tool": "work", "args": {"x": 2}},
                ]
            }
        )
        a, e = await execute(
            plan, {"work": worker}, Checkpoint(tmp_path, "parallel"), {}, max_parallel=2
        )
        assert not e and len(a) == 2

    asyncio.run(scenario())
