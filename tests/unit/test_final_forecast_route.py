import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "benchmarks" / "final_selection"
ROUTE = ROOT / "data-planning-global" / "final_forecast_routes.json"

if str(FINAL) not in sys.path:
    sys.path.insert(0, str(FINAL))

from selection_policy import choose_model  # noqa: E402


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_final_route_matches_the_approved_dataset_model_matrix() -> None:
    route = load_json(ROUTE)
    assert route["frozen"] is True
    assert route["dataset_matrix"] == {
        "M5": [
            "Naive",
            "Mean4",
            "ETS",
            "TSB",
            "Global_LightGBM_Tweedie",
            "Quantile/CQR",
        ],
        "Retail Stocks": [
            "Naive",
            "Mean4",
            "ETS",
            "TSB",
            "Global_LightGBM_Tweedie",
            "KNN + 商品属性",
            "Quantile/CQR",
        ],
        "FreshRetailNet-50K": [
            "Naive",
            "Mean7",
            "Global_LightGBM_Tweedie",
        ],
    }
    assert route["routes"]["M5"]["selected_model"] == "ETS"
    assert route["routes"]["Retail Stocks"]["selected_model"] == "Global_LightGBM_Tweedie"
    assert route["routes"]["FreshRetailNet-50K"]["selected_model"] == "Global_LightGBM_Tweedie"
    assert route["routes"]["Retail Stocks"]["cold_start_model"] == "KNN + 商品属性"


def test_historical_models_are_not_part_of_the_default_route() -> None:
    route = load_json(ROUTE)
    selected = {value["selected_model"] for value in route["routes"].values()}
    default_candidates = {model for models in route["dataset_matrix"].values() for model in models}
    retired = set(route["historical_only"]["forecast_models"])
    assert selected.isdisjoint(retired)
    assert default_candidates.isdisjoint({"Croston", "SBA", "LightGBM L1", "LightGBM L2", "Hurdle"})
    assert {
        "Stochastic CP-SAT",
        "Stochastic CP-SAT + CVaR",
        "Newsvendor",
    }.issubset(set(route["historical_only"]["optimization_methods"]))


def test_predeclared_bias_gate_rejects_a_near_zero_model() -> None:
    validation = {
        "NearZero": {
            "wape": 1.0,
            "bias": -0.99,
            "rmse_over_mean_actual": 1.0,
        },
        "Balanced": {
            "wape": 0.70,
            "bias": 0.05,
            "rmse_over_mean_actual": 0.60,
        },
    }
    selected, eligible, scores = choose_model(validation, ("NearZero", "Balanced"))
    assert selected == "Balanced"
    assert eligible == ["Balanced"]
    assert "NearZero" not in scores


def test_selection_fails_closed_when_no_model_passes_the_bias_gate() -> None:
    validation = {
        "NearZeroA": {
            "wape": 1.0,
            "bias": -0.99,
            "rmse_over_mean_actual": 1.0,
        },
        "NearZeroB": {
            "wape": 1.1,
            "bias": 0.80,
            "rmse_over_mean_actual": 1.1,
        },
    }
    with pytest.raises(ValueError, match="Bias gate"):
        choose_model(validation, tuple(validation))


def test_final_route_sources_are_hash_traceable() -> None:
    route = load_json(ROUTE)
    for dataset in ("M5", "Retail Stocks", "FreshRetailNet-50K"):
        item = route["routes"][dataset]
        source = ROOT / item["source_metrics"]
        data = source.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data).hexdigest()
        assert digest == item["source_sha256"]


def test_final_inventory_has_only_six_scenarios_and_three_methods() -> None:
    route = load_json(ROUTE)
    inventory = load_json(FINAL / "inventory" / "metrics.json")
    assert (
        inventory["forecast_route"]["selected_model"]
        == (route["inventory_optimization"]["forecast_model"])
    )
    assert set(inventory["results"]) == set(route["inventory_optimization"]["scenarios"])
    assert len(inventory["results"]) == 6
    for methods in inventory["results"].values():
        assert set(methods) == {
            "Deterministic_CP_SAT",
            "Constrained_BaseStock",
            "No_Reorder",
        }
    assert inventory["validation"]["all_cp_sat_optimal"] is True
    assert inventory["validation"]["all_capacity_budget_moq_violations_zero"] is True


def test_final_interval_evidence_reports_zero_cqr_increment_honestly() -> None:
    route = load_json(ROUTE)
    retail = route["routes"]["Retail Stocks"]
    assert retail["interval_calibration"]["cqr_qhat_95"] == 0.0
    assert retail["interval_calibration"]["cqr_increment"] == "none (qhat=0)"
    m5 = route["routes"]["M5"]
    assert (
        m5["uncertainty"]["after_calibration"]["empirical_coverage"]
        > m5["uncertainty"]["pre_calibration"]["empirical_coverage"]
    )
    assert (
        m5["uncertainty"]["after_calibration"]["mean_width"]
        > (m5["uncertainty"]["pre_calibration"]["mean_width"])
    )
