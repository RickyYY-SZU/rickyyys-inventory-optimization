"""Build the frozen manifest consumed by the final simplified Agent route."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL = Path(__file__).resolve().parent
ROUTES = ROOT / "data-planning-global" / "final_forecast_routes.json"
M5_ETS_SPECS = ROOT / "data-planning-global" / "final_m5_ets_specs.json"

EXPECTED_MATRIX = {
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


def sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".json", ".txt", ".csv", ".md"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load(name: str):
    path = FINAL / name
    return json.loads(path.read_text(encoding="utf-8")), path


def main() -> None:
    m5, m5_path = load("m5_selection_metrics.json")
    retail, retail_path = load("retail_selection_metrics.json")
    frn, frn_path = load("frn_selection_metrics.json")

    if m5["protocol"]["candidate_models"] != EXPECTED_MATRIX["M5"][:-1]:
        raise AssertionError("M5 candidate matrix does not match final scope")
    if retail["candidate_models"] != EXPECTED_MATRIX["Retail Stocks"][:5]:
        raise AssertionError("Retail Stocks candidate matrix does not match final scope")
    if frn["protocol"]["candidate_models"] != EXPECTED_MATRIX["FreshRetailNet-50K"]:
        raise AssertionError("FreshRetailNet candidate matrix does not match final scope")
    if m5["selected_model"] not in EXPECTED_MATRIX["M5"]:
        raise AssertionError("Selected M5 model is outside the final matrix")
    if retail["selected_model"] not in EXPECTED_MATRIX["Retail Stocks"]:
        raise AssertionError("Selected Retail Stocks model is outside the final matrix")
    if frn["selected_model"] not in EXPECTED_MATRIX["FreshRetailNet-50K"]:
        raise AssertionError("Selected FreshRetailNet model is outside the final matrix")

    M5_ETS_SPECS.write_text(
        json.dumps(
            m5["ets_spec_by_series"],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    route = {
        "schema_version": "final-forecast-routes/1.0",
        "version": "final-simplified-freeze",
        "frozen": True,
        "selection_rule": {
            "bias_gate": "abs(validation Bias) <= 0.25",
            "score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "test_usage": (
                "Final test windows are reported only after validation "
                "selection and are retrospective, not new blind tests."
            ),
        },
        "dataset_matrix": EXPECTED_MATRIX,
        "dataset_roles": {
            "M5": ("Long-history demand and annual seasonality; direct 1-4 week forecast."),
            "Retail Stocks": (
                "Anonymous product attributes, intermittent demand, "
                "simulated cold start, probability calibration and "
                "inventory optimization; 1-4 weeks."
            ),
            "FreshRetailNet-50K": (
                "Short-horizon observed normalized sales and stockout robustness; 1-7 days."
            ),
        },
        "routes": {
            "M5": {
                "selected_model": m5["selected_model"],
                "interval_method": m5["uncertainty"]["selected_interval_method"],
                "interval_calibration": {
                    "qhat_90": m5["uncertainty"]["calibration_qhat_90"],
                    "qhat_95": m5["uncertainty"]["residual_conformal_qhat_95_global"],
                    "warning": m5["protocol"]["calibration_warning"],
                },
                "selection_basis": m5["selected_basis"],
                "validation": m5["validation"],
                "retrospective_test": m5["test"],
                "uncertainty": m5["uncertainty"],
                "source_metrics": m5_path.relative_to(ROOT).as_posix(),
                "source_sha256": sha256(m5_path),
                "artifact": ("data-planning-global/m5_sku_store_v2_1/artifact.json"),
                "point_route_file": ("data-planning-global/final_m5_ets_specs.json"),
                "selection_scope": m5["protocol"]["selection_scope"],
                "retrain_on_route_load": False,
            },
            "Retail Stocks": {
                "selected_model": retail["selected_model"],
                "cold_start_model": retail["cold_start"]["selected_method"],
                "interval_method": ("LightGBM native quantile regression + CQR"),
                "interval_calibration": {
                    "cqr_qhat_95": retail["uncertainty"]["cqr_qhat_95"],
                    "residual_conformal_qhat_95": retail["uncertainty"][
                        "residual_conformal_qhat_95"
                    ],
                    "cqr_increment": retail["uncertainty"]["cqr_increment"],
                },
                "selection_basis": retail["selected_basis"],
                "validation": retail["internal_validation"],
                "retrospective_test": retail["retrospective_final_window"],
                "uncertainty": retail["uncertainty"],
                "source_metrics": retail_path.relative_to(ROOT).as_posix(),
                "source_sha256": sha256(retail_path),
                "predictions": ("benchmarks/v21/retail_stocks/probability_v21_predictions.parquet"),
                "retrain_on_route_load": False,
            },
            "FreshRetailNet-50K": {
                "selected_model": frn["selected_model"],
                "interval_method": "not_in_approved_matrix",
                "selection_basis": frn["selected_basis"],
                "validation": frn["validation"],
                "retrospective_test": frn["test"],
                "selected_test_by_stockout_group": frn["test_by_target_stockout_group"][
                    frn["selected_model"]
                ],
                "source_metrics": frn_path.relative_to(ROOT).as_posix(),
                "source_sha256": sha256(frn_path),
                "target": frn["protocol"]["target"],
                "latent_demand_label": False,
                "retrain_on_route_load": False,
            },
        },
        "inventory_optimization": {
            "dataset": "Retail Stocks",
            "forecast_route": "Retail Stocks",
            "forecast_model": retail["selected_model"],
            "primary_algorithm": "Deterministic CP-SAT",
            "baseline": "Constrained Base-stock",
            "diagnostic_reference": "No Reorder",
            "scenarios": [
                "normal_inventory",
                "low_inventory",
                "high_inventory",
                "budget_constrained",
                "capacity_constrained",
                "demand_surge_50pct",
            ],
            "default_scope": "simulated inventory benchmark",
        },
        "historical_only": {
            "forecast_models": [
                "Zero",
                "Croston",
                "SBA",
                "LightGBM L1",
                "LightGBM L2",
                "LightGBM Poisson",
                "Hurdle",
                "Seasonal Naive 52",
            ],
            "optimization_methods": [
                "Stochastic CP-SAT",
                "Stochastic CP-SAT + CVaR",
                "Newsvendor",
            ],
            "status": (
                "Source, metrics and reproduction history retained; "
                "not selected by the default simplified route."
            ),
        },
        "boundaries": {
            "benchmark_only": True,
            "production_purchase_order": False,
            "no_cross_dataset_training": True,
            "raw_large_datasets_in_git": False,
            "simulated_inventory": True,
        },
    }
    ROUTES.write_text(
        json.dumps(route, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "route_file": ROUTES.relative_to(ROOT).as_posix(),
                "selected_models": {
                    key: value["selected_model"] for key, value in route["routes"].items()
                },
                "matrix": EXPECTED_MATRIX,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
