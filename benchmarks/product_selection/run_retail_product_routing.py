"""Compare frozen dataset-level Retail routing with product-level routing."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from product_routing_core import (
    choose_product_routes,
    evaluate_policies,
    route_summary,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ARTIFACTS = ROOT / "artifacts"

MIN_VALIDATION_ROWS = 4
MIN_NONZERO_TARGETS = 2
CANDIDATES = {
    "Naive": "Naive",
    "Mean4": "Mean4",
    "ETS": "SES",
    "TSB": "TSB",
    "Global_LightGBM_Tweedie": "LGBM_Tweedie",
}


def main() -> None:
    validation_path = ARTIFACTS / "demand_v21_validation_predictions.csv"
    test_path = ARTIFACTS / "demand_v21_prediction_samples.csv"
    if not validation_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Retail candidate predictions are missing. Run "
            "benchmarks/product_selection/run_retail_candidate_generation.py first."
        )
    frozen = json.loads(
        (REPO / "benchmarks" / "final_selection" / "retail_selection_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    default_model = frozen["selected_model"]
    validation = pd.read_csv(validation_path, encoding="utf-8-sig")
    test = pd.read_csv(test_path, encoding="utf-8-sig")

    routes = choose_product_routes(
        validation,
        product_column="product_no",
        target_column="target",
        candidate_columns=CANDIDATES,
        default_model=default_model,
        min_rows=MIN_VALIDATION_ROWS,
        min_nonzero=MIN_NONZERO_TARGETS,
    )
    summary = route_summary(
        routes,
        default_model=default_model,
        min_rows=MIN_VALIDATION_ROWS,
        min_nonzero=MIN_NONZERO_TARGETS,
    )
    evaluation = evaluate_policies(
        test,
        product_column="product_no",
        target_column="target",
        candidate_columns=CANDIDATES,
        routes=routes,
        default_model=default_model,
        horizon_column="horizon",
    )
    result = {
        "dataset": "Retail Stocks",
        "version": "product-routing-experiment-1.0",
        "seed": frozen["seed"],
        "protocol": {
            "routing_unit": ("product-level: pooled across stores for one product_no"),
            "dataset_default_model": default_model,
            "source_candidates": {**CANDIDATES, "ETS": "SES"},
            "validation_targets": [19, 22],
            "test_targets": [43, 46],
            "selection_gate": "abs(product validation Bias) <= 0.25",
            "selection_score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "fallback_policy": (
                "Use the frozen dataset-level model when the product has "
                "fewer than four validation rows, fewer than two nonzero "
                "targets, or no candidate passes the Bias gate."
            ),
            "test_warning": (
                "Weeks 43-46 were already inspected in prior versions and "
                "are retrospective, not a fresh blind test."
            ),
        },
        "route_summary": summary,
        "evaluation": evaluation,
        "routes": routes,
    }
    (ROOT / "retail_product_routing_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "dataset": "Retail Stocks",
                "route_summary": summary,
                "evaluation": {
                    "dataset_level": evaluation["dataset_level"],
                    "product_level": evaluation["product_level"],
                    "wape_improvement_pct": evaluation["wape_improvement_pct"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
