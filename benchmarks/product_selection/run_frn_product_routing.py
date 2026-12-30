"""Compare frozen dataset-level FRN routing with product-level routing."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
from product_routing_core import (
    choose_product_routes,
    evaluate_policies,
    route_summary,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ARTIFACTS = ROOT / "artifacts"

MIN_VALIDATION_ROWS = 7
MIN_NONZERO_TARGETS = 2
CANDIDATES = {
    "Naive": "Naive",
    "Mean7": "Mean7",
    "Global_LightGBM_Tweedie": "Global_LightGBM_Tweedie",
}


def main() -> None:
    validation_path = ARTIFACTS / "frn_validation_predictions.parquet"
    test_path = ARTIFACTS / "frn_test_predictions.parquet"
    if not validation_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "FreshRetailNet candidate predictions are missing. Run "
            "benchmarks/product_selection/run_frn_candidate_generation.py first."
        )
    frozen = json.loads(
        (REPO / "benchmarks" / "final_selection" / "frn_selection_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    default_model = frozen["selected_model"]
    con = duckdb.connect()
    validation = con.execute(f"select * from read_parquet('{validation_path.as_posix()}')").df()
    test = con.execute(f"select * from read_parquet('{test_path.as_posix()}')").df()
    con.close()

    routes = choose_product_routes(
        validation,
        product_column="product_id",
        target_column="actual_sale_amount",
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
        product_column="product_id",
        target_column="actual_sale_amount",
        candidate_columns=CANDIDATES,
        routes=routes,
        default_model=default_model,
        horizon_column="horizon_day",
    )
    result = {
        "dataset": "FreshRetailNet-50K",
        "version": "product-routing-experiment-1.0",
        "seed": frozen["seed"],
        "protocol": {
            "routing_unit": ("product-level: pooled across stores for one product_id"),
            "dataset_default_model": default_model,
            "candidates": list(CANDIDATES),
            "validation_target_days": [84, 90],
            "test_target_days": [91, 97],
            "selection_gate": "abs(product validation Bias) <= 0.25",
            "selection_score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "fallback_policy": (
                "Use the frozen dataset-level model when the product has "
                "fewer than seven validation rows, fewer than two nonzero "
                "targets, or no candidate passes the Bias gate."
            ),
            "test_warning": (
                "The official evaluation days were inspected in prior "
                "versions and are retrospective, not a fresh blind test."
            ),
        },
        "route_summary": summary,
        "evaluation": evaluation,
        "routes": routes,
    }
    (ROOT / "frn_product_routing_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "dataset": "FreshRetailNet-50K",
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
