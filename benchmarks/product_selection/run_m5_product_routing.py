"""Compare frozen dataset-level M5 routing with product-level routing."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from product_routing_core import (
    choose_product_routes,
    evaluate_policies,
    route_summary,
    write_parquet,
)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ARTIFACTS = ROOT / "artifacts"
FINAL_SELECTION = REPO / "benchmarks" / "final_selection"
sys.path.insert(0, str(FINAL_SELECTION))

import run_m5_selection as m5  # noqa: E402

MIN_VALIDATION_ROWS = 4
MIN_NONZERO_TARGETS = 2
CANDIDATES = (
    "Naive",
    "Mean4",
    "ETS",
    "TSB",
    "Global_LightGBM_Tweedie",
)


def product_frame(
    artifact: dict,
    *,
    origin: int,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    series = pd.DataFrame(artifact["series"])[["item_id", "store_id"]]
    count = len(series)
    frame = (
        pd.DataFrame(
            {
                "item_id": series["item_id"].to_numpy(),
                "store_id": series["store_id"].to_numpy(),
            }
        )
        .loc[lambda value: value.index.repeat(4)]
        .reset_index(drop=True)
    )
    frame["horizon"] = np.tile(np.arange(1, 5), count)
    frame["origin_week"] = origin
    frame["target_week"] = frame["origin_week"] + frame["horizon"]
    frame["target"] = actual
    for name, values in predictions.items():
        frame[name] = values
    return frame


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if not m5.CALENDAR.exists():
        raise FileNotFoundError(f"M5 calendar not found: {m5.CALENDAR}. Set M5_CALENDAR.")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((FINAL_SELECTION / "m5_selection_metrics.json").read_text(encoding="utf-8"))
    default_model = frozen["selected_model"]
    artifact, state, mean_model, _ = m5.load_artifact()
    demand = state["demand"].astype(float)
    ets_specs = m5.choose_ets_specs(demand)

    validation_frames = []
    for origin in m5.VALIDATION_ORIGINS:
        simple = m5.baseline_predictions(demand, ets_specs, origin)
        predictions = {name: simple[name] for name in CANDIDATES[:-1]}
        predictions["Global_LightGBM_Tweedie"] = m5.global_predictions(
            artifact, state, mean_model, origin
        )
        actual = demand[:, origin : origin + 4].reshape(-1)
        validation_frames.append(
            product_frame(
                artifact,
                origin=origin,
                actual=actual,
                predictions=predictions,
            )
        )
    validation = pd.concat(validation_frames, ignore_index=True)

    test_actual, _ = m5.test_actual_from_frozen_predictions(artifact)
    test_simple = m5.baseline_predictions(demand, ets_specs, m5.TEST_ORIGIN)
    test_predictions = {name: test_simple[name] for name in CANDIDATES[:-1]}
    test_predictions["Global_LightGBM_Tweedie"] = m5.global_predictions(
        artifact, state, mean_model, m5.TEST_ORIGIN
    )
    test = product_frame(
        artifact,
        origin=m5.TEST_ORIGIN,
        actual=test_actual,
        predictions=test_predictions,
    )

    candidate_columns = {name: name for name in CANDIDATES}
    routes = choose_product_routes(
        validation,
        product_column="item_id",
        target_column="target",
        candidate_columns=candidate_columns,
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
        product_column="item_id",
        target_column="target",
        candidate_columns=candidate_columns,
        routes=routes,
        default_model=default_model,
        horizon_column="horizon",
    )
    result = {
        "dataset": "M5",
        "version": "product-routing-experiment-1.0",
        "seed": m5.SEED,
        "protocol": {
            "routing_unit": "product-level: pooled across stores for one item_id",
            "dataset_default_model": default_model,
            "candidates": list(CANDIDATES),
            "validation_origins": list(m5.VALIDATION_ORIGINS),
            "validation_target_weeks": [218, 269],
            "test_origin_week": m5.TEST_ORIGIN,
            "test_target_weeks": [270, 273],
            "selection_gate": "abs(product validation Bias) <= 0.25",
            "selection_score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "fallback_policy": (
                "Use the frozen dataset-level model when the product has "
                "fewer than four validation rows, fewer than two nonzero "
                "targets, or no candidate passes the Bias gate."
            ),
            "test_warning": (
                "Weeks 270-273 were already inspected in prior versions and "
                "are retrospective, not a fresh blind test."
            ),
        },
        "route_summary": summary,
        "evaluation": evaluation,
        "routes": routes,
    }
    (ROOT / "m5_product_routing_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_parquet(
        validation,
        ARTIFACTS / "m5_validation_predictions.parquet",
    )
    write_parquet(
        test,
        ARTIFACTS / "m5_test_predictions.parquet",
    )
    print(
        json.dumps(
            {
                "dataset": "M5",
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
