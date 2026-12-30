"""Shared product-level routing and evaluation utilities.

Product-level routing is an experimental overlay on top of the frozen
dataset-level routes. It selects one approved model per product using pooled
validation targets across that product's stores, and falls back to the frozen
dataset-level model when evidence is insufficient.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

BIAS_GATE = 0.25


def clean(value):
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def metrics(actual, predicted) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[mask]
    predicted = predicted[mask]
    if not len(actual):
        return {
            "n": 0,
            "actual_total": 0.0,
            "predicted_total": None,
            "wape": None,
            "rmse": None,
            "bias": None,
            "mae": None,
            "rmse_over_mean_actual": None,
        }
    error = predicted - actual
    actual_total = float(actual.sum())
    mean_actual = float(actual.mean())
    rmse = float(np.sqrt(np.mean(error**2)))
    return {
        "n": int(len(actual)),
        "actual_total": clean(actual_total),
        "predicted_total": clean(predicted.sum()),
        "wape": clean(np.abs(error).sum() / actual_total) if actual_total else None,
        "rmse": clean(rmse),
        "bias": clean(error.sum() / actual_total) if actual_total else None,
        "mae": clean(np.abs(error).mean()),
        "rmse_over_mean_actual": clean(rmse / mean_actual) if mean_actual else None,
    }


def composite_score(item: dict[str, Any]) -> float:
    return (
        0.50 * float(item["wape"])
        + 0.25 * abs(float(item["bias"]))
        + 0.25 * float(item["rmse_over_mean_actual"])
    )


def choose_product_routes(
    validation: pd.DataFrame,
    *,
    product_column: str,
    target_column: str,
    candidate_columns: dict[str, str],
    default_model: str,
    min_rows: int,
    min_nonzero: int,
    bias_gate: float = BIAS_GATE,
) -> dict[str, dict[str, Any]]:
    """Select one model per product, using pooled validation rows across stores."""
    routes: dict[str, dict[str, Any]] = {}
    for product, group in validation.groupby(product_column, sort=True):
        actual = group[target_column].to_numpy(dtype=float)
        base_mask = np.isfinite(actual)
        nonzero_count = int(np.sum(base_mask & (actual > 0)))
        candidate_metrics = {
            model: metrics(actual, group[column].to_numpy(dtype=float))
            for model, column in candidate_columns.items()
        }
        eligible = []
        for model, item in candidate_metrics.items():
            if (
                item["n"] >= min_rows
                and nonzero_count >= min_nonzero
                and item["wape"] is not None
                and item["bias"] is not None
                and item["rmse_over_mean_actual"] is not None
                and abs(float(item["bias"])) <= bias_gate
            ):
                eligible.append(model)
        scores = {model: clean(composite_score(candidate_metrics[model])) for model in eligible}
        if len(actual) < min_rows:
            selected = default_model
            fallback = True
            reason = f"validation_rows_below_{min_rows}"
        elif nonzero_count < min_nonzero:
            selected = default_model
            fallback = True
            reason = f"nonzero_targets_below_{min_nonzero}"
        elif not eligible:
            selected = default_model
            fallback = True
            reason = f"no_model_passed_bias_gate_{bias_gate}"
        else:
            selected = min(scores, key=lambda model: (scores[model], model))
            fallback = False
            reason = None
        routes[str(product)] = {
            "product_id": str(product),
            "selected_model": selected,
            "fallback": fallback,
            "fallback_reason": reason,
            "validation_rows": int(len(actual)),
            "validation_nonzero_targets": nonzero_count,
            "eligible_models": eligible,
            "selection_scores": scores,
            "validation_metrics": candidate_metrics,
        }
    return routes


def apply_product_policy(
    frame: pd.DataFrame,
    *,
    product_column: str,
    candidate_columns: dict[str, str],
    routes: dict[str, dict[str, Any]],
    default_model: str,
) -> tuple[np.ndarray, list[str], list[bool]]:
    predictions = []
    selected_models = []
    used_fallback = []
    default_column = candidate_columns[default_model]
    for row in frame.itertuples(index=False):
        product = str(getattr(row, product_column))
        route = routes.get(product)
        model = (
            route["selected_model"]
            if route is not None and not route["fallback"]
            else default_model
        )
        value = float(getattr(row, candidate_columns[model]))
        fallback = route is None or route["fallback"]
        if not math.isfinite(value):
            model = default_model
            value = float(getattr(row, default_column))
            fallback = True
        predictions.append(value)
        selected_models.append(model)
        used_fallback.append(fallback)
    return (
        np.asarray(predictions, dtype=float),
        selected_models,
        used_fallback,
    )


def product_improvement_summary(
    test: pd.DataFrame,
    *,
    product_column: str,
    target_column: str,
    dataset_prediction: np.ndarray,
    product_prediction: np.ndarray,
) -> dict[str, Any]:
    working = test[[product_column, target_column]].copy()
    working["dataset_prediction"] = dataset_prediction
    working["product_prediction"] = product_prediction
    improved = equal = worsened = insufficient = 0
    rows = []
    for product, group in working.groupby(product_column, sort=True):
        actual = group[target_column].to_numpy(dtype=float)
        total = float(np.sum(actual))
        if total <= 0:
            insufficient += 1
            continue
        base = metrics(actual, group["dataset_prediction"])
        routed = metrics(actual, group["product_prediction"])
        delta = float(routed["wape"]) - float(base["wape"])
        if delta < -1e-9:
            improved += 1
        elif delta > 1e-9:
            worsened += 1
        else:
            equal += 1
        rows.append(
            {
                "product_id": str(product),
                "dataset_wape": base["wape"],
                "product_wape": routed["wape"],
                "wape_delta": clean(delta),
            }
        )
    return {
        "products_with_test_sales": len(rows),
        "improved": improved,
        "equal": equal,
        "worsened": worsened,
        "insufficient": insufficient,
        "examples_best": sorted(rows, key=lambda row: row["wape_delta"])[:10],
        "examples_worst": sorted(rows, key=lambda row: row["wape_delta"], reverse=True)[:10],
    }


def evaluate_policies(
    test: pd.DataFrame,
    *,
    product_column: str,
    target_column: str,
    candidate_columns: dict[str, str],
    routes: dict[str, dict[str, Any]],
    default_model: str,
    horizon_column: str | None = None,
) -> dict[str, Any]:
    actual = test[target_column].to_numpy(dtype=float)
    dataset_prediction = test[candidate_columns[default_model]].to_numpy(dtype=float)
    product_prediction, selected_models, used_fallback = apply_product_policy(
        test,
        product_column=product_column,
        candidate_columns=candidate_columns,
        routes=routes,
        default_model=default_model,
    )
    dataset_metrics = metrics(actual, dataset_prediction)
    product_metrics = metrics(actual, product_prediction)
    result = {
        "dataset_level": dataset_metrics,
        "product_level": product_metrics,
        "wape_improvement_pct": clean(
            100 * (dataset_metrics["wape"] - product_metrics["wape"]) / dataset_metrics["wape"]
        ),
        "rmse_improvement_pct": clean(
            100 * (dataset_metrics["rmse"] - product_metrics["rmse"]) / dataset_metrics["rmse"]
        ),
        "bias_absolute_delta": clean(abs(product_metrics["bias"]) - abs(dataset_metrics["bias"])),
        "selected_model_counts": dict(sorted(Counter(selected_models).items())),
        "rows_using_dataset_fallback": int(sum(used_fallback)),
        "rows_using_product_route": int(len(used_fallback) - sum(used_fallback)),
        "product_improvement": product_improvement_summary(
            test,
            product_column=product_column,
            target_column=target_column,
            dataset_prediction=dataset_prediction,
            product_prediction=product_prediction,
        ),
    }
    if horizon_column is not None:
        result["by_horizon"] = {}
        for horizon, group_index in test.groupby(horizon_column, sort=True).groups.items():
            indices = np.asarray(list(group_index), dtype=int)
            result["by_horizon"][str(horizon)] = {
                "dataset_level": metrics(actual[indices], dataset_prediction[indices]),
                "product_level": metrics(actual[indices], product_prediction[indices]),
            }
    return result


def route_summary(
    routes: dict[str, dict[str, Any]],
    *,
    default_model: str,
    min_rows: int,
    min_nonzero: int,
) -> dict[str, Any]:
    fallback = [row for row in routes.values() if row["fallback"]]
    overrides = [row for row in routes.values() if not row["fallback"]]
    selected_counts = Counter(row["selected_model"] for row in routes.values())
    reason_counts = Counter(row["fallback_reason"] for row in fallback if row["fallback_reason"])
    return {
        "product_count": len(routes),
        "override_count": len(overrides),
        "fallback_count": len(fallback),
        "default_model": default_model,
        "selection_counts": dict(sorted(selected_counts.items())),
        "fallback_reason_counts": dict(sorted(reason_counts.items())),
        "min_validation_rows": min_rows,
        "min_nonzero_targets": min_nonzero,
        "bias_gate": BIAS_GATE,
    }


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("result", frame)
    con.execute(f"COPY result TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    con.close()
