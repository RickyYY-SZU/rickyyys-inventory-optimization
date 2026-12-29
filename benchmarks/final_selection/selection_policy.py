"""Predeclared selection policy shared by the frozen final experiments."""

from __future__ import annotations

from typing import Any

BIAS_GATE = 0.25
CANDIDATE_MATRIX = {
    "M5": [
        "Naive",
        "Mean4",
        "ETS",
        "TSB",
        "Global_LightGBM_Tweedie",
    ],
    "Retail Stocks": [
        "Naive",
        "Mean4",
        "ETS",
        "TSB",
        "Global_LightGBM_Tweedie",
    ],
    "FreshRetailNet-50K": [
        "Naive",
        "Mean7",
        "Global_LightGBM_Tweedie",
    ],
}


def composite_score(metrics: dict[str, Any]) -> float:
    return (
        0.5 * float(metrics["wape"])
        + 0.25 * abs(float(metrics["bias"]))
        + 0.25 * float(metrics["rmse_over_mean_actual"])
    )


def choose_model(
    validation: dict[str, dict[str, Any]],
    candidates: tuple[str, ...] | list[str],
    *,
    bias_gate: float = BIAS_GATE,
) -> tuple[str, list[str], dict[str, float]]:
    """Choose using validation only, after the predeclared Bias gate."""
    eligible = [model for model in candidates if abs(float(validation[model]["bias"])) <= bias_gate]
    if not eligible:
        raise ValueError("No candidate passes the predeclared absolute Bias gate.")
    scores = {model: composite_score(validation[model]) for model in eligible}
    selected = min(scores, key=lambda model: (scores[model], model))
    return selected, eligible, scores
