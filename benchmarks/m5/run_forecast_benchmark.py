"""Evaluate the project's current baseline forecast and probabilistic upgrade on M5."""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
os.environ["PLANNING_DATA_DIR"] = str(DATA_DIR)
os.environ["PLANNING_SIM_DATA_DIR"] = str(DATA_DIR)

from analytics_agent.planning.data import load_demand_split  # noqa: E402
from analytics_agent.planning.forecast import forecast_demand  # noqa: E402
from analytics_agent.planning.probabilistic import probability_forecast  # noqa: E402


def evaluate(rows: dict[tuple[str, str, str], dict], actual: dict[tuple[str, str, str], float]) -> dict:
    paired = [(actual[key], row) for key, row in rows.items() if key in actual]
    errors = [row["forecast_units"] - value for value, row in paired]
    absolute_errors = [abs(error) for error in errors]
    actual_total = sum(value for value, _ in paired)
    forecast_total = sum(row["forecast_units"] for _, row in paired)
    intervals = [
        (value, row)
        for value, row in paired
        if row.get("lower_units") is not None and row.get("upper_units") is not None
    ]
    covered = [
        row["lower_units"] <= value <= row["upper_units"] for value, row in intervals
    ]
    interval_scores = []
    for value, row in intervals:
        lower = row["lower_units"]
        upper = row["upper_units"]
        score = upper - lower
        if value < lower:
            score += 20.0 * (lower - value)
        if value > upper:
            score += 20.0 * (value - upper)
        interval_scores.append(score)

    series_actual: dict[tuple[str, str], list[float]] = defaultdict(list)
    series_predicted: dict[tuple[str, str], list[float]] = defaultdict(list)
    for key, row in rows.items():
        if key not in actual:
            continue
        series_key = key[:2]
        series_actual[series_key].append(actual[key])
        series_predicted[series_key].append(float(row["forecast_units"]))
    series_wape = {}
    for series_key, values in series_actual.items():
        denominator = sum(values)
        predictions = series_predicted[series_key]
        series_wape[series_key] = (
            sum(abs(a - p) for a, p in zip(values, predictions, strict=False)) / denominator
            if denominator
            else 0.0
        )
    ordered_wape = sorted(series_wape.values())

    return {
        "points": len(paired),
        "series": len(series_actual),
        "actual_total": actual_total,
        "forecast_total": forecast_total,
        "wape": sum(absolute_errors) / actual_total if actual_total else None,
        "mae": sum(absolute_errors) / len(paired) if paired else None,
        "rmse": math.sqrt(sum(error**2 for error in errors) / len(errors)) if errors else None,
        "bias": (forecast_total - actual_total) / actual_total if actual_total else None,
        "interval_coverage": sum(covered) / len(covered) if covered else None,
        "mean_interval_width": (
            sum(row["upper_units"] - row["lower_units"] for _, row in intervals) / len(intervals)
            if intervals
            else None
        ),
        "mean_relative_interval_width": (
            sum(
                (row["upper_units"] - row["lower_units"]) / max(1, row["forecast_units"])
                for _, row in intervals
            )
            / len(intervals)
            if intervals
            else None
        ),
        "mean_interval_score_95": (
            sum(interval_scores) / len(interval_scores) if interval_scores else None
        ),
        "series_wape_median": ordered_wape[len(ordered_wape) // 2] if ordered_wape else None,
        "series_wape_p90": ordered_wape[min(len(ordered_wape) - 1, math.ceil(len(ordered_wape) * 0.9) - 1)] if ordered_wape else None,
        "series_wape": {
            f"{category}|{warehouse}": value
            for (category, warehouse), value in sorted(series_wape.items())
        },
    }


def seasonal_naive(actual_rows: list[dict], train_validation_rows: list[dict], horizon: int = 4) -> list[dict]:
    history: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in train_validation_rows + actual_rows:
        history[(row["category"], row["warehouse_id"])].append(row)
    for rows in history.values():
        rows.sort(key=lambda row: row["week_start"])
    output = []
    for row in actual_rows:
        key = (row["category"], row["warehouse_id"])
        rows = history[key]
        target_week = row["week_start"]
        week_index = next(i for i, item in enumerate(rows) if item["week_start"] == target_week)
        source_index = week_index - 52
        forecast_units = (
            rows[source_index]["demand_units"] if source_index >= 0 else rows[week_index - 1]["demand_units"]
        )
        output.append(
            {
                **row,
                "forecast_units": float(forecast_units),
                "lower_units": None,
                "upper_units": None,
            }
        )
    return output


def keyed(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {
        (row["category"], row["warehouse_id"], row["week_start"]): row
        for row in rows
    }


def round_numbers(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: round_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_numbers(item) for item in value]
    return value


def main() -> None:
    actual_rows = load_demand_split("forecast_actual", "sim")
    history_rows = load_demand_split("train", "sim") + load_demand_split("validation", "sim")
    actual = {
        (row["category"], row["warehouse_id"], row["week_start"]): float(row["demand_units"])
        for row in actual_rows
    }

    baseline = forecast_demand(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        scenario="sim",
    )
    upgrade = probability_forecast(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        scenario="sim",
    )
    seasonal = seasonal_naive(actual_rows, history_rows, horizon=4)

    baseline_rows = keyed(baseline["rows"])
    upgrade_rows = keyed(upgrade["rows"])
    seasonal_rows = keyed(seasonal)

    baseline_metrics = evaluate(baseline_rows, actual)
    upgrade_metrics = evaluate(upgrade_rows, actual)
    seasonal_metrics = evaluate(seasonal_rows, actual)
    paired_series = sorted(baseline_metrics["series_wape"])
    upgrade_series_wins = [
        key
        for key in paired_series
        if upgrade_metrics["series_wape"][key] < baseline_metrics["series_wape"][key]
    ]

    output = {
        "protocol": {
            "dataset": "M5 Forecasting Accuracy (Walmart)",
            "period_train": "2011-01-29 to 2015-03-21",
            "period_validation": "2015-03-28 to 2016-03-19",
            "period_test": "2016-03-26 to 2016-04-16",
            "series": 30,
            "test_points": len(actual),
            "interval_level": 0.95,
        },
        "baseline_ets": baseline_metrics,
        "upgrade_conformal": upgrade_metrics,
        "seasonal_naive_reference": seasonal_metrics,
        "comparison": {
            "wape_change_absolute": upgrade_metrics["wape"] - baseline_metrics["wape"],
            "wape_change_relative": (
                upgrade_metrics["wape"] / baseline_metrics["wape"] - 1
                if baseline_metrics["wape"]
                else None
            ),
            "coverage_change_points": (
                (upgrade_metrics["interval_coverage"] - baseline_metrics["interval_coverage"]) * 100
            ),
            "coverage_change_relative": (
                upgrade_metrics["interval_coverage"] / baseline_metrics["interval_coverage"] - 1
                if baseline_metrics["interval_coverage"]
                else None
            ),
            "width_change_relative": (
                upgrade_metrics["mean_interval_width"]
                / baseline_metrics["mean_interval_width"]
                - 1
                if baseline_metrics["mean_interval_width"]
                else None
            ),
            "mae_change_relative": (
                upgrade_metrics["mae"] / baseline_metrics["mae"] - 1
                if baseline_metrics["mae"]
                else None
            ),
            "rmse_change_relative": (
                upgrade_metrics["rmse"] / baseline_metrics["rmse"] - 1
                if baseline_metrics["rmse"]
                else None
            ),
            "bias_change_points": (
                (upgrade_metrics["bias"] - baseline_metrics["bias"]) * 100
            ),
            "interval_score_change_relative": (
                upgrade_metrics["mean_interval_score_95"]
                / baseline_metrics["mean_interval_score_95"]
                - 1
                if baseline_metrics["mean_interval_score_95"]
                else None
            ),
            "upgrade_wins_series": len(upgrade_series_wins),
            "upgrade_losses_series": len(paired_series) - len(upgrade_series_wins),
        },
        "model_selection": {
            "baseline": dict(Counter(row["selected_model"] for row in baseline["series"])),
            "upgrade": dict(Counter(row["selected_model"] for row in upgrade["series"])),
        },
        "upgrade_candidate_models": upgrade["candidate_models"],
        "upgrade_risk_route": {
            "route": upgrade["risk_route"],
            "max_relative_interval_width": upgrade["max_relative_interval_width"],
            "threshold": upgrade["risk_threshold_relative_width"],
        },
        "caveat": (
            "No M5 forecast in this run is recursive; the test period is strictly after "
            "train/validation. The unchanged baseline uses three non-seasonal ETS models. "
            "The upgrade adds 52-week additive/multiplicative Holt-Winters and seasonal "
            "naive, and selects candidates from rolling training origins only."
        ),
    }
    result = round_numbers(output)
    target = ROOT / "forecast_benchmark.json"
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
