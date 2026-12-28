"""Isolate rolling model selection and conformal interval effects on M5."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from statistics import NormalDist, mean


ROOT = Path(__file__).resolve().parent
from run_forecast_benchmark import (  # noqa: E402
    evaluate,
    keyed,
)

from analytics_agent.planning.data import load_demand_split  # noqa: E402
from analytics_agent.planning.forecast import (  # noqa: E402
    _MODEL_SPECS,
    _SEASONAL_MODEL_SPECS,
    _fit_model,
    _wape,
)
from analytics_agent.planning.probabilistic import (  # noqa: E402
    _CANDIDATE_MODELS,
    _calibrate,
    _group,
    predict,
    probability_forecast,
)


def recent_origins(length: int) -> list[int]:
    return list(range(max(12, length - 16), length, 4))


def normal_interval_forecast(history, model_name):
    spec = next(
        (
            spec
            for spec in (*_MODEL_SPECS, *_SEASONAL_MODEL_SPECS)
            if spec["name"] == model_name
        ),
        None,
    )
    if spec is not None:
        fit = _fit_model(history, spec)
        predictions = [max(0.0, float(value)) for value in fit.forecast(4)]
        residuals = [
            float(value) for value in fit.resid if math.isfinite(float(value))
        ]
    else:
        predictions = [max(0.0, float(value)) for value in predict(history, model_name, 4)]
        residuals = []
        if model_name == "naive":
            for index in range(1, len(history)):
                residuals.append(history[index] - history[index - 1])
        elif model_name == "mean4":
            for index in range(4, len(history)):
                residuals.append(history[index] - mean(history[index - 4 : index]))
        elif model_name == "seasonal_naive":
            for index in range(52, len(history)):
                residuals.append(history[index] - history[index - 52])
        else:
            raise ValueError(f"Unsupported model for normal interval: {model_name}")
    residual_std = (
        math.sqrt(
            sum(value * value for value in residuals) / max(len(residuals) - 1, 1)
        )
        if residuals
        else 0.0
    )
    return predictions, NormalDist().inv_cdf(0.95) * residual_std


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
    actual = {
        (row["category"], row["warehouse_id"], row["week_start"]): float(
            row["demand_units"]
        )
        for row in actual_rows
    }
    train = _group(load_demand_split("train", "sim"))
    validation = _group(load_demand_split("validation", "sim"))

    upgrade = probability_forecast(
        category="",
        warehouse="",
        horizon_weeks=4,
        service_level=0.95,
        scenario="sim",
    )
    from analytics_agent.planning.lineage import dataset_identity

    fits, _ = _calibrate(
        "sim",
        dataset_identity("sim")["dataset_version"],
        4,
    )
    conformal_rows = keyed(upgrade["rows"])

    recent_selection_rows: list[dict] = []
    normal_interval_rows: dict[tuple[str, str, str], dict] = {}
    recent_models = Counter()
    multi_models = Counter()
    changed_models = 0

    for key, rows in sorted(train.items()):
        train_values = [float(row["demand_units"]) for row in rows]
        validation_values = [float(row["demand_units"]) for row in validation[key]]
        history = train_values + validation_values
        selected_recent = None
        selected_recent_scores = {}
        # Recent-only selection is computed on the same 8-model pool.
        scores = {}
        for model in _CANDIDATE_MODELS:
            observed: list[float] = []
            predicted: list[float] = []
            try:
                for origin in recent_origins(len(train_values)):
                    actual_window = train_values[origin : origin + 4]
                    if len(actual_window) < 4:
                        continue
                    observed.extend(actual_window)
                    predicted.extend(predict(train_values[:origin], model, 4))
                scores[model] = _wape(observed, predicted)
            except Exception:
                continue
        selected_recent = min(scores, key=lambda model: (scores[model], model))
        selected_recent_scores = scores
        recent_models[selected_recent] += 1

        selected_multi, multi_scores, all_values, scale, paths, last = fits[key]
        multi_models[selected_multi] += 1
        changed_models += int(selected_recent != selected_multi)

        start_week = next(
            row["week_start"]
            for row in actual_rows
            if (row["category"], row["warehouse_id"]) == key
        )
        from datetime import date, timedelta

        recent_forecast = predict(history, selected_recent, 4)
        for step, value in enumerate(recent_forecast, 1):
            recent_selection_rows.append(
                {
                    "week_start": (
                        date.fromisoformat(validation[key][-1]["week_start"])
                        + timedelta(weeks=step)
                    ).isoformat(),
                    "category": key[0],
                    "warehouse_id": key[1],
                    "forecast_units": round(value),
                    "forecast_mean": round(value, 2),
                    "lower_units": None,
                    "upper_units": None,
                }
            )

        normal_predictions, width = normal_interval_forecast(history, selected_multi)
        for step, value in enumerate(normal_predictions, 1):
            row = {
                "week_start": (
                    date.fromisoformat(validation[key][-1]["week_start"])
                    + timedelta(weeks=step)
                ).isoformat(),
                "category": key[0],
                "warehouse_id": key[1],
                "forecast_units": int(round(max(0.0, float(value)))),
                "forecast_mean": round(max(0.0, float(value)), 2),
                "lower_units": max(0, math.floor(float(value) - width)),
                "upper_units": max(0, math.ceil(float(value) + width)),
            }
            normal_interval_rows[
                (row["category"], row["warehouse_id"], row["week_start"])
            ] = row

    recent_rows = keyed(recent_selection_rows)
    recent_metrics = evaluate(recent_rows, actual)
    multi_metrics = evaluate(conformal_rows, actual)
    normal_metrics = evaluate(normal_interval_rows, actual)
    conformal_metrics = evaluate(conformal_rows, actual)

    result = {
        "rolling_model_selection": {
            "same_candidate_pool": _CANDIDATE_MODELS,
            "recent_origin_window": "last 16 training weeks, stride 4",
            "multi_season_origin_window": (
                "from week 104 to latest origin, stride 13 weeks"
            ),
            "recent_selection_models": dict(recent_models),
            "multi_season_selection_models": dict(multi_models),
            "changed_model_series": changed_models,
            "recent_selection": recent_metrics,
            "multi_season_rolling_selection": multi_metrics,
            "wape_change_absolute": multi_metrics["wape"] - recent_metrics["wape"],
            "wape_change_relative": (
                multi_metrics["wape"] / recent_metrics["wape"] - 1
                if recent_metrics["wape"]
                else None
            ),
            "mae_change_relative": (
                multi_metrics["mae"] / recent_metrics["mae"] - 1
                if recent_metrics["mae"]
                else None
            ),
            "rmse_change_relative": (
                multi_metrics["rmse"] / recent_metrics["rmse"] - 1
                if recent_metrics["rmse"]
                else None
            ),
        },
        "interval_calibration": {
            "same_point_forecast": True,
            "normal_interval": normal_metrics,
            "conformal_interval": conformal_metrics,
            "coverage_change_points": (
                conformal_metrics["interval_coverage"]
                - normal_metrics["interval_coverage"]
            )
            * 100,
            "mean_width_change_relative": (
                conformal_metrics["mean_interval_width"]
                / normal_metrics["mean_interval_width"]
                - 1
                if normal_metrics["mean_interval_width"]
                else None
            ),
            "mean_interval_score_change_relative": (
                conformal_metrics["mean_interval_score_95"]
                / normal_metrics["mean_interval_score_95"]
                - 1
                if normal_metrics["mean_interval_score_95"]
                else None
            ),
        },
        "caveat": (
            "Both ablations hold the other pipeline choices fixed on the same M5 "
            "120-point test split. Interval comparison uses identical multi-season "
            "rolling point forecasts; only the normal versus conformal width changes."
        ),
    }
    rounded = round_numbers(result)
    target = ROOT / "component_ablation.json"
    target.write_text(
        json.dumps(rounded, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(rounded, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
