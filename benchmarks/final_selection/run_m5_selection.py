"""Final M5 candidate selection using only the approved simplified route.

The experiment reuses the frozen V2.1 Global LightGBM Tweedie artifact and
adds no new model. Candidate selection is performed on SKU-store series over
historical validation origins. The already published weeks 270-273 are
reported afterwards as a retrospective result, not as a fresh blind test.
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from selection_policy import (
    BIAS_GATE,
    CANDIDATE_MATRIX,
    choose_model,
)

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "backend" / "src"))

from analytics_agent.planning.forecast import _choose_model, _fit_model  # noqa: E402

SEED = 42
HORIZONS = (1, 2, 3, 4)
VALIDATION_ORIGINS = (218, 226, 234, 242, 250, 258, 265)
TEST_ORIGIN = 269
CANDIDATES = CANDIDATE_MATRIX["M5"]
ARTIFACT = REPO / "data-planning-global" / "m5_sku_store_v2_1"
CALENDAR = Path(
    os.environ.get(
        "M5_CALENDAR",
        str(ROOT / "m5-raw" / "calendar.csv"),
    )
)


def clean(value):
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    error = predicted - actual
    total = float(actual.sum())
    return {
        "n": int(len(actual)),
        "actual_total": clean(total),
        "predicted_total": clean(predicted.sum()),
        "wape": clean(np.abs(error).sum() / total) if total else None,
        "rmse": clean(np.sqrt(np.mean(error**2))),
        "bias": clean(error.sum() / total) if total else None,
    }


def interval_metrics(actual, lower, upper, alpha=0.05):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    below = np.maximum(lower - actual, 0.0)
    above = np.maximum(actual - upper, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return {
        "n": int(len(actual)),
        "nominal_coverage": clean(1.0 - alpha),
        "empirical_coverage": clean(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width": clean(np.mean(width)),
        "median_width": clean(np.median(width)),
        "interval_score": clean(np.mean(score)),
    }


def conformal_quantile(scores, alpha):
    values = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(values) + 1) * (1.0 - alpha))
    return float(values[min(max(rank, 1), len(values)) - 1])


def load_artifact():
    artifact = json.loads((ARTIFACT / "artifact.json").read_text(encoding="utf-8"))
    state = np.load(ARTIFACT / "runtime_history.npz", allow_pickle=False)
    mean_model = lgb.Booster(
        model_str=(ARTIFACT / "models" / "conditional_mean.txt").read_text(encoding="utf-8")
    )
    quantile_models = {
        column: lgb.Booster(
            model_str=(ARTIFACT / "models" / f"{column}.txt").read_text(encoding="utf-8")
        )
        for column in ("q025", "q975")
    }
    return artifact, state, mean_model, quantile_models


@lru_cache(maxsize=1)
def calendar_weeks():
    calendar = pd.read_csv(CALENDAR)
    calendar["d_num"] = calendar["d"].str.removeprefix("d_").astype(int)
    day_columns = 273 * 7
    subset = calendar[calendar["d_num"] <= day_columns].copy()
    rows = []
    for week, (_, group) in enumerate(subset.groupby("wm_yr_wk", sort=True), start=1):
        start = pd.Timestamp(group["date"].iloc[0])
        rows.append(
            {
                "week_index": week,
                "week_of_year": int(start.isocalendar().week),
                "month": int(start.month),
                "quarter": int(start.quarter),
                "year": int(start.year),
                "sin1": math.sin(2 * math.pi * (week - 1) / 52),
                "cos1": math.cos(2 * math.pi * (week - 1) / 52),
                "event_days": int(group["event_name_1"].notna().sum()),
                "snap_CA": int(pd.to_numeric(group["snap_CA"], errors="coerce").fillna(0).sum()),
                "snap_TX": int(pd.to_numeric(group["snap_TX"], errors="coerce").fillna(0).sum()),
                "snap_WI": int(pd.to_numeric(group["snap_WI"], errors="coerce").fillna(0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("week_index")


def _global_feature_frame(artifact, state, origin, horizon):
    demand = state["demand"].astype(float)
    price = state["price"].astype(float)
    n_series = len(demand)
    history = demand[:, :origin]
    count = (history > 0).sum(axis=1)

    def lag(weeks):
        return demand[:, origin - weeks] if origin >= weeks else np.full(n_series, np.nan)

    def recent(window):
        part = history[:, -window:]
        total = part.sum(axis=1)
        mean = total / window
        variance = ((part - mean[:, None]) ** 2).sum(axis=1) / max(window - 1, 1)
        nonzero = (part > 0).mean(axis=1)
        return window, mean, np.sqrt(np.maximum(variance, 0)), nonzero

    count4, mean4, std4, nonzero4 = recent(4)
    count13, mean13, std13, nonzero13 = recent(13)
    price_history = price[:, :origin]
    price_last = price_history[:, -1]
    price_recent = price_history[:, -13:]
    valid_price = np.isfinite(price_recent)
    price_count = valid_price.sum(axis=1)
    price_mean = np.divide(
        np.nansum(price_recent, axis=1),
        price_count,
        out=np.full(n_series, np.nan),
        where=price_count > 0,
    )
    first_positive = np.array(
        [np.where(row > 0)[0][0] + 1 if np.any(row > 0) else np.nan for row in history]
    )
    history_features = pd.DataFrame(
        {
            "history_count": count,
            "lag_1": lag(1),
            "lag_2": lag(2),
            "lag_4": lag(4),
            "lag_8": lag(8),
            "lag_13": lag(13),
            "lag_26": lag(26),
            "lag_52": lag(52),
            "known_count_4": count4,
            "known_count_13": count13,
            "rolling_mean_4": mean4,
            "rolling_std_4": std4,
            "rolling_mean_13": mean13,
            "rolling_std_13": std13,
            "nonzero_rate_4": nonzero4,
            "nonzero_rate_13": nonzero13,
            "recent_growth": np.divide(
                mean4 - mean13,
                mean13,
                out=np.full(n_series, np.nan),
                where=mean13 > 0,
            ),
            "observed_age": np.where(
                np.isfinite(first_positive) & (first_positive <= origin),
                origin - first_positive + 1,
                np.nan,
            ),
            "price_last": price_last,
            "price_mean_13": price_mean,
            "price_change_13": np.divide(
                price_last - price_mean,
                price_mean,
                out=np.full(n_series, np.nan),
                where=price_mean > 0,
            ),
        }
    )
    static = pd.DataFrame(artifact["series"])
    target = origin + horizon
    meta = calendar_weeks().loc[target]
    frame = pd.concat(
        [static.reset_index(drop=True), history_features.reset_index(drop=True)],
        axis=1,
    )
    frame["horizon"] = horizon
    frame["origin_week"] = origin
    frame["target_week"] = target
    for column in (
        "week_of_year",
        "month",
        "quarter",
        "year",
        "sin1",
        "cos1",
        "event_days",
    ):
        frame[column] = meta[column]
    frame["snap_state_days"] = np.select(
        [
            frame["state_id"] == "CA",
            frame["state_id"] == "TX",
            frame["state_id"] == "WI",
        ],
        [meta["snap_CA"], meta["snap_TX"], meta["snap_WI"]],
        default=0,
    )
    return frame


def global_predictions(artifact, state, model, origin, columns=None):
    n_series = len(state["demand"])
    matrix = np.zeros((n_series, len(HORIZONS)), dtype=float)
    feature_columns = columns or artifact["feature_columns"]
    for horizon in HORIZONS:
        frame = _global_feature_frame(artifact, state, origin, horizon)
        matrix[:, horizon - 1] = np.maximum(0.0, model.predict(frame[feature_columns]))
    return matrix.reshape(-1)


def global_quantile_predictions(artifact, state, models, origin):
    n_series = len(state["demand"])
    lower = np.zeros((n_series, len(HORIZONS)), dtype=float)
    upper = np.zeros_like(lower)
    for horizon in HORIZONS:
        frame = _global_feature_frame(artifact, state, origin, horizon)
        lower[:, horizon - 1] = np.maximum(
            0.0, models["q025"].predict(frame[artifact["feature_columns"]])
        )
        upper[:, horizon - 1] = np.maximum(
            0.0, models["q975"].predict(frame[artifact["feature_columns"]])
        )
    return lower.reshape(-1), upper.reshape(-1)


def tsb_forecasts(demand, origin, alpha=0.1, beta=0.1):
    observed = np.asarray(demand[:, :origin], dtype=float)
    n_series, length = observed.shape
    positive = observed > 0
    positive_count = positive.sum(axis=1)
    size = np.divide(
        np.where(positive, observed, 0.0).sum(axis=1),
        positive_count,
        out=np.zeros(n_series, dtype=float),
        where=positive_count > 0,
    )
    interval = np.maximum(1.0, length / np.maximum(1, positive_count))
    probability = np.maximum(0.01, positive_count / length)
    current_interval = np.ones(n_series, dtype=float)
    for position in range(length):
        values = observed[:, position]
        active = values > 0
        size = np.where(active, alpha * values + (1 - alpha) * size, size)
        interval = np.where(
            active,
            beta * current_interval + (1 - beta) * interval,
            interval,
        )
        current_interval = np.where(active, 1.0, current_interval + 1.0)
        probability = alpha * active.astype(float) + (1 - alpha) * probability
    return np.maximum(0.0, probability * size)


def choose_ets_specs(demand):
    return [
        _choose_model(
            values[:165].tolist(),
            values[165:217].tolist(),
        )
        for values in demand
    ]


def baseline_predictions(demand, ets_specs, origin):
    n_series = len(demand)
    history = demand[:, :origin]
    forecasts = {
        "Naive": np.zeros((n_series, len(HORIZONS)), dtype=float),
        "Mean4": np.zeros((n_series, len(HORIZONS)), dtype=float),
        "ETS": np.zeros((n_series, len(HORIZONS)), dtype=float),
        "TSB": np.zeros((n_series, len(HORIZONS)), dtype=float),
    }
    forecasts["Naive"][:] = history[:, -1, None]
    forecasts["Mean4"][:] = history[:, -4:].mean(axis=1, keepdims=True)
    forecasts["TSB"][:] = tsb_forecasts(demand, origin)[:, None]
    for index, values in enumerate(history):
        fit = _fit_model(values.tolist(), ets_specs[index])
        forecasts["ETS"][index, :] = np.maximum(0.0, fit.forecast(len(HORIZONS)))
    return {name: values.reshape(-1) for name, values in forecasts.items()}


def normal_interval_scale(demand, origin, model_name, ets_specs):
    history = demand[:, :origin]
    if model_name == "Naive":
        return np.std(np.diff(history, axis=1), axis=1, ddof=1)
    if model_name == "Mean4":
        residuals = np.column_stack(
            [
                history[:, position] - history[:, position - 4 : position].mean(axis=1)
                for position in range(4, origin)
            ]
        )
        return np.std(residuals, axis=1, ddof=1)
    if model_name == "ETS":
        scales = np.zeros(len(demand), dtype=float)
        for index, values in enumerate(history):
            fit = _fit_model(values.tolist(), ets_specs[index])
            residuals = np.asarray(fit.resid, dtype=float)
            residuals = residuals[np.isfinite(residuals)]
            scales[index] = math.sqrt(float(np.mean(residuals**2))) if len(residuals) else 0.0
        return scales
    # TSB has no native probabilistic interval. This pre-Conformal proxy uses
    # observed training history only and is never fitted on the test window.
    return np.std(history[:, -52:], axis=1, ddof=1)


def test_actual_from_frozen_predictions(artifact):
    predictions_path = (ROOT / "m5_sku_store" / "global_predictions.parquet").as_posix()
    frame = duckdb.sql(
        f"""
        SELECT id, horizon, target_units
        FROM read_parquet('{predictions_path}')
        WHERE origin_week = {TEST_ORIGIN}
        ORDER BY id, horizon
        """
    ).df()
    lookup = {str(record["id"]): index for index, record in enumerate(artifact["series"])}
    actual = np.zeros((len(artifact["series"]), len(HORIZONS)), dtype=float)
    for row in frame.itertuples(index=False):
        actual[lookup[str(row.id)], int(row.horizon) - 1] = float(row.target_units)
    return actual.reshape(-1), lookup


def main():
    if not CALENDAR.exists():
        raise FileNotFoundError(
            f"M5 calendar is missing at {CALENDAR}. Set M5_CALENDAR or "
            "place the official calendar at benchmarks/m5-raw/calendar.csv."
        )
    artifact, state, mean_model, quantile_models = load_artifact()
    demand = state["demand"].astype(float)
    ets_specs = choose_ets_specs(demand)

    validation_actual = []
    validation_predictions = {name: [] for name in CANDIDATES}
    for origin in VALIDATION_ORIGINS:
        validation_actual.append(demand[:, origin : origin + len(HORIZONS)].reshape(-1))
        simple = baseline_predictions(demand, ets_specs, origin)
        for name, values in simple.items():
            validation_predictions[name].append(values)
        validation_predictions["Global_LightGBM_Tweedie"].append(
            global_predictions(artifact, state, mean_model, origin)
        )
    validation_actual = np.concatenate(validation_actual)
    validation_predictions = {
        name: np.concatenate(values) for name, values in validation_predictions.items()
    }
    validation_metrics = {
        name: metrics(validation_actual, values) for name, values in validation_predictions.items()
    }
    for name in CANDIDATES:
        validation_metrics[name]["rmse_over_mean_actual"] = clean(
            validation_metrics[name]["rmse"] / np.mean(validation_actual)
        )

    selected, eligible, scores = choose_model(validation_metrics, CANDIDATES)

    test_actual, lookup = test_actual_from_frozen_predictions(artifact)
    test_predictions = {
        **baseline_predictions(demand, ets_specs, TEST_ORIGIN),
        "Global_LightGBM_Tweedie": global_predictions(artifact, state, mean_model, TEST_ORIGIN),
    }
    test_metrics = {name: metrics(test_actual, values) for name, values in test_predictions.items()}

    selected_validation_prediction = validation_predictions[selected]
    selected_residual_qhat = conformal_quantile(
        np.abs(validation_actual - selected_validation_prediction),
        0.05,
    )
    selected_residual_qhat_90 = conformal_quantile(
        np.abs(validation_actual - selected_validation_prediction),
        0.10,
    )
    selected_test_prediction = test_predictions[selected]
    if selected == "Global_LightGBM_Tweedie":
        raw_lower, raw_upper = global_quantile_predictions(
            artifact, state, quantile_models, TEST_ORIGIN
        )
        lower = raw_lower
        upper = np.maximum(lower, raw_upper)
        qhat = float(artifact["cqr_95_qhat"])
        calibrated_lower = np.maximum(0.0, raw_lower - qhat)
        calibrated_upper = np.maximum(calibrated_lower, raw_upper + qhat)
        pre_label = "LightGBM native uncalibrated quantiles"
    else:
        scale = normal_interval_scale(demand, TEST_ORIGIN, selected, ets_specs)
        sigma = np.repeat(scale, len(HORIZONS))
        z_score = NormalDist().inv_cdf(0.95)
        lower = np.maximum(0.0, selected_test_prediction - z_score * sigma)
        upper = selected_test_prediction + z_score * sigma
        qhat = selected_residual_qhat
        calibrated_lower = np.maximum(0.0, selected_test_prediction - qhat)
        calibrated_upper = selected_test_prediction + qhat
        pre_label = "Normal residual interval before Conformal calibration"

    pre_calibration_interval = interval_metrics(test_actual, lower, upper)
    calibrated_interval = interval_metrics(test_actual, calibrated_lower, calibrated_upper)
    cqr_qhat = float(artifact["cqr_95_qhat"])
    result = {
        "dataset": "M5 Forecasting Accuracy",
        "seed": SEED,
        "protocol": {
            "role": "long_history_annual_seasonality",
            "selection_scope": ("dataset-level across 1750 stratified SKU-store series"),
            "candidate_models": list(CANDIDATES),
            "series": len(artifact["series"]),
            "train_target_weeks": [1, 217],
            "validation_origins": list(VALIDATION_ORIGINS),
            "validation_target_weeks": [218, 269],
            "test_origin_week": TEST_ORIGIN,
            "test_target_weeks": [270, 273],
            "ets_spec_selection": (
                "SES/Holt/damped ETS selected per series on internal targets 166-217."
            ),
            "lightgbm_source": ("Frozen V2.1 Global LightGBM Tweedie artifact; no retraining."),
            "selection_gate": (f"abs(validation Bias) <= {BIAS_GATE}"),
            "selection_score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "calibration_warning": (
                "Validation weeks 218-269 are independent of training and "
                "test, but are reused for rolling model selection and residual "
                "calibration. No untouched calibration window remains."
            ),
            "test_warning": (
                "Weeks 270-273 were already evaluated in V2 and are "
                "retrospective, not a fresh blind test."
            ),
        },
        "validation": validation_metrics,
        "eligible_models": eligible,
        "selection_scores": {key: clean(value) for key, value in scores.items()},
        "selected_model": selected,
        "selected_basis": (
            f"{selected} has the lowest predeclared composite score among "
            "models passing the 25% Bias gate on validation weeks 218-269."
        ),
        "test": test_metrics,
        "uncertainty": {
            "selected_point_model": selected,
            "selected_interval_method": (
                "LightGBM native quantile regression + CQR"
                if selected == "Global_LightGBM_Tweedie"
                else "Validation residual Conformal"
            ),
            "pre_calibration_interval": pre_label,
            "pre_calibration": pre_calibration_interval,
            "after_calibration": calibrated_interval,
            "calibration_qhat_95": clean(qhat),
            "calibration_qhat_90": clean(selected_residual_qhat_90),
            "residual_conformal_qhat_95_global": clean(selected_residual_qhat),
            "cqr_qhat_95": clean(cqr_qhat),
            "cqr_increment": (
                "none (qhat=0)"
                if selected == "Global_LightGBM_Tweedie" and cqr_qhat == 0.0
                else None
            ),
        },
        "ets_spec_by_series": {
            str(record["id"]): ets_specs[index]["name"]
            for index, record in enumerate(artifact["series"])
        },
        "test_target_lookup_count": len(lookup),
    }
    (OUT / "m5_selection_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "validation": validation_metrics,
        "selection_scores": result["selection_scores"],
        "selected_model": selected,
        "test": test_metrics,
        "uncertainty": result["uncertainty"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
