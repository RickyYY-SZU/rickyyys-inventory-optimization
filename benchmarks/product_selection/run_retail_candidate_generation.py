"""V2.1 demand-model repair for sparse Retail Stocks demand.

Model selection uses only the internal time block 19-22 after fitting on
targets <=18.  The final weeks 43-46 are a retrospective evaluation window
that was already inspected in V2; they are reported as such and never drive
the selection rule.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RETAIL = WORKSPACE_ROOT / "benchmarks" / "retail_stocks"
PANEL = (
    Path(
        os.environ.get(
            "RETAIL_PANEL_PATH",
            str(RETAIL / "prepared" / "weekly_panel.parquet"),
        )
    )
    .expanduser()
    .resolve()
    .as_posix()
)
OUT = Path(__file__).resolve().parent / "artifacts"
SEED = 42
HORIZONS = (1, 2, 3, 4)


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
    if not len(actual):
        return {"n": 0}
    error = predicted - actual
    total = float(actual.sum())
    mean_actual = float(actual.mean())
    wape = np.abs(error).sum() / total if total else None
    bias = error.sum() / total if total else None
    rmse = np.sqrt(np.mean(error**2))
    return {
        "n": int(len(actual)),
        "actual_total": clean(total),
        "predicted_total": clean(predicted.sum()),
        "wape": clean(wape),
        "mae": clean(np.abs(error).mean()),
        "rmse": clean(rmse),
        "bias": clean(bias),
        "rmse_over_mean_actual": clean(rmse / mean_actual) if mean_actual > 0 else None,
        "median_pinball_loss": clean(np.abs(error).mean() / 2.0),
    }


def composite_score(item):
    # Fixed before looking at the 43-46 retrospective window.
    return (
        0.50 * float(item["wape"])
        + 0.25 * abs(float(item["bias"]))
        + 0.25 * float(item["rmse_over_mean_actual"])
    )


def pivot(panel, column):
    return panel.pivot(
        index=["product_no", "store_id"],
        columns="week_index",
        values=column,
    ).sort_index()


def safe_ses(history):
    observed = history[np.isfinite(history)]
    if len(observed) < 8:
        return float("nan")
    best = (float("inf"), observed[-1])
    for alpha in np.linspace(0.05, 0.95, 19):
        level = observed[0]
        sse = 0.0
        for value in observed[1:]:
            sse += (value - level) ** 2
            level = alpha * value + (1 - alpha) * level
        if sse < best[0]:
            best = (sse, level)
    return max(0.0, best[1])


def intermittent_forecasts(history, alpha=0.1, beta=0.1):
    observed = np.asarray(history, dtype=float)
    observed = observed[np.isfinite(observed)]
    if len(observed) == 0:
        return {"Croston": 0.0, "SBA": 0.0, "TSB": 0.0}
    positive = observed[observed > 0]
    size = float(positive.mean()) if len(positive) else 0.0
    interval = max(1.0, len(observed) / max(1, len(positive)))
    probability = max(0.01, len(positive) / len(observed))
    current_interval = 1
    for demand in observed:
        if demand > 0:
            size = alpha * demand + (1 - alpha) * size
            interval = beta * current_interval + (1 - beta) * interval
            current_interval = 1
        else:
            current_interval += 1
        probability = alpha * (1.0 if demand > 0 else 0.0) + (1 - alpha) * probability
    croston = size / max(interval, 1.0)
    sba = croston * (1 - alpha / 2.0)
    tsb = probability * size
    return {"Croston": max(0, croston), "SBA": max(0, sba), "TSB": max(0, tsb)}


def history_model_predictions(history):
    observed = history[np.isfinite(history)]
    latest = float(observed[-1]) if len(observed) else 0.0
    mean4 = float(observed[-4:].mean()) if len(observed) else 0.0
    output = {
        "Zero": 0.0,
        "Naive": max(0.0, latest),
        "Mean4": max(0.0, mean4),
        "SES": safe_ses(history),
        **intermittent_forecasts(history),
    }
    return output


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL}')").fetchdf()
    pairs = (
        panel[["product_no", "store_id"]]
        .drop_duplicates()
        .sort_values(["product_no", "store_id"])
        .reset_index(drop=True)
    )
    known = pivot(panel, "target_gross_units_known").to_numpy(dtype=float)
    gross = pivot(panel, "gross_units").to_numpy(dtype=float)
    amount = pivot(panel, "gross_sales_amount").to_numpy(dtype=float)
    price = np.asarray(pivot(panel, "avg_unit_selling_price").to_numpy(dtype=float))
    assert known.shape[1] == 46
    pair_count = len(pairs)
    valid_units = np.isfinite(gross) & (gross > 0)
    realized = np.full_like(known, np.nan)
    realized[valid_units] = amount[valid_units] / gross[valid_units]
    price = np.where(np.isfinite(realized), realized, price)
    non_full = pivot(panel, "non_full_price_units").to_numpy(dtype=float)
    promo = pivot(panel, "promo_units").to_numpy(dtype=float)
    first_positive = np.full(pair_count, np.nan)
    for index in range(pair_count):
        positions = np.where(np.isfinite(gross[index]) & (gross[index] > 0))[0]
        if len(positions):
            first_positive[index] = positions[0] + 1

    week_meta = (
        panel[["week_index", "week_start"]]
        .drop_duplicates()
        .sort_values("week_index")
        .reset_index(drop=True)
    )
    week_meta["week_start"] = pd.to_datetime(week_meta["week_start"])
    week_meta["week_of_year"] = week_meta["week_start"].dt.isocalendar().week.astype(int)
    week_meta["month"] = week_meta["week_start"].dt.month
    week_meta["quarter"] = week_meta["week_start"].dt.quarter
    week_meta["year"] = week_meta["week_start"].dt.year
    week_meta["sin1"] = np.sin(2 * np.pi * (week_meta["week_index"] - 1) / 52.0)
    week_meta["cos1"] = np.cos(2 * np.pi * (week_meta["week_index"] - 1) / 52.0)
    week_index = week_meta.set_index("week_index")

    def history_features(origin_week):
        history = known[:, :origin_week]
        finite = np.isfinite(history)
        count = finite.sum(axis=1)
        total = np.nansum(history, axis=1)

        def lag(weeks):
            return (
                known[:, origin_week - weeks]
                if origin_week >= weeks
                else np.full(pair_count, np.nan)
            )

        def recent(window):
            part = history[:, -window:]
            ok = np.isfinite(part)
            n = ok.sum(axis=1)
            sum_values = np.nansum(part, axis=1)
            mean = np.divide(
                sum_values,
                n,
                out=np.full(pair_count, np.nan),
                where=n > 0,
            )
            square = np.divide(
                np.nansum(np.where(ok, part * part, 0.0), axis=1),
                n,
                out=np.full(pair_count, np.nan),
                where=n > 0,
            )
            std = np.where(n >= 2, np.sqrt(np.maximum(square - mean * mean, 0)), np.nan)
            positive = (ok & (part > 0)).sum(axis=1)
            nonzero = np.divide(
                positive,
                n,
                out=np.full(pair_count, np.nan),
                where=n > 0,
            )
            return n, mean, std, nonzero

        c4, m4, s4, nz4 = recent(4)
        c13, m13, s13, nz13 = recent(13)
        price_history = price[:, :origin_week]
        recent_price = price_history[:, -13:]
        price_count = np.isfinite(recent_price).sum(axis=1)
        price_mean = np.divide(
            np.nansum(recent_price, axis=1),
            price_count,
            out=np.full(pair_count, np.nan),
            where=price_count > 0,
        )
        last_price = price[:, origin_week - 1]
        units4 = np.nansum(gross[:, max(0, origin_week - 4) : origin_week], axis=1)
        promo4 = np.nansum(promo[:, max(0, origin_week - 4) : origin_week], axis=1)
        non_full4 = np.nansum(non_full[:, max(0, origin_week - 4) : origin_week], axis=1)
        age = np.where(
            np.isfinite(first_positive) & (first_positive <= origin_week),
            origin_week - first_positive + 1,
            np.nan,
        )
        return pd.DataFrame(
            {
                "history_known_count": count,
                "history_total": total,
                "lag_1": lag(1),
                "lag_2": lag(2),
                "lag_4": lag(4),
                "lag_8": lag(8),
                "lag_13": lag(13),
                "lag_26": lag(26),
                "known_count_4": c4,
                "known_count_13": c13,
                "rolling_mean_4": m4,
                "rolling_std_4": s4,
                "rolling_mean_13": m13,
                "rolling_std_13": s13,
                "nonzero_rate_4": nz4,
                "nonzero_rate_13": nz13,
                "recent_growth": np.divide(
                    m4 - m13,
                    m13,
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(m13) & (m13 > 0),
                ),
                "observed_sales_age": age,
                "last_price": last_price,
                "price_mean_13": price_mean,
                "price_change_13": np.divide(
                    last_price - price_mean,
                    price_mean,
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(price_mean) & (price_mean > 0),
                ),
                "promo_ratio_4": np.divide(
                    promo4,
                    units4,
                    out=np.zeros(pair_count),
                    where=units4 > 0,
                ),
                "non_full_price_ratio_4": np.divide(
                    non_full4,
                    units4,
                    out=np.zeros(pair_count),
                    where=units4 > 0,
                ),
            }
        )

    history_columns = [
        "history_known_count",
        "history_total",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "lag_13",
        "lag_26",
        "known_count_4",
        "known_count_13",
        "rolling_mean_4",
        "rolling_std_4",
        "rolling_mean_13",
        "rolling_std_13",
        "nonzero_rate_4",
        "nonzero_rate_13",
        "recent_growth",
        "observed_sales_age",
        "last_price",
        "price_mean_13",
        "price_change_13",
        "promo_ratio_4",
        "non_full_price_ratio_4",
    ]
    time_columns = [
        "horizon",
        "origin_week",
        "target_week",
        "week_of_year",
        "month",
        "quarter",
        "year",
        "sin1",
        "cos1",
    ]
    features = history_columns + time_columns

    def origin_frame(origin, maximum=None):
        history = history_features(origin)
        frames = []
        for horizon in HORIZONS:
            target_week = origin + horizon
            if target_week > 46 or (maximum is not None and target_week > maximum):
                continue
            row = week_index.loc[target_week]
            frame = history.copy()
            frame["pair_index"] = np.arange(pair_count)
            frame["horizon"] = horizon
            frame["origin_week"] = origin
            frame["target_week"] = target_week
            frame["target"] = known[:, target_week - 1]
            for column in (
                "week_of_year",
                "month",
                "quarter",
                "year",
                "sin1",
                "cos1",
            ):
                frame[column] = row[column]
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def origins(cutoff):
        values = list(range(13, cutoff - 3, 4))
        if cutoff - 4 not in values:
            values.append(cutoff - 4)
        return sorted(values)

    parameters = {
        "n_estimators": 240,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "random_state": SEED,
        "n_jobs": 8,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }

    def fit_candidates(train):
        fitted = {}
        for name, objective in (
            ("LGBM_L1", "regression_l1"),
            ("LGBM_L2", "regression_l2"),
            ("LGBM_Poisson", "poisson"),
            ("LGBM_Tweedie", "tweedie"),
        ):
            model = lgb.LGBMRegressor(**parameters, objective=objective)
            if objective == "tweedie":
                model.set_params(variance_power=1.5)
            model.fit(train[features], train["target"])
            fitted[name] = model
        classifier = lgb.LGBMClassifier(**parameters, objective="binary")
        classifier.fit(train[features], (train["target"].to_numpy() > 0).astype(int))
        positive = train[train["target"] > 0]
        positive_model = lgb.LGBMRegressor(**parameters, objective="regression_l2")
        positive_model.fit(positive[features], positive["target"])
        fitted["Hurdle"] = (classifier, positive_model)
        return fitted

    def predict_candidates(fitted, frame):
        output = {}
        for name, model in fitted.items():
            if name == "Hurdle":
                classifier, positive_model = model
                probability = classifier.predict_proba(frame[features])[:, 1]
                positive_mean = np.maximum(0.0, positive_model.predict(frame[features]))
                output[name] = np.maximum(0.0, probability * positive_mean)
            else:
                output[name] = np.maximum(0.0, model.predict(frame[features]))
        return output

    def baseline_predictions(origin, frame):
        forecast_by_pair = np.full((pair_count, 7), np.nan)
        names = ["Zero", "Naive", "Mean4", "SES", "Croston", "SBA", "TSB"]
        for index in range(pair_count):
            values = history_model_predictions(known[index, :origin])
            for column, name in enumerate(names):
                forecast_by_pair[index, column] = values[name]
        output = {}
        for column, name in enumerate(names):
            output[name] = forecast_by_pair[frame["pair_index"].to_numpy(dtype=int), column]
        return output

    # Internal selection window: cohort was selected using weeks 1-18 only,
    # training targets <=18, and validation targets 19-22 are strictly later.
    internal_train = pd.concat(
        [origin_frame(origin, maximum=18) for origin in origins(18)],
        ignore_index=True,
    )
    internal_train = internal_train[internal_train["target"].notna()].reset_index(drop=True)
    internal_validation = origin_frame(18, maximum=22)
    internal_validation = internal_validation[internal_validation["target"].notna()].reset_index(
        drop=True
    )
    internal_models = fit_candidates(internal_train)
    internal_predictions = baseline_predictions(18, internal_validation) | predict_candidates(
        internal_models, internal_validation
    )
    validation_frame = internal_validation[
        ["origin_week", "target_week", "horizon", "target"]
    ].copy()
    for name, values in internal_predictions.items():
        validation_frame[name] = values
    validation_frame["product_no"] = pairs["product_no"].to_numpy()[
        internal_validation["pair_index"].to_numpy(dtype=int)
    ]
    validation_frame["store_id"] = pairs["store_id"].to_numpy()[
        internal_validation["pair_index"].to_numpy(dtype=int)
    ]
    validation_frame.to_csv(
        OUT / "demand_v21_validation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    all_names = list(internal_predictions)
    internal_metrics = {
        name: metrics(internal_validation["target"], internal_predictions[name])
        for name in all_names
    }
    internal_scores = {name: clean(composite_score(internal_metrics[name])) for name in all_names}
    unconstrained_selected = min(internal_scores, key=lambda name: (internal_scores[name], name))
    bias_gate = 0.25
    eligible_models = [
        name for name in all_names if abs(float(internal_metrics[name]["bias"])) <= bias_gate
    ]
    selected_model = min(eligible_models, key=lambda name: (internal_scores[name], name))

    # Retrospective final window: already viewed in V2. Fit using target <=42.
    final_train = pd.concat(
        [origin_frame(origin, maximum=42) for origin in origins(42)],
        ignore_index=True,
    )
    final_train = final_train[final_train["target"].notna()].reset_index(drop=True)
    final_test = origin_frame(42, maximum=46)
    final_test = final_test[final_test["target"].notna()].reset_index(drop=True)
    final_models = fit_candidates(final_train)
    final_predictions = baseline_predictions(42, final_test) | predict_candidates(
        final_models, final_test
    )
    final_metrics = {
        name: metrics(final_test["target"], final_predictions[name]) for name in all_names
    }
    final_by_horizon = {
        str(horizon): {name: metrics(group["target"], group[name]) for name in all_names}
        for horizon, group in final_test.assign(
            **{name: values for name, values in final_predictions.items()}
        ).groupby("horizon")
    }
    final_by_frequency = {}
    train_frequency = np.divide(
        np.nansum((known[:, :42] > 0), axis=1),
        np.isfinite(known[:, :42]).sum(axis=1),
        out=np.zeros(pair_count),
        where=np.isfinite(known[:, :42]).sum(axis=1) > 0,
    )
    for label, mask in (
        ("intermittent_lt_0p1", train_frequency < 0.1),
        ("low_0p1_to_0p3", (train_frequency >= 0.1) & (train_frequency < 0.3)),
        ("regular_ge_0p3", train_frequency >= 0.3),
    ):
        row_mask = mask[final_test["pair_index"].to_numpy(dtype=int)]
        final_by_frequency[label] = {
            name: metrics(
                final_test.loc[row_mask, "target"],
                final_predictions[name][row_mask],
            )
            for name in all_names
        }

    prediction_frame = final_test[["origin_week", "target_week", "horizon", "target"]].copy()
    for name, values in final_predictions.items():
        prediction_frame[name] = values
    prediction_frame["product_no"] = pairs["product_no"].to_numpy()[
        final_test["pair_index"].to_numpy(dtype=int)
    ]
    prediction_frame["store_id"] = pairs["store_id"].to_numpy()[
        final_test["pair_index"].to_numpy(dtype=int)
    ]
    prediction_frame.to_csv(
        OUT / "demand_v21_prediction_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    result = {
        "seed": SEED,
        "version": "2.1",
        "selection_protocol": {
            "training_targets": [1, 18],
            "internal_validation_targets": [19, 22],
            "final_retrospective_targets": [43, 46],
            "final_window_warning": (
                "Weeks 43-46 were already inspected in V2 and are not an untouched "
                "external test set. They are reported only after the selection rule is frozen."
            ),
            "score": (
                "0.50*WAPE + 0.25*abs(total Bias) + 0.25*RMSE/mean(actual), "
                "fixed before retrospective evaluation."
            ),
            "selection_gate": (
                "Absolute internal-validation total Bias must be <=0.25; among "
                "models passing this gate, choose the lowest composite score. "
                "This prevents a median-like model with -98% bias from winning."
            ),
            "no_test_tuning": True,
        },
        "candidates": all_names,
        "internal_validation": internal_metrics,
        "internal_scores": internal_scores,
        "bias_gate": bias_gate,
        "bias_gate_eligible_models": eligible_models,
        "unconstrained_selected_model": unconstrained_selected,
        "selected_model": selected_model,
        "selected_reason": (
            f"Lowest pre-registered composite score on internal validation 19-22: "
            f"{internal_scores[selected_model]:.6f}."
        ),
        "retrospective_final_window": final_metrics,
        "retrospective_by_horizon": final_by_horizon,
        "retrospective_by_history_frequency": final_by_frequency,
        "zero_baseline_note": (
            "Zero Forecast has WAPE=1 and Bias=-1. The old V2 L1 WAPE=1.0062 "
            "was worse than Zero on WAPE."
        ),
        "frequency_definition": (
            "Nonzero share among known targets in weeks 1-42, calculated before "
            "the retrospective test window."
        ),
    }
    (OUT / "demand_v21_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "selected_model.json").write_text(
        json.dumps(
            {
                "selected_model": selected_model,
                "internal_score": internal_scores[selected_model],
                "internal_metrics": internal_metrics[selected_model],
                "bias_gate": bias_gate,
                "eligible_models": eligible_models,
                "unconstrained_selected_model": unconstrained_selected,
                "selection_window": [19, 22],
                "retrospective_metrics": final_metrics[selected_model],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_model": selected_model,
                "internal_scores": internal_scores,
                "internal_metrics": internal_metrics,
                "retrospective_final_window": final_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
