"""Direct multi-horizon LightGBM quantiles and CQR on Retail Stocks.

Each rolling window has three non-overlapping time blocks: model training,
conformal calibration, and final test.  Calibration residuals never train the
quantile models, and test observations are only used for final evaluation.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PANEL_PATH = (ROOT / "prepared" / "weekly_panel.parquet").as_posix()
SEED = 42
MIN_HISTORY = 13
HORIZONS = (1, 2, 3, 4)
TRAIN_CUTOFFS = (22, 30, 38)
QUANTILES = (0.025, 0.10, 0.50, 0.90, 0.95, 0.975)


def clean_number(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def regression_metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(prediction)
    actual = actual[mask]
    prediction = prediction[mask]
    if not len(actual):
        return {"n": 0}
    error = prediction - actual
    actual_total = float(actual.sum())
    return {
        "n": int(len(actual)),
        "actual_total": clean_number(actual_total),
        "predicted_total": clean_number(prediction.sum()),
        "wape": clean_number(np.abs(error).sum() / actual_total)
        if actual_total
        else None,
        "mae": clean_number(np.abs(error).mean()),
        "rmse": clean_number(np.sqrt(np.mean(error**2))),
        "bias": clean_number(error.sum() / actual_total) if actual_total else None,
    }


def pinball_loss(actual, prediction, quantile):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = actual - prediction
    return clean_number(
        np.mean(np.maximum(quantile * error, (quantile - 1.0) * error))
    )


def interval_metrics(actual, lower, upper, alpha):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(lower) & np.isfinite(upper)
    actual = actual[mask]
    lower = lower[mask]
    upper = upper[mask]
    if not len(actual):
        return {"n": 0}
    width = upper - lower
    below = np.maximum(lower - actual, 0.0)
    above = np.maximum(actual - upper, 0.0)
    interval_score = width + (2.0 / alpha) * (below + above)
    return {
        "n": int(len(actual)),
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage": clean_number(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width": clean_number(np.mean(width)),
        "median_width": clean_number(np.median(width)),
        "interval_score": clean_number(np.mean(interval_score)),
        "mean_underprediction_excess": clean_number(np.mean(above)),
        "mean_overprediction_excess": clean_number(np.mean(below)),
    }


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0:
        raise ValueError("Empty calibration residual set")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    rank = min(max(rank, 1), n)
    return float(values[rank - 1])


def pivot(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        panel.pivot(index=["product_no", "store_id"], columns="week_index", values=column)
        .sort_index()
    )


def main() -> None:
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL_PATH}')").fetchdf()

    pairs = (
        panel[["product_no", "store_id"]]
        .drop_duplicates()
        .sort_values(["product_no", "store_id"])
        .reset_index(drop=True)
    )
    pair_count = len(pairs)
    known = pivot(panel, "target_gross_units_known").to_numpy(dtype=float)
    uncensored = pivot(panel, "target_gross_units_uncensored").to_numpy(dtype=float)
    gross = pivot(panel, "gross_units").to_numpy(dtype=float)
    amount = pivot(panel, "gross_sales_amount").to_numpy(dtype=float)
    non_full = pivot(panel, "non_full_price_units").to_numpy(dtype=float)
    promo = pivot(panel, "promo_units").to_numpy(dtype=float)
    inventory_price = pivot(panel, "avg_unit_selling_price").to_numpy(dtype=float)

    realized_price = np.full_like(known, np.nan)
    valid_units = np.isfinite(gross) & (gross > 0)
    realized_price[valid_units] = amount[valid_units] / gross[valid_units]
    price = np.where(np.isfinite(realized_price), realized_price, inventory_price)

    static = (
        panel.sort_values(["product_no", "store_id", "week_index"])
        .groupby(["product_no", "store_id"], as_index=False)
        .first()
    )
    static = pairs.merge(
        static[
            [
                "product_no",
                "store_id",
                "product_division",
                "product_category",
                "product_subcategory",
                "product_segment",
                "supplier",
                "coverage_ge_60",
                "coverage_ge_80",
                "coverage_ge_90",
                "coverage_eq_100",
                "training_inventory_coverage",
            ]
        ],
        on=["product_no", "store_id"],
        how="left",
        validate="one_to_one",
    )
    attrs = [
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
    ]
    for column in attrs:
        values = sorted(static[column].dropna().astype(str).unique())
        mapping = {value: index + 1 for index, value in enumerate(values)}
        static[f"{column}_code"] = (
            static[column].astype(str).map(mapping).fillna(0).astype(int)
        )
    product_values = sorted(static["product_no"].unique())
    product_map = {value: index + 1 for index, value in enumerate(product_values)}
    static["product_id_code"] = (
        static["product_no"].map(product_map).astype(int)
    )

    week_meta = (
        panel[["week_index", "week_start"]]
        .drop_duplicates()
        .sort_values("week_index")
        .reset_index(drop=True)
    )
    week_meta["week_start"] = pd.to_datetime(week_meta["week_start"])
    week_meta["week_of_year"] = (
        week_meta["week_start"].dt.isocalendar().week.astype(int)
    )
    week_meta["month"] = week_meta["week_start"].dt.month
    week_meta["quarter"] = week_meta["week_start"].dt.quarter
    week_meta["year"] = week_meta["week_start"].dt.year
    for harmonic in (1, 2):
        angle = 2 * np.pi * harmonic * (week_meta["week_index"] - 1) / 52.0
        week_meta[f"sin{harmonic}"] = np.sin(angle)
        week_meta[f"cos{harmonic}"] = np.cos(angle)
    week_index = week_meta.set_index("week_index")

    first_positive = np.full(pair_count, np.nan)
    for row_index in range(pair_count):
        positive = np.where(
            np.isfinite(gross[row_index]) & (gross[row_index] > 0)
        )[0]
        if len(positive):
            first_positive[row_index] = positive[0] + 1

    def history_frame(origin_week: int) -> pd.DataFrame:
        history = uncensored[:, :origin_week]
        available = np.isfinite(history)
        known_count = available.sum(axis=1)

        def lag(weeks: int):
            if origin_week < weeks:
                return np.full(pair_count, np.nan)
            return uncensored[:, origin_week - weeks]

        def recent(window: int):
            part = history[:, -window:]
            finite = np.isfinite(part)
            count = finite.sum(axis=1)
            total = np.nansum(part, axis=1)
            mean = np.divide(
                total,
                count,
                out=np.full(pair_count, np.nan),
                where=count > 0,
            )
            mean_square = np.divide(
                np.nansum(np.where(finite, part * part, 0.0), axis=1),
                count,
                out=np.full(pair_count, np.nan),
                where=count > 0,
            )
            variance = np.maximum(mean_square - mean * mean, 0.0)
            std = np.where(count >= 2, np.sqrt(variance), np.nan)
            positive_count = (finite & (part > 0)).sum(axis=1)
            nonzero = np.divide(
                positive_count,
                count,
                out=np.full(pair_count, np.nan),
                where=count > 0,
            )
            return count, mean, std, nonzero

        count4, mean4, std4, nonzero4 = recent(4)
        count13, mean13, std13, nonzero13 = recent(13)
        price_history = price[:, :origin_week]
        last_price = price[:, origin_week - 1]
        finite_price = np.isfinite(price_history[:, -13:])
        price_count = finite_price.sum(axis=1)
        price_mean13 = np.divide(
            np.nansum(price_history[:, -13:], axis=1),
            price_count,
            out=np.full(pair_count, np.nan),
            where=price_count > 0,
        )
        units4 = np.nansum(gross[:, max(0, origin_week - 4) : origin_week], axis=1)
        non_full4 = np.nansum(
            non_full[:, max(0, origin_week - 4) : origin_week], axis=1
        )
        promo4 = np.nansum(promo[:, max(0, origin_week - 4) : origin_week], axis=1)
        age = np.where(
            np.isfinite(first_positive) & (first_positive <= origin_week),
            origin_week - first_positive + 1,
            np.nan,
        )
        return pd.DataFrame(
            {
                "history_known_count": known_count,
                "lag_1": lag(1),
                "lag_2": lag(2),
                "lag_4": lag(4),
                "lag_8": lag(8),
                "lag_13": lag(13),
                "lag_26": lag(26),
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
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(mean13) & (mean13 > 0),
                ),
                "observed_sales_age": age,
                "last_price": last_price,
                "price_mean_13": price_mean13,
                "price_change_13": np.divide(
                    last_price - price_mean13,
                    price_mean13,
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(price_mean13) & (price_mean13 > 0),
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
        "sin2",
        "cos2",
    ]
    attr_columns = [f"{column}_code" for column in attrs]
    feature_columns = (
        history_columns + time_columns + attr_columns + ["product_id_code"]
    )
    categorical_columns = attr_columns + ["product_id_code"]
    base_static = static[
        [
            "product_no",
            "store_id",
            "product_id_code",
            *attr_columns,
            "coverage_ge_60",
            "coverage_ge_80",
            "coverage_ge_90",
            "coverage_eq_100",
            "training_inventory_coverage",
            "product_division",
        ]
    ].reset_index(drop=True)

    def origin_frame(origin_week: int, maximum_target: int | None = None):
        history = history_frame(origin_week)
        frames = []
        for horizon in HORIZONS:
            target_week = origin_week + horizon
            if maximum_target is not None and target_week > maximum_target:
                continue
            if target_week > 46:
                continue
            row = week_index.loc[target_week]
            frame = pd.concat([base_static.copy(), history.copy()], axis=1)
            frame["horizon"] = horizon
            frame["origin_week"] = origin_week
            frame["target_week"] = target_week
            frame["target_gross_units"] = uncensored[:, target_week - 1]
            for column in (
                "week_of_year",
                "month",
                "quarter",
                "year",
                "sin1",
                "cos1",
                "sin2",
                "cos2",
            ):
                frame[column] = row[column]
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def training_origins(cutoff: int):
        origins = list(range(MIN_HISTORY, cutoff - 3, 4))
        last = cutoff - 4
        if last >= MIN_HISTORY and last not in origins:
            origins.append(last)
        return sorted(origins)

    model_params = {
        "n_estimators": 180,
        "learning_rate": 0.05,
        "num_leaves": 31,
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

    prediction_frames = []
    window_results = []
    for cutoff in TRAIN_CUTOFFS:
        train = pd.concat(
            [
                origin_frame(origin, maximum_target=cutoff)
                for origin in training_origins(cutoff)
            ],
            ignore_index=True,
        )
        train = train[train["target_gross_units"].notna()].reset_index(drop=True)
        calibration = origin_frame(cutoff, maximum_target=cutoff + 4)
        calibration = calibration[calibration["target_gross_units"].notna()].reset_index(
            drop=True
        )
        test = origin_frame(cutoff + 4, maximum_target=cutoff + 8)
        test = test[test["target_gross_units"].notna()].reset_index(drop=True)

        quantile_models = {}
        for quantile in QUANTILES:
            model = lgb.LGBMRegressor(
                **model_params, objective="quantile", alpha=quantile
            )
            model.fit(
                train[feature_columns],
                train["target_gross_units"],
                categorical_feature=categorical_columns,
            )
            quantile_models[quantile] = model
            calibration[f"raw_q{int(quantile * 1000):03d}"] = model.predict(
                calibration[feature_columns]
            )
            test[f"raw_q{int(quantile * 1000):03d}"] = model.predict(
                test[feature_columns]
            )

        mean_model = lgb.LGBMRegressor(**model_params, objective="regression_l2")
        mean_model.fit(
            train[feature_columns],
            train["target_gross_units"],
            categorical_feature=categorical_columns,
        )
        calibration["conditional_mean"] = mean_model.predict(
            calibration[feature_columns]
        )
        test["conditional_mean"] = mean_model.predict(test[feature_columns])

        quantile_columns = [f"raw_q{int(q * 1000):03d}" for q in QUANTILES]
        calibration[quantile_columns] = np.maximum(
            0.0, calibration[quantile_columns].to_numpy(dtype=float)
        )
        test[quantile_columns] = np.maximum(
            0.0, test[quantile_columns].to_numpy(dtype=float)
        )
        calibration_raw_crossings = int(
            np.sum(
                np.diff(
                    calibration[quantile_columns].to_numpy(dtype=float), axis=1
                )
                < 0
            )
        )
        test_raw_crossings = int(
            np.sum(
                np.diff(test[quantile_columns].to_numpy(dtype=float), axis=1) < 0
            )
        )
        calibration[quantile_columns] = np.sort(
            calibration[quantile_columns].to_numpy(dtype=float), axis=1
        )
        test[quantile_columns] = np.sort(
            test[quantile_columns].to_numpy(dtype=float), axis=1
        )

        y_calibration = calibration["target_gross_units"].to_numpy(dtype=float)
        lower95 = calibration["raw_q025"].to_numpy(dtype=float)
        upper95 = calibration["raw_q975"].to_numpy(dtype=float)
        lower90 = calibration["raw_q100"].to_numpy(dtype=float)
        upper90 = calibration["raw_q900"].to_numpy(dtype=float)
        cqr_scores_95 = np.maximum(lower95 - y_calibration, y_calibration - upper95)
        cqr_scores_90 = np.maximum(lower90 - y_calibration, y_calibration - upper90)
        residual_scores = np.abs(
            calibration["conditional_mean"].to_numpy(dtype=float) - y_calibration
        )
        qhat95 = conformal_quantile(cqr_scores_95, 0.05)
        qhat90 = conformal_quantile(cqr_scores_90, 0.10)
        residual_qhat95 = conformal_quantile(residual_scores, 0.05)
        residual_qhat90 = conformal_quantile(residual_scores, 0.10)

        test["uncalibrated_lower_95"] = test["raw_q025"]
        test["uncalibrated_upper_95"] = test["raw_q975"]
        test["residual_conformal_lower_95"] = np.maximum(
            0.0, test["conditional_mean"] - residual_qhat95
        )
        test["residual_conformal_upper_95"] = (
            test["conditional_mean"] + residual_qhat95
        )
        test["cqr_lower_95"] = np.maximum(0.0, test["raw_q025"] - qhat95)
        test["cqr_upper_95"] = np.maximum(
            test["cqr_lower_95"], test["raw_q975"] + qhat95
        )
        test["uncalibrated_lower_90"] = test["raw_q100"]
        test["uncalibrated_upper_90"] = test["raw_q900"]
        test["residual_conformal_lower_90"] = np.maximum(
            0.0, test["conditional_mean"] - residual_qhat90
        )
        test["residual_conformal_upper_90"] = (
            test["conditional_mean"] + residual_qhat90
        )
        test["cqr_lower_90"] = np.maximum(0.0, test["raw_q100"] - qhat90)
        test["cqr_upper_90"] = np.maximum(
            test["cqr_lower_90"], test["raw_q900"] + qhat90
        )
        test["train_target_cutoff"] = cutoff
        test["calibration_start"] = cutoff + 1
        test["calibration_end"] = cutoff + 4
        test["test_window_end"] = cutoff + 8
        prediction_frames.append(test)

        actual = test["target_gross_units"]
        window_results.append(
            {
                "train_target_cutoff": cutoff,
                "calibration_weeks": [cutoff + 1, cutoff + 4],
                "test_weeks": [cutoff + 5, cutoff + 8],
                "training_origins": training_origins(cutoff),
                "counts": {
                    "train": int(len(train)),
                    "calibration": int(len(calibration)),
                    "test": int(len(test)),
                },
                "raw_crossing_adjustments": {
                    "calibration_adjacent_pairs": calibration_raw_crossings,
                    "test_adjacent_pairs": test_raw_crossings,
                    "policy": "row-wise sort after all quantile predictions",
                },
                "conformal_adjustment": {
                    "qhat_95_cqr": clean_number(qhat95),
                    "qhat_95_residual": clean_number(residual_qhat95),
                    "qhat_90_cqr": clean_number(qhat90),
                    "qhat_90_residual": clean_number(residual_qhat90),
                },
                "point_metrics": {
                    "conditional_mean": regression_metrics(
                        actual, test["conditional_mean"]
                    ),
                    "median_q50": regression_metrics(actual, test["raw_q500"]),
                },
                "interval_metrics_95": {
                    "uncalibrated_quantiles": interval_metrics(
                        actual,
                        test["uncalibrated_lower_95"],
                        test["uncalibrated_upper_95"],
                        0.05,
                    ),
                    "residual_conformal": interval_metrics(
                        actual,
                        test["residual_conformal_lower_95"],
                        test["residual_conformal_upper_95"],
                        0.05,
                    ),
                    "cqr": interval_metrics(
                        actual, test["cqr_lower_95"], test["cqr_upper_95"], 0.05
                    ),
                },
                "interval_metrics_90": {
                    "uncalibrated_quantiles": interval_metrics(
                        actual,
                        test["uncalibrated_lower_90"],
                        test["uncalibrated_upper_90"],
                        0.10,
                    ),
                    "residual_conformal": interval_metrics(
                        actual,
                        test["residual_conformal_lower_90"],
                        test["residual_conformal_upper_90"],
                        0.10,
                    ),
                    "cqr": interval_metrics(
                        actual, test["cqr_lower_90"], test["cqr_upper_90"], 0.10
                    ),
                },
            }
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)

    def grouped_metrics(frame):
        actual = frame["target_gross_units"]
        return {
            "point": {
                "conditional_mean": regression_metrics(
                    actual, frame["conditional_mean"]
                ),
                "median_q50": regression_metrics(actual, frame["raw_q500"]),
            },
            "interval_95": {
                "uncalibrated_quantiles": interval_metrics(
                    actual,
                    frame["uncalibrated_lower_95"],
                    frame["uncalibrated_upper_95"],
                    0.05,
                ),
                "residual_conformal": interval_metrics(
                    actual,
                    frame["residual_conformal_lower_95"],
                    frame["residual_conformal_upper_95"],
                    0.05,
                ),
                "cqr": interval_metrics(
                    actual, frame["cqr_lower_95"], frame["cqr_upper_95"], 0.05
                ),
            },
        }

    pinball = {
        f"q{q}": pinball_loss(
            predictions["target_gross_units"], predictions[f"raw_q{int(q * 1000):03d}"], q
        )
        for q in QUANTILES
    }
    by_horizon = {
        str(horizon): grouped_metrics(group)
        for horizon, group in predictions.groupby("horizon")
    }
    by_window = {
        str(window): grouped_metrics(group)
        for window, group in predictions.groupby("test_window_end")
    }
    by_coverage = {}
    for label, column in (
        ("ge_60", "coverage_ge_60"),
        ("ge_80", "coverage_ge_80"),
        ("ge_90", "coverage_ge_90"),
        ("eq_100", "coverage_eq_100"),
    ):
        by_coverage[label] = grouped_metrics(predictions[predictions[column] == 1])

    result = {
        "seed": SEED,
        "protocol": {
            "model": "Direct multi-horizon global LightGBM",
            "target": "gross units on 7/7 inventory-covered weeks only",
            "feature_set": feature_columns,
            "categorical_features": categorical_columns,
            "quantiles": list(QUANTILES),
            "mean_model": "separate regression_l2 LightGBM",
            "crossing_policy": "row-wise sorting of predicted quantiles; raw crossing count is reported",
            "calibration": (
                "Each window uses one independent future four-week block. CQR uses "
                "finite-sample max(lo-y, y-hi) conformal quantiles; residual conformal "
                "uses absolute conditional-mean residuals."
            ),
            "test_isolation": (
                "Model weights use target weeks <= cutoff, calibration uses cutoff+1..+4, "
                "and test uses cutoff+5..+8. No test labels enter fitting, early stopping, "
                "feature selection, or calibration."
            ),
        },
        "bootstrap_note": (
            "Four horizons for the same product-store pair are correlated. The rolling "
            "calibration gives empirical finite-sample marginal calibration for each window, "
            "not an unconditional guarantee under distribution shift or within-product dependence."
        ),
        "overall": grouped_metrics(predictions),
        "pinball_loss": pinball,
        "by_window": by_window,
        "by_horizon": by_horizon,
        "by_coverage": by_coverage,
        "rolling_windows": window_results,
        "sample_count": int(len(predictions)),
    }
    (ROOT / "quantile_cqr_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sample_columns = [
        "product_no",
        "store_id",
        "origin_week",
        "target_week",
        "horizon",
        "target_gross_units",
        "conditional_mean",
        "raw_q025",
        "raw_q500",
        "raw_q975",
        "uncalibrated_lower_95",
        "uncalibrated_upper_95",
        "residual_conformal_lower_95",
        "residual_conformal_upper_95",
        "cqr_lower_95",
        "cqr_upper_95",
        "train_target_cutoff",
    ]
    predictions[sample_columns].head(3000).to_csv(
        ROOT / "quantile_cqr_prediction_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    full_columns = list(
        dict.fromkeys(
            [
                "product_no",
                "store_id",
                *sample_columns,
                "coverage_ge_60",
                "coverage_ge_80",
                "coverage_ge_90",
                "coverage_eq_100",
            ]
        )
    )
    con.register("full_predictions", predictions[full_columns])
    con.execute(
        f"copy full_predictions to '{(ROOT / 'quantile_cqr_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    print(
        json.dumps(
            {
                "sample_count": len(predictions),
                "overall": result["overall"],
                "pinball_loss": pinball,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
