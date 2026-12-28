"""Stockout-stratified short-horizon experiment on FreshRetailNet-50K.

The target remains observed normalized sales.  Stockout hours are used only to
stratify evaluation and are never converted into latent demand or actual units.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TRAIN_PATH = (ROOT / "raw" / "train.parquet").as_posix()
EVAL_PATH = (ROOT / "raw" / "eval.parquet").as_posix()
SEED = 42
HORIZONS = tuple(range(1, 8))
SAMPLE_MODULUS = 10
SAMPLE_REMAINDER = 0
TRAIN_TARGET_LAST_INDEX = 82
CALIBRATION_ORIGIN_INDEX = 82
TEST_ORIGIN_INDEX = 89


def clean_number(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def metrics(actual, prediction):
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
        "actual_sale_amount": clean_number(actual_total),
        "predicted_sale_amount": clean_number(prediction.sum()),
        "wape": clean_number(np.abs(error).sum() / actual_total)
        if actual_total
        else None,
        "mae": clean_number(np.abs(error).mean()),
        "rmse": clean_number(np.sqrt(np.mean(error**2))),
        "bias": clean_number(error.sum() / actual_total) if actual_total else None,
    }


def stockout_group(hours):
    hours = np.asarray(hours)
    return np.select(
        [hours == 0, hours <= 4, hours <= 8],
        ["no_stockout", "mild_1_4h", "moderate_5_8h"],
        default="severe_9_16h",
    )


def safe_mean(array: np.ndarray):
    return np.nanmean(array, axis=1)


def main() -> None:
    np.random.seed(SEED)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    series = con.execute(
        f"""
        select
            store_id,
            product_id,
            any_value(city_id) as city_id,
            any_value(management_group_id) as management_group_id,
            any_value(first_category_id) as first_category_id,
            any_value(second_category_id) as second_category_id,
            any_value(third_category_id) as third_category_id
        from read_parquet('{TRAIN_PATH}')
        group by store_id, product_id
        order by store_id, product_id
        """
    ).fetchdf()
    series["series_id"] = (
        series["store_id"].astype(str) + "|" + series["product_id"].astype(str)
    )
    series["sample_hash"] = series["series_id"].map(
        lambda value: int.from_bytes(
            hashlib.sha256(value.encode("utf-8")).digest()[:4], "big"
        )
    )
    selected = series[
        series["sample_hash"] % SAMPLE_MODULUS == SAMPLE_REMAINDER
    ].copy()
    all_series_count = len(series)
    selected_series_count = len(selected)
    con.register("selected_series", selected[["store_id", "product_id", "series_id"]])

    def read_rows(path: str):
        return con.execute(
            f"""
            select
                t.store_id,
                t.product_id,
                s.series_id,
                t.dt,
                t.sale_amount,
                t.stock_hour6_22_cnt,
                t.discount,
                t.holiday_flag
            from read_parquet('{path}') t
            join selected_series s using(store_id, product_id)
            order by s.series_id, t.dt
            """
        ).fetchdf()

    train_long = read_rows(TRAIN_PATH)
    eval_long = read_rows(EVAL_PATH)
    train_long["date"] = pd.to_datetime(train_long["dt"])
    eval_long["date"] = pd.to_datetime(eval_long["dt"])
    train_dates = sorted(train_long["date"].unique())
    eval_dates = sorted(eval_long["date"].unique())
    if len(train_dates) != 90 or len(eval_dates) != 7:
        raise ValueError("Unexpected FreshRetailNet date dimensions")
    if train_long["series_id"].nunique() != selected_series_count:
        raise ValueError("Selected series have inconsistent training coverage")
    if eval_long["series_id"].nunique() != selected_series_count:
        raise ValueError("Selected series have inconsistent evaluation coverage")

    train_long["day_index"] = (
        train_long["date"] - pd.Timestamp(train_dates[0])
    ).dt.days.astype(int)
    eval_long["day_index"] = (
        eval_long["date"] - pd.Timestamp(eval_dates[0])
    ).dt.days.astype(int)
    ordered_series = sorted(selected["series_id"])

    def pivot_frame(frame, column):
        result = frame.pivot(index="series_id", columns="day_index", values=column)
        return result.reindex(index=ordered_series).to_numpy(dtype=float)

    train_sales = pivot_frame(train_long, "sale_amount")
    train_stockout = pivot_frame(train_long, "stock_hour6_22_cnt")
    train_discount = pivot_frame(train_long, "discount")
    train_holiday = pivot_frame(train_long, "holiday_flag")
    eval_sales = pivot_frame(eval_long, "sale_amount")
    eval_stockout = pivot_frame(eval_long, "stock_hour6_22_cnt")
    eval_holiday = pivot_frame(eval_long, "holiday_flag")
    selected = selected.set_index("series_id").loc[ordered_series].reset_index()
    row_count = len(selected)

    categorical_names = [
        "city_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
    ]
    categorical_values = {
        name: selected[name].to_numpy(dtype=int) for name in categorical_names
    }
    static_text_values = {
        "store_id": selected["store_id"].to_numpy(),
        "product_id": selected["product_id"].to_numpy(),
    }

    def feature_frame(origin_index: int, target_index: int, horizon: int, eval_mode: bool):
        sales_history = train_sales[:, : origin_index + 1]
        stockout_history = train_stockout[:, : origin_index + 1]
        discount_history = train_discount[:, : origin_index + 1]
        values = {
            "horizon": horizon,
            "lag_1": train_sales[:, origin_index],
            "lag_2": train_sales[:, origin_index - 1],
            "lag_7": train_sales[:, origin_index - 6],
            "mean_4": safe_mean(train_sales[:, origin_index - 3 : origin_index + 1]),
            "mean_7": safe_mean(train_sales[:, origin_index - 6 : origin_index + 1]),
            "mean_14": safe_mean(train_sales[:, origin_index - 13 : origin_index + 1]),
            "std_7": np.nanstd(
                train_sales[:, origin_index - 6 : origin_index + 1], axis=1
            ),
            "zero_rate_14": np.mean(
                sales_history[:, -14:] == 0.0, axis=1
            ),
            "stockout_hours_last": stockout_history[:, -1],
            "stockout_hours_mean_7": np.mean(stockout_history[:, -7:], axis=1),
            "stockout_hours_total_7": np.sum(stockout_history[:, -7:], axis=1),
            "discount_last": discount_history[:, -1],
            "discount_mean_7": np.mean(discount_history[:, -7:], axis=1),
        }
        if eval_mode:
            target_date = pd.Timestamp(eval_dates[target_index])
            values["holiday_flag_target"] = eval_holiday[:, target_index]
        else:
            target_date = pd.Timestamp(train_dates[target_index])
            values["holiday_flag_target"] = train_holiday[:, target_index]
        values["day_of_week"] = target_date.dayofweek
        values["month"] = target_date.month
        frame = pd.DataFrame(values)
        for name in categorical_names:
            frame[name] = categorical_values[name]
        return frame

    def build_training_rows():
        frames = []
        for origin_index in range(14, 83, 3):
            for horizon in HORIZONS:
                target_index = origin_index + horizon
                if target_index > TRAIN_TARGET_LAST_INDEX:
                    continue
                frame = feature_frame(origin_index, target_index, horizon, False)
                frame["target_sale_amount"] = train_sales[:, target_index]
                frame["origin_day"] = origin_index + 1
                frame["target_day"] = target_index + 1
                frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    train = build_training_rows()
    feature_columns = [
        "horizon",
        "lag_1",
        "lag_2",
        "lag_7",
        "mean_4",
        "mean_7",
        "mean_14",
        "std_7",
        "zero_rate_14",
        "stockout_hours_last",
        "stockout_hours_mean_7",
        "stockout_hours_total_7",
        "discount_last",
        "discount_mean_7",
        "holiday_flag_target",
        "day_of_week",
        "month",
        *categorical_names,
    ]
    params = {
        "objective": "regression_l2",
        "n_estimators": 180,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 2.0,
        "random_state": SEED,
        "n_jobs": 8,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    model = lgb.LGBMRegressor(**params)
    model.fit(
        train[feature_columns],
        train["target_sale_amount"],
        categorical_feature=categorical_names,
    )

    def score_origin(origin_index, sales_target, stockout_target, eval_mode):
        frames = []
        for horizon in HORIZONS:
            target_index = horizon - 1 if eval_mode else origin_index + horizon
            features = feature_frame(
                origin_index, target_index, horizon, eval_mode
            )
            features["series_id"] = selected["series_id"].to_numpy()
            features["store_id"] = static_text_values["store_id"]
            features["product_id"] = static_text_values["product_id"]
            features["horizon_day"] = horizon
            features["target_date"] = (
                eval_dates[target_index] if eval_mode else train_dates[target_index]
            )
            features["actual_sale_amount"] = sales_target[:, target_index]
            features["target_stockout_hours"] = stockout_target[:, target_index]
            features["target_stockout_group"] = stockout_group(
                stockout_target[:, target_index]
            )
            features["A_last_value"] = train_sales[:, origin_index]
            features["A_mean_7"] = np.mean(
                train_sales[:, origin_index - 6 : origin_index + 1], axis=1
            )
            features["B_lightgbm_observed_sales"] = np.maximum(
                0.0, model.predict(features[feature_columns])
            )
            frames.append(features)
        return pd.concat(frames, ignore_index=True)

    calibration = score_origin(
        CALIBRATION_ORIGIN_INDEX,
        train_sales,
        train_stockout,
        eval_mode=False,
    )
    test = score_origin(TEST_ORIGIN_INDEX, eval_sales, eval_stockout, eval_mode=True)
    model_names = ["A_last_value", "A_mean_7", "B_lightgbm_observed_sales"]

    by_group = {}
    by_horizon = {}
    by_horizon_group = {}
    for name in model_names:
        by_group[name] = {
            group: metrics(frame["actual_sale_amount"], frame[name])
            for group, frame in test.groupby("target_stockout_group")
        }
        by_horizon[name] = {
            str(horizon): metrics(frame["actual_sale_amount"], frame[name])
            for horizon, frame in test.groupby("horizon_day")
        }
        by_horizon_group[name] = {}
        for horizon, horizon_frame in test.groupby("horizon_day"):
            by_horizon_group[name][str(horizon)] = {
                group: metrics(frame["actual_sale_amount"], frame[name])
                for group, frame in horizon_frame.groupby("target_stockout_group")
            }

    group_diagnostics = {
        str(group): {
            "n": int(len(frame)),
            "mean_observed_sale_amount": clean_number(frame["actual_sale_amount"].mean()),
            "zero_observed_sale_rate": clean_number(
                (frame["actual_sale_amount"] == 0).mean()
            ),
            "mean_target_stockout_hours": clean_number(
                frame["target_stockout_hours"].mean()
            ),
        }
        for group, frame in test.groupby("target_stockout_group")
    }
    importance = model.booster_.feature_importance(importance_type="gain")
    result = {
        "seed": SEED,
        "selection": {
            "rule": (
                "First four bytes of SHA-256(store_id|product_id) modulo 10 equals 0; "
                "selection uses identifiers only and never sale or stockout outcomes."
            ),
            "all_series": int(all_series_count),
            "selected_series": int(selected_series_count),
            "sampling_fraction_actual": clean_number(
                selected_series_count / all_series_count
            ),
        },
        "protocol": {
            "train_target_days": [1, TRAIN_TARGET_LAST_INDEX + 1],
            "calibration_target_days": [84, 90],
            "test_target_dates": [str(date.date()) for date in eval_dates],
            "target": "observed sale_amount normalized by the dataset's unknown global factor",
            "latent_demand_label": False,
            "stockout_hours_definition": (
                "stock_hour6_22_cnt counts hours in the observation window with stock-status "
                "indicator 1; the audit's empirical relationship shows this is the stockout-hour count (range 0-16)."
            ),
            "future_stockout_feature": False,
            "test_stockout_usage": "evaluation stratification only",
            "no_latent_demand_claim": (
                "Observed sales on stockout days are censored and are not relabelled or imputed as latent demand."
            ),
        },
        "training_rows": int(len(train)),
        "sample_counts": {
            "calibration": int(len(calibration)),
            "test": int(len(test)),
        },
        "calibration": {
            name: metrics(calibration["actual_sale_amount"], calibration[name])
            for name in model_names
        },
        "test": {
            name: metrics(test["actual_sale_amount"], test[name])
            for name in model_names
        },
        "test_by_target_stockout_group": by_group,
        "test_by_horizon": by_horizon,
        "test_by_horizon_and_stockout_group": by_horizon_group,
        "stockout_group_diagnostics": group_diagnostics,
        "feature_importance_gain": [
            {"feature": feature, "gain": clean_number(gain)}
            for feature, gain in sorted(
                zip(feature_columns, importance, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        ],
        "limitations": [
            "sale_amount is normalized by an undocumented global factor and cannot be converted to physical units or currency.",
            "The dataset contains no latent-demand label, so this experiment measures observed-sales prediction under censoring.",
            "There are no product names, colour/material attributes or true stock quantities.",
        ],
    }
    (ROOT / "stockout_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sample_columns = [
        "series_id",
        "store_id",
        "product_id",
        "target_date",
        "horizon_day",
        "actual_sale_amount",
        "target_stockout_hours",
        "target_stockout_group",
        *model_names,
    ]
    test[sample_columns].head(4000).to_csv(
        ROOT / "stockout_prediction_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    con.register("full_predictions", test[sample_columns])
    con.execute(
        f"copy full_predictions to '{(ROOT / 'stockout_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    print(
        json.dumps(
            {
                "selection": result["selection"],
                "training_rows": result["training_rows"],
                "test": result["test"],
                "test_by_target_stockout_group": by_group,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
