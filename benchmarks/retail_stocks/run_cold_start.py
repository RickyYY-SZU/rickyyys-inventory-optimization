"""F-H unseen-SKU and simulated 1/2/4-week cold-start forecasting.

The source has no product launch date.  The first observed positive sale week is
therefore an explicit retrospective proxy for launch.  Splits are isolated both
by time and by Product Subcategory (the available product-group identifier).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from run_quantile_cqr import conformal_quantile, interval_metrics, pinball_loss


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "Retail Transactions and Stocks Data"
SALES_CSV = (RAW / "retail_sales_ml_apl.csv").as_posix()
INVENTORY_DAILY = (ROOT / "prepared" / "inventory_daily.parquet").as_posix()

SEED = 42
HISTORY_SCENARIOS = (0, 1, 2, 4)
HORIZONS = (1, 2, 3, 4)
TRAIN_LAST_LAUNCH_WEEK = 15
TRAIN_TARGET_CUTOFF = 22
CAL_LAUNCH_WEEKS = (23, 27)
CAL_TARGET_CUTOFF = 34
TEST_FIRST_LAUNCH_WEEK = 36
WINDOW_START = pd.Timestamp("2025-06-02")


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
        "actual_total": clean_number(actual_total),
        "predicted_total": clean_number(prediction.sum()),
        "wape": clean_number(np.abs(error).sum() / actual_total)
        if actual_total
        else None,
        "mae": clean_number(np.abs(error).mean()),
        "rmse": clean_number(np.sqrt(np.mean(error**2))),
        "bias": clean_number(error.sum() / actual_total) if actual_total else None,
    }


def make_subcategory_split() -> dict[str, str]:
    """Deterministic product-group split independent of sales outcomes."""
    con = duckdb.connect()
    rows = con.execute(
        f"""
        select distinct "Product Subcategory"
        from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        """
    ).fetchall()
    groups = sorted(row[0] for row in rows if row[0] is not None)
    random.Random(SEED).shuffle(groups)
    train_end = int(0.60 * len(groups))
    calibration_end = int(0.80 * len(groups))
    return {
        group: (
            "train"
            if index < train_end
            else "calibration"
            if index < calibration_end
            else "test"
        )
        for index, group in enumerate(groups)
    }


def load_source():
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    first_sale = con.execute(
        f"""
        select
            "Product No" as product_no,
            min(
                cast(floor(date_diff('day', date '2025-06-02', "Transaction Date") / 7) as integer) + 1
            ) filter (where "Is Return" = 0 and "Qty Sold" > 0) as first_sale_week
        from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        group by 1
        """
    ).fetchdf()

    sales = con.execute(
        f"""
        select
            "Product No" as product_no,
            "Store" as store_id,
            cast(floor(date_diff('day', date '2025-06-02', "Transaction Date") / 7) as integer) + 1
                as week_index,
            sum(case when "Is Return" = 0 then "Qty Sold" else 0 end) as gross_units,
            sum(case when "Is Return" = 1 then -"Qty Sold" else 0 end) as return_units
        from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        where "Transaction Date" between date '2025-06-02' and date '2026-04-19'
        group by 1, 2, 3
        """
    ).fetchdf()

    pairs = con.execute(
        f"""
        select
            product_no,
            store_id,
            any_value(product_description) as product_description,
            any_value(product_division) as product_division,
            any_value(product_category) as product_category,
            any_value(product_subcategory) as product_subcategory,
            any_value(product_segment) as product_segment,
            any_value(supplier) as supplier,
            avg(raw_unit_selling_price) as historical_unit_selling_price,
            median(clean_unit_cost_price) as historical_unit_cost_price,
            count(distinct date) as observed_inventory_days
        from read_parquet('{INVENTORY_DAILY}')
        group by product_no, store_id
        """
    ).fetchdf()

    inventory = con.execute(
        f"""
        select
            product_no,
            store_id,
            cast(floor(date_diff('day', date '2025-06-02', date) / 7) as integer) + 1
                as week_index,
            count(*) as inventory_days,
            sum(case when clean_qty_on_hand > 0 then 1 else 0 end) as positive_inventory_days,
            avg(raw_unit_selling_price) as avg_unit_selling_price
        from read_parquet('{INVENTORY_DAILY}')
        group by 1, 2, 3
        """
    ).fetchdf()
    return first_sale, sales, pairs, inventory


def attach_target(frame: pd.DataFrame, sales: pd.DataFrame, inventory: pd.DataFrame):
    target = sales.rename(
        columns={
            "week_index": "target_week",
            "gross_units": "target_gross_units_sales",
        }
    )
    inv = inventory.rename(
        columns={
            "week_index": "target_week",
            "inventory_days": "target_inventory_days",
            "positive_inventory_days": "target_positive_inventory_days",
            "avg_unit_selling_price": "target_unit_selling_price",
        }
    )
    result = frame.merge(
        target,
        on=["product_no", "store_id", "target_week"],
        how="left",
        validate="many_to_one",
    )
    result = result.merge(
        inv,
        on=["product_no", "store_id", "target_week"],
        how="left",
        validate="many_to_one",
    )
    uncensored = (
        (result["target_inventory_days"] == 7)
        & (result["target_positive_inventory_days"] == 7)
    )
    result["target_uncensored"] = np.where(
        uncensored, result["target_gross_units_sales"].fillna(0.0), np.nan
    )
    return result


def build_cohort_frame(
    pairs: pd.DataFrame,
    sales: pd.DataFrame,
    inventory: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    rows = []
    static_columns = [
        "product_no",
        "store_id",
        "first_sale_week",
        "product_description",
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
        "historical_unit_selling_price",
        "historical_unit_cost_price",
        "observed_inventory_days",
    ]
    for history_weeks in HISTORY_SCENARIOS:
        for horizon in HORIZONS:
            frame = pairs[static_columns].copy()
            frame["history_weeks"] = history_weeks
            frame["horizon"] = horizon
            frame["target_age"] = history_weeks + horizon
            frame["target_week"] = (
                frame["first_sale_week"] + history_weeks + horizon - 1
            )
            frame["split"] = split
            rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    result = attach_target(result, sales, inventory)

    for history_weeks in HISTORY_SCENARIOS:
        if history_weeks == 0:
            continue
        histories = []
        for offset in range(history_weeks):
            h = sales[["product_no", "store_id", "week_index", "gross_units"]].rename(
                columns={
                    "week_index": f"history_{offset}_week",
                    "gross_units": f"history_{offset}_sales",
                }
            )
            left = result.copy()
            left[f"history_{offset}_week"] = (
                left["first_sale_week"] + offset
            )
            merged = left.merge(
                h,
                on=["product_no", "store_id", f"history_{offset}_week"],
                how="left",
                validate="many_to_one",
            )
            histories.append(merged[f"history_{offset}_sales"])
        history_matrix = pd.concat(histories, axis=1).to_numpy(dtype=float)
        mask = result["history_weeks"].to_numpy() > 0
        known = np.isfinite(history_matrix)
        count = known.sum(axis=1)
        total = np.nansum(history_matrix, axis=1)
        positive = (history_matrix > 0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.divide(total, count, out=np.full(len(result), np.nan), where=count > 0)
            nonzero = np.divide(
                positive, count, out=np.full(len(result), np.nan), where=count > 0
            )
        result["history_known_count"] = np.where(mask, count, 0)
        result["history_total"] = np.where(mask, total, np.nan)
        result["history_mean"] = np.where(mask, mean, np.nan)
        result["history_nonzero_rate"] = np.where(mask, nonzero, np.nan)
        if history_weeks >= 1:
            last_valid = np.full(len(result), np.nan)
            for column_index in range(history_weeks - 1, -1, -1):
                values = history_matrix[:, column_index]
                use = ~np.isfinite(last_valid) & np.isfinite(values)
                last_valid[use] = values[use]
            result["history_last_sales"] = np.where(mask, last_valid, np.nan)
    return result


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    dates = WINDOW_START + pd.to_timedelta((frame["target_week"] - 1) * 7, unit="D")
    frame["week_of_year"] = dates.dt.isocalendar().week.astype(float)
    frame["month"] = dates.dt.month.astype(float)
    frame["quarter"] = dates.dt.quarter.astype(float)
    cycle = 2 * np.pi * (frame["week_of_year"] - 1) / 52.0
    frame["sin_week"] = np.sin(cycle)
    frame["cos_week"] = np.cos(cycle)
    return frame


def encode_attributes(train: pd.DataFrame, others: list[pd.DataFrame]):
    columns = [
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
    ]
    mappings = {}
    for column in columns:
        values = sorted(train[column].dropna().astype(str).unique())
        mapping = {value: index + 1 for index, value in enumerate(values)}
        mappings[column] = mapping
        for frame in [train, *others]:
            frame[f"{column}_code"] = (
                frame[column].astype(str).map(mapping).fillna(0).astype(int)
            )
    return columns, mappings


def curve_statistics(train_age: pd.DataFrame):
    """Training-only historical new-product curves at launch ages 1..8."""
    usable = train_age[train_age["target_uncensored"].notna()].copy()
    stats = {}
    group_columns = ["product_category", "product_subcategory", "product_segment"]
    for group_column in group_columns:
        grouped = usable.groupby(
            [group_column, "target_age"], as_index=False
        ).agg(demand_sum=("target_uncensored", "sum"), demand_count=("target_uncensored", "size"))
        product_sum = usable.groupby(
            [group_column, "product_no", "target_age"], as_index=False
        ).agg(
            product_demand_sum=("target_uncensored", "sum"),
            product_demand_count=("target_uncensored", "size"),
        )
        stats[group_column] = (grouped, product_sum)
    global_grouped = usable.groupby("target_age", as_index=False).agg(
        demand_sum=("target_uncensored", "sum"),
        demand_count=("target_uncensored", "size"),
    )
    global_product = usable.groupby(["product_no", "target_age"], as_index=False).agg(
        product_demand_sum=("target_uncensored", "sum"),
        product_demand_count=("target_uncensored", "size"),
    )
    stats["global"] = (global_grouped, global_product)
    return stats


def attach_curve_feature(
    frame: pd.DataFrame,
    stats,
    group_column: str | None,
    *,
    exclude_current_product: bool,
    fallback: np.ndarray | None = None,
):
    joined = frame.copy()
    if group_column is None:
        group_cols = ["target_age"]
        grouped, product_sum = stats["global"]
        joined = joined.merge(
            grouped, on=group_cols, how="left", validate="many_to_one"
        )
        joined = joined.merge(
            product_sum,
            on=["product_no", "target_age"],
            how="left",
            validate="many_to_one",
        )
    else:
        group_cols = [group_column, "target_age"]
        grouped, product_sum = stats[group_column]
        joined = joined.merge(
            grouped, on=group_cols, how="left", validate="many_to_one"
        )
        joined = joined.merge(
            product_sum,
            on=[group_column, "product_no", "target_age"],
            how="left",
            validate="many_to_one",
        )
    if exclude_current_product:
        joined["demand_sum"] = joined["demand_sum"].fillna(0) - joined[
            "product_demand_sum"
        ].fillna(0)
        joined["demand_count"] = joined["demand_count"].fillna(0) - joined[
            "product_demand_count"
        ].fillna(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.divide(
            joined["demand_sum"],
            joined["demand_count"],
            out=np.full(len(joined), np.nan),
            where=joined["demand_count"] > 0,
        )
    if fallback is not None:
        mean = np.where(np.isfinite(mean), mean, fallback)
    return mean


def feature_columns():
    categorical = [
        "product_division_code",
        "product_category_code",
        "product_subcategory_code",
        "product_segment_code",
        "supplier_code",
    ]
    base = [
        "history_weeks",
        "horizon",
        "target_age",
        "first_sale_week",
        "week_of_year",
        "month",
        "quarter",
        "sin_week",
        "cos_week",
        "history_known_count",
        "history_total",
        "history_mean",
        "history_nonzero_rate",
        "history_last_sales",
        "historical_unit_selling_price",
        "historical_unit_cost_price",
    ]
    similar = [
        "similar_global_curve",
        "similar_category_curve",
        "similar_subcategory_curve",
        "similar_segment_curve",
    ]
    return base + categorical, base + categorical + similar, categorical


def add_similar_features(
    frame: pd.DataFrame,
    stats,
    *,
    exclude_current_product: bool,
    global_fallback: np.ndarray | None = None,
):
    global_values = attach_curve_feature(
        frame,
        stats,
        None,
        exclude_current_product=exclude_current_product,
    )
    if global_fallback is not None:
        global_values = np.where(
            np.isfinite(global_values), global_values, global_fallback
        )
    category_values = attach_curve_feature(
        frame,
        stats,
        "product_category",
        exclude_current_product=exclude_current_product,
        fallback=global_values,
    )
    subcategory_values = attach_curve_feature(
        frame,
        stats,
        "product_subcategory",
        exclude_current_product=exclude_current_product,
        fallback=category_values,
    )
    segment_values = attach_curve_feature(
        frame,
        stats,
        "product_segment",
        exclude_current_product=exclude_current_product,
        fallback=subcategory_values,
    )
    frame["similar_global_curve"] = global_values
    frame["similar_category_curve"] = category_values
    frame["similar_subcategory_curve"] = subcategory_values
    frame["similar_segment_curve"] = segment_values
    return frame


def group_metrics(frame: pd.DataFrame, model_names: list[str], group_column: str):
    result = {}
    for key, group in frame.groupby(group_column, dropna=False):
        result[str(key)] = {
            model: metrics(group["target_uncensored"], group[model])
            for model in model_names
        }
    return result


def main() -> None:
    np.random.seed(SEED)
    split_map = make_subcategory_split()
    first_sale, sales, pairs, inventory = load_source()
    pairs = pairs.merge(first_sale, on="product_no", how="left", validate="many_to_one")
    pairs["group_split"] = pairs["product_subcategory"].map(split_map)

    train_pairs = pairs[
        (pairs["group_split"] == "train")
        & (pairs["first_sale_week"] >= 0)
        & (pairs["first_sale_week"] <= TRAIN_LAST_LAUNCH_WEEK)
    ].copy()
    calibration_pairs = pairs[
        (pairs["group_split"] == "calibration")
        & pairs["first_sale_week"].between(*CAL_LAUNCH_WEEKS)
    ].copy()
    test_pairs = pairs[
        (pairs["group_split"] == "test")
        & (pairs["first_sale_week"] >= TEST_FIRST_LAUNCH_WEEK)
    ].copy()

    train = build_cohort_frame(train_pairs, sales, inventory, "train")
    calibration = build_cohort_frame(
        calibration_pairs, sales, inventory, "calibration"
    )
    test = build_cohort_frame(test_pairs, sales, inventory, "test")
    for frame in (train, calibration, test):
        add_calendar_features(frame)

    attr_columns, attr_maps = encode_attributes(train, [calibration, test])
    train = train[
        train["target_uncensored"].notna()
        & (train["target_week"] <= TRAIN_TARGET_CUTOFF)
    ].reset_index(drop=True)
    # Historical new-product curves may only use training-period targets.
    stats = curve_statistics(train)
    train = add_similar_features(train, stats, exclude_current_product=True)
    calibration = add_similar_features(
        calibration, stats, exclude_current_product=False
    )
    test = add_similar_features(test, stats, exclude_current_product=False)
    calibration = calibration[
        calibration["target_uncensored"].notna()
        & (calibration["target_week"] <= CAL_TARGET_CUTOFF)
    ].reset_index(drop=True)
    # No target-year filtering is needed for test: all launch cohorts begin after
    # the calibration cutoff, and the complete 46-week panel ends at week 46.
    test = test[
        (test["target_week"] >= TEST_FIRST_LAUNCH_WEEK)
        & (test["target_week"] <= 46)
        & test["target_uncensored"].notna()
    ].reset_index(drop=True)

    g_features, h_features, categorical = feature_columns()
    model_params = {
        "objective": "regression_l2",
        "n_estimators": 320,
        "learning_rate": 0.04,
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
    models = {}
    for name, columns in (("G_attributes_time_history", g_features), ("H_similar_curve", h_features)):
        model = lgb.LGBMRegressor(**model_params)
        model.fit(
            train[columns],
            train["target_uncensored"],
            categorical_feature=categorical,
        )
        models[name] = (model, columns)

    for frame in (calibration, test):
        # F: historical new-product initial curve in the same product category.
        frame["F_category_curve_baseline"] = frame["similar_category_curve"]
        for name, (model, columns) in models.items():
            frame[name] = np.maximum(
                0.0, model.predict(frame[columns])
            )

    # Cold-start uncertainty is calibrated on independent product groups and a
    # later launch cohort. The point LightGBM (H features) is reused as the
    # conditional-mean model for residual-conformal comparison.
    quantiles = (0.025, 0.10, 0.50, 0.90, 0.95, 0.975)
    quantile_columns = [f"raw_q{int(q * 1000):03d}" for q in quantiles]
    quantile_models = {}
    for quantile in quantiles:
        quantile_model = lgb.LGBMRegressor(
            **{
                **model_params,
                "objective": "quantile",
                "alpha": quantile,
            }
        )
        quantile_model.fit(
            train[h_features],
            train["target_uncensored"],
            categorical_feature=categorical,
        )
        quantile_models[quantile] = quantile_model
        column = f"raw_q{int(quantile * 1000):03d}"
        calibration[column] = np.maximum(
            0.0, quantile_model.predict(calibration[h_features])
        )
        test[column] = np.maximum(0.0, quantile_model.predict(test[h_features]))
    calibration_raw_crossings = int(
        np.sum(np.diff(calibration[quantile_columns].to_numpy(), axis=1) < 0)
    )
    test_raw_crossings = int(
        np.sum(np.diff(test[quantile_columns].to_numpy(), axis=1) < 0)
    )
    calibration[quantile_columns] = np.sort(
        calibration[quantile_columns].to_numpy(), axis=1
    )
    test[quantile_columns] = np.sort(test[quantile_columns].to_numpy(), axis=1)

    y_calibration = calibration["target_uncensored"].to_numpy(dtype=float)
    calibration_prediction = calibration["H_similar_curve"].to_numpy(dtype=float)
    cqr_scores = np.maximum(
        calibration["raw_q025"].to_numpy(dtype=float) - y_calibration,
        y_calibration - calibration["raw_q975"].to_numpy(dtype=float),
    )
    residual_scores = np.abs(calibration_prediction - y_calibration)
    qhat95 = conformal_quantile(cqr_scores, 0.05)
    residual_qhat95 = conformal_quantile(residual_scores, 0.05)
    for frame in (calibration, test):
        frame["uncalibrated_lower_95"] = frame["raw_q025"]
        frame["uncalibrated_upper_95"] = frame["raw_q975"]
        frame["residual_conformal_lower_95"] = np.maximum(
            0.0, frame["H_similar_curve"] - residual_qhat95
        )
        frame["residual_conformal_upper_95"] = (
            frame["H_similar_curve"] + residual_qhat95
        )
        frame["cqr_lower_95"] = np.maximum(0.0, frame["raw_q025"] - qhat95)
        frame["cqr_upper_95"] = np.maximum(
            frame["cqr_lower_95"], frame["raw_q975"] + qhat95
        )

    model_names = [
        "F_category_curve_baseline",
        "G_attributes_time_history",
        "H_similar_curve",
    ]
    common = test[test[model_names].notna().all(axis=1)].reset_index(drop=True)

    by_history = group_metrics(common, model_names, "history_weeks")
    by_horizon = group_metrics(common, model_names, "horizon")
    by_launch_week = group_metrics(common, model_names, "first_sale_week")
    calibration_metrics = {
        name: metrics(calibration["target_uncensored"], calibration[name])
        for name in model_names
    }
    test_metrics = {
        name: metrics(common["target_uncensored"], common[name])
        for name in model_names
    }

    def uncertainty_block(frame):
        actual = frame["target_uncensored"]
        return {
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
            "pinball_loss": {
                str(q): pinball_loss(actual, frame[f"raw_q{int(q * 1000):03d}"], q)
                for q in quantiles
            },
        }

    uncertainty_by_history = {
        str(history): uncertainty_block(group)
        for history, group in common.groupby("history_weeks")
    }
    by_history_horizon = {}
    for history, history_frame in common.groupby("history_weeks"):
        by_history_horizon[str(history)] = {}
        for name in model_names:
            by_history_horizon[str(history)][name] = {
                str(horizon): metrics(group["target_uncensored"], group[name])
                for horizon, group in history_frame.groupby("horizon")
            }

    feature_importance = {}
    for name, (model, columns) in models.items():
        values = model.booster_.feature_importance(importance_type="gain")
        feature_importance[name] = [
            {"feature": feature, "gain": clean_number(gain)}
            for feature, gain in sorted(
                zip(columns, values, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    product_sets = {
        "train": set(train_pairs["product_no"]),
        "calibration": set(calibration_pairs["product_no"]),
        "test": set(test_pairs["product_no"]),
    }
    group_sets = {
        name: set(pairs.loc[pairs["group_split"] == name, "product_subcategory"])
        for name in ("train", "calibration", "test")
    }
    isolation = {
        "product_overlap": {
            "train_calibration": len(product_sets["train"] & product_sets["calibration"]),
            "train_test": len(product_sets["train"] & product_sets["test"]),
            "calibration_test": len(
                product_sets["calibration"] & product_sets["test"]
            ),
        },
        "product_subcategory_group_overlap": {
            "train_calibration": len(group_sets["train"] & group_sets["calibration"]),
            "train_test": len(group_sets["train"] & group_sets["test"]),
            "calibration_test": len(
                group_sets["calibration"] & group_sets["test"]
            ),
        },
        "target_week_ranges": {
            "train": [
                int(train["target_week"].min()),
                int(train["target_week"].max()),
            ],
            "calibration": [
                int(calibration["target_week"].min()),
                int(calibration["target_week"].max()),
            ],
            "test": [
                int(test["target_week"].min()),
                int(test["target_week"].max()),
            ],
        },
        "target_product_history_rule": (
            "The target product is absent from model training. Zero-shot hides all "
            "target-product history; 1/2/4-week scenarios expose only the preceding "
            "observed sales weeks and never future values."
        ),
    }
    if any(isolation["product_overlap"].values()) or any(
        isolation["product_subcategory_group_overlap"].values()
    ):
        raise AssertionError("Cold-start isolation failed")
    if (
        isolation["target_week_ranges"]["calibration"][1]
        >= isolation["target_week_ranges"]["test"][0]
    ):
        raise AssertionError("Cold-start temporal isolation failed")

    result = {
        "seed": SEED,
        "protocol": {
            "launch_proxy": (
                "First observed positive non-return sale week at product level; "
                "this is a retrospective simulated cold-start, not a real pre-launch blind test."
            ),
            "target": "gross units; only weeks with 7/7 positive inventory coverage are scored",
            "scenarios": {
                "0": "unseen SKU / zero-shot",
                "1": "simulated cold start with one observed week",
                "2": "simulated cold start with two observed weeks",
                "4": "simulated cold start with four observed weeks",
            },
            "split": (
                "Time blocks and product groups are both disjoint. Product Subcategory "
                "groups were shuffled with seed 42 and split 60/20/20 independently of outcomes."
            ),
            "similar_curve_leakage_control": (
                "Training rows use leave-one-product-out historical curves. Calibration/test "
                "curves use training products only."
            ),
            "model_objective": "LightGBM regression_l2 conditional mean",
            "uncertainty_model": (
                "LightGBM quantile objective on H features; CQR and residual conformal "
                "are calibrated on later, product-group-isolated calibration products."
            ),
        },
        "counts": {
            "train_products": int(train_pairs["product_no"].nunique()),
            "calibration_products": int(calibration_pairs["product_no"].nunique()),
            "test_products": int(test_pairs["product_no"].nunique()),
            "train_rows": int(len(train)),
            "calibration_rows": int(len(calibration)),
            "test_rows": int(len(test)),
            "matched_test_rows": int(len(common)),
        },
        "isolation_checks": isolation,
        "calibration": calibration_metrics,
        "test": test_metrics,
        "test_by_history": by_history,
        "test_by_horizon": by_horizon,
        "test_by_history_and_horizon": by_history_horizon,
        "test_by_launch_week": by_launch_week,
        "feature_importance_gain": feature_importance,
        "uncertainty": {
            "qhat_95_cqr": clean_number(qhat95),
            "qhat_95_residual": clean_number(residual_qhat95),
            "raw_crossing_adjustments": {
                "calibration_adjacent_pairs": calibration_raw_crossings,
                "test_adjacent_pairs": test_raw_crossings,
            },
            "overall": uncertainty_block(common),
            "by_history": uncertainty_by_history,
        },
        "limitations": [
            "No true launch date exists; first observed sale is a proxy and can be later than real availability.",
            "Only anonymous/coded product attributes are available; colour, material and text embeddings cannot be constructed.",
            "Stockout-censored target weeks are excluded rather than labelled as zero demand.",
        ],
    }
    (ROOT / "cold_start_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = [
        "split",
        "product_no",
        "store_id",
        "product_description",
        "product_category",
        "product_subcategory",
        "first_sale_week",
        "history_weeks",
        "horizon",
        "target_week",
        "target_uncensored",
        "uncalibrated_lower_95",
        "uncalibrated_upper_95",
        "residual_conformal_lower_95",
        "residual_conformal_upper_95",
        "cqr_lower_95",
        "cqr_upper_95",
        *model_names,
    ]
    common[columns].head(3000).to_csv(
        ROOT / "cold_start_prediction_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    parquet_con = duckdb.connect()
    parquet_con.register("full_predictions", common[columns])
    parquet_con.execute(
        f"copy full_predictions to '{(ROOT / 'cold_start_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    print(
        json.dumps(
            {
                "counts": result["counts"],
                "isolation_checks": isolation,
                "test": test_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
