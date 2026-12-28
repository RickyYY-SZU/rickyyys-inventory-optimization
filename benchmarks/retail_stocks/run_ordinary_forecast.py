"""A-E ordinary demand forecasting on Retail Transactions and Stocks Data."""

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
PREPARED = ROOT / "prepared"
PANEL_PATH = (PREPARED / "weekly_panel.parquet").as_posix()
SEED = 42
MIN_HISTORY = 13
HORIZONS = (1, 2, 3, 4)
TEST_ORIGINS = (22, 34, 42)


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
    if len(actual) == 0:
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


def load_panel() -> pd.DataFrame:
    con = duckdb.connect()
    return con.execute(f"select * from read_parquet('{PANEL_PATH}')").fetchdf()


def pivot_table(panel: pd.DataFrame, column: str):
    return (
        panel.pivot(index=["product_no", "store_id"], columns="week_index", values=column)
        .sort_index()
        .fillna(np.nan)
    )


def fit_ses(values: np.ndarray) -> float:
    observed = values[np.isfinite(values)]
    if len(observed) < 8:
        return float("nan")
    best_sse = float("inf")
    best_level = float(observed[-1])
    for alpha in np.linspace(0.05, 0.95, 19):
        level = float(observed[0])
        sse = 0.0
        for value in observed[1:]:
            sse += (value - level) ** 2
            level = alpha * value + (1 - alpha) * level
        if sse < best_sse:
            best_sse = sse
            best_level = level
    return max(0.0, best_level)


def main() -> None:
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
        message="Degrees of freedom <= 0 for slice",
    )
    panel = load_panel()
    pairs = (
        panel[["product_no", "store_id"]]
        .drop_duplicates()
        .sort_values(["product_no", "store_id"])
        .reset_index(drop=True)
    )
    pair_count = len(pairs)

    gross_known = pivot_table(panel, "target_gross_units_known")
    gross_uncensored = pivot_table(panel, "target_gross_units_uncensored")
    gross_raw = pivot_table(panel, "gross_units")
    gross_sales_amount = pivot_table(panel, "gross_sales_amount")
    non_full_units = pivot_table(panel, "non_full_price_units")
    promo_units = pivot_table(panel, "promo_units")
    inventory_price = pivot_table(panel, "avg_unit_selling_price")

    known_array = gross_known.to_numpy(dtype=float)
    uncensored_array = gross_uncensored.to_numpy(dtype=float)
    gross_raw_array = gross_raw.to_numpy(dtype=float)
    sales_amount_array = gross_sales_amount.to_numpy(dtype=float)
    non_full_array = non_full_units.to_numpy(dtype=float)
    promo_array = promo_units.to_numpy(dtype=float)
    inventory_price_array = inventory_price.to_numpy(dtype=float)

    realized_price = np.full_like(known_array, np.nan)
    valid_units = np.isfinite(gross_raw_array) & (gross_raw_array > 0)
    realized_price[valid_units] = (
        sales_amount_array[valid_units] / gross_raw_array[valid_units]
    )
    price_array = np.where(np.isfinite(realized_price), realized_price, inventory_price_array)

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
    )

    attr_columns = [
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
    ]
    attr_maps = {}
    for column in attr_columns:
        values = sorted(static[column].dropna().astype(str).unique())
        mapping = {value: idx + 1 for idx, value in enumerate(values)}
        static[f"{column}_code"] = static[column].map(mapping).fillna(0).astype(int)
        attr_maps[column] = mapping

    product_values = sorted(static["product_no"].unique())
    product_map = {value: idx + 1 for idx, value in enumerate(product_values)}
    static["product_id_code"] = static["product_no"].map(product_map).astype(int)
    store_values = sorted(static["store_id"].unique())
    store_map = {value: idx + 1 for idx, value in enumerate(store_values)}
    static["store_id_code"] = static["store_id"].map(store_map).astype(int)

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
    week_meta["sin2"] = np.sin(4 * np.pi * (week_meta["week_index"] - 1) / 52.0)
    week_meta["cos2"] = np.cos(4 * np.pi * (week_meta["week_index"] - 1) / 52.0)
    week_index = week_meta.set_index("week_index")

    first_positive = np.full(pair_count, np.nan)
    for row_index in range(pair_count):
        positive = np.where(
            np.isfinite(gross_raw_array[row_index])
            & (gross_raw_array[row_index] > 0)
        )[0]
        if len(positive):
            first_positive[row_index] = positive[0] + 1

    def history_frames(origin_week):
        history = known_array[:, :origin_week]
        available = np.isfinite(history)
        row_count = np.sum(available, axis=1)

        def lag(weeks):
            if origin_week < weeks:
                return np.full(pair_count, np.nan)
            return known_array[:, origin_week - weeks]

        def recent(window):
            part = history[:, -window:]
            count = np.sum(np.isfinite(part), axis=1)
            mean = np.nanmean(part, axis=1)
            std = np.nanstd(part, axis=1, ddof=1)
            positive = np.sum(np.isfinite(part) & (part > 0), axis=1)
            return count, mean, std, positive

        count4, mean4, std4, positive4 = recent(4)
        count13, mean13, std13, positive13 = recent(13)
        price_history = price_array[:, :origin_week]
        price_mean13 = np.nanmean(price_history[:, -13:], axis=1)
        last_price = price_array[:, origin_week - 1]
        units4 = np.nansum(gross_raw_array[:, max(0, origin_week - 4) : origin_week], axis=1)
        non_full4 = np.nansum(
            non_full_array[:, max(0, origin_week - 4) : origin_week], axis=1
        )
        promo4 = np.nansum(
            promo_array[:, max(0, origin_week - 4) : origin_week], axis=1
        )
        sales_age = np.where(
            np.isfinite(first_positive) & (first_positive <= origin_week),
            origin_week - first_positive + 1,
            np.nan,
        )
        return pd.DataFrame(
            {
                "history_known_count": row_count,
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
                "nonzero_rate_4": np.divide(
                    positive4, count4, out=np.full(pair_count, np.nan), where=count4 > 0
                ),
                "nonzero_rate_13": np.divide(
                    positive13,
                    count13,
                    out=np.full(pair_count, np.nan),
                    where=count13 > 0,
                ),
                "recent_growth": np.divide(
                    mean4 - mean13,
                    mean13,
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(mean13) & (mean13 > 0),
                ),
                "observed_sales_age": sales_age,
                "last_price": last_price,
                "price_mean_13": price_mean13,
                "price_change_13": np.divide(
                    last_price - price_mean13,
                    price_mean13,
                    out=np.full(pair_count, np.nan),
                    where=np.isfinite(price_mean13) & (price_mean13 > 0),
                ),
                "promo_ratio_4": np.divide(
                    promo4, units4, out=np.zeros(pair_count), where=units4 > 0
                ),
                "non_full_price_ratio_4": np.divide(
                    non_full4, units4, out=np.zeros(pair_count), where=units4 > 0
                ),
            }
        )

    base_static = static[
        [
            "product_no",
            "store_id",
            "product_id_code",
            "store_id_code",
            *[f"{column}_code" for column in attr_columns],
        ]
    ].copy()
    attr_feature_columns = [
        "product_division_code",
        "product_category_code",
        "product_subcategory_code",
        "product_segment_code",
        "supplier_code",
    ]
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
    feature_sets = {
        "B_history_time": history_columns + time_columns,
        "C_history_time_id": history_columns + time_columns + ["product_id_code"],
        "D_history_time_attrs": history_columns + time_columns + attr_feature_columns,
        "E_attrs_id": history_columns
        + time_columns
        + attr_feature_columns
        + ["product_id_code"],
    }
    categorical_sets = {
        "B_history_time": [],
        "C_history_time_id": ["product_id_code"],
        "D_history_time_attrs": attr_feature_columns,
        "E_attrs_id": attr_feature_columns + ["product_id_code"],
    }

    def origin_frame(origin_week, cutoff_week):
        history = history_frames(origin_week)
        frames = []
        for horizon in HORIZONS:
            target_week = origin_week + horizon
            if target_week > cutoff_week or target_week > 46:
                continue
            target_pos = target_week - 1
            time_row = week_index.loc[target_week]
            frame = pd.concat([base_static.reset_index(drop=True), history], axis=1)
            frame["horizon"] = horizon
            frame["origin_week"] = origin_week
            frame["target_week"] = target_week
            frame["target_gross_units"] = known_array[:, target_pos]
            frame["target_uncensored"] = uncensored_array[:, target_pos]
            for key in (
                "week_of_year",
                "month",
                "quarter",
                "year",
                "sin1",
                "cos1",
                "sin2",
                "cos2",
            ):
                frame[key] = time_row[key]
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def training_origins(cutoff_week):
        origins = list(range(MIN_HISTORY, cutoff_week - 3, 4))
        last = cutoff_week - 4
        if last >= MIN_HISTORY and last not in origins:
            origins.append(last)
        return sorted(origins)

    model_params = {
        "objective": "regression_l1",
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": SEED,
        "n_jobs": 8,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }

    prediction_frames = []
    feature_importance = {name: {} for name in feature_sets}
    for cutoff_week in TEST_ORIGINS:
        train_frames = [
            origin_frame(origin, cutoff_week)
            for origin in training_origins(cutoff_week)
        ]
        train = pd.concat(train_frames, ignore_index=True)
        train = train[train["target_gross_units"].notna()].reset_index(drop=True)
        test = origin_frame(cutoff_week, cutoff_week + 4).reset_index(drop=True)

        window_predictions = pd.DataFrame(
            {
                "product_no": test["product_no"],
                "store_id": test["store_id"],
                "origin_week": test["origin_week"],
                "target_week": test["target_week"],
                "horizon": test["horizon"],
                "actual": test["target_gross_units"],
                "uncensored": test["target_uncensored"],
                "test_window_end": cutoff_week + 4,
            }
        )
        meta_test = static.reset_index(drop=True)
        for column in (
            "coverage_ge_60",
            "coverage_ge_80",
            "coverage_ge_90",
            "coverage_eq_100",
            "training_inventory_coverage",
            "product_division",
        ):
            window_predictions[column] = np.tile(meta_test[column].to_numpy(), 4)

        for model_name, feature_columns in feature_sets.items():
            model = lgb.LGBMRegressor(**model_params)
            model.fit(
                train[feature_columns],
                train["target_gross_units"],
                categorical_feature=categorical_sets[model_name],
            )
            window_predictions[model_name] = np.maximum(
                0.0, model.predict(test[feature_columns])
            )
            importance = model.booster_.feature_importance(importance_type="gain")
            for feature, value in zip(feature_columns, importance, strict=True):
                feature_importance[model_name][feature] = (
                    feature_importance[model_name].get(feature, 0.0) + float(value)
                )

        history_at_origin = known_array[:, :cutoff_week]
        naive = np.full(pair_count, np.nan)
        mean4 = np.full(pair_count, np.nan)
        ses = np.full(pair_count, np.nan)
        for index in range(pair_count):
            observed = history_at_origin[index][np.isfinite(history_at_origin[index])]
            if len(observed):
                naive[index] = max(0.0, observed[-1])
                mean4[index] = max(0.0, float(observed[-4:].mean()))
                ses[index] = fit_ses(history_at_origin[index])
        for name, values in (("A_naive", naive), ("A_mean4", mean4), ("A_ses", ses)):
            window_predictions[name] = np.tile(values, 4)
        prediction_frames.append(window_predictions)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = predictions[predictions["actual"].notna()].reset_index(drop=True)
    model_names = [
        "A_naive",
        "A_mean4",
        "A_ses",
        "B_history_time",
        "C_history_time_id",
        "D_history_time_attrs",
        "E_attrs_id",
    ]
    common_mask = predictions[model_names].notna().all(axis=1)
    common = predictions.loc[common_mask].copy()

    overall = {
        name: metrics(predictions["actual"], predictions[name])
        for name in model_names
    }
    matched = {
        name: metrics(common["actual"], common[name])
        for name in model_names
    }
    by_horizon = {}
    by_coverage = {}
    by_division = {}
    by_window = {}
    for name in model_names:
        by_horizon[name] = {
            str(horizon): metrics(group["actual"], group[name])
            for horizon, group in common.groupby("horizon")
        }
        by_coverage[name] = {}
        for label, column in (
            ("ge_60", "coverage_ge_60"),
            ("ge_80", "coverage_ge_80"),
            ("ge_90", "coverage_ge_90"),
            ("eq_100", "coverage_eq_100"),
        ):
            group = common[common[column] == 1]
            by_coverage[name][label] = metrics(group["actual"], group[name])
        by_division[name] = {
            str(division): metrics(group["actual"], group[name])
            for division, group in common.groupby("product_division")
        }
        by_window[name] = {
            str(window): metrics(group["actual"], group[name])
            for window, group in common.groupby("test_window_end")
        }

    result = {
        "seed": SEED,
        "windows": [
            {
                "train_target_cutoff_week": cutoff,
                "test_weeks": [cutoff + 1, cutoff + 4],
                "training_origins": training_origins(cutoff),
            }
            for cutoff in TEST_ORIGINS
        ],
        "cohort": {
            "pairs": pair_count,
            "condition": "inventory coverage >= 60% in first 18 weeks and positive gross sales in first 18 weeks",
        },
        "target_definition": {
            "target": "gross_units from non-return transactions",
            "zero_rule": "zero only when inventory is covered and positive for all 7 target-week days",
            "unknown_rule": "missing/stockout coverage remains unknown and is not scored",
        },
        "sample_counts": {
            "known_test_rows": int(len(predictions)),
            "matched_rows_with_all_models": int(len(common)),
            "unknown_target_rows_in_cohort_panel": int(
                panel["target_gross_units_known"].isna().sum()
            ),
        },
        "overall": overall,
        "matched_common_subset": matched,
        "by_horizon": by_horizon,
        "by_coverage": by_coverage,
        "by_division": by_division,
        "by_window": by_window,
        "feature_importance_gain": {
            name: [
                {"feature": feature, "gain": clean_number(value)}
                for feature, value in sorted(
                    importance.items(), key=lambda item: item[1], reverse=True
                )[:25]
            ]
            for name, importance in feature_importance.items()
        },
        "unavailable_baseline": {
            "seasonal_naive_lag_52": (
                "Not executed: the cleaned time window contains only 46 complete weeks."
            )
        },
    }
    (ROOT / "ordinary_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    full_predictions = common[
        [
            "product_no",
            "store_id",
            "target_week",
            "horizon",
            "actual",
            *model_names,
        ]
    ].head(2000).to_csv(
        ROOT / "ordinary_prediction_samples.csv", index=False, encoding="utf-8-sig"
    )
    full_predictions = common[
        [
            "product_no",
            "store_id",
            "target_week",
            "horizon",
            "actual",
            *model_names,
        ]
    ]
    parquet_con = duckdb.connect()
    parquet_con.register("full_predictions", full_predictions)
    parquet_con.execute(
        f"copy full_predictions to '{(ROOT / 'ordinary_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    print(json.dumps({"sample_counts": result["sample_counts"], "matched": matched}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
