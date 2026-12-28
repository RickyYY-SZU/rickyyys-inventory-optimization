"""M5 SKU x store x week global forecasting with LightGBM, quantiles, and CQR.

The original 30-series M5 benchmark is not modified.  This module creates a
separate stratified subset: 10 stores x 7 departments x 25 item-store series
selected by a stable ID hash, independently of sales outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
PROJECT = WORKSPACE
RAW = WORKSPACE / "benchmarks" / "m5-raw"
EXTRACTED = RAW / "extracted"
SALES_PATH = EXTRACTED / "sales_train_validation.csv"
PRICE_PATH = EXTRACTED / "sell_prices.csv"
CALENDAR_PATH = RAW / "calendar.csv"
ARTIFACT_DIR = PROJECT / "data-planning-global" / "m5_sku_store"

SEED = 42
SERIES_PER_STORE_DEPARTMENT = 25
TRAIN_WEEKS = 217
CALIBRATION_START = 218
CALIBRATION_END = 269
TEST_START = 270
TEST_END = 273
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.025, 0.10, 0.50, 0.90, 0.95, 0.975)


def clean_number(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def regression_metrics(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(prediction)
    actual = actual[mask]
    prediction = prediction[mask]
    if len(actual) == 0:
        return {"n": 0}
    error = prediction - actual
    total = float(actual.sum())
    return {
        "n": int(len(actual)),
        "actual_total": clean_number(total),
        "predicted_total": clean_number(prediction.sum()),
        "wape": clean_number(np.abs(error).sum() / total) if total else None,
        "mae": clean_number(np.abs(error).mean()),
        "rmse": clean_number(np.sqrt(np.mean(error**2))),
        "bias": clean_number(error.sum() / total) if total else None,
    }


def interval_metrics(actual, lower, upper, alpha):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    below = np.maximum(lower - actual, 0.0)
    above = np.maximum(actual - upper, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return {
        "n": int(len(actual)),
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage": clean_number(
            np.mean((actual >= lower) & (actual <= upper))
        ),
        "mean_width": clean_number(np.mean(width)),
        "median_width": clean_number(np.median(width)),
        "interval_score": clean_number(np.mean(score)),
    }


def pinball_loss(actual, prediction, quantile):
    error = np.asarray(actual, dtype=float) - np.asarray(prediction, dtype=float)
    return clean_number(
        np.mean(np.maximum(quantile * error, (quantile - 1.0) * error))
    )


def conformal_quantile(scores, alpha):
    values = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(values) + 1) * (1.0 - alpha))
    return float(values[min(max(rank, 1), len(values)) - 1])


def read_and_prepare():
    calendar = pd.read_csv(CALENDAR_PATH)
    calendar["d_num"] = calendar["d"].str.removeprefix("d_").astype(int)
    probe = pd.read_csv(SALES_PATH, nrows=1)
    raw_day_columns = [column for column in probe.columns if column.startswith("d_")]
    complete_days = (len(raw_day_columns) // 7) * 7
    day_columns = raw_day_columns[:complete_days]
    complete_weeks = complete_days // 7
    if complete_weeks != 273:
        raise ValueError(f"Expected 273 complete M5 weeks, found {complete_weeks}")

    dtypes = {
        "id": "string",
        "item_id": "string",
        "dept_id": "string",
        "cat_id": "string",
        "store_id": "string",
        "state_id": "string",
        **{column: "uint16" for column in day_columns},
    }
    sales = pd.read_csv(SALES_PATH, dtype=dtypes)

    # Outcome-independent stratified selection: smallest stable SHA-256 IDs in
    # each store x department stratum.
    sales["_selection_hash"] = sales["id"].map(
        lambda value: int.from_bytes(
            hashlib.sha256(str(value).encode("utf-8")).digest()[:8], "big"
        )
    )
    sales["_rank"] = sales.groupby(["store_id", "dept_id"])[
        "_selection_hash"
    ].rank(method="first")
    selected = sales[
        sales["_rank"] <= SERIES_PER_STORE_DEPARTMENT
    ].sort_values("id").reset_index(drop=True)
    if len(selected) != 10 * 7 * SERIES_PER_STORE_DEPARTMENT:
        raise ValueError(f"Unexpected selected series count: {len(selected)}")

    daily = selected[day_columns].to_numpy(dtype=np.uint16)
    weekly = daily.reshape(len(selected), complete_weeks, 7).sum(
        axis=2, dtype=np.int32
    )

    calendar_subset = calendar[calendar["d_num"] <= complete_days].copy()
    groups = list(calendar_subset.groupby("wm_yr_wk", sort=True))
    if len(groups) != complete_weeks or any(len(group) != 7 for _, group in groups):
        raise ValueError("M5 calendar weeks are incomplete")
    week_rows = []
    week_map = {}
    for week_index, (wm_yr_wk, group) in enumerate(groups, start=1):
        week_map[int(wm_yr_wk)] = week_index
        start_date = pd.Timestamp(group["date"].iloc[0])
        week_rows.append(
            {
                "week_index": week_index,
                "wm_yr_wk": int(wm_yr_wk),
                "week_start": start_date.date().isoformat(),
                "week_of_year": int(start_date.isocalendar().week),
                "month": int(start_date.month),
                "quarter": int(start_date.quarter),
                "year": int(start_date.year),
                "sin1": math.sin(2 * math.pi * (week_index - 1) / 52.0),
                "cos1": math.cos(2 * math.pi * (week_index - 1) / 52.0),
                "event_days": int(group["event_name_1"].notna().sum()),
                "snap_CA": int(pd.to_numeric(group["snap_CA"], errors="coerce").fillna(0).sum()),
                "snap_TX": int(pd.to_numeric(group["snap_TX"], errors="coerce").fillna(0).sum()),
                "snap_WI": int(pd.to_numeric(group["snap_WI"], errors="coerce").fillna(0).sum()),
            }
        )
    week_meta = pd.DataFrame(week_rows).set_index("week_index")

    con = duckdb.connect()
    selected_keys = selected[["store_id", "item_id"]].drop_duplicates()
    con.register("selected_keys", selected_keys)
    prices_long = con.execute(
        f"""
        select
            p.store_id,
            p.item_id,
            p.wm_yr_wk,
            avg(cast(p.sell_price as double)) as sell_price
        from read_csv_auto('{PRICE_PATH.as_posix()}', header=true, sample_size=-1) p
        join selected_keys s using(store_id, item_id)
        group by 1, 2, 3
        """
    ).fetchdf()
    prices_long["week_index"] = prices_long["wm_yr_wk"].map(week_map)
    prices_long = prices_long[
        prices_long["week_index"].notna()
        & prices_long["week_index"].between(1, CALIBRATION_END)
    ]
    prices_long["week_index"] = prices_long["week_index"].astype(int)

    selected["_series_id"] = (
        selected["store_id"].astype(str) + "|" + selected["item_id"].astype(str)
    )
    prices_long["_series_id"] = (
        prices_long["store_id"].astype(str) + "|" + prices_long["item_id"].astype(str)
    )
    price_matrix = (
        prices_long.pivot(
            index="_series_id", columns="week_index", values="sell_price"
        )
        .reindex(index=selected["_series_id"], columns=range(1, CALIBRATION_END + 1))
        .to_numpy(dtype=float)
    )
    price_history = (
        pd.DataFrame(price_matrix).ffill(axis=1).to_numpy(dtype=float)
    )

    static_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]
    static = selected[static_columns].copy()
    mappings = {}
    for column in ("store_id", "state_id", "cat_id", "dept_id", "item_id"):
        values = sorted(static[column].astype(str).unique())
        mapping = {value: index + 1 for index, value in enumerate(values)}
        mappings[column] = mapping
        static[f"{column}_code"] = static[column].astype(str).map(mapping).astype(int)
    first_positive = np.full(len(selected), np.nan)
    for row_index in range(len(selected)):
        positive = np.where(weekly[row_index] > 0)[0]
        if len(positive):
            first_positive[row_index] = positive[0] + 1
    return {
        "selected": selected,
        "static": static,
        "weekly": weekly,
        "price": price_matrix,
        "price_history": price_history,
        "week_meta": week_meta,
        "first_positive": first_positive,
        "mappings": mappings,
    }


def feature_columns():
    history = [
        "history_count",
        "lag_1",
        "lag_2",
        "lag_4",
        "lag_8",
        "lag_13",
        "lag_26",
        "lag_52",
        "known_count_4",
        "known_count_13",
        "rolling_mean_4",
        "rolling_std_4",
        "rolling_mean_13",
        "rolling_std_13",
        "nonzero_rate_4",
        "nonzero_rate_13",
        "recent_growth",
        "observed_age",
        "price_last",
        "price_mean_13",
        "price_change_13",
    ]
    time = [
        "horizon",
        "origin_week",
        "target_week",
        "week_of_year",
        "month",
        "quarter",
        "year",
        "sin1",
        "cos1",
        "event_days",
        "snap_state_days",
    ]
    common = history + time + ["store_id_code"]
    sets = {
        "B_history_time_price": (common, ["store_id_code"]),
        "C_plus_item_id": (common + ["item_id_code"], ["store_id_code", "item_id_code"]),
        "D_plus_product_attributes": (
            common + ["cat_id_code", "dept_id_code"],
            ["store_id_code", "cat_id_code", "dept_id_code"],
        ),
        "E_attributes_plus_item_id": (
            common + ["cat_id_code", "dept_id_code", "item_id_code"],
            ["store_id_code", "cat_id_code", "dept_id_code", "item_id_code"],
        ),
    }
    return sets


def history_features(data, origin_week):
    weekly = data["weekly"]
    price_history = data["price_history"]
    count = len(weekly)
    history = weekly[:, :origin_week]
    available_count = (history > 0).sum(axis=1)

    def lag(weeks):
        return weekly[:, origin_week - weeks] if origin_week >= weeks else np.full(count, np.nan)

    def recent(window):
        part = history[:, -window:]
        size = part.shape[1]
        total = part.sum(axis=1)
        mean = total / size
        variance = np.maximum(((part - mean[:, None]) ** 2).sum(axis=1) / max(size - 1, 1), 0)
        nonzero = (part > 0).mean(axis=1)
        return size, mean, np.sqrt(variance), nonzero

    count4, mean4, std4, nonzero4 = recent(4)
    count13, mean13, std13, nonzero13 = recent(13)
    price_part = price_history[:, :origin_week]
    price_last = price_part[:, -1]
    price_recent = price_part[:, -13:]
    finite_price = np.isfinite(price_recent)
    price_count = finite_price.sum(axis=1)
    price_mean = np.divide(
        np.nansum(price_recent, axis=1),
        price_count,
        out=np.full(count, np.nan),
        where=price_count > 0,
    )
    age = np.where(
        np.isfinite(data["first_positive"])
        & (data["first_positive"] <= origin_week),
        origin_week - data["first_positive"] + 1,
        np.nan,
    )
    return pd.DataFrame(
        {
            "history_count": available_count,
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
                out=np.full(count, np.nan),
                where=mean13 > 0,
            ),
            "observed_age": age,
            "price_last": price_last,
            "price_mean_13": price_mean,
            "price_change_13": np.divide(
                price_last - price_mean,
                price_mean,
                out=np.full(count, np.nan),
                where=price_mean > 0,
            ),
        }
    )


def origin_frame(data, origin_week):
    static = data["static"].copy()
    history = history_features(data, origin_week)
    frames = []
    state = static["state_id"].astype(str).to_numpy()
    for horizon in HORIZONS:
        target_week = origin_week + horizon
        if target_week > 273:
            continue
        calendar = data["week_meta"].loc[target_week]
        frame = pd.concat([static.reset_index(drop=True), history.reset_index(drop=True)], axis=1)
        frame["horizon"] = horizon
        frame["origin_week"] = origin_week
        frame["target_week"] = target_week
        for column in (
            "week_of_year",
            "month",
            "quarter",
            "year",
            "sin1",
            "cos1",
            "event_days",
        ):
            frame[column] = calendar[column]
        frame["snap_state_days"] = np.select(
            [state == "CA", state == "TX", state == "WI"],
            [calendar["snap_CA"], calendar["snap_TX"], calendar["snap_WI"]],
            default=0,
        )
        frame["target_units"] = data["weekly"][:, target_week - 1]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def export_agent_artifact(data, mean_model, quantile_models, full_features, qhats, calibration):
    """Freeze an origin-269 runtime snapshot for compatible Agent inference."""
    if ARTIFACT_DIR.exists():
        shutil.rmtree(ARTIFACT_DIR)
    (ARTIFACT_DIR / "models").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="m5_lightgbm_") as temporary:
        temporary_dir = Path(temporary)
        # LightGBM's C++ writer does not accept this workspace's Chinese path.
        temporary_mean = temporary_dir / "conditional_mean.txt"
        mean_model.booster_.save_model(str(temporary_mean))
        shutil.copyfile(
            temporary_mean,
            ARTIFACT_DIR / "models" / "conditional_mean.txt",
        )
        for quantile, model in quantile_models.items():
            column = f"q{int(quantile * 1000):03d}"
            temporary_model = temporary_dir / f"{column}.txt"
            model.booster_.save_model(str(temporary_model))
            shutil.copyfile(
                temporary_model,
                ARTIFACT_DIR / "models" / f"{column}.txt",
            )
    quantile_columns = []
    quantile_alphas = {}
    for quantile, model in quantile_models.items():
        column = f"q{int(quantile * 1000):03d}"
        quantile_columns.append(column)
        quantile_alphas[column] = quantile

    origin_week = CALIBRATION_END
    demand_history = data["weekly"][:, :origin_week].astype(np.int32)
    price_history = pd.DataFrame(data["price"][:, :origin_week]).ffill(axis=1)
    price_history = price_history.to_numpy(dtype=np.float32)
    np.savez_compressed(
        ARTIFACT_DIR / "runtime_history.npz",
        demand=demand_history,
        price=price_history,
    )
    static = data["static"]
    records = static[
        [
            "id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "store_id_code",
            "state_id_code",
            "cat_id_code",
            "dept_id_code",
            "item_id_code",
        ]
    ].to_dict(orient="records")
    calendar_records = []
    for week in range(origin_week + 1, origin_week + HORIZONS[-1] + 1):
        record = data["week_meta"].loc[week].to_dict()
        record["week_index"] = week
        calendar_records.append(record)
    artifact = {
        "schema_version": "m5-global-sku-artifact/1.0",
        "dataset": "M5 Forecasting Accuracy",
        "model": "global LightGBM Tweedie mean + native quantile regression + CQR",
        "training_target_weeks": [1, TRAIN_WEEKS],
        "calibration_target_weeks": [CALIBRATION_START, CALIBRATION_END],
        "runtime_origin_week": origin_week,
        "runtime_target_weeks": [origin_week + 1, origin_week + 4],
        "forecast_horizons": list(HORIZONS),
        "feature_columns": full_features,
        "quantile_columns": quantile_columns,
        "quantile_alphas": quantile_alphas,
        "cqr_95_qhat": clean_number(qhats[0.05]),
        "cqr_90_qhat": clean_number(qhats[0.10]),
        "residual_95_qhat": clean_number(qhats["residual_95"]),
        "calibration_rows": int(len(calibration)),
        "series_count": len(records),
        "series": records,
        "future_calendar": calendar_records,
        "files": {
            "conditional_mean": "models/conditional_mean.txt",
            "quantiles": {column: f"models/{column}.txt" for column in quantile_columns},
            "runtime_history": "runtime_history.npz",
        },
        "assumptions": {
            "future_price": "Historical price as-of origin only; future target price is not used.",
            "costs_and_inventory": (
                "M5 has no inventory quantity or procurement costs. Agent replenishment "
                "uses explicit simulated assumptions returned with every response."
            ),
        },
        "caveat": (
            "CQR calibration uses rolling validation residuals; finite-sample coverage "
            "is not guaranteed under temporal dependence or distribution shift."
        ),
    }
    (ARTIFACT_DIR / "artifact.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    checksums = {}
    for path in sorted(ARTIFACT_DIR.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[path.relative_to(ARTIFACT_DIR).as_posix()] = sha256(path)
    (ARTIFACT_DIR / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    data = read_and_prepare()
    feature_sets = feature_columns()

    training_origins = list(range(53, TRAIN_WEEKS - 3, 4))
    last_origin = TRAIN_WEEKS - HORIZONS[-1]
    if last_origin not in training_origins:
        training_origins.append(last_origin)
    training_origins = sorted(training_origins)
    train = pd.concat(
        [origin_frame(data, origin) for origin in training_origins],
        ignore_index=True,
    )

    model_params = {
        "objective": "tweedie",
        "variance_power": 1.5,
        "n_estimators": 240,
        "learning_rate": 0.04,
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
    models = {}
    prediction_frame = None
    feature_importance = {}
    test = origin_frame(data, TEST_START - 1)
    prediction_frame = test[
        [
            "id",
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "origin_week",
            "target_week",
            "horizon",
            "target_units",
        ]
    ].copy()
    for name, (columns, categorical) in feature_sets.items():
        model = lgb.LGBMRegressor(**model_params)
        model.fit(train[columns], train["target_units"], categorical_feature=categorical)
        models[name] = model
        prediction_frame[name] = np.maximum(
            0.0, model.predict(test[columns])
        )
        gains = model.booster_.feature_importance(importance_type="gain")
        feature_importance[name] = [
            {"feature": feature, "gain": clean_number(float(gain))}
            for feature, gain in sorted(
                zip(columns, gains, strict=True),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    # Baselines use only observations up to the test origin (week 269).
    last_values = data["weekly"][:, TEST_START - 2]
    mean4 = data["weekly"][:, TEST_START - 6 : TEST_START - 2].mean(axis=1)
    prediction_frame["A_naive"] = np.tile(last_values, len(HORIZONS))
    prediction_frame["A_mean4"] = np.tile(mean4, len(HORIZONS))
    target_weeks = sorted(prediction_frame["target_week"].unique())
    seasonal = np.concatenate(
        [
            data["weekly"][:, int(target_week) - 53]
            for target_week in target_weeks
        ]
    )
    prediction_frame["A_seasonal_naive_52"] = seasonal

    point_names = [
        "A_naive",
        "A_mean4",
        "A_seasonal_naive_52",
        *feature_sets,
    ]
    overall = {
        name: regression_metrics(
            prediction_frame["target_units"], prediction_frame[name]
        )
        for name in point_names
    }
    by_horizon = {
        name: {
            str(horizon): regression_metrics(group["target_units"], group[name])
            for horizon, group in prediction_frame.groupby("horizon")
        }
        for name in point_names
    }
    by_department = {
        name: {
            str(department): regression_metrics(group["target_units"], group[name])
            for department, group in prediction_frame.groupby("dept_id")
        }
        for name in point_names
    }
    by_store = {
        name: {
            str(store): regression_metrics(group["target_units"], group[name])
            for store, group in prediction_frame.groupby("store_id")
        }
        for name in point_names
    }

    full_name = "E_attributes_plus_item_id"
    full_features, full_categorical = feature_sets[full_name]
    full_model = models[full_name]
    quantile_params = {
        **model_params,
        "objective": "quantile",
        "variance_power": 1.5,
    }
    quantile_models = {}
    for quantile in QUANTILES:
        model = lgb.LGBMRegressor(**{**quantile_params, "alpha": quantile})
        model.fit(
            train[full_features],
            train["target_units"],
            categorical_feature=full_categorical,
        )
        quantile_models[quantile] = model

    calibration_origins = list(range(TRAIN_WEEKS, CALIBRATION_END - 3, 4))
    last_cal_origin = CALIBRATION_END - HORIZONS[-1]
    if last_cal_origin not in calibration_origins:
        calibration_origins.append(last_cal_origin)
    calibration_origins = sorted(calibration_origins)
    calibration = pd.concat(
        [origin_frame(data, origin) for origin in calibration_origins],
        ignore_index=True,
    )
    calibration["conditional_mean"] = np.maximum(
        0.0, full_model.predict(calibration[full_features])
    )
    raw_quantiles = {}
    for quantile, model in quantile_models.items():
        train_column = f"raw_q{int(quantile * 1000):03d}"
        calibration[train_column] = np.maximum(
            0.0, model.predict(calibration[full_features])
        )
        prediction_frame[train_column] = np.maximum(
            0.0, model.predict(test[full_features])
        )
        raw_quantiles[quantile] = train_column
    quantile_columns = [raw_quantiles[q] for q in QUANTILES]
    calibration[quantile_columns] = np.sort(
        calibration[quantile_columns].to_numpy(), axis=1
    )
    prediction_frame[quantile_columns] = np.sort(
        prediction_frame[quantile_columns].to_numpy(), axis=1
    )

    y_cal = calibration["target_units"].to_numpy(dtype=float)
    lower90 = calibration["raw_q100"].to_numpy(dtype=float)
    upper90 = calibration["raw_q900"].to_numpy(dtype=float)
    lower95 = calibration["raw_q025"].to_numpy(dtype=float)
    upper95 = calibration["raw_q975"].to_numpy(dtype=float)
    qhats = {
        0.05: conformal_quantile(np.maximum(lower95 - y_cal, y_cal - upper95), 0.05),
        0.10: conformal_quantile(np.maximum(lower90 - y_cal, y_cal - upper90), 0.10),
        "residual_95": conformal_quantile(
            np.abs(calibration["conditional_mean"].to_numpy(dtype=float) - y_cal),
            0.05,
        ),
    }
    prediction_frame["uncalibrated_lower_95"] = prediction_frame["raw_q025"]
    prediction_frame["uncalibrated_upper_95"] = prediction_frame["raw_q975"]
    prediction_frame["residual_lower_95"] = np.maximum(
        0.0, prediction_frame[full_name] - qhats["residual_95"]
    )
    prediction_frame["residual_upper_95"] = (
        prediction_frame[full_name] + qhats["residual_95"]
    )
    prediction_frame["cqr_lower_95"] = np.maximum(
        0.0, prediction_frame["raw_q025"] - qhats[0.05]
    )
    prediction_frame["cqr_upper_95"] = np.maximum(
        prediction_frame["cqr_lower_95"],
        prediction_frame["raw_q975"] + qhats[0.05],
    )

    intervals = {
        "uncalibrated_quantiles": interval_metrics(
            prediction_frame["target_units"],
            prediction_frame["uncalibrated_lower_95"],
            prediction_frame["uncalibrated_upper_95"],
            0.05,
        ),
        "residual_conformal": interval_metrics(
            prediction_frame["target_units"],
            prediction_frame["residual_lower_95"],
            prediction_frame["residual_upper_95"],
            0.05,
        ),
        "cqr": interval_metrics(
            prediction_frame["target_units"],
            prediction_frame["cqr_lower_95"],
            prediction_frame["cqr_upper_95"],
            0.05,
        ),
    }
    pinball = {
        str(quantile): pinball_loss(
            prediction_frame["target_units"],
            prediction_frame[raw_quantiles[quantile]],
            quantile,
        )
        for quantile in QUANTILES
    }
    by_horizon_interval = {
        str(horizon): interval_metrics(
            group["target_units"],
            group["cqr_lower_95"],
            group["cqr_upper_95"],
            0.05,
        )
        for horizon, group in prediction_frame.groupby("horizon")
    }

    export_agent_artifact(
        data,
        full_model,
        quantile_models,
        full_features,
        qhats,
        calibration,
    )
    result = {
        "seed": SEED,
        "protocol": {
            "selection": (
                "For each of 70 store x department strata, select 25 series with "
                "the smallest SHA-256(id); no sales outcomes are used."
            ),
            "raw_series": 30490,
            "selected_series": len(data["selected"]),
            "stores": int(data["static"]["store_id"].nunique()),
            "departments": int(data["static"]["dept_id"].nunique()),
            "train_target_weeks": [1, TRAIN_WEEKS],
            "calibration_target_weeks": [CALIBRATION_START, CALIBRATION_END],
            "test_target_weeks": [TEST_START, TEST_END],
            "training_origins": training_origins,
            "calibration_origins": calibration_origins,
            "test_origin_week": TEST_START - 1,
            "target": "weekly item-store units summed from seven daily M5 sales",
            "model": (
                "Global LightGBM Tweedie conditional mean for B-E; native LightGBM "
                "quantile regression for probabilities; CQR uses validation targets only."
            ),
            "future_price_leakage": (
                "Only price as-of the forecast origin and prior 13-week mean are features."
            ),
        },
        "counts": {
            "train_rows": int(len(train)),
            "calibration_rows": int(len(calibration)),
            "test_rows": int(len(test)),
        },
        "overall": overall,
        "by_horizon": by_horizon,
        "by_department": by_department,
        "by_store": by_store,
        "feature_importance_gain": feature_importance,
        "probabilistic": {
            "conditional_mean_model": full_name,
            "quantiles": list(QUANTILES),
            "quantile_crossing_policy": "row-wise sort",
            "cqr_qhat_95": clean_number(qhats[0.05]),
            "residual_qhat_95": clean_number(qhats["residual_95"]),
            "intervals_95": intervals,
            "by_horizon_cqr_95": by_horizon_interval,
            "pinball_loss": pinball,
        },
        "agent_artifact": {
            "path": ARTIFACT_DIR.as_posix(),
            "schema_version": "m5-global-sku-artifact/1.0",
            "origin_week": CALIBRATION_END,
            "series_count": len(data["selected"]),
            "checksums_manifest": (ARTIFACT_DIR / "checksums.json").as_posix(),
        },
        "limitations": [
            "M5 contains no real inventory quantity, MOQ, procurement cost, lead time, or capacity; Agent replenishment must label those as simulated.",
            "The selected sample is stratified by IDs and is not all 30,490 series.",
            "Forecast intervals are empirically calibrated on rolling 2015 targets and do not guarantee coverage after distribution shift.",
        ],
    }
    (ROOT / "global_forecast_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    prediction_frame.head(5000).to_csv(
        ROOT / "global_prediction_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    con = duckdb.connect()
    con.register("prediction_frame", prediction_frame)
    con.execute(
        f"copy prediction_frame to '{(ROOT / 'global_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    (ROOT / "SOURCE.json").write_text(
        json.dumps(
            {
                "dataset": "M5 Forecasting Accuracy",
                "source_files": {
                    "calendar": {
                        "path": CALENDAR_PATH.as_posix(),
                        "sha256": sha256(CALENDAR_PATH),
                    },
                    "sales": {
                        "path": SALES_PATH.as_posix(),
                        "sha256": sha256(SALES_PATH),
                    },
                    "prices": {
                        "path": PRICE_PATH.as_posix(),
                        "sha256": sha256(PRICE_PATH),
                    },
                },
                "original_m5_benchmark_modified": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selection": result["protocol"],
                "counts": result["counts"],
                "overall": overall,
                "intervals_95": intervals,
                "agent_artifact": result["agent_artifact"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
