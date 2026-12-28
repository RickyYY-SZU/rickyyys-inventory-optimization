"""V2.1 quantile/CQR experiment using the internally selected point objective."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
RETAIL = WORKSPACE_ROOT / "benchmarks" / "retail_stocks"
PANEL = (RETAIL / "prepared" / "weekly_panel.parquet").as_posix()
OUT = Path(__file__).resolve().parent
SEED = 42
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.025, 0.10, 0.50, 0.90, 0.95, 0.975)


def clean(value):
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(float(value)) else round(float(value), 6)
    return value


def regression(actual, predicted):
    actual = np.asarray(actual, float)
    predicted = np.asarray(predicted, float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[mask], predicted[mask]
    if not len(actual):
        return {"n": 0}
    error = predicted - actual
    total = actual.sum()
    return {
        "n": int(len(actual)),
        "actual_total": clean(total),
        "predicted_total": clean(predicted.sum()),
        "wape": clean(np.abs(error).sum() / total) if total else None,
        "mae": clean(np.abs(error).mean()),
        "rmse": clean(np.sqrt(np.mean(error**2))),
        "bias": clean(error.sum() / total) if total else None,
    }


def interval(actual, lower, upper, alpha):
    actual = np.asarray(actual, float)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    width = upper - lower
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    score = width + 2 / alpha * (below + above)
    return {
        "n": int(len(actual)),
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": clean(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width": clean(np.mean(width)),
        "interval_score": clean(np.mean(score)),
        "mean_above_upper": clean(np.mean(above)),
        "mean_below_lower": clean(np.mean(below)),
    }


def pinball(actual, predicted, alpha):
    error = np.asarray(actual, float) - np.asarray(predicted, float)
    return clean(np.mean(np.maximum(alpha * error, (alpha - 1) * error)))


def conformal(values, alpha):
    values = np.sort(np.asarray(values, float))
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(values[min(max(rank, 1), len(values)) - 1])


def pivot(panel, column):
    return (
        panel.pivot(
            index=["product_no", "store_id"],
            columns="week_index",
            values=column,
        )
        .sort_index()
    )


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    selected = json.loads(
        (OUT / "selected_model.json").read_text(encoding="utf-8")
    )["selected_model"]
    objective_map = {
        "LGBM_Tweedie": ("tweedie", {"variance_power": 1.5}),
        "LGBM_L2": ("regression_l2", {}),
        "LGBM_Poisson": ("poisson", {}),
        "LGBM_L1": ("regression_l1", {}),
        "Hurdle": ("regression_l2", {}),
    }
    mean_objective, mean_extra = objective_map[selected]

    con = duckdb.connect()
    panel = con.execute(f"select * from read_parquet('{PANEL}')").fetchdf()
    pairs = (
        panel[["product_no", "store_id"]]
        .drop_duplicates()
        .sort_values(["product_no", "store_id"])
        .reset_index(drop=True)
    )
    n_pairs = len(pairs)
    known = pivot(panel, "target_gross_units_known").to_numpy(float)
    gross = pivot(panel, "gross_units").to_numpy(float)
    amount = pivot(panel, "gross_sales_amount").to_numpy(float)
    promo = pivot(panel, "promo_units").to_numpy(float)
    non_full = pivot(panel, "non_full_price_units").to_numpy(float)
    inventory_price = pivot(panel, "avg_unit_selling_price").to_numpy(float)
    realized = np.full_like(known, np.nan)
    valid = np.isfinite(gross) & (gross > 0)
    realized[valid] = amount[valid] / gross[valid]
    price = np.where(np.isfinite(realized), realized, inventory_price)
    first_positive = np.full(n_pairs, np.nan)
    for index in range(n_pairs):
        pos = np.where(np.isfinite(gross[index]) & (gross[index] > 0))[0]
        if len(pos):
            first_positive[index] = pos[0] + 1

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
    week_meta["sin1"] = np.sin(
        2 * np.pi * (week_meta["week_index"] - 1) / 52
    )
    week_meta["cos1"] = np.cos(
        2 * np.pi * (week_meta["week_index"] - 1) / 52
    )
    week_index = week_meta.set_index("week_index")

    def history_frame(origin):
        history = known[:, :origin]
        finite = np.isfinite(history)
        count = finite.sum(axis=1)
        total = np.nansum(history, axis=1)

        def lag(weeks):
            return (
                known[:, origin - weeks]
                if origin >= weeks
                else np.full(n_pairs, np.nan)
            )

        def recent(window):
            part = history[:, -window:]
            ok = np.isfinite(part)
            n = ok.sum(axis=1)
            mean = np.divide(
                np.nansum(part, axis=1),
                n,
                out=np.full(n_pairs, np.nan),
                where=n > 0,
            )
            square = np.divide(
                np.nansum(np.where(ok, part * part, 0.0), axis=1),
                n,
                out=np.full(n_pairs, np.nan),
                where=n > 0,
            )
            std = np.where(
                n >= 2, np.sqrt(np.maximum(square - mean * mean, 0)), np.nan
            )
            nonzero = np.divide(
                (ok & (part > 0)).sum(axis=1),
                n,
                out=np.full(n_pairs, np.nan),
                where=n > 0,
            )
            return n, mean, std, nonzero

        c4, m4, s4, nz4 = recent(4)
        c13, m13, s13, nz13 = recent(13)
        recent_price = price[:, max(0, origin - 13) : origin]
        price_count = np.isfinite(recent_price).sum(axis=1)
        price_mean = np.divide(
            np.nansum(recent_price, axis=1),
            price_count,
            out=np.full(n_pairs, np.nan),
            where=price_count > 0,
        )
        last_price = price[:, origin - 1]
        units4 = np.nansum(gross[:, max(0, origin - 4) : origin], axis=1)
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
                    out=np.full(n_pairs, np.nan),
                    where=np.isfinite(m13) & (m13 > 0),
                ),
                "observed_sales_age": np.where(
                    np.isfinite(first_positive) & (first_positive <= origin),
                    origin - first_positive + 1,
                    np.nan,
                ),
                "last_price": last_price,
                "price_mean_13": price_mean,
                "price_change_13": np.divide(
                    last_price - price_mean,
                    price_mean,
                    out=np.full(n_pairs, np.nan),
                    where=np.isfinite(price_mean) & (price_mean > 0),
                ),
                "promo_ratio_4": np.divide(
                    np.nansum(promo[:, max(0, origin - 4) : origin], axis=1),
                    units4,
                    out=np.zeros(n_pairs),
                    where=units4 > 0,
                ),
                "non_full_price_ratio_4": np.divide(
                    np.nansum(non_full[:, max(0, origin - 4) : origin], axis=1),
                    units4,
                    out=np.zeros(n_pairs),
                    where=units4 > 0,
                ),
            }
        )

    history_columns = list(history_frame(13).columns)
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
        history = history_frame(origin)
        frames = []
        for horizon in HORIZONS:
            target_week = origin + horizon
            if target_week > 46 or (maximum and target_week > maximum):
                continue
            row = week_index.loc[target_week]
            frame = history.copy()
            frame["pair_index"] = np.arange(n_pairs)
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

    train_origins = list(range(13, 35, 4))
    train = pd.concat(
        [origin_frame(origin, maximum=38) for origin in train_origins],
        ignore_index=True,
    )
    train = train[train["target"].notna()].reset_index(drop=True)
    calibration = origin_frame(38, maximum=42)
    calibration = calibration[calibration["target"].notna()].reset_index(drop=True)
    test = origin_frame(42, maximum=46)
    test = test[test["target"].notna()].reset_index(drop=True)
    parameters = {
        "n_estimators": 220,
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
    mean_model = lgb.LGBMRegressor(
        **parameters, objective=mean_objective, **mean_extra
    )
    mean_model.fit(train[features], train["target"])
    calibration["conditional_mean"] = np.maximum(
        0, mean_model.predict(calibration[features])
    )
    test["conditional_mean"] = np.maximum(
        0, mean_model.predict(test[features])
    )
    quantile_models = {}
    for alpha in QUANTILES:
        model = lgb.LGBMRegressor(
            **parameters, objective="quantile", alpha=alpha
        )
        model.fit(train[features], train["target"])
        quantile_models[alpha] = model
        column = f"raw_q{int(alpha * 1000):03d}"
        calibration[column] = np.maximum(
            0, model.predict(calibration[features])
        )
        test[column] = np.maximum(0, model.predict(test[features]))
    qcols = [f"raw_q{int(a * 1000):03d}" for a in QUANTILES]
    crossings = int(
        np.sum(np.diff(test[qcols].to_numpy(), axis=1) < 0)
    )
    calibration[qcols] = np.sort(calibration[qcols].to_numpy(), axis=1)
    test[qcols] = np.sort(test[qcols].to_numpy(), axis=1)
    y_cal = calibration["target"].to_numpy(float)
    score = np.maximum(
        calibration["raw_q025"].to_numpy(float) - y_cal,
        y_cal - calibration["raw_q975"].to_numpy(float),
    )
    residual_score = np.abs(
        calibration["conditional_mean"].to_numpy(float) - y_cal
    )
    qhat = conformal(score, 0.05)
    residual_qhat = conformal(residual_score, 0.05)
    test["uncalibrated_lower"] = test["raw_q025"]
    test["uncalibrated_upper"] = test["raw_q975"]
    test["residual_lower"] = np.maximum(
        0, test["conditional_mean"] - residual_qhat
    )
    test["residual_upper"] = test["conditional_mean"] + residual_qhat
    test["cqr_lower"] = np.maximum(0, test["raw_q025"] - qhat)
    test["cqr_upper"] = np.maximum(
        test["cqr_lower"], test["raw_q975"] + qhat
    )
    prior_known = known[:, :38]
    prior_count = np.isfinite(prior_known).sum(axis=1)
    frequency = np.divide(
        (np.isfinite(prior_known) & (prior_known > 0)).sum(axis=1),
        prior_count,
        out=np.zeros(n_pairs),
        where=prior_count > 0,
    )
    test["history_nonzero_rate_38w"] = frequency[
        test["pair_index"].to_numpy(int)
    ]
    test["frequency_group"] = np.select(
        [
            test["history_nonzero_rate_38w"] < 0.1,
            test["history_nonzero_rate_38w"] < 0.3,
        ],
        ["intermittent_lt_0p1", "low_0p1_to_0p3"],
        default="regular_ge_0p3",
    )

    def block(frame):
        return {
            "point": {
                selected: regression(frame["target"], frame["conditional_mean"]),
                "P50": regression(frame["target"], frame["raw_q500"]),
            },
            "interval_95": {
                "uncalibrated": interval(
                    frame["target"],
                    frame["uncalibrated_lower"],
                    frame["uncalibrated_upper"],
                    0.05,
                ),
                "residual_conformal": interval(
                    frame["target"],
                    frame["residual_lower"],
                    frame["residual_upper"],
                    0.05,
                ),
                "cqr": interval(
                    frame["target"],
                    frame["cqr_lower"],
                    frame["cqr_upper"],
                    0.05,
                ),
            },
            "pinball": {
                str(alpha): pinball(
                    frame["target"],
                    frame[f"raw_q{int(alpha * 1000):03d}"],
                    alpha,
                )
                for alpha in QUANTILES
            },
        }

    result = {
        "seed": SEED,
        "version": "2.1",
        "protocol": {
            "point_model_from_internal_selection": selected,
            "training_target_weeks": [1, 38],
            "training_origins": train_origins,
            "calibration_target_weeks": [39, 42],
            "test_target_weeks": [43, 46],
            "test_warning": (
                "Weeks 43-46 were inspected in V2 and are retrospective, not untouched."
            ),
            "quantiles": list(QUANTILES),
            "conditional_mean": selected,
            "cqr_qhat_95": clean(qhat),
            "residual_conformal_qhat_95": clean(residual_qhat),
            "raw_quantile_crossings": crossings,
        },
        "counts": {
            "train": len(train),
            "calibration": len(calibration),
            "test": len(test),
        },
        "overall": block(test),
        "by_horizon": {
            str(horizon): block(group)
            for horizon, group in test.groupby("horizon")
        },
        "by_history_frequency": {
            group: block(frame)
            for group, frame in test.groupby("frequency_group")
        },
        "metric_distinction": {
            "prediction_interval_coverage": (
                "Share of target observations between forecast interval bounds."
            ),
            "cycle_service_level": (
                "Probability that demand in an inventory review cycle is fully met; "
                "computed only in the inventory simulation, not copied from interval coverage."
            ),
            "fill_rate": (
                "Units sold divided by total demand in a scenario or the aggregate volume."
            ),
        },
        "limitations": [
            "Calibration uses four correlated horizons for the same product-store pair.",
            "The final weeks are already viewed and do not provide fresh external validation.",
            "CQR is not forced to improve over uncalibrated quantiles.",
        ],
    }
    (OUT / "probability_v21_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = [
        "product_no",
        "store_id",
        "origin_week",
        "target_week",
        "horizon",
        "target",
        "history_nonzero_rate_38w",
        "frequency_group",
        "conditional_mean",
        *qcols,
        "uncalibrated_lower",
        "uncalibrated_upper",
        "residual_lower",
        "residual_upper",
        "cqr_lower",
        "cqr_upper",
    ]
    output = test.copy()
    output["product_no"] = pairs["product_no"].to_numpy()[
        output["pair_index"].to_numpy(int)
    ]
    output["store_id"] = pairs["store_id"].to_numpy()[
        output["pair_index"].to_numpy(int)
    ]
    output[columns].head(5000).to_csv(
        OUT / "probability_v21_sample.csv",
        index=False,
        encoding="utf-8-sig",
    )
    con.register("probability_output", output[columns])
    con.execute(
        f"copy probability_output to '{(OUT / 'probability_v21_predictions.parquet').as_posix()}' "
        "(format parquet, compression zstd)"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
