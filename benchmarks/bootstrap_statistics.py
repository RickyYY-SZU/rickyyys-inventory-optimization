"""Paired cluster-bootstrap uncertainty analysis for the main comparisons.

Clusters respect repeated observations from the same product-store pair,
product, or FreshRetailNet series. Confidence intervals are descriptive and do
not turn rolling windows into independent draws.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RETAIL = ROOT / "retail_stocks"
FRN = ROOT / "frn50k"
SEED = 42
BOOTSTRAP_DRAWS = 1000


def percentiles(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"lower_95": None, "median": None, "upper_95": None}
    low, median, high = np.quantile(finite, [0.025, 0.5, 0.975])
    return {
        "lower_95": round(float(low), 6),
        "median": round(float(median), 6),
        "upper_95": round(float(high), 6),
    }


def bootstrap_ratio_improvement(
    frame: pd.DataFrame,
    cluster: str,
    actual: str,
    baseline: str,
    candidate: str,
    *,
    subset: str | None = None,
    subset_value=None,
):
    if subset is not None:
        frame = frame[frame[subset] == subset_value]
    work = frame[[cluster, actual, baseline, candidate]].copy()
    work["baseline_abs"] = np.abs(
        work[baseline].to_numpy(dtype=float) - work[actual].to_numpy(dtype=float)
    )
    work["candidate_abs"] = np.abs(
        work[candidate].to_numpy(dtype=float) - work[actual].to_numpy(dtype=float)
    )
    grouped = work.groupby(cluster, as_index=False).agg(
        actual_sum=(actual, "sum"),
        baseline_abs_sum=("baseline_abs", "sum"),
        candidate_abs_sum=("candidate_abs", "sum"),
        n=(actual, "size"),
    )
    denominator = grouped["actual_sum"].to_numpy(dtype=float)
    baseline_num = grouped["baseline_abs_sum"].to_numpy(dtype=float)
    candidate_num = grouped["candidate_abs_sum"].to_numpy(dtype=float)
    point_baseline = baseline_num.sum() / denominator.sum()
    point_candidate = candidate_num.sum() / denominator.sum()
    point_improvement = 1.0 - point_candidate / point_baseline
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        indices = rng.integers(0, len(grouped), size=len(grouped))
        denominator_draw = denominator[indices].sum()
        if denominator_draw <= 0:
            draws.append(np.nan)
            continue
        baseline_draw = baseline_num[indices].sum() / denominator_draw
        candidate_draw = candidate_num[indices].sum() / denominator_draw
        draws.append(1.0 - candidate_draw / baseline_draw)
    draws = np.asarray(draws, dtype=float)
    return {
        "cluster": cluster,
        "clusters": int(len(grouped)),
        "observations": int(len(work)),
        "bootstraps": BOOTSTRAP_DRAWS,
        "seed": SEED,
        "baseline": baseline,
        "candidate": candidate,
        "baseline_wape": round(float(point_baseline), 6),
        "candidate_wape": round(float(point_candidate), 6),
        "relative_wape_improvement": round(float(point_improvement), 6),
        "bootstrap_ci": percentiles(draws),
        "probability_positive_improvement": round(
            float(np.mean(draws > 0)), 6
        ),
    }


def bootstrap_interval_metric(
    frame: pd.DataFrame,
    cluster: str,
    lower: str,
    upper: str,
    *,
    alpha: float,
    subset: str | None = None,
    subset_value=None,
    actual_column: str = "target_gross_units",
):
    if subset is not None:
        frame = frame[frame[subset] == subset_value]
    y = frame[actual_column].to_numpy(dtype=float)
    lo = frame[lower].to_numpy(dtype=float)
    hi = frame[upper].to_numpy(dtype=float)
    work = pd.DataFrame(
        {
            cluster: frame[cluster].to_numpy(),
            "covered": ((y >= lo) & (y <= hi)).astype(float),
            "width": hi - lo,
            "interval_score": (hi - lo)
            + (2.0 / alpha)
            * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)),
        }
    )
    grouped = work.groupby(cluster, as_index=False).agg(
        covered=("covered", "sum"),
        width=("width", "sum"),
        interval_score=("interval_score", "sum"),
        n=("covered", "size"),
    )
    count = grouped["n"].to_numpy(dtype=float)
    covered = grouped["covered"].to_numpy(dtype=float)
    widths = grouped["width"].to_numpy(dtype=float)
    scores = grouped["interval_score"].to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    coverage_draws = []
    width_draws = []
    score_draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        indices = rng.integers(0, len(grouped), size=len(grouped))
        total = count[indices].sum()
        coverage_draws.append(covered[indices].sum() / total)
        width_draws.append(widths[indices].sum() / total)
        score_draws.append(scores[indices].sum() / total)
    return {
        "cluster": cluster,
        "clusters": int(len(grouped)),
        "observations": int(len(work)),
        "bootstraps": BOOTSTRAP_DRAWS,
        "seed": SEED,
        "coverage": round(float(covered.sum() / count.sum()), 6),
        "coverage_ci": percentiles(coverage_draws),
        "mean_width": round(float(widths.sum() / count.sum()), 6),
        "mean_width_ci": percentiles(width_draws),
        "interval_score": round(float(scores.sum() / count.sum()), 6),
        "interval_score_ci": percentiles(score_draws),
    }


def main() -> None:
    con = duckdb.connect()
    ordinary = con.execute(
        f"select * from read_parquet('{(RETAIL / 'ordinary_predictions.parquet').as_posix()}')"
    ).fetchdf()
    ordinary["pair"] = (
        ordinary["product_no"].astype(str) + "|" + ordinary["store_id"].astype(str)
    )
    cold = con.execute(
        f"select * from read_parquet('{(RETAIL / 'cold_start_predictions.parquet').as_posix()}')"
    ).fetchdf()
    quantile = con.execute(
        f"select * from read_parquet('{(RETAIL / 'quantile_cqr_predictions.parquet').as_posix()}')"
    ).fetchdf()
    quantile["pair"] = (
        quantile["product_no"].astype(str) + "|" + quantile["store_id"].astype(str)
    )
    frn = con.execute(
        f"select * from read_parquet('{(FRN / 'stockout_predictions.parquet').as_posix()}')"
    ).fetchdf()
    m5_global = con.execute(
        f"select * from read_parquet('{(ROOT / 'm5_sku_store' / 'global_predictions.parquet').as_posix()}')"
    ).fetchdf()
    m5_global["series_cluster"] = (
        m5_global["store_id"].astype(str) + "|" + m5_global["item_id"].astype(str)
    )

    result = {
        "method": (
            "Paired cluster bootstrap with 1000 draws and fixed seed 42. "
            "WAPE comparisons resample product-store, product, or series clusters; "
            "nominal percentile intervals are descriptive."
        ),
        "ordinary": {
            "B_vs_mean4_wape": bootstrap_ratio_improvement(
                ordinary,
                "pair",
                "actual",
                "A_mean4",
                "B_history_time",
            )
            if "pair" in ordinary.columns
            else None,
            "B_vs_naive_wape": bootstrap_ratio_improvement(
                ordinary,
                "pair",
                "actual",
                "A_naive",
                "B_history_time",
            )
            if "pair" in ordinary.columns
            else None,
        },
        "cold_start": {
            "H_vs_G_wape": bootstrap_ratio_improvement(
                cold,
                "product_no",
                "target_uncensored",
                "G_attributes_time_history",
                "H_similar_curve",
            ),
            "H_vs_F_wape": bootstrap_ratio_improvement(
                cold,
                "product_no",
                "target_uncensored",
                "F_category_curve_baseline",
                "H_similar_curve",
            ),
        },
        "quantile_95": {
            "cqr": bootstrap_interval_metric(
                quantile,
                "pair",
                "cqr_lower_95",
                "cqr_upper_95",
                alpha=0.05,
            ),
            "residual_conformal": bootstrap_interval_metric(
                quantile,
                "pair",
                "residual_conformal_lower_95",
                "residual_conformal_upper_95",
                alpha=0.05,
            ),
            "uncalibrated_quantiles": bootstrap_interval_metric(
                quantile,
                "pair",
                "uncalibrated_lower_95",
                "uncalibrated_upper_95",
                alpha=0.05,
            ),
        },
        "freshretailnet": {
            "lightgbm_vs_mean7_wape": bootstrap_ratio_improvement(
                frn,
                "series_id",
                "actual_sale_amount",
                "A_mean_7",
                "B_lightgbm_observed_sales",
            ),
            "severe_stockout_lightgbm_vs_mean7_wape": bootstrap_ratio_improvement(
                frn,
                "series_id",
                "actual_sale_amount",
                "A_mean_7",
                "B_lightgbm_observed_sales",
                subset="target_stockout_group",
                subset_value="severe_9_16h",
            ),
        },
        "m5_global_sku_store": {
            "D_attributes_vs_B_wape": bootstrap_ratio_improvement(
                m5_global,
                "series_cluster",
                "target_units",
                "B_history_time_price",
                "D_plus_product_attributes",
            ),
            "D_attributes_vs_C_item_wape": bootstrap_ratio_improvement(
                m5_global,
                "series_cluster",
                "target_units",
                "C_plus_item_id",
                "D_plus_product_attributes",
            ),
            "cqr_95": bootstrap_interval_metric(
                m5_global,
                "series_cluster",
                "cqr_lower_95",
                "cqr_upper_95",
                alpha=0.05,
                actual_column="target_units",
            ),
        },
    }
    (ROOT / "BOOTSTRAP_ANALYSIS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
