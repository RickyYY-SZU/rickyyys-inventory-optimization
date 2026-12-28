"""V2.1 leakage-free cold-start experiments.

Two independent protocols are run:
  1. seen_category_unseen_sku: product subcategory groups are disjoint while
     product categories overlap.
  2. whole_category_unseen: product category groups, and therefore every
     product inside them, are disjoint from training.

All inventory prices, costs and attributes are selected as-of each forecast
origin.  Target weeks after the origin never enter a feature.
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
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[3]
RETAIL = ROOT / "benchmarks" / "retail_stocks"
OUT = Path(__file__).resolve().parent
RAW = RETAIL / "raw" / "Retail Transactions and Stocks Data"
SALES_CSV = (RAW / "retail_sales_ml_apl.csv").as_posix()
INVENTORY_DAILY = (RETAIL / "prepared" / "inventory_daily.parquet").as_posix()

SEED = 42
HISTORIES = (0, 1, 2, 4)
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.025, 0.10, 0.50, 0.90, 0.95, 0.975)
KNN_K = 25
WINDOW_START = pd.Timestamp("2025-06-02") - pd.Timedelta(days=1)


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
    return {
        "n": int(len(actual)),
        "actual_total": clean(total),
        "predicted_total": clean(predicted.sum()),
        "wape": clean(np.abs(error).sum() / total) if total else None,
        "mae": clean(np.abs(error).mean()),
        "rmse": clean(np.sqrt(np.mean(error**2))),
        "bias": clean(error.sum() / total) if total else None,
    }


def interval_metrics(actual, lower, upper, alpha):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    width = upper - lower
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    score = width + 2.0 / alpha * (below + above)
    return {
        "n": int(len(actual)),
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": clean(np.mean((actual >= lower) & (actual <= upper))),
        "mean_width": clean(np.mean(width)),
        "interval_score": clean(np.mean(score)),
    }


def pinball(actual, predicted, alpha):
    error = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    return clean(np.mean(np.maximum(alpha * error, (alpha - 1) * error)))


def conformal_quantile(values, alpha):
    values = np.sort(np.asarray(values, dtype=float))
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(values[min(max(rank, 1), len(values)) - 1])


def load_source():
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    sales_weekly = con.execute(
        f"""
        select
            "Product No" as product_no,
            "Store" as store_id,
            cast(floor(date_diff('day', date '2025-06-02', "Transaction Date") / 7) as integer) + 1 as week_index,
            sum(case when "Is Return" = 0 then "Qty Sold" else 0 end) as gross_units,
            count(*) filter (where "Is Return" = 0 and "Qty Sold" > 0) as sale_rows,
            1 as sales_present
        from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        where "Transaction Date" between date '2025-06-02' and date '2026-04-19'
        group by 1, 2, 3
        """
    ).fetchdf()
    inventory_weekly = con.execute(
        f"""
        select
            product_no,
            store_id,
            cast(floor(date_diff('day', date '2025-06-02', date) / 7) as integer) + 1 as week_index,
            arg_max(product_description, date) as product_description,
            arg_max(product_division, date) as product_division,
            arg_max(product_category, date) as product_category,
            arg_max(product_subcategory, date) as product_subcategory,
            arg_max(product_segment, date) as product_segment,
            arg_max(supplier, date) as supplier,
            count(*) as inventory_days,
            sum(case when clean_qty_on_hand > 0 then 1 else 0 end) as positive_days,
            avg(raw_unit_selling_price) as avg_unit_selling_price,
            avg(clean_unit_cost_price) as avg_unit_cost_price
        from read_parquet('{INVENTORY_DAILY}')
        group by 1, 2, 3
        """
    ).fetchdf()
    first_sale_values = (
        sales_weekly[sales_weekly["gross_units"] > 0]
        .groupby("product_no")["week_index"]
        .min()
        .rename("first_sale_week")
        .reset_index()
    )
    first_sale = first_sale_values.copy()

    panel = inventory_weekly.merge(
        sales_weekly,
        on=["product_no", "store_id", "week_index"],
        how="outer",
    )
    panel["inventory_days"] = panel["inventory_days"].fillna(0).astype(int)
    panel["positive_days"] = panel["positive_days"].fillna(0).astype(int)
    panel["sales_present"] = panel["sales_present"].fillna(0).astype(int)
    full_positive = (panel["inventory_days"] == 7) & (panel["positive_days"] == 7)
    panel["observed_sales"] = np.where(
        panel["sales_present"] == 1,
        panel["gross_units"],
        np.where(full_positive, 0.0, np.nan),
    )
    panel["target_uncensored"] = np.where(
        full_positive, panel["gross_units"].fillna(0.0), np.nan
    )
    return first_sale, inventory_weekly, panel


def group_split(values, seed, proportions=(0.6, 0.8)):
    unique = sorted({str(value) for value in values if pd.notna(value)})
    random.Random(seed).shuffle(unique)
    first = int(proportions[0] * len(unique))
    second = int(proportions[1] * len(unique))
    return {
        value: (
            "train" if index < first else "calibration" if index < second else "test"
        )
        for index, value in enumerate(unique)
    }


def protocol_pairs(first_sale, inventory_weekly, protocol):
    pairs = (
        inventory_weekly[
            [
                "product_no",
                "store_id",
                "product_description",
                "product_division",
                "product_category",
                "product_subcategory",
                "product_segment",
                "supplier",
            ]
        ]
        .drop_duplicates(["product_no", "store_id"])
        .merge(first_sale, on="product_no", how="inner")
    )
    pairs["first_inventory_week"] = (
        inventory_weekly.groupby(["product_no", "store_id"])["week_index"]
        .min()
        .reindex(
            pd.MultiIndex.from_frame(pairs[["product_no", "store_id"]])
        )
        .to_numpy()
    )
    if protocol == "seen_category_unseen_sku":
        mapping = group_split(pairs["product_subcategory"], seed=42)
        pairs["group_split"] = pairs["product_subcategory"].map(mapping)
        train = pairs[
            (pairs["group_split"] == "train")
            & pairs["first_sale_week"].between(2, 15)
        ]
        calibration = pairs[
            (pairs["group_split"] == "calibration")
            & pairs["first_sale_week"].between(23, 27)
        ]
        test = pairs[
            (pairs["group_split"] == "test")
            & (pairs["first_sale_week"] >= 36)
        ]
        return {
            "split": "subcategory",
            "mapping": mapping,
            "train": train,
            "calibration": calibration,
            "test": test,
        }
    mapping = group_split(pairs["product_category"], seed=2026)
    pairs["group_split"] = pairs["product_category"].map(mapping)
    train = pairs[pairs["group_split"] == "train"].copy()
    calibration = pairs[pairs["group_split"] == "calibration"].copy()
    test = pairs[pairs["group_split"] == "test"].copy()
    def stable_limit(frame, maximum):
        if len(frame) <= maximum:
            return frame
        score = frame.apply(
            lambda row: int.from_bytes(
                hashlib.sha256(
                    f"{row['product_no']}|{row['store_id']}".encode("utf-8")
                ).digest()[:8],
                "big",
            ),
            axis=1,
        )
        return frame.assign(_sample_score=score).nsmallest(
            maximum, "_sample_score"
        ).drop(columns="_sample_score")

    # Six thousand training/calibration pairs keep global estimators bounded;
    # selection depends only on stable IDs, never target outcomes.
    train = stable_limit(train, 6000)
    calibration = stable_limit(calibration, 6000)
    test = stable_limit(test, 6000)
    return {
        "split": "category",
        "mapping": mapping,
        "train": train,
        "calibration": calibration,
        "test": test,
    }


def week_calendar(week):
    start = WINDOW_START + pd.Timedelta(weeks=int(week))
    return {
        "week_start": start.date().isoformat(),
        "week_of_year": int(start.isocalendar().week),
        "month": int(start.month),
        "quarter": int(start.quarter),
        "year": int(start.year),
        "sin1": math.sin(2 * math.pi * (week - 1) / 52),
        "cos1": math.cos(2 * math.pi * (week - 1) / 52),
    }


def make_base_frame(
    pairs,
    *,
    protocol,
    split_name,
    panel,
):
    frames = []
    for history_weeks in HISTORIES:
        for horizon in HORIZONS:
            frame = pairs.copy()
            frame["history_weeks"] = history_weeks
            frame["horizon"] = horizon
            frame["target_age"] = history_weeks + horizon
            if protocol == "seen_category_unseen_sku":
                frame["origin_week"] = (
                    frame["first_sale_week"] + history_weeks - 1
                )
                frame["target_week"] = (
                    frame["origin_week"] + horizon
                )
            elif split_name == "train":
                frame["origin_week"] = 18
                frame["target_week"] = 18 + horizon
                frame = frame[
                    frame["first_sale_week"]
                    <= frame["origin_week"] - history_weeks + 1
                ]
            elif split_name == "calibration":
                frame["origin_week"] = 26
                frame["target_week"] = 26 + horizon
                frame = frame[
                    frame["first_sale_week"]
                    <= frame["origin_week"] - history_weeks + 1
                ]
            else:
                frame["origin_week"] = 30
                frame["target_week"] = 30 + horizon
                frame = frame[
                    frame["first_sale_week"]
                    <= frame["origin_week"] - history_weeks + 1
                ]
            frame["split"] = split_name
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    if split_name == "train" and protocol == "seen_category_unseen_sku":
        result = result[result["target_week"] <= 22]
    elif split_name == "calibration" and protocol == "seen_category_unseen_sku":
        result = result[result["target_week"] <= 34]
    elif split_name == "test" and protocol == "seen_category_unseen_sku":
        result = result[result["target_week"] <= 46]
    return result


def attach_asof_inventory(
    frame: pd.DataFrame,
    inventory_weekly: pd.DataFrame,
):
    """Attach only fields whose latest observation week is <= each origin_week."""
    inv = inventory_weekly.sort_values(
        ["product_no", "store_id", "week_index"]
    ).copy()
    for column in (
        "product_description",
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
        "avg_unit_selling_price",
        "avg_unit_cost_price",
    ):
        inv[column] = inv.groupby(["product_no", "store_id"], sort=False)[
            column
        ].ffill()
    inv = inv.sort_values(
        ["week_index", "product_no", "store_id"]
    ).reset_index(drop=True)
    inv["week_index"] = inv["week_index"].astype("int64")
    keys = (
        frame[["product_no", "store_id", "origin_week"]]
        .drop_duplicates()
        .sort_values(["origin_week", "product_no", "store_id"])
        .reset_index(drop=True)
    )
    keys["origin_week"] = keys["origin_week"].astype("int64")
    context = pd.merge_asof(
        keys,
        inv[
            [
                "product_no",
                "store_id",
                "week_index",
                "product_description",
                "product_division",
                "product_category",
                "product_subcategory",
                "product_segment",
                "supplier",
                "avg_unit_selling_price",
                "avg_unit_cost_price",
            ]
        ].rename(columns={"week_index": "context_week"}),
        left_on="origin_week",
        right_on="context_week",
        by=["product_no", "store_id"],
        direction="backward",
        allow_exact_matches=True,
    )
    context = context[context["context_week"].notna()].copy()
    context = context.rename(
        columns={
            "avg_unit_selling_price": "price_last",
            "avg_unit_cost_price": "cost_last",
        }
    )

    means = []
    for origin in sorted(context["origin_week"].unique()):
        keys_at_origin = context[
            context["origin_week"] == origin
        ][["product_no", "store_id"]].drop_duplicates()
        history = inv[
            inv["week_index"].between(int(origin) - 12, int(origin))
        ][
            [
                "product_no",
                "store_id",
                "avg_unit_selling_price",
                "avg_unit_cost_price",
            ]
        ]
        grouped = keys_at_origin.merge(history, on=["product_no", "store_id"])
        grouped = grouped.groupby(["product_no", "store_id"], as_index=False).agg(
            price_mean_13=("avg_unit_selling_price", "mean"),
            cost_mean_13=("avg_unit_cost_price", "mean"),
        )
        grouped["origin_week"] = int(origin)
        means.append(grouped)
    context = context.merge(
        pd.concat(means, ignore_index=True),
        on=["product_no", "store_id", "origin_week"],
        how="left",
    )
    asof_columns = [
        "product_description",
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
    ]
    result = frame.drop(
        columns=[column for column in asof_columns if column in frame.columns]
    ).merge(
        context.drop(columns=["context_week"]),
        on=["product_no", "store_id", "origin_week"],
        how="inner",
        validate="many_to_one",
    )
    return result


def attach_target_and_history(
    frame,
    panel,
):
    target = panel[
        [
            "product_no",
            "store_id",
            "week_index",
            "target_uncensored",
            "inventory_days",
            "positive_days",
        ]
    ].rename(
        columns={
            "week_index": "target_week",
            "inventory_days": "target_inventory_days",
            "positive_days": "target_positive_days",
        }
    )
    result = frame.merge(
        target,
        on=["product_no", "store_id", "target_week"],
        how="left",
        validate="many_to_one",
    )

    observed_lookup = panel[
        ["product_no", "store_id", "week_index", "observed_sales"]
    ]
    history_columns = {}
    for history_weeks in HISTORIES:
        if history_weeks == 0:
            continue
        values = []
        for offset in range(history_weeks):
            source_week = (
                result["origin_week"] - history_weeks + 1 + offset
            )
            lookup = observed_lookup.rename(columns={"week_index": "_week"}).copy()
            left = result[["product_no", "store_id"]].copy()
            left["_source_week"] = source_week.to_numpy()
            merged = left.merge(
                lookup,
                left_on=["product_no", "store_id", "_source_week"],
                right_on=["product_no", "store_id", "_week"],
                how="left",
                validate="many_to_one",
            )
            values.append(merged["observed_sales"].to_numpy(dtype=float))
        history_columns[str(history_weeks)] = pd.concat(
            [pd.Series(value) for value in values], axis=1
        ).to_numpy(dtype=float)

    result["history_known_count"] = 0.0
    result["history_mean"] = np.nan
    result["history_total"] = np.nan
    result["history_nonzero_rate"] = np.nan
    result["history_last_sales"] = np.nan
    for history_weeks in HISTORIES[1:]:
        # Exact scenario matching is essential: a >0 mask would overwrite
        # one/two-week histories with the final four-week block.
        mask = result["history_weeks"].to_numpy() == history_weeks
        matrix = history_columns[str(history_weeks)]
        finite = np.isfinite(matrix)
        count = finite.sum(axis=1)
        total = np.nansum(matrix, axis=1)
        positive = (finite & (matrix > 0)).sum(axis=1)
        mean = np.divide(
            total,
            count,
            out=np.full(len(result), np.nan),
            where=count > 0,
        )
        nonzero = np.divide(
            positive,
            count,
            out=np.full(len(result), np.nan),
            where=count > 0,
        )
        last = np.full(len(result), np.nan)
        for column in range(history_weeks - 1, -1, -1):
            value = matrix[:, column]
            use = ~np.isfinite(last) & np.isfinite(value)
            last[use] = value[use]
        result.loc[mask, "history_known_count"] = count[mask]
        result.loc[mask, "history_total"] = total[mask]
        result.loc[mask, "history_mean"] = mean[mask]
        result.loc[mask, "history_nonzero_rate"] = nonzero[mask]
        result.loc[mask, "history_last_sales"] = last[mask]
    return result


def calendar_features(frame):
    for column in (
        "week_of_year",
        "month",
        "quarter",
        "year",
        "sin1",
        "cos1",
        "week_start",
    ):
        frame[column] = frame["target_week"].map(
            lambda week: week_calendar(week)[column]
        )
    return frame


def train_curve_table(train_pairs, panel):
    pair_columns = ["product_no", "store_id"]
    curve_source = panel[
        pair_columns
        + ["week_index", "target_uncensored", "observed_sales"]
    ]
    rows = []
    for age in range(1, 9):
        part = train_pairs[pair_columns + ["first_sale_week"]].copy()
        part["target_age"] = age
        part["week_index"] = part["first_sale_week"] + age - 1
        merged = part.merge(
            curve_source,
            on=pair_columns + ["week_index"],
            how="left",
            validate="many_to_one",
        )
        rows.append(merged)
    return pd.concat(rows, ignore_index=True)


def encode_neighbor_features(
    neighbor_context,
    query_context,
    *,
    protocol,
):
    train = neighbor_context.reset_index(drop=True).copy()
    query = query_context.reset_index(drop=True).copy()
    text_vectorizer = HashingVectorizer(
        n_features=32,
        alternate_sign=False,
        norm="l2",
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    train_text = text_vectorizer.transform(
        train["product_description"].fillna("")
    ).toarray()
    query_text = text_vectorizer.transform(
        query["product_description"].fillna("")
    ).toarray()

    def codes(train_values, query_values):
        mapping = {
            value: index
            for index, value in enumerate(sorted(train_values.dropna().unique()))
        }
        return (
            train_values.map(mapping).fillna(-1).to_numpy(dtype=int),
            query_values.map(mapping).fillna(-1).to_numpy(dtype=int),
        )

    encoded = {}
    for column in (
        ["product_division", "supplier"]
        + (
            ["product_category", "product_subcategory"]
            if protocol == "seen_category_unseen_sku"
            else []
        )
    ):
        encoded[column] = codes(train[column], query[column])
    price_median = max(1.0, float(train["price_last"].median()))
    train["price_log"] = np.log1p(train["price_last"] / price_median)
    query["price_log"] = np.log1p(query["price_last"] / price_median)
    for source, month, frame in (
        ("train", train["first_sale_week"], train),
        ("query", query["origin_week"], query),
    ):
        angle = 2 * np.pi * (month % 52) / 52.0
        frame["season_sin"] = np.sin(angle)
        frame["season_cos"] = np.cos(angle)
    def one_hot(values, size):
        matrix = np.zeros((len(values), size), dtype=float)
        valid = np.asarray(values) >= 0
        matrix[np.arange(len(values))[valid], np.asarray(values)[valid]] = 1.0
        return matrix

    train_blocks = []
    query_blocks = []
    weights = {
        "product_division": math.sqrt(2.0),
        "supplier": 1.0,
        "product_category": math.sqrt(2.0),
        "product_subcategory": math.sqrt(0.5),
    }
    for column, (train_codes, query_codes) in encoded.items():
        size = max(
            1,
            int(max(train_codes.max(initial=-1), query_codes.max(initial=-1))) + 1,
        )
        train_blocks.append(one_hot(train_codes, size) * weights[column])
        query_blocks.append(one_hot(query_codes, size) * weights[column])
    train_blocks.append(train[["price_log"]].to_numpy() * 0.5)
    query_blocks.append(query[["price_log"]].to_numpy() * 0.5)
    train_blocks.append(train[["season_sin", "season_cos"]].to_numpy() * 0.5)
    query_blocks.append(query[["season_sin", "season_cos"]].to_numpy() * 0.5)
    train_blocks.append(train_text * 0.8)
    query_blocks.append(query_text * 0.8)
    return {
        "train": train,
        "query": query,
        "train_text": train_text,
        "query_text": query_text,
        "codes": encoded,
        "train_matrix": np.hstack(train_blocks),
        "query_matrix": np.hstack(query_blocks),
    }


def nearest_neighbors(
    path,
    query_key_columns,
):
    query = path["query"]
    count = min(KNN_K, len(path["train_matrix"]))
    search = NearestNeighbors(
        n_neighbors=count,
        metric="manhattan",
        algorithm="brute",
        n_jobs=8,
    ).fit(path["train_matrix"])
    distances, indices = search.kneighbors(path["query_matrix"])
    assignments = []
    for query_index in range(len(query)):
        assignments.append(
            {
                "query": tuple(query.loc[query_index, query_key_columns]),
                "neighbors": indices[query_index],
                "distances": distances[query_index],
            }
        )
    return {
        item["query"]: (item["neighbors"], item["distances"])
        for item in assignments
    }


def knn_and_curve_predictions(
    protocol,
    train_pairs,
    frames,
    panel,
    inventory_weekly,
):
    neighbor_pairs = train_pairs[
        ["product_no", "store_id", "first_sale_week"]
    ].drop_duplicates().reset_index(drop=True)
    neighbor_context = attach_asof_inventory(
        neighbor_pairs.rename(columns={"first_sale_week": "origin_week"}).assign(
            history_weeks=0,
            horizon=0,
            target_age=0,
            target_week=lambda frame: frame["origin_week"],
            split="neighbor",
        ),
        inventory_weekly,
    )
    # Preserve one context row per physical pair.
    neighbor_context = neighbor_context.drop_duplicates(
        ["product_no", "store_id"]
    ).reset_index(drop=True)
    neighbor_context["first_sale_week"] = neighbor_context["origin_week"]
    curve_table = train_curve_table(neighbor_pairs, panel)
    curve = (
        curve_table.pivot(
            index=["product_no", "store_id"],
            columns="target_age",
            values="target_uncensored",
        )
        .reindex(
            pd.MultiIndex.from_frame(
                neighbor_context[["product_no", "store_id"]]
            ),
            columns=range(1, 9),
        )
        .to_numpy(dtype=float)
    )
    global_curve = np.nanmean(curve, axis=0) if np.any(np.isfinite(curve)) else np.zeros(8)
    query_context = pd.concat(
        [
            frame[
                [
                    "product_no",
                    "store_id",
                    "origin_week",
                    "history_weeks",
                    "product_description",
                    "product_division",
                    "product_category",
                    "product_subcategory",
                    "supplier",
                    "price_last",
                ]
            ]
            for frame in frames
        ],
        ignore_index=True,
    ).drop_duplicates(
        ["product_no", "store_id", "origin_week"]
    )
    encoded = encode_neighbor_features(
        neighbor_context,
        query_context,
        protocol=protocol,
    )
    assignments = nearest_neighbors(
        encoded,
        ["product_no", "store_id", "origin_week"],
    )

    # Historical new-product curve baseline: category when categories overlap,
    # otherwise division (the category is deliberately unseen).
    group_column = (
        "product_category"
        if protocol == "seen_category_unseen_sku"
        else "product_division"
    )
    curve_rows = neighbor_context[
        ["product_no", "store_id", group_column]
    ].merge(
        pd.DataFrame(
            curve,
            columns=[f"age_{age}" for age in range(1, 9)],
        ).assign(product_no=neighbor_context["product_no"], store_id=neighbor_context["store_id"]),
        on=["product_no", "store_id"],
    )
    grouped_curve = {
        age: curve_rows.groupby(group_column)[f"age_{age}"].mean().to_dict()
        for age in range(1, 9)
    }
    global_age = {
        age: float(global_curve[age - 1]) if np.isfinite(global_curve[age - 1]) else 0.0
        for age in range(1, 9)
    }

    for frame in frames:
        knn_values = np.full(len(frame), np.nan)
        curve_values = np.full(len(frame), np.nan)
        for row_index, row in enumerate(frame.itertuples(index=False)):
            key = (
                row.product_no,
                row.store_id,
                int(row.origin_week),
            )
            neighbors, distances = assignments[key]
            age = int(row.target_age)
            values = curve[neighbors, age - 1]
            finite = np.isfinite(values)
            if finite.any():
                weights = 1.0 / (distances[finite] + 0.05)
                knn_values[row_index] = float(np.average(values[finite], weights=weights))
            else:
                knn_values[row_index] = global_age[age]
            group_value = row.product_category if group_column == "product_category" else row.product_division
            curve_values[row_index] = grouped_curve[age].get(group_value, global_age[age])
        frame["K_knn_similarity"] = np.maximum(0.0, knn_values)
        frame[
            "F_category_curve_baseline"
            if protocol == "seen_category_unseen_sku"
            else "F_division_curve_baseline"
        ] = np.maximum(0.0, curve_values)
    return {"global_curve": global_curve, "neighbor_pairs": len(neighbor_pairs)}


def feature_sets():
    static = [
        "product_division_code",
        "product_category_code",
        "product_subcategory_code",
        "product_segment_code",
        "supplier_code",
    ]
    history = [
        "history_known_count",
        "history_total",
        "history_mean",
        "history_nonzero_rate",
        "history_last_sales",
        "price_last",
        "price_mean_13",
        "price_change_13",
        "cost_last",
        "cost_mean_13",
    ]
    time = [
        "history_weeks",
        "horizon",
        "target_age",
        "origin_week",
        "week_of_year",
        "month",
        "quarter",
        "year",
        "sin1",
        "cos1",
    ]
    g = history + time + static
    h = g + [
        "K_knn_similarity",
        "historical_curve_baseline",
    ]
    return g, h, static


def encode_static(train, others):
    columns = [
        "product_division",
        "product_category",
        "product_subcategory",
        "product_segment",
        "supplier",
    ]
    for column in columns:
        values = sorted(train[column].dropna().astype(str).unique())
        mapping = {value: index + 1 for index, value in enumerate(values)}
        for frame in [train, *others]:
            frame[f"{column}_code"] = (
                frame[column].astype(str).map(mapping).fillna(0).astype(int)
            )
    return [f"{column}_code" for column in columns]


def add_price_changes(frame):
    frame["price_change_13"] = np.divide(
        frame["price_last"] - frame["price_mean_13"],
        frame["price_mean_13"],
        out=np.full(len(frame), np.nan),
        where=np.isfinite(frame["price_mean_13"]) & (frame["price_mean_13"] > 0),
    )
    return frame


def fit_probability(
    train,
    calibration,
    test,
    features,
    categorical,
):
    parameters = {
        "objective": "tweedie",
        "variance_power": 1.5,
        "n_estimators": 220,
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
    mean = lgb.LGBMRegressor(**parameters)
    mean.fit(
        train[features],
        train["target_uncensored"],
        categorical_feature=categorical,
    )
    calibration["conditional_mean"] = np.maximum(
        0.0, mean.predict(calibration[features])
    )
    test["conditional_mean"] = np.maximum(0.0, mean.predict(test[features]))

    quantile_columns = []
    for alpha in QUANTILES:
        model = lgb.LGBMRegressor(
            **{**parameters, "objective": "quantile", "alpha": alpha}
        )
        model.fit(
            train[features],
            train["target_uncensored"],
            categorical_feature=categorical,
        )
        column = f"raw_q{int(alpha * 1000):03d}"
        quantile_columns.append(column)
        calibration[column] = np.maximum(
            0.0, model.predict(calibration[features])
        )
        test[column] = np.maximum(0.0, model.predict(test[features]))
    calibration[quantile_columns] = np.sort(
        calibration[quantile_columns].to_numpy(), axis=1
    )
    test[quantile_columns] = np.sort(test[quantile_columns].to_numpy(), axis=1)
    y_cal = calibration["target_uncensored"].to_numpy(dtype=float)
    score95 = np.maximum(
        calibration["raw_q025"].to_numpy() - y_cal,
        y_cal - calibration["raw_q975"].to_numpy(),
    )
    residual95 = np.abs(
        calibration["conditional_mean"].to_numpy() - y_cal
    )
    qhat = conformal_quantile(score95, 0.05)
    residual_qhat = conformal_quantile(residual95, 0.05)
    for frame in (calibration, test):
        frame["uncalibrated_lower_95"] = frame["raw_q025"]
        frame["uncalibrated_upper_95"] = frame["raw_q975"]
        frame["residual_lower_95"] = np.maximum(
            0, frame["conditional_mean"] - residual_qhat
        )
        frame["residual_upper_95"] = (
            frame["conditional_mean"] + residual_qhat
        )
        frame["cqr_lower_95"] = np.maximum(
            0, frame["raw_q025"] - qhat
        )
        frame["cqr_upper_95"] = np.maximum(
            frame["cqr_lower_95"], frame["raw_q975"] + qhat
        )
    return {
        "qhat_95_cqr": clean(qhat),
        "qhat_95_residual": clean(residual_qhat),
        "pinball": {
            str(alpha): pinball(
                test["target_uncensored"],
                test[f"raw_q{int(alpha * 1000):03d}"],
                alpha,
            )
            for alpha in QUANTILES
        },
    }


def group_metrics(frame, models, group):
    output = {}
    for key, group_frame in frame.groupby(group, dropna=False):
        output[str(key)] = {
            model: metrics(
                group_frame["target_uncensored"], group_frame[model]
            )
            for model in models
        }
    return output


def run_protocol(protocol, data):
    first_sale, inventory_weekly, panel = data
    protocol_data = protocol_pairs(
        first_sale, inventory_weekly, protocol
    )
    frames = {}
    for split in ("train", "calibration", "test"):
        frame = make_base_frame(
            protocol_data[split],
            protocol=protocol,
            split_name=split,
            panel=panel,
        )
        frame = attach_asof_inventory(frame, inventory_weekly)
        frame = attach_target_and_history(frame, panel)
        frame = calendar_features(frame)
        frame = add_price_changes(frame)
        frames[split] = frame[
            frame["target_uncensored"].notna()
        ].reset_index(drop=True)

    curve_summary = knn_and_curve_predictions(
        protocol,
        protocol_data["train"],
        [frames["train"], frames["calibration"], frames["test"]],
        panel,
        inventory_weekly,
    )
    for frame in frames.values():
        baseline_column = (
            "F_category_curve_baseline"
            if protocol == "seen_category_unseen_sku"
            else "F_division_curve_baseline"
        )
        frame["historical_curve_baseline"] = frame[baseline_column]

    train, calibration, test = (
        frames["train"],
        frames["calibration"],
        frames["test"],
    )
    categorical = encode_static(train, [calibration, test])
    g_features, h_features, _ = feature_sets()
    parameters = {
        "objective": "tweedie",
        "variance_power": 1.5,
        "n_estimators": 240,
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
    for name, features in (
        ("G_attributes_time_history", g_features),
        ("H_knn_history", h_features),
    ):
        model = lgb.LGBMRegressor(**parameters)
        model.fit(
            train[features],
            train["target_uncensored"],
            categorical_feature=categorical,
        )
        models[name] = model
        for frame in (calibration, test):
            frame[name] = np.maximum(
                0.0, model.predict(frame[features])
            )

    baseline_column = (
        "F_category_curve_baseline"
        if protocol == "seen_category_unseen_sku"
        else "F_division_curve_baseline"
    )
    model_names = [
        baseline_column,
        "K_knn_similarity",
        "G_attributes_time_history",
        "H_knn_history",
    ]
    probability = fit_probability(
        train,
        calibration,
        test,
        h_features,
        categorical,
    )
    test["cqr_lower_95"] = np.maximum(0, test["cqr_lower_95"])
    test["cqr_upper_95"] = np.maximum(
        test["cqr_lower_95"], test["cqr_upper_95"]
    )

    group_column = (
        "product_subcategory"
        if protocol_data["split"] == "subcategory"
        else "product_category"
    )
    isolation = {
        "split_column": protocol_data["split"],
        "product_overlap": {
            "train_calibration": len(
                set(train["product_no"]) & set(calibration["product_no"])
            ),
            "train_test": len(set(train["product_no"]) & set(test["product_no"])),
            "calibration_test": len(
                set(calibration["product_no"]) & set(test["product_no"])
            ),
        },
        "group_overlap": {
            "train_calibration": len(
                set(train[group_column])
                & set(calibration[group_column])
            ),
            "train_test": len(
                set(train[group_column])
                & set(test[group_column])
            ),
            "calibration_test": len(
                set(calibration[group_column])
                & set(test[group_column])
            ),
        },
        "target_week_ranges": {
            "train": [int(train["target_week"].min()), int(train["target_week"].max())],
            "calibration": [
                int(calibration["target_week"].min()),
                int(calibration["target_week"].max()),
            ],
            "test": [int(test["target_week"].min()), int(test["target_week"].max())],
        },
    }
    if any(isolation["product_overlap"].values()) or any(
        isolation["group_overlap"].values()
    ):
        raise AssertionError(f"Cold isolation failed for {protocol}")

    interval_overall = {
        "uncalibrated": interval_metrics(
            test["target_uncensored"],
            test["uncalibrated_lower_95"],
            test["uncalibrated_upper_95"],
            0.05,
        ),
        "residual_conformal": interval_metrics(
            test["target_uncensored"],
            test["residual_lower_95"],
            test["residual_upper_95"],
            0.05,
        ),
        "cqr": interval_metrics(
            test["target_uncensored"],
            test["cqr_lower_95"],
            test["cqr_upper_95"],
            0.05,
        ),
    }
    interval_by_history = {
        str(history): {
            name: interval_metrics(
                group["target_uncensored"],
                group[
                    "uncalibrated_lower_95"
                    if name == "uncalibrated"
                    else "residual_lower_95"
                    if name == "residual_conformal"
                    else "cqr_lower_95"
                ],
                group[
                    "uncalibrated_upper_95"
                    if name == "uncalibrated"
                    else "residual_upper_95"
                    if name == "residual_conformal"
                    else "cqr_upper_95"
                ],
                0.05,
            )
            for name in ("uncalibrated", "residual_conformal", "cqr")
        }
        for history, group in test.groupby("history_weeks")
    }
    result = {
        "protocol": protocol,
        "protocol_description": (
            "Unseen product with overlapping product category."
            if protocol == "seen_category_unseen_sku"
            else "Held-out product category and all products inside it; no target history enters training."
        ),
        "counts": {
            "train_products": int(train["product_no"].nunique()),
            "calibration_products": int(calibration["product_no"].nunique()),
            "test_products": int(test["product_no"].nunique()),
            "train_rows": int(len(train)),
            "calibration_rows": int(len(calibration)),
            "test_rows": int(len(test)),
        },
        "as_of_policy": (
            "Inventory attributes, selling price and unit cost use the latest "
            "weekly record at or before origin_week; 13-week means use origin-12..origin only."
        ),
        "history_mask_policy": (
            "Each scenario uses exact equality history_weeks == h. A 1/2/4-week "
            "history block is never overwritten by the four-week block."
        ),
        "knn": {
            "k": KNN_K,
            "distance": (
                "Division/supplier/product-group mismatch + as-of price distance + "
                "launch-season distance + available-description token cosine distance."
            ),
            "neighbor_pairs": curve_summary["neighbor_pairs"],
        },
        "isolation": isolation,
        "calibration": {
            model: metrics(
                calibration["target_uncensored"], calibration[model]
            )
            for model in model_names
        },
        "test": {
            model: metrics(test["target_uncensored"], test[model])
            for model in model_names
        },
        "test_by_history": group_metrics(test, model_names, "history_weeks"),
        "test_by_horizon": group_metrics(test, model_names, "horizon"),
        "uncertainty": {
            **probability,
            "overall": interval_overall,
            "by_history": interval_by_history,
        },
        "target_frequency_in_test_history": {
            str(history): {
                "rows": int(len(group)),
                "history_nonzero_rate_mean": clean(
                    group["history_nonzero_rate"].mean()
                ),
            }
            for history, group in test.groupby("history_weeks")
        },
    }
    return result, test, model_names


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    data = load_source()
    results = {}
    samples = []
    for protocol in ("seen_category_unseen_sku", "whole_category_unseen"):
        result, test, model_names = run_protocol(protocol, data)
        results[protocol] = result
        columns = [
            "product_no",
            "store_id",
            "product_description",
            "product_category",
            "product_subcategory",
            "history_weeks",
            "horizon",
            "origin_week",
            "target_week",
            "target_uncensored",
            *model_names,
            "uncalibrated_lower_95",
            "uncalibrated_upper_95",
            "residual_lower_95",
            "residual_upper_95",
            "cqr_lower_95",
            "cqr_upper_95",
        ]
        sample = test[columns].copy()
        sample["protocol"] = protocol
        samples.append(sample.head(3000))
    output = {
        "seed": SEED,
        "version": "2.1",
        "status": "leakage_fixed_rerun",
        "protocols": results,
        "invalidates_v2_cold_results": True,
        "v2_invalid_reason": (
            "V2 used a history_weeks > 0 mask and overwrote 1/2-week history "
            "blocks with the 4-week block; its cold-start metrics are exploratory only."
        ),
    }
    (OUT / "cold_start_v21_metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.concat(samples, ignore_index=True).to_csv(
        OUT / "cold_start_v21_sample.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2)[:20000])


if __name__ == "__main__":
    main()
