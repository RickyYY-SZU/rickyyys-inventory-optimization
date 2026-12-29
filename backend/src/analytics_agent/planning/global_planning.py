"""Frozen M5 SKU-store global forecasting and single-SKU replenishment.

This module adds a new capability beside the original department x warehouse
planning tools.  Existing ETS/CP-SAT interfaces remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "data-planning-global" / "m5_sku_store_v2_1"
ARTIFACT_SCHEMA = "m5-global-sku-artifact/1.0"
FINAL_ROUTE_PATH = PROJECT_ROOT / "data-planning-global" / "final_forecast_routes.json"
FINAL_ROUTE_SCHEMA = "final-forecast-routes/1.0"
_M5_ETS_SPECS: dict[str, dict[str, Any]] = {
    "ses": {
        "name": "ses",
        "trend": None,
        "damped_trend": False,
    },
    "holt_additive": {
        "name": "holt_additive",
        "trend": "add",
        "damped_trend": False,
    },
    "holt_damped": {
        "name": "holt_damped",
        "trend": "add",
        "damped_trend": True,
    },
}


def artifact_dir() -> Path:
    configured = os.environ.get("ANALYTICS_GLOBAL_PLANNING_DIR", "")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_ARTIFACT_DIR


def _sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in {".json", ".txt", ".csv", ".md"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _checksum_matches(path: Path, expected: str) -> bool:
    """Accept the historical Windows-CRLF and Git-LF text hashes."""
    data = path.read_bytes()
    variants = {hashlib.sha256(data).hexdigest()}
    if path.suffix.lower() in {".json", ".txt", ".csv", ".md"}:
        lf_data = data.replace(b"\r\n", b"\n")
        variants.add(hashlib.sha256(lf_data).hexdigest())
        variants.add(hashlib.sha256(lf_data.replace(b"\n", b"\r\n")).hexdigest())
    return expected in variants


def _load_booster(path: Path) -> lgb.Booster:
    # Python handles the repository's non-ASCII path; LightGBM's C++ file loader
    # does not on Windows.
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _load_artifact(version: str) -> dict[str, Any]:
    del version  # Cache key only; the artifact directory is immutable for a run.
    root = artifact_dir()
    artifact_path = root / "artifact.json"
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Global planning artifact is missing: {artifact_path}. "
            "Run benchmarks/m5_sku_store/run_m5_sku_store.py first."
        )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if artifact.get("schema_version") != ARTIFACT_SCHEMA:
        raise ValueError("Unsupported global planning artifact schema")
    checksum_path = root / "checksums.json"
    if not checksum_path.exists():
        raise ValueError("Global planning artifact checksums are missing")
    checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
    for relative, expected in checksums.items():
        path = root / relative
        if not path.exists() or not _checksum_matches(path, expected):
            raise ValueError(f"Global planning artifact checksum mismatch: {relative}")

    state = np.load(root / artifact["files"]["runtime_history"], allow_pickle=False)
    mean_model = _load_booster(root / artifact["files"]["conditional_mean"])
    quantile_models = {
        column: _load_booster(root / relative)
        for column, relative in artifact["files"]["quantiles"].items()
    }
    lookup = {
        (str(record["store_id"]), str(record["item_id"])): index
        for index, record in enumerate(artifact["series"])
    }
    return {
        "root": root,
        "artifact": artifact,
        "state": state,
        "mean_model": mean_model,
        "quantile_models": quantile_models,
        "lookup": lookup,
        "artifact_hash": hashlib.sha256(
            json.dumps(checksums, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }


def _artifact_version() -> str:
    root = artifact_dir()
    artifact = root / "artifact.json"
    checksums = root / "checksums.json"
    if not artifact.exists() or not checksums.exists():
        raise FileNotFoundError(f"Global planning artifact is missing: {root}")
    return "|".join([str(root.resolve()), _sha256(artifact), _sha256(checksums)])


@lru_cache(maxsize=4)
def _load_final_route(version: str) -> dict[str, Any]:
    del version
    if not FINAL_ROUTE_PATH.exists():
        raise FileNotFoundError(
            f"Final forecast route is missing: {FINAL_ROUTE_PATH}. "
            "Run benchmarks/final_selection/build_final_routes.py first."
        )
    route = json.loads(FINAL_ROUTE_PATH.read_text(encoding="utf-8"))
    if route.get("schema_version") != FINAL_ROUTE_SCHEMA:
        raise ValueError("Unsupported final forecast route schema")
    if route.get("frozen") is not True:
        raise ValueError("Final forecast route must be frozen")
    return route


def _final_route_version() -> str:
    if not FINAL_ROUTE_PATH.exists():
        raise FileNotFoundError(f"Final forecast route is missing: {FINAL_ROUTE_PATH}")
    return f"{FINAL_ROUTE_PATH.resolve()}|{_sha256(FINAL_ROUTE_PATH)}"


def _load_m5_ets_specs(route: dict[str, Any]) -> dict[str, str]:
    relative = route["routes"]["M5"]["point_route_file"]
    path = PROJECT_ROOT / relative
    if not path.exists():
        raise FileNotFoundError(f"Final M5 point route is missing: {path}")
    specs = json.loads(path.read_text(encoding="utf-8"))
    if len(specs) != int(route["routes"]["M5"]["validation"]["ETS"]["n"]) / 28:
        # Validation has seven rolling origins x four horizons per series.
        raise ValueError("Final M5 point-route series count is inconsistent")
    return specs


def global_catalog() -> dict[str, Any]:
    loaded = _load_artifact(_artifact_version())
    final_route = _load_final_route(_final_route_version())
    m5_route = final_route["routes"]["M5"]
    artifact = loaded["artifact"]
    return {
        "artifact_version": loaded["artifact_hash"],
        "final_route_version": final_route["version"],
        "final_route_file": ("data-planning-global/final_forecast_routes.json"),
        "selected_model": m5_route["selected_model"],
        "interval_method": m5_route["interval_method"],
        "selection_basis": m5_route["selection_basis"],
        "schema_version": artifact["schema_version"],
        "model_version": artifact.get("model_version", "2.0.0-benchmark"),
        "data_time_range": artifact.get("data_time_range", {}),
        "deployment_scope": artifact.get(
            "deployment_scope",
            {"scope": "historical_benchmark_demonstration_only"},
        ),
        "model_registry": {
            **artifact.get("model_registry", {}),
            "m5_final_simplified": {
                "version": final_route["version"],
                "status": "integrated_benchmark_demo",
                "point_model": m5_route["selected_model"],
                "probability_model": m5_route["interval_method"],
                "selection_basis": m5_route["selection_basis"],
            },
        },
        "series_count": artifact["series_count"],
        "runtime_origin_week": artifact["runtime_origin_week"],
        "runtime_target_weeks": artifact["runtime_target_weeks"],
        "products_sample": [
            {"product_id": row["item_id"], "store_id": row["store_id"]}
            for row in artifact["series"][:20]
        ],
        "stores": sorted({row["store_id"] for row in artifact["series"]}),
        "departments": sorted({row["dept_id"] for row in artifact["series"]}),
    }


def _history_features(
    demand: np.ndarray,
    price: np.ndarray,
) -> dict[str, float]:
    # Arrays contain weeks 1..origin in chronological order.
    origin_week = len(demand)
    first_positive = np.where(demand > 0)[0]
    observed_age = (
        float(origin_week - (int(first_positive[0]) + 1) + 1)
        if len(first_positive)
        else float("nan")
    )

    def lag(weeks: int) -> float:
        return float(demand[origin_week - weeks]) if origin_week >= weeks else float("nan")

    def recent(window: int):
        part = demand[-window:].astype(float)
        mean = float(part.mean())
        std = float(part.std(ddof=1)) if len(part) > 1 else float("nan")
        return len(part), mean, std, float((part > 0).mean())

    count4, mean4, std4, nonzero4 = recent(4)
    count13, mean13, std13, nonzero13 = recent(13)
    price_part = price[-13:].astype(float)
    finite_price = price_part[np.isfinite(price_part)]
    price_last = float(price[-1]) if np.isfinite(price[-1]) else float("nan")
    price_mean = float(finite_price.mean()) if len(finite_price) else float("nan")
    return {
        "history_count": float((demand > 0).sum()),
        "lag_1": lag(1),
        "lag_2": lag(2),
        "lag_4": lag(4),
        "lag_8": lag(8),
        "lag_13": lag(13),
        "lag_26": lag(26),
        "lag_52": lag(52),
        "known_count_4": float(count4),
        "known_count_13": float(count13),
        "rolling_mean_4": mean4,
        "rolling_std_4": std4,
        "rolling_mean_13": mean13,
        "rolling_std_13": std13,
        "nonzero_rate_4": nonzero4,
        "nonzero_rate_13": nonzero13,
        "recent_growth": (mean4 - mean13) / mean13 if mean13 > 0 else float("nan"),
        "observed_age": observed_age,
        "price_last": price_last,
        "price_mean_13": price_mean,
        "price_change_13": (
            (price_last - price_mean) / price_mean
            if np.isfinite(price_last) and price_mean > 0
            else float("nan")
        ),
    }


def _runtime_features(loaded, record: dict[str, Any], index: int, horizon: int):
    artifact = loaded["artifact"]
    demand = loaded["state"]["demand"][index]
    price = loaded["state"]["price"][index]
    row = _history_features(demand, price)
    calendar = artifact["future_calendar"][horizon - 1]
    row.update(
        {
            "horizon": horizon,
            "origin_week": artifact["runtime_origin_week"],
            "target_week": calendar["week_index"],
            "week_of_year": calendar["week_of_year"],
            "month": calendar["month"],
            "quarter": calendar["quarter"],
            "year": calendar["year"],
            "sin1": calendar["sin1"],
            "cos1": calendar["cos1"],
            "event_days": calendar["event_days"],
            "snap_state_days": {
                "CA": calendar["snap_CA"],
                "TX": calendar["snap_TX"],
                "WI": calendar["snap_WI"],
            }.get(str(record["state_id"]), 0),
            "store_id_code": record["store_id_code"],
            "state_id_code": record["state_id_code"],
            "cat_id_code": record["cat_id_code"],
            "dept_id_code": record["dept_id_code"],
            "item_id_code": record["item_id_code"],
        }
    )
    return row


def _validate_sku_request(loaded, product_id: str, store_id: str):
    key = (str(store_id), str(product_id))
    if key not in loaded["lookup"]:
        sample = ", ".join(
            f"{item['product_id']} @ {item['store_id']}"
            for item in global_catalog()["products_sample"][:5]
        )
        raise ValueError(
            f"Product-store pair is not in the frozen global M5 subset: "
            f"{product_id} @ {store_id}. Examples: {sample}"
        )
    return loaded["lookup"][key]


def _tsb_forecast(values: np.ndarray, alpha: float = 0.1, beta: float = 0.1):
    observed = np.asarray(values, dtype=float)
    positive = observed > 0
    positive_count = int(positive.sum())
    size = float(observed[positive].mean()) if positive_count else 0.0
    interval = max(1.0, len(observed) / max(1, positive_count))
    probability = max(0.01, positive_count / max(1, len(observed)))
    current_interval = 1.0
    for demand in observed:
        if demand > 0:
            size = alpha * demand + (1 - alpha) * size
            interval = beta * current_interval + (1 - beta) * interval
            current_interval = 1.0
        else:
            current_interval += 1.0
        probability = alpha * float(demand > 0) + (1 - alpha) * probability
    return max(0.0, probability * size)


def _point_model_forecasts(
    demand: np.ndarray,
    model_name: str,
    ets_spec_name: str | None,
):
    values = np.asarray(demand, dtype=float)
    if model_name == "Naive":
        return np.repeat(max(0.0, float(values[-1])), 4)
    if model_name == "Mean4":
        return np.repeat(max(0.0, float(values[-4:].mean())), 4)
    if model_name == "TSB":
        return np.repeat(_tsb_forecast(values), 4)
    if model_name == "ETS":
        if ets_spec_name not in _M5_ETS_SPECS:
            raise ValueError(f"Unsupported frozen ETS point-route spec: {ets_spec_name}")
        from analytics_agent.planning.forecast import _fit_model

        fit = _fit_model(
            values.tolist(),
            _M5_ETS_SPECS[ets_spec_name],
        )
        return np.maximum(0.0, np.asarray(fit.forecast(4), dtype=float))
    raise ValueError(f"Point model {model_name!r} is not handled by the native M5 route")


@lru_cache(maxsize=1024)
def _final_forecast_cached(
    product_id: str,
    store_id: str,
    horizon_weeks: int,
    service_level: float,
    route_version: str,
    artifact_version: str,
):
    route = _load_final_route(route_version)
    route_item = route["routes"]["M5"]
    selected_model = route_item["selected_model"]
    if selected_model == "Global_LightGBM_Tweedie":
        result = _forecast_cached(
            str(product_id),
            str(store_id),
            int(horizon_weeks),
            service_level,
            artifact_version,
        )
        result["model_name"] = selected_model
        result["route_version"] = route["version"]
        result["selection_basis"] = route_item["selection_basis"]
        result["final_route"] = {
            "file": "data-planning-global/final_forecast_routes.json",
            "version": route["version"],
            "selected_model": selected_model,
        }
        return result

    loaded = _load_artifact(artifact_version)
    index = _validate_sku_request(loaded, str(product_id), str(store_id))
    if not 1 <= int(horizon_weeks) <= 4:
        raise ValueError("Global SKU forecast horizon must be between 1 and 4 weeks")
    if service_level not in (0.90, 0.95):
        raise ValueError("Final M5 interval routing supports service levels 0.90 and 0.95")
    artifact = loaded["artifact"]
    record = artifact["series"][index]
    demand = loaded["state"]["demand"][index].astype(float)
    ets_specs = _load_m5_ets_specs(route) if selected_model == "ETS" else {}
    ets_spec_name = ets_specs.get(str(record["id"]))
    forecasts = _point_model_forecasts(
        demand,
        selected_model,
        ets_spec_name,
    )
    qhat = float(
        route_item["interval_calibration"]["qhat_95" if service_level == 0.95 else "qhat_90"]
    )
    rows = []
    for horizon in range(1, int(horizon_weeks) + 1):
        mean = max(0.0, float(forecasts[horizon - 1]))
        lower = max(0.0, mean - qhat)
        upper = mean + qhat
        calendar = artifact["future_calendar"][horizon - 1]
        rows.append(
            {
                "week_start": calendar["week_start"],
                "week_index": calendar["week_index"],
                "category": record["dept_id"],
                "warehouse_id": record["store_id"],
                "product_id": record["item_id"],
                "forecast_units": int(round(mean)),
                "forecast_mean": round(mean, 4),
                "median_units": round(mean, 4),
                "lower_units": max(0, math.floor(lower)),
                "upper_units": math.ceil(upper),
                "interval_lower": round(lower, 4),
                "interval_upper": round(upper, 4),
                "safety_stock_units": math.ceil(max(0.0, upper - mean)),
            }
        )
    relative_widths = [
        (row["upper_units"] - row["lower_units"]) / max(1.0, row["forecast_mean"]) for row in rows
    ]
    max_relative_width = max(relative_widths, default=0.0)
    return {
        "method": "m5_final_selected_point_model_residual_conformal",
        "model_name": selected_model,
        "model_version": artifact.get("model_version", "2.1.0-benchmark"),
        "route_version": route["version"],
        "scenario": "m5_sku_store",
        "inventory_kind": "not_available_in_m5",
        "deployment_scope": artifact.get(
            "deployment_scope",
            {"scope": "historical_benchmark_demonstration_only"},
        ),
        "lineage": {
            "source": "frozen_m5_global_artifact_and_final_route",
            "artifact_version": loaded["artifact_hash"],
            "route_version": route_version,
            "schema_version": artifact["schema_version"],
            "training_target_weeks": artifact["training_target_weeks"],
            "validation_target_weeks": [218, 269],
            "runtime_origin_week": artifact["runtime_origin_week"],
            "runtime_target_weeks": artifact["runtime_target_weeks"],
        },
        "selection_basis": route_item["selection_basis"],
        "validation_metrics": route_item["validation"],
        "service_level": service_level,
        "interval_nominal_coverage": service_level,
        "coverage_caveat": (
            "Residual Conformal calibration uses validation weeks 218-269. "
            "The same window was used for rolling model selection, and "
            "coverage is not guaranteed under temporal distribution shift."
        ),
        "data_time_range": artifact.get("data_time_range", {}),
        "horizon_weeks": int(horizon_weeks),
        "series_count": 1,
        "series": [
            {
                "product_id": record["item_id"],
                "warehouse_id": record["store_id"],
                "category": record["dept_id"],
                "selected_model": selected_model,
                "point_model": selected_model,
                "ets_spec": ets_spec_name,
                "interval_model": "validation_residual_conformal",
                "calibration": "residual_conformal",
                "qhat": qhat,
                "selection_scope": route_item["selection_scope"],
            }
        ],
        "rows": rows,
        "risk_quantification": {
            "method": "conformal_interval_width",
            "max_relative_interval_width": round(max_relative_width, 4),
            "threshold": 0.5,
        },
        "risk_route": "deterministic",
        "risk_threshold_relative_width": 0.5,
        "max_relative_interval_width": round(max_relative_width, 4),
        "final_route": {
            "file": "data-planning-global/final_forecast_routes.json",
            "version": route["version"],
            "selected_model": selected_model,
        },
    }


@lru_cache(maxsize=1024)
def _forecast_cached(
    product_id: str,
    store_id: str,
    horizon_weeks: int,
    service_level: float,
    artifact_version: str,
):
    loaded = _load_artifact(artifact_version)
    key = (str(store_id), str(product_id))
    if key not in loaded["lookup"]:
        sample = ", ".join(
            f"{item['product_id']} @ {item['store_id']}"
            for item in global_catalog()["products_sample"][:5]
        )
        raise ValueError(
            f"Product-store pair is not in the frozen global M5 subset: {product_id} @ {store_id}. "
            f"Examples: {sample}"
        )
    if not 1 <= int(horizon_weeks) <= 4:
        raise ValueError("Global SKU forecast horizon must be between 1 and 4 weeks")
    if service_level not in (0.90, 0.95):
        raise ValueError("Global SKU CQR currently supports service levels 0.90 and 0.95")
    index = loaded["lookup"][key]
    record = loaded["artifact"]["series"][index]
    artifact = loaded["artifact"]
    rows = []
    for horizon in range(1, int(horizon_weeks) + 1):
        feature_row = _runtime_features(loaded, record, index, horizon)
        matrix = pd.DataFrame([feature_row])
        columns = artifact["feature_columns"]
        mean = max(0.0, float(loaded["mean_model"].predict(matrix[columns])[0]))
        raw_quantiles = {
            column: max(
                0.0,
                float(loaded["quantile_models"][column].predict(matrix[columns])[0]),
            )
            for column in artifact["quantile_columns"]
        }
        ordered = sorted(raw_quantiles.values())
        if service_level == 0.95:
            lower_column, upper_column, qhat = (
                "q025",
                "q975",
                artifact["cqr_95_qhat"],
            )
        else:
            lower_column, upper_column, qhat = (
                "q100",
                "q900",
                artifact["cqr_90_qhat"],
            )
        lower_raw = raw_quantiles[lower_column]
        upper_raw = raw_quantiles[upper_column]
        lower = max(0.0, lower_raw - qhat)
        upper = max(lower, upper_raw + qhat)
        calendar = artifact["future_calendar"][horizon - 1]
        rows.append(
            {
                "week_start": calendar["week_start"],
                "week_index": calendar["week_index"],
                "category": record["dept_id"],
                "warehouse_id": record["store_id"],
                "product_id": record["item_id"],
                "forecast_units": int(round(mean)),
                "forecast_mean": round(mean, 4),
                "median_units": round(ordered[2], 4),
                "lower_units": max(0, math.floor(lower)),
                "upper_units": math.ceil(upper),
                "interval_lower": round(lower, 4),
                "interval_upper": round(upper, 4),
                "safety_stock_units": math.ceil(max(0.0, upper - mean)),
                "distribution_quantiles": {
                    column: round(raw_quantiles[column], 4)
                    for column in artifact["quantile_columns"]
                },
            }
        )
    relative_widths = [
        (row["upper_units"] - row["lower_units"]) / max(1.0, row["forecast_mean"]) for row in rows
    ]
    max_relative_width = max(relative_widths, default=0.0)
    result = {
        "method": "global_lightgbm_tweedie_quantile_cqr",
        "model_version": artifact.get("model_version", "2.0.0-benchmark"),
        "scenario": "m5_sku_store",
        "inventory_kind": "not_available_in_m5",
        "deployment_scope": artifact.get(
            "deployment_scope",
            {"scope": "historical_benchmark_demonstration_only"},
        ),
        "lineage": {
            "source": "frozen_m5_global_artifact",
            "artifact_version": loaded["artifact_hash"],
            "schema_version": artifact["schema_version"],
            "training_target_weeks": artifact["training_target_weeks"],
            "calibration_target_weeks": artifact["calibration_target_weeks"],
            "runtime_origin_week": artifact["runtime_origin_week"],
        },
        "service_level": service_level,
        "interval_nominal_coverage": service_level,
        "coverage_caveat": artifact["caveat"],
        "data_time_range": artifact.get("data_time_range", {}),
        "horizon_weeks": int(horizon_weeks),
        "series_count": 1,
        "series": [
            {
                "product_id": record["item_id"],
                "warehouse_id": record["store_id"],
                "category": record["dept_id"],
                "selected_model": "global_lightgbm_tweedie_quantile_cqr",
                "mean_model": "global_lightgbm_tweedie",
                "quantile_model": "lightgbm_native_quantile_regression",
                "calibration": "CQR",
                "cqr_qhat": artifact["cqr_95_qhat"]
                if service_level == 0.95
                else artifact["cqr_90_qhat"],
            }
        ],
        "rows": rows,
        "risk_quantification": {
            "method": "model_quantile_interval_width",
            "max_relative_interval_width": round(max_relative_width, 4),
            "threshold": 0.5,
        },
        "risk_route": "stochastic" if max_relative_width >= 0.5 else "deterministic",
        "risk_threshold_relative_width": 0.5,
        "max_relative_interval_width": round(max_relative_width, 4),
    }
    return result


def global_sku_forecast(
    product_id: str,
    store_id: str,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
) -> dict[str, Any]:
    return json.loads(
        json.dumps(
            _final_forecast_cached(
                str(product_id),
                str(store_id),
                int(horizon_weeks),
                round(float(service_level), 6),
                _final_route_version(),
                _artifact_version(),
            ),
            allow_nan=False,
        )
    )


def _scenario_demands(rows: list[dict[str, Any]], count: int, seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    # A stratified shared rank preserves cross-horizon dependence and spans the model CDF.
    ranks = (np.arange(count, dtype=float) + 0.5) / count
    rng.shuffle(ranks)
    levels = np.array([0.025, 0.10, 0.50, 0.90, 0.95, 0.975])
    columns = ["q025", "q100", "q500", "q900", "q950", "q975"]
    scenario_matrix = np.zeros((count, len(rows)), dtype=float)
    for horizon, row in enumerate(rows):
        values = np.array([float(row["distribution_quantiles"][column]) for column in columns])
        interpolated = np.interp(
            ranks,
            levels,
            values,
            left=values[0],
            right=values[-1],
        )
        implied_mean = float(interpolated.mean())
        shift = float(row["forecast_mean"]) - implied_mean
        scenario_matrix[:, horizon] = np.maximum(0.0, np.rint(interpolated + shift))
    return [[int(value) for value in row] for row in scenario_matrix]


def _simulate_single_sku(
    orders: list[int],
    scenarios: list[list[int]],
    *,
    initial_inventory: int,
    capacity: int,
    lead_time_weeks: int,
    unit_purchase_cost: float,
    holding_cost_per_unit_week: float,
    stockout_cost_per_unit: float,
    fixed_order_cost: float,
) -> dict[str, Any]:
    results = []
    for demand in scenarios:
        inventory = int(initial_inventory)
        purchase = fixed = holding = shortage_cost = 0.0
        demand_total = sold_total = lost_total = inventory_total = capacity_violation = 0
        for period, value in enumerate(demand):
            quantity = int(orders[period])
            arrival = int(orders[period - lead_time_weeks]) if period >= lead_time_weeks else 0
            available = inventory + arrival
            sold = min(available, value)
            lost = value - sold
            inventory = available - sold
            purchase += quantity * unit_purchase_cost
            fixed += fixed_order_cost if quantity else 0.0
            holding += inventory * holding_cost_per_unit_week
            shortage_cost += lost * stockout_cost_per_unit
            demand_total += value
            sold_total += sold
            lost_total += lost
            inventory_total += inventory
            capacity_violation += max(0, inventory - capacity)
        results.append(
            {
                "cost": purchase + fixed + holding + shortage_cost,
                "purchase_cost": purchase,
                "fixed_order_cost": fixed,
                "holding_cost": holding,
                "shortage_cost": shortage_cost,
                "demand_units": demand_total,
                "sold_units": sold_total,
                "lost_units": lost_total,
                "fill_rate": 1.0 - lost_total / max(1, demand_total),
                "average_inventory": inventory_total / len(demand),
                "capacity_violation_units": capacity_violation,
            }
        )
    costs = np.array([row["cost"] for row in results], dtype=float)
    tail_count = max(1, math.ceil(0.10 * len(costs)))
    summary = {
        "scenarios": len(results),
        "expected_cost": float(costs.mean()),
        "empirical_cvar_90": float(np.sort(costs)[-tail_count:].mean()),
    }
    for field in (
        "purchase_cost",
        "fixed_order_cost",
        "holding_cost",
        "shortage_cost",
        "demand_units",
        "sold_units",
        "lost_units",
        "fill_rate",
        "average_inventory",
        "capacity_violation_units",
    ):
        summary[field] = float(np.mean([row[field] for row in results]))
    return summary


def _replenishment_cpsat(
    scenarios: list[list[int]],
    *,
    initial_inventory: int,
    capacity: int,
    budget: float,
    lead_time_weeks: int,
    moq: int,
    service_level: float,
    risk_weight: float,
    unit_purchase_cost: float,
    holding_cost_per_unit_week: float,
    stockout_cost_per_unit: float,
    fixed_order_cost: float,
    time_limit_seconds: float,
) -> dict[str, Any]:
    from ortools.sat.python import cp_model

    scenario_count = len(scenarios)
    horizon = len(scenarios[0])
    max_total = max(sum(row) for row in scenarios)
    bound = max(moq, max_total + moq)
    scale = 100
    purchase_cents = round(unit_purchase_cost * scale)
    fixed_cents = round(fixed_order_cost * scale)
    holding_cents = round(holding_cost_per_unit_week * scale)
    shortage_cents = round(stockout_cost_per_unit * scale)
    budget_cents = round(budget * scale)
    max_cost = max(
        1,
        horizon
        * (
            purchase_cents * bound
            + fixed_cents
            + holding_cents * (initial_inventory + horizon * bound)
        )
        + shortage_cents * max_total,
    )

    model = cp_model.CpModel()
    orders = []
    active = []
    purchase_terms = []
    for period in range(horizon):
        quantity = model.new_int_var(0, bound, f"order_{period}")
        flag = model.new_bool_var(f"order_active_{period}")
        model.add(quantity >= moq * flag)
        model.add(quantity <= bound * flag)
        if period + lead_time_weeks >= horizon:
            model.add(quantity == 0)
        orders.append(quantity)
        active.append(flag)
        purchase_terms.append(purchase_cents * quantity + fixed_cents * flag)
    model.add(sum(purchase_terms) <= budget_cents)

    costs = []
    guards: dict[int, str] = {}
    for scenario_index, demand in enumerate(scenarios):
        ending: list[Any] = []
        cost_terms = list(purchase_terms)
        lost_total = []
        for period in range(horizon):
            previous = initial_inventory if period == 0 else ending[-1]
            arrival = orders[period - lead_time_weeks] if period >= lead_time_weeks else 0
            available = previous + arrival
            stock = model.new_int_var(
                0,
                initial_inventory + horizon * bound,
                f"inventory_{scenario_index}_{period}",
            )
            lost = model.new_int_var(0, demand[period], f"lost_{scenario_index}_{period}")
            model.add(lost >= demand[period] - available)
            model.add(stock == available - demand[period] + lost)
            model.add(stock <= capacity)
            ending.append(stock)
            lost_total.append(lost)
            cost_terms.extend([holding_cents * stock, shortage_cents * lost])
        service_flag = model.new_bool_var(f"service_{scenario_index}")
        guards[service_flag.index] = f"service_level scenario={scenario_index}"
        allowed_lost = math.floor((1.0 - service_level) * sum(demand) + 1e-9)
        model.add(sum(lost_total) <= allowed_lost).only_enforce_if(service_flag)
        model.add_assumption(service_flag)
        cost = model.new_int_var(0, max_cost, f"cost_{scenario_index}")
        model.add(cost == sum(cost_terms))
        costs.append(cost)

    if risk_weight > 0 and scenario_count > 1:
        eta = model.new_int_var(0, max_cost, "cvar_var_90")
        excess = []
        for scenario_index, cost in enumerate(costs):
            z = model.new_int_var(0, max_cost, f"cvar_excess_{scenario_index}")
            model.add(z >= cost - eta)
            excess.append(z)
        risk_coefficient = round(risk_weight * 100)
        model.minimize(
            100 * sum(costs)
            + risk_coefficient * scenario_count * eta
            + 10 * risk_coefficient * sum(excess)
        )
    else:
        model.minimize(sum(costs))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = min(60.0, max(1.0, float(time_limit_seconds)))
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = 42
    status = solver.solve(model)
    name = solver.status_name(status)
    base = {
        "method": "global_sku_cp_sat_cvar"
        if scenario_count > 1 and risk_weight > 0
        else "global_sku_cp_sat",
        "scenario": "m5_sku_store_simulated_inventory",
        "status": name,
        "scenario_count": scenario_count,
        "risk_weight": risk_weight,
        "cvar_alpha": 0.90,
        "service_level": service_level,
    }
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        conflict = (
            solver.sufficient_assumptions_for_infeasibility()
            if status == cp_model.INFEASIBLE
            else []
        )
        return {
            **base,
            "error": "No verified feasible plan under the stated simulated constraints.",
            "conflict_core": [guards.get(index, str(index)) for index in conflict],
            "replanning_options": [
                "provide a higher simulated initial inventory or budget",
                "explicitly approve a lower service level or higher capacity",
            ],
        }
    quotas = [int(solver.value(variable)) for variable in orders]
    return {
        **base,
        "orders": quotas,
        "objective_scaled": int(round(solver.objective_value)),
        "best_bound_scaled": float(solver.best_objective_bound),
        "wall_time_seconds": float(solver.wall_time),
    }


def global_sku_replenish(
    product_id: str,
    store_id: str,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    risk_weight: float = 0.5,
    mode: str = "auto",
    scenario_count: int = 12,
    initial_inventory_units: int = -1,
    budget: float = -1.0,
    time_limit_seconds: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Forecast one M5 SKU-store and return a constraint-aware simulated plan."""
    if mode not in {"auto", "deterministic", "stochastic"}:
        raise ValueError("mode must be auto, deterministic, or stochastic")
    if not 0.0 <= float(risk_weight) <= 5.0:
        raise ValueError("risk_weight must be between 0 and 5")
    if not 2 <= int(scenario_count) <= 30:
        raise ValueError("scenario_count must be between 2 and 30")
    selected_mode = "deterministic" if mode in {"auto", "deterministic"} else "stochastic"
    if selected_mode == "deterministic":
        forecast = global_sku_forecast(
            product_id,
            store_id,
            horizon_weeks=horizon_weeks,
            service_level=service_level,
        )
        scenarios = [[max(0, int(round(row["forecast_mean"]))) for row in forecast["rows"]]]
        forecast_role = "final_unified_route"
    else:
        # Historical compatibility path. CVaR is never selected by the
        # simplified default route; it runs only when explicitly requested.
        forecast = json.loads(
            json.dumps(
                _forecast_cached(
                    str(product_id),
                    str(store_id),
                    int(horizon_weeks),
                    round(float(service_level), 6),
                    _artifact_version(),
                ),
                allow_nan=False,
            )
        )
        scenarios = _scenario_demands(forecast["rows"], int(scenario_count), seed)
        forecast_role = "historical_legacy_cqr_for_explicit_stochastic_mode"

    loaded = _load_artifact(_artifact_version())
    index = _validate_sku_request(loaded, str(product_id), str(store_id))
    price_values = loaded["state"]["price"][index].astype(float)
    finite_prices = price_values[np.isfinite(price_values)]
    if not len(finite_prices):
        raise ValueError("No historical M5 selling price is available for this series")
    retail_price = max(0.25, float(finite_prices[-1]))
    unit_purchase_cost = round(retail_price * 0.60, 4)
    holding_cost = round(retail_price * 0.0015, 6)
    stockout_cost = round(retail_price * 1.20, 4)
    fixed_order_cost = 100.0
    moq = 10
    lead_time_weeks = 1

    if int(initial_inventory_units) >= 0:
        initial_inventory = int(initial_inventory_units)
        inventory_basis = "user-provided simulated initial inventory"
    elif selected_mode == "deterministic":
        initial_inventory = int(math.ceil(scenarios[0][0]))
        inventory_basis = (
            "simulated initial inventory equals the rounded-up first-week "
            "final-route point forecast; M5 has no inventory quantity"
        )
    else:
        first_week_scenario = sorted(row[0] for row in scenarios)
        high_index = min(
            len(first_week_scenario) - 1,
            max(0, math.ceil(0.95 * len(first_week_scenario)) - 1),
        )
        initial_inventory = int(first_week_scenario[high_index])
        inventory_basis = (
            "simulated initial inventory equals the 95th percentile first-week "
            "scenario, covering lead-time demand; M5 has no inventory quantity"
        )
    capacity = int(
        initial_inventory
        + max(sum(row) for row in scenarios)
        + 2 * math.ceil(np.mean([sum(row) for row in scenarios]))
    )
    if float(budget) >= 0:
        budget_value = float(budget)
    else:
        maximum_units = max(
            moq,
            initial_inventory + max(sum(row) for row in scenarios),
        )
        budget_value = round(
            fixed_order_cost * horizon_weeks + unit_purchase_cost * maximum_units * 1.5,
            2,
        )

    solver = _replenishment_cpsat(
        scenarios,
        initial_inventory=initial_inventory,
        capacity=capacity,
        budget=budget_value,
        lead_time_weeks=lead_time_weeks,
        moq=moq,
        service_level=float(service_level),
        risk_weight=float(risk_weight) if selected_mode == "stochastic" else 0.0,
        unit_purchase_cost=unit_purchase_cost,
        holding_cost_per_unit_week=holding_cost,
        stockout_cost_per_unit=stockout_cost,
        fixed_order_cost=fixed_order_cost,
        time_limit_seconds=time_limit_seconds,
    )
    result = {
        **solver,
        "routing_mode": selected_mode,
        "forecast": forecast,
        "forecast_role": forecast_role,
        "model_name": forecast.get("model_name", "Global_LightGBM_Tweedie"),
        "route_version": forecast.get("route_version", "historical-v2.1"),
        "inventory_kind": "simulated",
        "inventory_basis": inventory_basis,
        "model_version": forecast["model_version"],
        "data_time_range": forecast["data_time_range"],
        "deployment_scope": forecast["deployment_scope"],
        "assumptions": {
            "retail_price_source": "latest historical M5 sell price as of the frozen origin",
            "unit_purchase_cost": unit_purchase_cost,
            "holding_cost_per_unit_week": holding_cost,
            "stockout_cost_per_unit": stockout_cost,
            "fixed_order_cost": fixed_order_cost,
            "moq_units": moq,
            "lead_time_weeks": lead_time_weeks,
            "initial_inventory_units": initial_inventory,
            "budget": budget_value,
            "capacity_units": capacity,
            "note": (
                "All inventory quantities and procurement constraints are explicit "
                "simulation assumptions; only demand history, calendar, and M5 price are observed."
            ),
            "production_status": (
                "historical benchmark demonstration only; never use simulated "
                "inventory and costs as a production purchase order"
            ),
        },
    }
    if "orders" in solver:
        result["plan"] = [
            {
                "product_id": product_id,
                "store_id": store_id,
                "week": period + 1,
                "order_units": quantity,
            }
            for period, quantity in enumerate(solver["orders"])
        ]
        optimization_metrics = _simulate_single_sku(
            solver["orders"],
            scenarios,
            initial_inventory=initial_inventory,
            capacity=capacity,
            lead_time_weeks=lead_time_weeks,
            unit_purchase_cost=unit_purchase_cost,
            holding_cost_per_unit_week=holding_cost,
            stockout_cost_per_unit=stockout_cost,
            fixed_order_cost=fixed_order_cost,
        )
        if selected_mode == "stochastic":
            validation_scenarios = _scenario_demands(
                forecast["rows"],
                max(20, int(scenario_count) * 2),
                seed + 1,
            )
            validation_label = (
                "Resampled historical model-quantile scenarios; not observed future M5 demand."
            )
        else:
            validation_scenarios = [
                [max(0, math.floor(row["interval_lower"])) for row in forecast["rows"]],
                scenarios[0],
                [max(0, math.ceil(row["interval_upper"])) for row in forecast["rows"]],
            ]
            validation_label = (
                "Conformal interval lower/point/upper stress scenarios; "
                "not independent observed demand."
            )
        validation_metrics = _simulate_single_sku(
            solver["orders"],
            validation_scenarios,
            initial_inventory=initial_inventory,
            capacity=capacity,
            lead_time_weeks=lead_time_weeks,
            unit_purchase_cost=unit_purchase_cost,
            holding_cost_per_unit_week=holding_cost,
            stockout_cost_per_unit=stockout_cost,
            fixed_order_cost=fixed_order_cost,
        )
        result["optimization_scenarios"] = optimization_metrics
        result[
            "independent_resampled_scenarios"
            if selected_mode == "stochastic"
            else "conformal_interval_bound_check"
        ] = validation_metrics
        service_level_met = optimization_metrics["fill_rate"] + 1e-9 >= float(service_level)
        total_purchase_cost = float(sum(solver["orders"]) * unit_purchase_cost)
        budget_violation = max(0.0, total_purchase_cost - budget_value)
        moq_violations = sum(1 for quantity in solver["orders"] if 0 < quantity < moq)
        lead_time_violations = sum(
            int(quantity) for quantity in solver["orders"][-lead_time_weeks:]
        )
        constraints_ok = (
            optimization_metrics["capacity_violation_units"] == 0
            and validation_metrics["capacity_violation_units"] == 0
            and budget_violation <= 1e-9
            and moq_violations == 0
            and lead_time_violations == 0
        )
        result["verification"] = {
            "status": ("passed" if constraints_ok else "failed"),
            "service_level_met_on_modeled_demand": service_level_met,
            "capacity_violation_units": optimization_metrics["capacity_violation_units"],
            "stress_capacity_violation_units": validation_metrics["capacity_violation_units"],
            "budget_violation_cost": round(budget_violation, 6),
            "moq_violation_lines": moq_violations,
            "lead_time_violation_units": lead_time_violations,
            "note": (
                f"{validation_label} All inventory values and business "
                "constraints are simulated benchmark assumptions."
            ),
        }
    return result
