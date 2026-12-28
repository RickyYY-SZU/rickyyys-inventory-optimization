from __future__ import annotations

import copy
import math
import warnings
from collections import defaultdict
from datetime import date, timedelta
from statistics import NormalDist
from typing import Any

from analytics_agent.planning.data import (
    filter_rows,
    load_demand_split,
    resolve_categories,
    resolve_warehouses,
)

_MODEL_SPECS = (
    {"name": "ses", "trend": None, "damped_trend": False},
    {"name": "holt_additive", "trend": "add", "damped_trend": False},
    {"name": "holt_damped", "trend": "add", "damped_trend": True},
)
_SEASONAL_MODEL_SPECS = (
    {
        "name": "holt_winters_additive",
        "trend": "add",
        "damped_trend": True,
        "seasonal": "add",
        "seasonal_periods": 52,
    },
    {
        "name": "holt_winters_multiplicative",
        "trend": "add",
        "damped_trend": True,
        "seasonal": "mul",
        "seasonal_periods": 52,
    },
)
_FORECAST_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _wape(actual: list[float], predicted: list[float]) -> float:
    denominator = sum(abs(value) for value in actual)
    if denominator <= 0:
        return sum(abs(a - p) for a, p in zip(actual, predicted, strict=False)) / max(
            len(actual), 1
        )
    return sum(abs(a - p) for a, p in zip(actual, predicted, strict=False)) / denominator


def _fit_model(values: list[float], spec: dict[str, Any]):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seasonal = spec.get("seasonal")
        seasonal_periods = spec.get("seasonal_periods")
        if seasonal and seasonal_periods and len(values) < seasonal_periods * 2:
            raise ValueError(
                f"{spec['name']} requires at least {seasonal_periods * 2} observations"
            )
        model = ExponentialSmoothing(
            values,
            trend=spec["trend"],
            damped_trend=spec["damped_trend"],
            seasonal=seasonal,
            seasonal_periods=seasonal_periods if seasonal else None,
            initialization_method="estimated",
        )
        return model.fit(optimized=True, remove_bias=True)


def _choose_model(train_values: list[float], validation_values: list[float]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    errors: list[str] = []
    for spec in _MODEL_SPECS:
        try:
            fit = _fit_model(train_values, spec)
            predicted = [max(0.0, float(value)) for value in fit.forecast(len(validation_values))]
            candidates.append(
                {
                    **spec,
                    "validation_wape": _wape(validation_values, predicted),
                }
            )
        except Exception as exc:
            errors.append(f"{spec['name']}: {exc}")
    if not candidates:
        raise ValueError("所有 ETS 模型均拟合失败：" + "; ".join(errors))
    return min(candidates, key=lambda item: (item["validation_wape"], item["name"]))


def _series_key(row: dict[str, Any]) -> tuple[str, str]:
    return row["category"], row["warehouse_id"]


def forecast_demand(
    category: str | list[str] | None = None,
    warehouse: str | list[str] | None = None,
    horizon_weeks: int = 4,
    service_level: float = 0.95,
    scenario: str = "actual",
) -> dict[str, Any]:
    horizon = max(1, min(int(horizon_weeks), 12))
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level 必须大于等于 0.5 且小于 1")

    categories = resolve_categories(category, scenario)
    warehouse_ids = resolve_warehouses(warehouse, scenario)
    from analytics_agent.planning.lineage import dataset_identity

    cache_key = (
        dataset_identity(scenario)["dataset_version"],
        tuple(categories),
        tuple(warehouse_ids),
        horizon,
        round(float(service_level), 6),
        scenario,
    )
    if cache_key in _FORECAST_CACHE:
        return copy.deepcopy(_FORECAST_CACHE[cache_key])

    train_rows = filter_rows(load_demand_split("train", scenario), categories, warehouse_ids)
    validation_rows = filter_rows(
        load_demand_split("validation", scenario), categories, warehouse_ids
    )
    if not train_rows or not validation_rows:
        raise ValueError("所选品类和仓库没有可用的训练或验证数据")

    train_by_series: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    validation_by_series: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        train_by_series[_series_key(row)].append(row)
    for row in validation_rows:
        validation_by_series[_series_key(row)].append(row)

    z_score = NormalDist().inv_cdf(service_level)
    output_rows: list[dict[str, Any]] = []
    series_metadata: list[dict[str, Any]] = []
    for key in sorted(train_by_series):
        train_series = sorted(train_by_series[key], key=lambda row: row["week_start"])
        validation_series = sorted(
            validation_by_series.get(key, []), key=lambda row: row["week_start"]
        )
        if len(train_series) < 8 or not validation_series:
            continue

        train_values = [float(row["demand_units"]) for row in train_series]
        validation_values = [float(row["demand_units"]) for row in validation_series]
        selected = _choose_model(train_values, validation_values)

        all_series = sorted(
            train_series + validation_series,
            key=lambda row: row["week_start"],
        )
        fit = _fit_model(
            [float(row["demand_units"]) for row in all_series],
            selected,
        )
        forecast_values = [max(0.0, float(value)) for value in fit.forecast(horizon)]
        residuals = [float(value) for value in fit.resid if math.isfinite(float(value))]
        residual_std = (
            math.sqrt(sum(value * value for value in residuals) / max(len(residuals) - 1, 1))
            if residuals
            else 0.0
        )
        safety_stock = math.ceil(z_score * residual_std)
        interval_width = z_score * residual_std
        last_week = date.fromisoformat(all_series[-1]["week_start"])
        category_id, warehouse_id = key
        category_name = all_series[-1]["category_name_zh"]
        warehouse_name = all_series[-1]["warehouse_name"]
        series_metadata.append(
            {
                "category": category_id,
                "category_name_zh": category_name,
                "warehouse_id": warehouse_id,
                "warehouse_name": warehouse_name,
                "selected_model": selected["name"],
                "validation_wape": round(selected["validation_wape"], 4),
                "residual_std": round(residual_std, 3),
                "safety_stock_units": safety_stock,
            }
        )
        for step, value in enumerate(forecast_values, start=1):
            output_rows.append(
                {
                    "week_start": (last_week + timedelta(weeks=step)).isoformat(),
                    "category": category_id,
                    "category_name_zh": category_name,
                    "warehouse_id": warehouse_id,
                    "warehouse_name": warehouse_name,
                    "forecast_units": int(round(value)),
                    "forecast_mean": round(value, 2),
                    "lower_units": max(0, int(math.floor(value - interval_width))),
                    "upper_units": max(0, int(math.ceil(value + interval_width))),
                    "safety_stock_units": safety_stock,
                }
            )

    if not output_rows:
        raise ValueError("所选条件没有足够的 ETS 训练数据")
    result = {
        "method": "statsmodels_ets",
        "scenario": scenario,
        "model_selection": "validation_wape",
        "candidate_models": [spec["name"] for spec in _MODEL_SPECS],
        "service_level": service_level,
        "horizon_weeks": horizon,
        "series_count": len(series_metadata),
        "series": series_metadata,
        "rows": output_rows,
    }
    _FORECAST_CACHE[cache_key] = copy.deepcopy(result)
    return result
