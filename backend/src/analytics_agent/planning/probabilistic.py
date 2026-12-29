"""Rolling-origin model selection and held-out, horizon-specific residual calibration."""

import math
import statistics
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache

from analytics_agent.planning.data import load_demand_split, resolve_categories, resolve_warehouses
from analytics_agent.planning.forecast import (
    _MODEL_SPECS,
    _SEASONAL_MODEL_SPECS,
    _fit_model,
    _wape,
)
from analytics_agent.planning.lineage import dataset_identity

_CANDIDATE_MODELS = ["naive", "mean4", "seasonal_naive"] + [
    spec["name"] for spec in (*_MODEL_SPECS, *_SEASONAL_MODEL_SPECS)
]


def predict(values, model, horizon):
    if model == "naive":
        return [values[-1]] * horizon
    if model == "mean4":
        return [statistics.mean(values[-4:])] * horizon
    if model == "seasonal_naive":
        period = 52
        if len(values) < period:
            raise ValueError("seasonal_naive requires at least 52 observations")
        season = values[-period:]
        return [season[index % period] for index in range(horizon)]
    specs = (*_MODEL_SPECS, *_SEASONAL_MODEL_SPECS)
    spec = next(s for s in specs if s["name"] == model)
    return [max(0.0, float(x)) for x in _fit_model(values, spec).forecast(horizon)]


def _selection_origins(length, horizon, step=13):
    """Use multi-season rolling origins with a bounded fallback for short data."""
    minimum_history = 104
    latest_origin = length - horizon
    if latest_origin < minimum_history:
        start = max(12, length - 16)
        return list(range(start, length, 4))
    origins = list(range(minimum_history, latest_origin + 1, step))
    if origins[-1] != latest_origin:
        origins.append(latest_origin)
    return origins


def conformal_radius(errors, coverage):
    """Finite-sample order statistic. Return None when sample is insufficient."""
    values = sorted(abs(float(e)) for e in errors if math.isfinite(float(e)))
    rank = math.ceil((len(values) + 1) * coverage)
    return values[rank - 1] if 1 <= rank <= len(values) else None


def _group(rows):
    out = defaultdict(list)
    for row in rows:
        out[(row["category"], row["warehouse_id"])].append(row)
    return {k: sorted(v, key=lambda x: x["week_start"]) for k, v in out.items()}


@lru_cache(maxsize=16)
def _calibrate(scenario, version, horizon):
    train = _group(load_demand_split("train", scenario))
    validation = _group(load_demand_split("validation", scenario))
    fits = {}
    pooled = defaultdict(list)
    for key, rows in train.items():
        tr = [float(r["demand_units"]) for r in rows]
        va = [float(r["demand_units"]) for r in validation.get(key, [])]
        if len(tr) < 12 or not va:
            continue
        scores = {}
        # Model selection uses train only; validation is reserved for calibration.
        origins = _selection_origins(len(tr), horizon)
        for name in _CANDIDATE_MODELS:
            obs, pred = [], []
            try:
                for origin in origins:
                    actual = tr[origin : origin + horizon]
                    if len(actual) < horizon:
                        continue
                    obs.extend(actual)
                    pred.extend(predict(tr[:origin], name, len(actual)))
                scores[name] = _wape(obs, pred)
            except Exception:
                continue
        selected = min(scores, key=lambda m: (scores[m], m))
        all_values = tr + va
        scale = max(1.0, statistics.mean(tr))
        paths = []
        # Every second origin keeps every horizon bucket large enough for 95%
        # conformal calibration while limiting repeated seasonal fits.
        for origin in range(len(tr), len(all_values), 2):
            actual = all_values[origin : origin + horizon]
            predicted = predict(all_values[:origin], selected, len(actual))
            errors = [(a - p) / scale for a, p in zip(actual, predicted)]
            paths.append(errors)
            for h, e in enumerate(errors, 1):
                pooled[h].append(e)
        fits[key] = (selected, scores, all_values, scale, paths, validation[key][-1])
    return fits, dict(pooled)


def probability_forecast(
    category="", warehouse="", horizon_weeks=4, service_level=0.95, scenario="actual"
):
    horizon = int(horizon_weeks)
    if not 1 <= horizon <= 12 or not 0.5 <= service_level < 1:
        raise ValueError("horizon 1–12 and service_level [0.5, 1) required")
    identity = dataset_identity(scenario)
    fits, pooled = _calibrate(scenario, identity["dataset_version"], horizon)
    cats, warehouses = (
        resolve_categories(category, scenario),
        resolve_warehouses(warehouse, scenario),
    )
    rows, metadata = [], []
    for key, (model, scores, values, scale, paths, last) in sorted(fits.items()):
        if key[0] not in cats or key[1] not in warehouses:
            continue
        predictions = predict(values, model, horizon)
        metadata.append(
            {
                "category": key[0],
                "warehouse_id": key[1],
                "selected_model": model,
                "rolling_wape": scores[model],
                "model_scores": scores,
                "residual_scale": scale,
                "normalized_residual_paths": paths,
            }
        )
        for h, p in enumerate(predictions, 1):
            errors = pooled.get(h, [])
            radius = conformal_radius(errors, service_level)
            width = radius * scale if radius is not None else None
            rows.append(
                {
                    "week_start": (
                        date.fromisoformat(last["week_start"]) + timedelta(weeks=h)
                    ).isoformat(),
                    "category": key[0],
                    "category_name_zh": last["category_name_zh"],
                    "warehouse_id": key[1],
                    "warehouse_name": last["warehouse_name"],
                    "forecast_units": round(p),
                    "forecast_mean": round(p, 2),
                    "lower_units": max(0, math.floor(p - width)) if width is not None else None,
                    "upper_units": math.ceil(p + width) if width is not None else None,
                    "safety_stock_units": math.ceil(width) if width is not None else None,
                    "calibration_n": len(errors),
                }
            )
    if not rows:
        raise ValueError("No forecast series available")
    uncertainty = max(
        (
            (r["upper_units"] - r["lower_units"]) / max(1, r["forecast_units"])
            if r["upper_units"] is not None
            else float("inf")
        )
        for r in rows
    )
    return {
        "method": "rolling_ets_conformal",
        "scenario": scenario,
        "lineage": identity,
        "service_level": service_level,
        "interval_nominal_coverage": service_level,
        "coverage_caveat": "Pooled normalized rolling residuals; temporal/cross-series dependence prevents unconditional finite-sample coverage guarantee.",
        "horizon_weeks": horizon,
        "series_count": len(metadata),
        "series": metadata,
        "rows": rows,
        "candidate_models": _CANDIDATE_MODELS,
        "risk_route": "stochastic" if uncertainty >= 0.5 else "deterministic",
        "risk_threshold_relative_width": 0.5,
        "max_relative_interval_width": round(uncertainty, 4)
        if math.isfinite(uncertainty)
        else None,
    }
