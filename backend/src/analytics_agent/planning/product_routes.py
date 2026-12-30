"""Experimental product-level routing overlay for frozen dataset routes."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROUTE_PATH = PROJECT_ROOT / "data-planning-global" / "product_level_routes.json"
ROUTE_SCHEMA = "product-level-routes/1.0"


def route_path() -> Path:
    configured = os.environ.get("ANALYTICS_PRODUCT_ROUTE_PATH", "")
    if configured:
        return Path(configured).expanduser().resolve()
    return DEFAULT_ROUTE_PATH


@lru_cache(maxsize=4)
def _load_routes(path_text: str) -> dict[str, Any]:
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"Product routing manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != ROUTE_SCHEMA:
        raise ValueError("Unsupported product routing manifest schema")
    if manifest.get("mode") != "experimental_overlay":
        raise ValueError("Product routing manifest must remain experimental")
    if manifest.get("default_policy") != "dataset_level":
        raise ValueError("Dataset-level routing must stay the default policy")
    return manifest


def product_route_manifest() -> dict[str, Any]:
    return _load_routes(str(route_path().resolve()))


def resolve_product_model(
    dataset: str,
    product_id: str,
    *,
    allow_override: bool = True,
) -> dict[str, Any]:
    """Resolve the effective model for one product without changing defaults.

    ``allow_override=False`` always returns the frozen dataset-level model.
    Unknown products and fallback routes also resolve to the dataset default.
    """
    manifest = product_route_manifest()
    dataset_routes = manifest["datasets"].get(dataset)
    if dataset_routes is None:
        raise ValueError(f"Product routing dataset is unavailable: {dataset}")
    default_model = str(dataset_routes["default_model"])
    product = dataset_routes["routes"].get(str(product_id))
    if product is None:
        return {
            "dataset": dataset,
            "product_id": str(product_id),
            "default_model": default_model,
            "selected_model": default_model,
            "override_applied": False,
            "fallback": True,
            "fallback_reason": "product_not_in_validation_route",
            "mode": manifest["mode"],
        }
    if not allow_override or product["fallback"]:
        return {
            "dataset": dataset,
            "product_id": str(product_id),
            "default_model": default_model,
            "selected_model": default_model,
            "override_applied": False,
            "fallback": True,
            "fallback_reason": product.get("fallback_reason") or "override_disabled",
            "mode": manifest["mode"],
        }
    return {
        "dataset": dataset,
        "product_id": str(product_id),
        "default_model": default_model,
        "selected_model": str(product["selected_model"]),
        "override_applied": True,
        "fallback": False,
        "fallback_reason": None,
        "validation_rows": product["validation_rows"],
        "validation_nonzero_targets": product["validation_nonzero_targets"],
        "selection_scores": product["selection_scores"],
        "mode": manifest["mode"],
    }
