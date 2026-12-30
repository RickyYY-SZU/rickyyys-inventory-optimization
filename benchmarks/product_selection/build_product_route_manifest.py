"""Build the combined experimental product-level routing manifest."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OUT = REPO / "data-planning-global" / "product_level_routes.json"


def load(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def compact_routes(routes: dict):
    compact = {}
    for product_id, row in routes.items():
        compact[str(product_id)] = {
            "selected_model": row["selected_model"],
            "fallback": row["fallback"],
            "fallback_reason": row["fallback_reason"],
            "validation_rows": row["validation_rows"],
            "validation_nonzero_targets": row["validation_nonzero_targets"],
            "eligible_models": row["eligible_models"],
            "selection_scores": row["selection_scores"],
        }
    return compact


def main() -> None:
    m5 = load("m5_product_routing_metrics.json")
    retail = load("retail_product_routing_metrics.json")
    frn = load("frn_product_routing_metrics.json")
    manifest = {
        "schema_version": "product-level-routes/1.0",
        "version": "product-routing-experiment-1.0",
        "mode": "experimental_overlay",
        "default_policy": "dataset_level",
        "routing_unit": "product-level across all stores",
        "selection_rule": {
            "bias_gate": "abs(product validation Bias) <= 0.25",
            "score": ("0.5*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)"),
            "fallback": (
                "Use the frozen dataset-level model when validation "
                "evidence is insufficient or no model passes the gate."
            ),
        },
        "datasets": {
            "M5": {
                "default_model": m5["protocol"]["dataset_default_model"],
                "candidates": m5["protocol"]["candidates"],
                "route_summary": m5["route_summary"],
                "evaluation": m5["evaluation"],
                "routes": compact_routes(m5["routes"]),
            },
            "Retail Stocks": {
                "default_model": retail["protocol"]["dataset_default_model"],
                "candidates": list(retail["protocol"]["source_candidates"]),
                "route_summary": retail["route_summary"],
                "evaluation": retail["evaluation"],
                "routes": compact_routes(retail["routes"]),
            },
            "FreshRetailNet-50K": {
                "default_model": frn["protocol"]["dataset_default_model"],
                "candidates": frn["protocol"]["candidates"],
                "route_summary": frn["route_summary"],
                "evaluation": frn["evaluation"],
                "routes": compact_routes(frn["routes"]),
            },
        },
        "promotion_guard": {
            "default_agent_route_changed": False,
            "default_inventory_route_changed": False,
            "interval_recalibration_completed": False,
            "reason": (
                "Product routing does not improve WAPE on all datasets and "
                "retains RMSE/Bias tradeoffs. It is an experimental overlay, "
                "not a replacement for the frozen dataset-level route."
            ),
        },
    }
    OUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": OUT.relative_to(REPO).as_posix(),
                "datasets": {
                    name: value["route_summary"] for name, value in manifest["datasets"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
