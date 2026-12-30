import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "product_selection"))

from analytics_agent.planning.product_routes import (  # noqa: E402
    resolve_product_model,
)
from product_routing_core import (  # noqa: E402
    apply_product_policy,
    choose_product_routes,
    evaluate_policies,
)


def sample_validation() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_id": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "target": [1.0, 2.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0],
            "default": [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            "accurate": [1.0, 2.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "overforecast": [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        }
    )


def test_product_route_selects_accurate_model_and_falls_back_on_sparse_data():
    validation = sample_validation()
    routes = choose_product_routes(
        validation,
        product_column="product_id",
        target_column="target",
        candidate_columns={
            "Default": "default",
            "Accurate": "accurate",
            "Overforecast": "overforecast",
        },
        default_model="Default",
        min_rows=4,
        min_nonzero=2,
    )
    assert routes["A"]["selected_model"] == "Accurate"
    assert routes["A"]["fallback"] is False
    assert routes["B"]["selected_model"] == "Default"
    assert routes["B"]["fallback"] is True
    assert routes["B"]["fallback_reason"] == ("nonzero_targets_below_2")


def test_product_policy_uses_fallback_per_product_and_evaluates_point_metrics():
    validation = sample_validation()
    candidates = {
        "Default": "default",
        "Accurate": "accurate",
        "Overforecast": "overforecast",
    }
    routes = choose_product_routes(
        validation,
        product_column="product_id",
        target_column="target",
        candidate_columns=candidates,
        default_model="Default",
        min_rows=4,
        min_nonzero=2,
    )
    test = pd.DataFrame(
        {
            "product_id": ["A", "A", "B", "B"],
            "target": [1.0, 2.0, 1.0, 1.0],
            "default": [1.5, 1.5, 1.0, 1.0],
            "accurate": [1.0, 2.0, 0.0, 0.0],
            "overforecast": [4.0, 4.0, 4.0, 4.0],
        }
    )
    predictions, models, fallback = apply_product_policy(
        test,
        product_column="product_id",
        candidate_columns=candidates,
        routes=routes,
        default_model="Default",
    )
    assert np.allclose(predictions, [1.0, 2.0, 1.0, 1.0])
    assert models == ["Accurate", "Accurate", "Default", "Default"]
    assert fallback == [False, False, True, True]
    evaluation = evaluate_policies(
        test,
        product_column="product_id",
        target_column="target",
        candidate_columns=candidates,
        routes=routes,
        default_model="Default",
    )
    assert evaluation["product_level"]["wape"] < evaluation["dataset_level"]["wape"]
    assert evaluation["rows_using_product_route"] == 2
    assert evaluation["rows_using_dataset_fallback"] == 2


def test_product_routing_artifacts_keep_dataset_route_as_default():
    manifest = json.loads(
        (ROOT / "data-planning-global" / "product_level_routes.json").read_text(encoding="utf-8")
    )
    assert manifest["mode"] == "experimental_overlay"
    assert manifest["default_policy"] == "dataset_level"
    assert set(manifest["datasets"]) == {
        "M5",
        "Retail Stocks",
        "FreshRetailNet-50K",
    }
    assert manifest["promotion_guard"]["default_agent_route_changed"] is False
    assert manifest["promotion_guard"]["default_inventory_route_changed"] is False
    assert (ROOT / "docs" / "PRODUCT_VS_DATASET_SELECTION_REPORT.md").exists()
    assert (ROOT / "docs" / "PRODUCT_VS_DATASET_SELECTION_REPORT.pdf").exists()


def test_runtime_product_route_resolver_supports_overrides_and_fallback():
    manifest = json.loads(
        (ROOT / "data-planning-global" / "product_level_routes.json").read_text(encoding="utf-8")
    )
    m5 = manifest["datasets"]["M5"]
    override_id = next(
        product_id for product_id, route in m5["routes"].items() if not route["fallback"]
    )
    resolved = resolve_product_model("M5", override_id)
    assert resolved["override_applied"] is True
    assert resolved["selected_model"] == m5["routes"][override_id]["selected_model"]
    disabled = resolve_product_model("M5", override_id, allow_override=False)
    assert disabled["selected_model"] == m5["default_model"]
    assert disabled["fallback"] is True
    unknown = resolve_product_model("M5", "__unknown_product__")
    assert unknown["selected_model"] == m5["default_model"]
    assert unknown["fallback_reason"] == ("product_not_in_validation_route")
