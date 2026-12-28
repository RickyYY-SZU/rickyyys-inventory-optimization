import sys
from pathlib import Path

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))
import run_cold_start_v21 as cold  # noqa: E402


def test_exact_history_masks_keep_one_two_and_four_week_blocks() -> None:
    frame = pd.DataFrame(
        {
            "product_no": ["P1"] * 4,
            "store_id": ["S1"] * 4,
            "origin_week": [10] * 4,
            "history_weeks": [0, 1, 2, 4],
            "horizon": [1] * 4,
            "target_age": [1, 2, 3, 5],
            "target_week": [11] * 4,
        }
    )
    weeks = list(range(1, 12))
    panel = pd.DataFrame(
        {
            "product_no": "P1",
            "store_id": "S1",
            "week_index": weeks,
            "observed_sales": [float(week) for week in weeks],
            "target_uncensored": [float(week) for week in weeks],
            "inventory_days": 7,
            "positive_days": 7,
        }
    )
    result = cold.attach_target_and_history(frame, panel)
    by_history = result.set_index("history_weeks")
    assert by_history.loc[0, "history_known_count"] == 0
    assert np.isnan(by_history.loc[0, "history_mean"])
    assert by_history.loc[1, "history_known_count"] == 1
    assert by_history.loc[1, "history_total"] == 10
    assert by_history.loc[1, "history_mean"] == 10
    assert by_history.loc[2, "history_known_count"] == 2
    assert by_history.loc[2, "history_total"] == 19
    assert by_history.loc[2, "history_mean"] == 9.5
    assert by_history.loc[4, "history_known_count"] == 4
    assert by_history.loc[4, "history_total"] == 34
    assert by_history.loc[4, "history_mean"] == 8.5


def test_future_mutation_does_not_change_asof_features_or_candidates() -> None:
    frame = pd.DataFrame(
        {
            "product_no": ["P1", "P2"],
            "store_id": ["S1", "S1"],
            "origin_week": [10, 10],
        }
    )
    rows = []
    for week in range(1, 13):
        rows.append(
            {
                "product_no": "P1",
                "store_id": "S1",
                "week_index": week,
                "product_description": f"known-{week}",
                "product_division": "Division",
                "product_category": "Category",
                "product_subcategory": "Subcategory",
                "product_segment": "Segment",
                "supplier": "Vendor",
                "avg_unit_selling_price": 100.0 + week,
                "avg_unit_cost_price": 50.0 + week,
            }
        )
    # P2's first inventory record is after the origin and must never become a candidate.
    rows.append(
        {
            "product_no": "P2",
            "store_id": "S1",
            "week_index": 11,
            "product_description": "future-product",
            "product_division": "Division",
            "product_category": "Category",
            "product_subcategory": "Subcategory",
            "product_segment": "Segment",
            "supplier": "Vendor",
            "avg_unit_selling_price": 999.0,
            "avg_unit_cost_price": 499.0,
        }
    )
    inventory = pd.DataFrame(rows)
    before = cold.attach_asof_inventory(frame, inventory)
    assert list(before["product_no"]) == ["P1"]
    assert before.loc[0, "price_last"] == 110.0

    mutated = inventory.copy()
    future = mutated["week_index"] > 10
    mutated.loc[future, "avg_unit_selling_price"] = 99_999.0
    mutated.loc[future, "avg_unit_cost_price"] = 88_888.0
    mutated.loc[future, "product_description"] = "tampered-future"
    mutated.loc[future, "product_division"] = "Future Division"
    mutated.loc[future, "supplier"] = "Future Vendor"
    after = cold.attach_asof_inventory(frame, mutated)
    pd.testing.assert_frame_equal(before, after)


def test_group_split_uses_unique_groups() -> None:
    mapping = cold.group_split(
        pd.Series(["A", "A", "B", "B", "C", "C", "D", "D"]),
        seed=42,
        proportions=(0.5, 0.75),
    )
    assert len(mapping) == 4
    assert set(mapping.values()) == {"train", "calibration", "test"}
