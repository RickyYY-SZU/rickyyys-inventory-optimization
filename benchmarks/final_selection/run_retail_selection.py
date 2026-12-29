"""Create the final Retail Stocks route from frozen V2.1 evidence.

No model is retrained. Historical candidates that are outside the approved
simplified route remain available in the V2.1 files but are excluded here.
"""

from __future__ import annotations

import json
from pathlib import Path

from selection_policy import (
    BIAS_GATE,
    CANDIDATE_MATRIX,
    choose_model,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
RETAIL = ROOT / "v21" / "retail_stocks"

CANDIDATES = CANDIDATE_MATRIX["Retail Stocks"]
SOURCE_NAMES = {
    "Naive": "Naive",
    "Mean4": "Mean4",
    "ETS": "SES",
    "TSB": "TSB",
    "Global_LightGBM_Tweedie": "LGBM_Tweedie",
}


def clean(value):
    if isinstance(value, float):
        return round(value, 6)
    return value


def main() -> None:
    demand = json.loads((RETAIL / "demand_v21_metrics.json").read_text(encoding="utf-8"))
    probability = json.loads((RETAIL / "probability_v21_metrics.json").read_text(encoding="utf-8"))
    cold_start = json.loads((RETAIL / "cold_start_v21_metrics.json").read_text(encoding="utf-8"))

    validation = {}
    retrospective = {}
    for final_name, source_name in SOURCE_NAMES.items():
        validation[final_name] = {
            **demand["internal_validation"][source_name],
            "source_candidate": source_name,
        }
        retrospective[final_name] = {
            **demand["retrospective_final_window"][source_name],
            "source_candidate": source_name,
        }

    selected, eligible, scores = choose_model(validation, CANDIDATES)

    protocols = {}
    for protocol_name, protocol in cold_start["protocols"].items():
        baseline_name = (
            "F_category_curve_baseline"
            if protocol_name == "seen_category_unseen_sku"
            else "F_division_curve_baseline"
        )
        protocols[protocol_name] = {
            "description": protocol["protocol_description"],
            "isolation": protocol["isolation"],
            "counts": protocol["counts"],
            "knn_overall": protocol["test"]["K_knn_similarity"],
            "baseline_overall": protocol["test"][baseline_name],
            "knn_by_history": {
                str(history): protocol["test_by_history"][str(history)]["K_knn_similarity"]
                for history in (0, 1, 2, 4)
            },
            "baseline_by_history": {
                str(history): protocol["test_by_history"][str(history)][baseline_name]
                for history in (0, 1, 2, 4)
            },
            "uncertainty": protocol["uncertainty"],
        }

    result = {
        "version": "final-simplified-selection",
        "seed": demand["seed"],
        "dataset": "Retail Transactions and Stocks Data",
        "selection_scope": (
            "dataset-level temporal rolling validation; global LightGBM "
            "and TSB share one model across product-store rows"
        ),
        "candidate_models": list(CANDIDATES),
        "source_mapping": SOURCE_NAMES,
        "selection_protocol": {
            **demand["selection_protocol"],
            "candidate_restriction": (
                "Only the five approved final-line candidates are eligible. "
                "Croston, SBA, L1, L2, Poisson, Hurdle and Zero remain "
                "historical evidence only."
            ),
            "selection_source": ("benchmarks/v21/retail_stocks/demand_v21_metrics.json"),
        },
        "internal_validation": validation,
        "bias_gate": BIAS_GATE,
        "eligible_models": eligible,
        "selection_scores": scores,
        "selected_model": selected,
        "selected_basis": (
            f"{selected} has the lowest predeclared composite score among "
            "the approved candidates passing the 25% Bias gate."
        ),
        "retrospective_final_window": retrospective,
        "uncertainty": {
            "point_model": probability["protocol"]["point_model_from_internal_selection"],
            "interval_95": probability["overall"]["interval_95"],
            "cqr_qhat_95": probability["protocol"]["cqr_qhat_95"],
            "residual_conformal_qhat_95": probability["protocol"]["residual_conformal_qhat_95"],
            "cqr_increment": (
                "none (qhat=0)" if probability["protocol"]["cqr_qhat_95"] == 0.0 else None
            ),
            "source": ("benchmarks/v21/retail_stocks/probability_v21_metrics.json"),
        },
        "cold_start": {
            "selected_method": "KNN + 商品属性",
            "selected_candidate": "K_knn_similarity",
            "history_scenarios": [0, 1, 2, 4],
            "protocols": protocols,
            "selection_basis": (
                "KNN similarity is the approved cold-start point model. "
                "The baseline comparison is retained so limited or negative "
                "gains are not hidden."
            ),
            "source": ("benchmarks/v21/retail_stocks/cold_start_v21_metrics.json"),
        },
        "limitations": [
            "Weeks 43-46 were already inspected in V2 and are retrospective.",
            "Tweedie still has WAPE above the Zero diagnostic baseline.",
            "KNN does not beat the category/division curve in every protocol.",
            "CQR adds no interval-width or coverage gain for the selected Tweedie point model.",
        ],
    }
    (OUT / "retail_selection_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "internal_validation": {
                    name: {key: clean(validation[name][key]) for key in ("wape", "rmse", "bias")}
                    for name in CANDIDATES
                },
                "eligible_models": eligible,
                "selection_scores": scores,
                "selected_model": selected,
                "retrospective_selected": retrospective[selected],
                "uncertainty": result["uncertainty"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
