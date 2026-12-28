"""Machine checks for V2.1 leakage fixes, model selection, and integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
WORKSPACE = BENCH.parent


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(name, passed, evidence):
    return {"check": name, "passed": bool(passed), "evidence": evidence}


def main():
    cold = read(HERE / "retail_stocks" / "cold_start_v21_metrics.json")
    demand = read(HERE / "retail_stocks" / "demand_v21_metrics.json")
    probability = read(HERE / "retail_stocks" / "probability_v21_metrics.json")
    inventory = read(
        HERE / "retail_stocks" / "inventory_closed_loop_v21_metrics.json"
    )
    agent = read(BENCH / "AGENT_INTEGRATION_CHECKS.json")
    checks = []

    protocol_evidence = {}
    for name, payload in cold["protocols"].items():
        isolation = payload["isolation"]
        protocol_evidence[name] = {
            "product_overlap": isolation["product_overlap"],
            "group_overlap": isolation["group_overlap"],
            "target_week_ranges": isolation["target_week_ranges"],
        }
    checks.append(
        check(
            "cold_start_exact_history_and_group_time_isolation",
            cold["invalidates_v2_cold_results"]
            and cold["protocols"]["seen_category_unseen_sku"]["counts"][
                "test_products"
            ]
            > 0
            and cold["protocols"]["whole_category_unseen"]["counts"][
                "test_products"
            ]
            > 0
            and all(
                not any(item["product_overlap"].values())
                and not any(item["group_overlap"].values())
                and item["target_week_ranges"]["train"][1]
                < item["target_week_ranges"]["test"][0]
                for item in protocol_evidence.values()
            ),
            protocol_evidence,
        )
    )

    selected = read(HERE / "retail_stocks" / "selected_model.json")
    internal = demand["internal_validation"]
    eligible = demand["bias_gate_eligible_models"]
    checks.append(
        check(
            "demand_model_selection_uses_internal_validation_and_bias_gate",
            demand["selection_protocol"]["training_targets"]
            == [1, 18]
            and demand["selection_protocol"]["internal_validation_targets"]
            == [19, 22]
            and "already inspected" in demand["selection_protocol"]["final_window_warning"]
            and selected["selected_model"] == "LGBM_Tweedie"
            and "LGBM_L1" not in eligible
            and abs(internal["LGBM_L1"]["bias"]) > demand["bias_gate"]
            and abs(internal[selected["selected_model"]]["bias"])
            <= demand["bias_gate"]
            and selected["unconstrained_selected_model"] == "LGBM_L1",
            {
                "selected": selected["selected_model"],
                "unconstrained_selected": selected[
                    "unconstrained_selected_model"
                ],
                "eligible": eligible,
                "L1_internal_bias": internal["LGBM_L1"]["bias"],
                "Tweedie_internal_bias": internal["LGBM_Tweedie"]["bias"],
                "retrospective_warning": demand["selection_protocol"][
                    "final_window_warning"
                ],
            },
        )
    )

    protocol = probability["protocol"]
    checks.append(
        check(
            "probability_train_calibration_test_time_isolation",
            protocol["training_target_weeks"][1]
            < protocol["calibration_target_weeks"][0]
            and protocol["calibration_target_weeks"][1]
            < protocol["test_target_weeks"][0]
            and "CQR is not forced" in " ".join(probability["limitations"])
            and set(probability["by_history_frequency"])
            == {"intermittent_lt_0p1", "low_0p1_to_0p3", "regular_ge_0p3"},
            {
                "training": protocol["training_target_weeks"],
                "calibration": protocol["calibration_target_weeks"],
                "test": protocol["test_target_weeks"],
                "coverage_by_frequency": {
                    key: value["interval_95"]["cqr"]["empirical_coverage"]
                    for key, value in probability["by_history_frequency"].items()
                },
            },
        )
    )

    baseline = inventory["baseline"]
    cp_names = [
        "Deterministic_CP_SAT",
        "Stochastic_CP_SAT",
        "Stochastic_CP_SAT_CVaR",
    ]
    cp_ok = True
    cp_evidence = {}
    for name in cp_names:
        payload = baseline["optimizers_fixed_forecast"][name]
        metric = payload.get("evaluation_scenarios")
        status = payload.get("solver", {}).get("status")
        cp_ok &= (
            status in {"OPTIMAL", "FEASIBLE"}
            and metric is not None
            and metric["capacity_violation_units"] == 0
            and metric["budget_violation_cost"] == 0
            and metric["moq_violation_lines"] == 0
        )
        cp_evidence[name] = {
            "status": status,
            "evaluation": metric,
        }
    classical_ok = True
    for name in ("Constrained_Newsvendor", "Constrained_BaseStock"):
        payload = baseline["optimizers_fixed_forecast"][name]
        metric = payload["evaluation_scenarios"]
        classical_ok &= (
            payload["projection"]["feasible"]
            and metric["capacity_violation_units"] == 0
            and metric["budget_violation_cost"] == 0
            and metric["moq_violation_lines"] == 0
        )
    checks.append(
        check(
            "inventory_multi_store_fair_loop_and_feasible_classical_policies",
            len(inventory["selection"]["stores"]) >= 3
            and inventory["selection"]["pair_count"] >= 30
            and cp_ok
            and classical_ok
            and len(baseline["forecasters_fixed_optimizer"]) == 3
            and len(inventory["sensitivity"]) >= 5,
            {
                "stores": inventory["selection"]["stores"],
                "pair_count": inventory["selection"]["pair_count"],
                "cp": cp_evidence,
                "classical_constraints_zero": classical_ok,
                "forecaster_ablations": list(
                    baseline["forecasters_fixed_optimizer"]
                ),
                "sensitivity_count": len(inventory["sensitivity"]),
            },
        )
    )

    checks.append(
        check(
            "agent_v21_version_range_service_and_infeasible_handling",
            agent["passed"]
            and agent["v21_model_management"]["model_version"]
            == "2.1.0-benchmark"
            and agent["v21_model_management"]["data_time_range"][
                "observed_start"
            ]
            == "2011-01-29"
            and agent["v21_model_management"]["service_level_90_nominal"]
            == 0.90
            and agent["v21_model_management"]["infeasible_status"]
            == "INFEASIBLE"
            and bool(
                agent["v21_model_management"]["infeasible_conflict_core"]
            )
            and agent["end_to_end_tool_chain"]["verification"]["status"]
            == "passed",
            agent["v21_model_management"],
        )
    )

    v2_archive = WORKSPACE / "benchmarks" / "archives" / "inventory-forecasting-v2-review.7z"
    if not v2_archive.exists():
        v2_archive = WORKSPACE / "inventory-forecasting-v2-review.7z"
    expected_v2 = (
        "1f6d27a0c8704cd6a5cba07309a9f96e90d705f94ecf5f290b9af4b988fa0ad5"
    )
    checks.append(
        check(
            "v2_original_archive_preserved",
            v2_archive.exists() and sha256(v2_archive) == expected_v2,
            {
                "path": v2_archive.as_posix(),
                "sha256": sha256(v2_archive) if v2_archive.exists() else None,
                "expected": expected_v2,
            },
        )
    )

    output = {
        "passed": all(item["passed"] for item in checks),
        "check_count": len(checks),
        "checks": checks,
    }
    (HERE / "V21_PROTOCOL_CHECKS.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
