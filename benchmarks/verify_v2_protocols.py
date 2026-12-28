"""Machine-check data semantics and time/product isolation for V2 experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent
RETAIL = ROOT / "retail_stocks"
FRN = ROOT / "frn50k"
PANEL = (RETAIL / "prepared" / "weekly_panel.parquet").as_posix()
DAILY = (RETAIL / "prepared" / "inventory_daily.parquet").as_posix()


def check(name: str, condition: bool, evidence):
    return {"check": name, "passed": bool(condition), "evidence": evidence}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    con = duckdb.connect()
    checks = []

    daily = con.execute(
        f"""
        select
            count(*) as rows,
            count(*) filter (where raw_qty_on_hand < 0) as raw_negative,
            count(*) filter (where negative_qty_flag = 1) as flagged_negative,
            count(*) filter (where clean_qty_on_hand < 0) as clean_negative,
            min(clean_qty_on_hand) as min_clean,
            count(*) filter (where zero_qty_flag = 1) as zero_rows,
            count(*) filter (where clean_unit_cost_price is null) as null_clean_cost
        from read_parquet('{DAILY}')
        """
    ).fetchdf().to_dict(orient="records")[0]
    checks.append(
        check(
            "negative_inventory_is_retained_and_flagged",
            int(daily["raw_negative"]) == int(daily["flagged_negative"]) > 0
            and int(daily["clean_negative"]) == 0,
            daily,
        )
    )

    panel = con.execute(
        f"""
        select
            count(*) as rows,
            count(distinct (product_no, store_id, week_index)) as distinct_keys,
            count(distinct (product_no, store_id)) as pairs,
            count(*) filter (
                where sales_present = 0
                  and not (
                      inventory_days = 7
                      and positive_inventory_days = 7
                  )
                  and target_gross_units_known is not null
            ) as unknown_filled_value,
            count(*) filter (
                where sales_present = 0
                  and target_gross_units_known = 0
                  and not (
                      inventory_days = 7
                      and positive_inventory_days = 7
                  )
            ) as zero_without_full_positive_coverage,
            count(*) filter (
                where sales_present = 0
                  and target_gross_units_known is null
                  and target_gross_units_uncensored is not null
            ) as inconsistent_uncensored
        from read_parquet('{PANEL}')
        """
    ).fetchdf().to_dict(orient="records")[0]
    checks.append(
        check(
            "weekly_panel_unique_cohort",
            int(panel["rows"]) == int(panel["distinct_keys"])
            and int(panel["pairs"]) == 11097,
            panel,
        )
    )
    checks.append(
        check(
            "missing_or_stockout_records_are_not_filled_as_zero",
            int(panel["unknown_filled_value"]) == 0
            and int(panel["zero_without_full_positive_coverage"]) == 0
            and int(panel["inconsistent_uncensored"]) == 0,
            panel,
        )
    )

    ordinary = read_json(RETAIL / "ordinary_metrics.json")
    ordinary_windows = ordinary["windows"]
    checks.append(
        check(
            "ordinary_forecast_time_ordering",
            all(
                window["train_target_cutoff_week"] < window["test_weeks"][0]
                for window in ordinary_windows
            )
            and ordinary["seed"] == 42,
            ordinary_windows,
        )
    )

    cold = read_json(RETAIL / "cold_start_metrics.json")
    isolation = cold["isolation_checks"]
    ranges = isolation["target_week_ranges"]
    checks.append(
        check(
            "cold_start_product_and_group_isolation",
            not any(isolation["product_overlap"].values())
            and not any(isolation["product_subcategory_group_overlap"].values()),
            isolation,
        )
    )
    checks.append(
        check(
            "cold_start_time_block_isolation",
            ranges["train"][1] < ranges["calibration"][0]
            and ranges["calibration"][1] < ranges["test"][0],
            ranges,
        )
    )

    quantile = read_json(RETAIL / "quantile_cqr_metrics.json")
    quantile_windows = quantile["rolling_windows"]
    checks.append(
        check(
            "quantile_fit_calibration_test_isolation",
            all(
                window["train_target_cutoff"] < window["calibration_weeks"][0]
                and window["calibration_weeks"][1] < window["test_weeks"][0]
                for window in quantile_windows
            )
            and quantile["seed"] == 42,
            [
                {
                    "train_end": window["train_target_cutoff"],
                    "calibration": window["calibration_weeks"],
                    "test": window["test_weeks"],
                }
                for window in quantile_windows
            ],
        )
    )

    frn = read_json(FRN / "stockout_metrics.json")
    frn_protocol = frn["protocol"]
    checks.append(
        check(
            "frn_observed_sales_not_relabelled_as_latent_demand",
            frn_protocol["latent_demand_label"] is False
            and frn_protocol["future_stockout_feature"] is False
            and frn_protocol["test_stockout_usage"]
            == "evaluation stratification only",
            {
                "target": frn_protocol["target"],
                "latent_demand_label": frn_protocol["latent_demand_label"],
                "future_stockout_feature": frn_protocol["future_stockout_feature"],
            },
        )
    )

    inventory = read_json(RETAIL / "inventory_strategy_metrics.json")
    scenario_design = inventory["scenario_design"]
    optimization_blocks = set(scenario_design["optimization"]["base_blocks"])
    evaluation_blocks = set(scenario_design["evaluation"]["base_blocks"])
    solver = inventory["baseline"]["solver_metadata"]
    constrained_policies = [
        "Deterministic_CP_SAT",
        "Stochastic_CP_SAT",
        "Stochastic_CP_SAT_CVaR",
    ]
    checks.append(
        check(
            "inventory_optimization_and_evaluation_blocks_are_disjoint",
            optimization_blocks.isdisjoint(evaluation_blocks)
            and max(optimization_blocks) < min(evaluation_blocks),
            scenario_design,
        )
    )
    checks.append(
        check(
            "inventory_cpsat_constraints_hold_in_evaluation",
            all(
                inventory["baseline"]["policies"][policy][
                    "capacity_violation_units"
                ]
                == 0
                and inventory["baseline"]["policies"][policy][
                    "budget_violation"
                ]
                == 0
                and inventory["baseline"]["policies"][policy][
                    "moq_violation_lines"
                ]
                == 0
                for policy in constrained_policies
            )
            and all(
                solver[policy]["status"] in {"OPTIMAL", "FEASIBLE"}
                for policy in constrained_policies
            ),
            {
                policy: {
                    "status": solver[policy]["status"],
                    "fill_rate": inventory["baseline"]["policies"][policy][
                        "fill_rate"
                    ],
                    "constraint_violations": {
                        "capacity": inventory["baseline"]["policies"][policy][
                            "capacity_violation_units"
                        ],
                        "budget": inventory["baseline"]["policies"][policy][
                            "budget_violation"
                        ],
                        "moq_lines": inventory["baseline"]["policies"][policy][
                            "moq_violation_lines"
                        ],
                    },
                }
                for policy in constrained_policies
            },
        )
    )

    m5 = read_json(ROOT / "m5_sku_store" / "global_forecast_metrics.json")
    m5_protocol = m5["protocol"]
    checks.append(
        check(
            "m5_global_train_calibration_test_isolation",
            m5_protocol["train_target_weeks"][1]
            < m5_protocol["calibration_target_weeks"][0]
            and m5_protocol["calibration_target_weeks"][1]
            < m5_protocol["test_target_weeks"][0]
            and m5_protocol["selected_series"] == 1750,
            {
                "train": m5_protocol["train_target_weeks"],
                "calibration": m5_protocol["calibration_target_weeks"],
                "test": m5_protocol["test_target_weeks"],
                "selected_series": m5_protocol["selected_series"],
            },
        )
    )
    artifact_root = Path(m5["agent_artifact"]["path"])
    checksum_path = artifact_root / "checksums.json"
    checksum_valid = False
    checksum_evidence = {"artifact_root": artifact_root.as_posix()}
    if checksum_path.exists():
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
        mismatches = []
        for relative, expected in checksums.items():
            file_path = artifact_root / relative
            actual = (
                hashlib.sha256(file_path.read_bytes()).hexdigest()
                if file_path.exists()
                else None
            )
            if actual != expected:
                mismatches.append(relative)
        checksum_valid = not mismatches
        checksum_evidence["file_count"] = len(checksums)
        checksum_evidence["mismatches"] = mismatches
    checks.append(
        check(
            "m5_agent_artifact_checksums_verified",
            checksum_valid,
            checksum_evidence,
        )
    )

    agent = read_json(ROOT / "AGENT_INTEGRATION_CHECKS.json")
    chain = agent["end_to_end_tool_chain"]
    checks.append(
        check(
            "agent_sku_forecast_to_replenishment_e2e",
            agent["passed"]
            and agent["compatibility"]["existing_tools_preserved"]
            and chain["solver_status"] in {"OPTIMAL", "FEASIBLE"}
            and chain["verification"]["status"] == "passed"
            and "simulation assumptions"
            in chain["assumptions"]["note"],
            {
                "pytest": agent["pytest"],
                "input": chain["input"],
                "forecast_method": chain["forecast_method"],
                "solver_status": chain["solver_status"],
                "plan": chain["plan"],
                "verification": chain["verification"],
                "assumptions_are_explicit": "simulation assumptions"
                in chain["assumptions"]["note"],
            },
        )
    )

    result = {
        "passed": all(item["passed"] for item in checks),
        "check_count": len(checks),
        "checks": checks,
    }
    (ROOT / "PROTOCOL_CHECKS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
