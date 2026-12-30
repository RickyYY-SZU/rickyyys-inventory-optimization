# Benchmark and experiment archive

This directory contains the frozen V1/V2/V2.1 experiment records for the inventory optimization Agent. Raw large datasets are intentionally excluded. Dataset provenance, official download routes, licenses, local SHA-256 values and audit reports are documented in [`datasets/README.md`](datasets/README.md).

## Version boundaries

| Version | Location | Status |
|---|---|---|
| V1 | `docs/archive/v1/` | Preserved historical record |
| V2 | `m5/`, `retail_stocks/` (V2 outputs), `frn50k/`, `docs/archive/v2/`, `archives/inventory-forecasting-v2-review.7z` | Frozen |
| V2.1 | `v21/`, `docs/archive/v2.1/`, `archives/inventory-forecasting-v2.1-review.7z` | Frozen release candidate |
| Final inventory supplement | `inventory_scenarios/` | Post-freeze engineering scenario validation; no forecast retraining |
| Final simplified route | `final_selection/`, `../data-planning-global/final_forecast_routes.json` | Frozen default: five forecast families, unified validation selection, deterministic CP-SAT |
| Product routing overlay | `product_selection/`, `../data-planning-global/product_level_routes.json` | Experimental; no change to default Agent or inventory routes |

The V2 cold-start results are explicitly marked **invalid for effective claims** because `history_weeks > 0` overwrote one/two-week histories with the four-week block and used non-as-of price/cost fields. They remain in the repository only as the leakage-fix audit trail. The replacement experiment is under `v21/retail_stocks/cold_start_v21_metrics.json`.

## Dataset-specific experiment map

| Dataset | Independent experimental role | Main entry points |
|---|---|---|
| M5 | Long-horizon demand and annual seasonality; original 30 department × store series and new 1,750 SKU × store series | `docs/archive/v2/M5_REPORT.md`, `m5/run_forecast_benchmark.py`, `m5_sku_store/global_forecast_metrics.json` |
| Retail Transactions and Stocks | Product-attribute prediction, simulated cold start, quantile/CQR, and constrained inventory decisions | `retail_stocks/run_ordinary_forecast.py`, `retail_stocks/run_cold_start.py`, `v21/retail_stocks/` |
| FreshRetailNet-50K | Short-horizon observed-sales prediction under stockout censoring | `frn50k/run_stockout_forecast.py`, `frn50k/stockout_metrics.json` |

The three datasets are **not pooled**. Each experiment uses independently documented splits, features, targets and evaluation assumptions.

## Frozen result files

- `metrics.json`: combined V2 metrics.
- `v21/metrics_v21.json`: combined V2.1 metrics and preserved V2 reference.
- `PROTOCOL_CHECKS.json`: 13 V2 data/leakage/protocol checks.
- `v21/V21_PROTOCOL_CHECKS.json`: 6 V2.1 leakage, model-selection, inventory and Agent checks.
- `BOOTSTRAP_ANALYSIS.json`: paired cluster-bootstrap comparisons.
- `AGENT_INTEGRATION_CHECKS.json`: V2.1 Agent version, service-level, infeasible-case and end-to-end checks.
- `docs/archive/v2/FORECASTING_V2_REPORT.md` and `docs/archive/v2.1/FORECASTING_V2.1_REPORT.md`: full historical reports.
- `docs/archive/v2/figures/` and `docs/archive/v2.1/figures/`: archived PNG and PDF figures generated from frozen metrics.
- `experiment_logs/` and `experiment_run_log.jsonl`: V2 run logs.
- `v21/diffs/`: unified V2 → V2.1 code diffs.
- `inventory_scenarios/REPORT.md`, `metrics.json`, CSV and PNG/PDF charts: final engineering inventory scenarios using the frozen V2.1 forecast.
- `final_selection/m5_selection_metrics.json`: M5 ETS selection and residual Conformal calibration.
- `final_selection/retail_selection_metrics.json`: Retail Stocks Tweedie selection, CQR and cold-start evidence.
- `final_selection/frn_selection_metrics.json`: the single matrix-required Tweedie supplement.
- `final_selection/inventory/metrics.json`: the six frozen scenarios using the final selected Retail forecast.
- `final_selection/figures/`: 10 PNG/PDF charts used by the unified final report.
- `docs/archive/v2.1.1/comparison_report/figures/`: all 16 archived cross-experiment comparison figures; narrative in `docs/archive/v2.1.1/ALL_COMPARISON_REPORT.md`.
- `archives/`: exact frozen review packages and SHA-256 files; neither package contains raw datasets or full intermediate panels.

## Reproduce without changing the frozen release

Use a fresh environment and obtain raw datasets according to `datasets/README.md`.

```bash
uv sync --locked

python benchmarks/retail_stocks/build_panel.py
python benchmarks/retail_stocks/run_ordinary_forecast.py
python benchmarks/retail_stocks/run_quantile_cqr.py
python benchmarks/retail_stocks/run_inventory_policies.py
python benchmarks/frn50k/run_stockout_forecast.py
python benchmarks/m5_sku_store/run_m5_sku_store.py

python benchmarks/v21/retail_stocks/run_cold_start_v21.py
python -m pytest benchmarks/v21/retail_stocks/tests/test_cold_start_v21.py -q
python benchmarks/v21/retail_stocks/run_demand_models_v21.py
python benchmarks/v21/retail_stocks/run_probability_v21.py
python benchmarks/v21/retail_stocks/run_inventory_closed_loop_v21.py
python benchmarks/v21/prepare_agent_artifact_v21.py
python benchmarks/verify_agent_integration.py
python benchmarks/v21/verify_v21_protocols.py
python benchmarks/inventory_scenarios/run_inventory_scenario_experiment.py
python benchmarks/inventory_scenarios/build_report.py
python benchmarks/build_all_comparison_report.py
python benchmarks/build_all_comparison_report_pdf.py

python benchmarks/final_selection/run_m5_selection.py
python benchmarks/final_selection/run_retail_selection.py
python benchmarks/final_selection/run_frn_selection.py
python benchmarks/final_selection/build_final_routes.py
python benchmarks/final_selection/run_final_inventory_scenarios.py
python benchmarks/final_selection/build_final_report.py
python benchmarks/final_selection/build_forecasting_final_figures.py
python benchmarks/final_selection/build_forecasting_final_report.py
```

The scripts write to their own benchmark directories. The release workflow only archives existing frozen outputs; it does not retrain or tune models.

## Explicit limitations

- Weeks 43–46 in Retail Stocks were already inspected during V2. V2.1 uses them only as a retrospective evaluation after model selection on internal weeks 19–22.
- CQR is reported without forcing an improvement. In the M5 and Retail V2.1 point-window checks the CQR adjustment was zero.
- FreshRetailNet-50K has no latent-demand label. Missing/stockout observations are never relabelled as true demand.
- M5 contains no real inventory quantity, MOQ, procurement cost, lead time or warehouse capacity. Agent replenishment for M5 is a historical benchmark simulation, not a production purchase order.
- Retail Stocks has real inventory quantities but anonymous attributes, sparse demand and incomplete open intervals. Its inventory simulation parameters beyond observed initial stock are explicit assumptions.
