# Experiment traceability index

Every number used in the README is traceable to a frozen artifact below.

| Claim | Frozen source |
|---|---|
| Final simplified M5/Retail/FreshRetailNet candidate selection | `benchmarks/final_selection/*_selection_metrics.json` |
| Final M5 ETS residual Conformal before/after coverage and width | `benchmarks/final_selection/m5_selection_metrics.json` -> `uncertainty` |
| Final Retail Tweedie/CQR and cold-start 0/1/2/4-week results | `benchmarks/final_selection/retail_selection_metrics.json` |
| Final FreshRetailNet Tweedie supplement | `benchmarks/final_selection/frn_selection_metrics.json` |
| Final unified route consumed by the Agent | `data-planning-global/final_forecast_routes.json` |
| Final six-scenario CP-SAT/Base-stock/No-reorder comparison | `benchmarks/final_selection/inventory/metrics.json` |
| Final forecasting report (13 charts) and PDF | `docs/FORECASTING_FINAL_REPORT.md`, `docs/FORECASTING_FINAL_REPORT.pdf`, `benchmarks/final_selection/forecasting_final_figures/` |
| Dataset-level vs product-level selection experiment | `docs/PRODUCT_VS_DATASET_SELECTION_REPORT.md`, `benchmarks/product_selection/*_product_routing_metrics.json`, `data-planning-global/product_level_routes.json` |
| M5 global Naive/Mean4/B/C/D/E WAPE | `benchmarks/m5_sku_store/global_forecast_metrics.json` → `overall` |
| M5 global CQR coverage, width and Interval Score | `benchmarks/m5_sku_store/global_forecast_metrics.json` → `probabilistic.intervals_95` |
| Retail Stocks A–E WAPE, Bias and rolling windows | `benchmarks/retail_stocks/ordinary_metrics.json` |
| V2 leakage-affected cold-start labels | `benchmarks/retail_stocks/cold_start_metrics.json`; marked invalid in `docs/archive/v2.1/FORECASTING_V2.1_REPORT.md` |
| V2.1 seen-category and whole-category cold-start metrics | `benchmarks/v21/retail_stocks/cold_start_v21_metrics.json` |
| Internal 19–22 model selection and retrospective 43–46 results | `benchmarks/v21/retail_stocks/demand_v21_metrics.json`, `selected_model.json` |
| Retail quantile regression, CQR and frequency strata | `benchmarks/v21/retail_stocks/probability_v21_metrics.json` |
| V2.1 multi-store optimizer/forecaster ablations | `benchmarks/v21/retail_stocks/inventory_closed_loop_v21_metrics.json` |
| Final deterministic CP-SAT engineering scenarios | `benchmarks/inventory_scenarios/metrics.json`, `scenario_comparison.csv` and `REPORT.md` |
| All 16 visual experiment comparisons | `docs/archive/v2.1.1/ALL_COMPARISON_REPORT.md`, `docs/archive/v2.1.1/comparison_report/figures/` and `chart_manifest.json` |
| FreshRetailNet observed-sales WAPE and stockout strata | `benchmarks/frn50k/stockout_metrics.json` |
| V2 historical M5 risk-aware inventory result | `docs/archive/v2/M5_REPORT.md`, `benchmarks/m5/optimization_comparison.json` |
| Paired cluster-bootstrap intervals | `benchmarks/BOOTSTRAP_ANALYSIS.json` |
| V2 13 protocol checks | `benchmarks/PROTOCOL_CHECKS.json` |
| V2.1 6 protocol checks | `benchmarks/v21/V21_PROTOCOL_CHECKS.json` |
| V2.1 310-test report | `docs/archive/v2.1/test-results/v2.1-unit-tests.txt` and `benchmarks/AGENT_INTEGRATION_CHECKS.json` |
| Frozen V2/V2.1 review packages | `benchmarks/archives/*.7z`, `*.sha256` |

The V2 cold-start result is deliberately retained but **must not be cited as effective performance**. V2.1 uses exact history masks, as-of-origin inventory fields and candidate filtering verified by counterfactual future-mutation tests.
