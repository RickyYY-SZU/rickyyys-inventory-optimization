# Changelog

The application package version remains `0.4.0`; experiment release tags record the benchmark state independently.

## Experimental product-level routing comparison — 2026-12-30

- Added a product-level routing overlay that pools validation targets across
  stores and falls back to the frozen dataset-level model when evidence is
  insufficient.
- Compared dataset-level and product-level routes on M5, Retail Stocks and
  FreshRetailNet-50K using the existing approved candidates only.
- Added six visual comparisons and a separate Markdown/PDF report:
  `docs/PRODUCT_VS_DATASET_SELECTION_REPORT.*`.
- Kept the item-level route experimental because WAPE did not improve across
  all datasets; Agent and inventory default routes remain dataset-level.

## Final forecasting documentation cleanup — 2026-12-29

- Replaced the mixed final overview with one formal prediction report:
  `docs/FORECASTING_FINAL_REPORT.md` and `.pdf`.
- Structured the report around datasets, model principles, experiment design,
  point forecasts, cold start, interval calibration and conclusions.
- Added 13 purpose-built Chinese figures covering the dataset matrix, time
  splits, every point-forecast comparison, Bias gates, FreshRetailNet
  stockout strata, both cold-start protocols and all interval comparisons.
- Archived V1, V2, V2.1, V2.1.1 and V2.1.2 reports plus duplicate report figures
  under `docs/archive/`, preserving all source, metrics, configs and test records.
- Updated README, experiment index, report builders and archived Markdown links
  for the new locations. Inventory reports, inventory figures and Agent docs
  remain in their original locations.

## v2.1.2-final-simplified — 2026-12-29

- Froze the default forecasting route to Naive, Mean4/Mean7, ETS, TSB, Global LightGBM Tweedie and KNN + product attributes.
- Added one shared validation policy: `|Bias| <= 25%`, then a predeclared WAPE/Bias/RMSE composite score.
- M5 unified validation selected **ETS** and residual Conformal; Retail Stocks selected **Global LightGBM Tweedie** with Quantile/CQR; FreshRetailNet received the single matrix-required Tweedie supplement.
- Preserved all historical Croston, SBA, LightGBM L1/L2/Poisson, Hurdle, Newsvendor, Stochastic CP-SAT and CVaR source and results as non-default archives.
- Routed the existing Agent through `final_forecast_routes.json`; default replenishment is now Deterministic CP-SAT and explicit stochastic mode is the historical CVaR compatibility path.
- Re-ran the six unchanged inventory scenarios from the final route without retraining forecasts.
- Added the unified Chinese report with 10 PNG/PDF visual comparisons and rendered A4 PDF.
- Fixed existing Ruff format/lint and Mypy failures; full unit suite passes with `318 passed`.
- Canonicalized text checksums to Git LF while preserving a compatible verifier, fixing Windows/Linux CI hash drift.

## v2.1.0-benchmark — 2026-12-28

- Integrated the three independent datasets: M5, Retail Transactions and Stocks, and FreshRetailNet-50K.
- Added M5 global SKU × store direct 1–4 week forecasting, LightGBM quantile regression and CQR.
- Fixed cold-start history-mask leakage, future price/cost leakage and candidate-set time leakage.
- Added exact history scenario tests, counterfactual future mutation tests, category-unseen and SKU-unseen protocols, and KNN similarity forecasting.
- Added Zero, Croston, SBA, TSB, LightGBM L1/L2/Poisson/Tweedie and two-stage Hurdle comparisons.
- Added multi-store constrained inventory closed-loop ablations and feasible Newsvendor/Base-stock projections.
- Added versioned M5 Agent artifacts, 0.90/0.95 service levels, infeasible-conflict diagnostics and benchmark-only boundaries.
- Archived V2 and V2.1 review packages, metrics, figures, logs and code diffs.

## v2.1.1-inventory-benchmark — 2026-12-29

- Added deterministic CP-SAT scenario validation without retraining forecasting models.
- Added normal, low, high, tight-budget, tight-capacity and independent +50% demand scenarios.
- Compared against the existing constrained Base-stock and No-reorder diagnostic under identical initial stock, costs, demand and constraints.
- Preserved CVaR and all previous V2.1 source code, metrics and version records.
- Added a single comprehensive visual report covering all frozen M5, Retail Stocks, FreshRetailNet, probability, cold-start, sensitivity and inventory comparisons with 16 PNG/PDF figures.
- Added the printable 15-page A4 PDF version and a reproducible Markdown-to-PDF build script.

## v2.0 — 2026-12-28

- Added weekly demand benchmark, seasonal ETS candidates, Conformal calibration and risk routing.
- Added stochastic CP-SAT with CVaR, shared orders, hard constraints and independent simulation.
- Added initial Retail Stocks and FreshRetailNet audit/preprocessing modules.
- Preserved the original M5 30 department × store experiment alongside a new global SKU × store experiment.
- V2 cold-start metrics were later invalidated by the V2.1 leakage regression and remain only as an audit trail.

## v1.0

- Initial Analytics Agent with FastAPI, LangGraph ReAct tools, SQL execution guards, Vega-Lite charts and simulated inventory planning.
- Added exponential smoothing candidates, rolling model selection and deterministic CP-SAT planning.
- Historical documentation is preserved in `docs/archive/v1/V1_README.md` and `docs/archive/v1/V1_ADVANCED_UPGRADE.md`.
