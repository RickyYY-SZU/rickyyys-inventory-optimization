# v2.1.2-final-simplified

This release freezes the simplified forecasting and inventory route without
deleting V1, V2, V2.1 or V2.1.1 evidence.

## Final route

- M5: ETS with validation residual Conformal intervals.
- Retail Stocks: Global LightGBM Tweedie with Quantile/CQR; KNN + product
  attributes for Zero-shot and 1/2/4-week Few-shot cold start.
- FreshRetailNet-50K: Global LightGBM Tweedie for observed normalized sales and
  stockout-stratified robustness.
- Inventory: Deterministic CP-SAT primary; constrained Base-stock baseline;
  No-reorder diagnostic.

## Frozen evidence

- M5 validation selected ETS: WAPE `0.432698`, Bias `-1.55%`; retrospective
  test WAPE `0.394072`.
- M5 residual Conformal coverage improved from `83.77%` to `95.49%`, while
  mean width increased from `11.16` to `15.58`. Interval Score worsened.
- Retail Stocks selected Tweedie with validation Bias `+3.06%`; retrospective
  WAPE `1.5230`. CQR adjustment is zero and is reported as no increment.
- FreshRetailNet Tweedie retrospective WAPE is `0.350879`, versus `0.366020`
  for Mean7. Severe-stockout WAPE remains `0.865719`.
- All six inventory scenarios returned `OPTIMAL`; capacity, budget and MOQ
  violations are zero.

## Agent behavior

- `sku_demand_forecast` consumes the frozen final route and returns the selected
  model, validation evidence, calibrated interval and benchmark boundary.
- `sku_inventory_plan(mode="auto")` selects Deterministic CP-SAT.
- `mode="stochastic"` remains available as an explicit historical CVaR path.

## Validation

- full unit suite: `318 passed, 8 warnings`
- MCP transport integration tests: `6 passed, 4 warnings`
- Ruff lint: passed
- Ruff format check: passed
- Mypy: no issues in 60 source files
- frontend TypeScript/Vite build: passed; ESLint `0 errors, 8 warnings`
- cross-platform checksum verification: Git-LF canonical text hashes with
  compatibility for historical CRLF manifests

The historical unified overview is archived at
`docs/archive/v2.1.2/FINAL_MODEL_REVIEW_REPORT.pdf`. The current formal
prediction report is `docs/FORECASTING_FINAL_REPORT.pdf`.
