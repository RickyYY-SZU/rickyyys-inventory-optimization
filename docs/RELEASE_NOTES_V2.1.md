# v2.1.0-benchmark release notes

This release freezes the offline V2.1 benchmark and Agent integration. It does not add V2.2 or change any model after evaluation.

## Highlights

- Three datasets are evaluated independently: M5, Retail Transactions and Stocks, and FreshRetailNet-50K.
- M5 global SKU × store WAPE for the product-hierarchy model D is `0.397592`, versus `0.471529` for Naive and `0.419382` for Mean4. D's CQR interval coverage is `95.73%`; the CQR calibration increment is zero, so CQR is not claimed as a gain.
- Retail V2.1 internal model selection uses targets 1–18 for fitting and 19–22 for selection. L1 is excluded by the ±25% Bias gate; Tweedie is selected with internal Bias `3.06%`.
- The retrospective weeks 43–46 result is `WAPE 1.5230`, `Bias +1.24%`; it is not a new untouched external test set.
- Leakage-free cold-start protocols and three regression tests are included. KNN improves over the division curve in the whole-category-unseen protocol but does not dominate in the seen-category protocol.
- FreshRetailNet LightGBM observed-sales WAPE is `0.3481` versus `0.3660` for the seven-day mean; severe-stockout WAPE remains `0.8782`.
- V2.1 inventory evaluation covers three stores and 36 products. Aggregate Fill Rate is `95.92%` with zero MOQ/budget/capacity violations in the shared evaluation; current high initial stock makes zero ordering optimal for the CP-SAT variants.
- Agent integration adds version `2.1.0-benchmark`, observed M5 time range, calibrated 0.90/0.95 service levels, infeasible conflict diagnostics and explicit benchmark-only scope.

## Validation

- V2.1 targeted integration tests: `9 passed`.
- Full unit suite: `310 passed` (seven existing dependency deprecation warnings).
- V2.1 protocol checks: 6/6 passed.
- V2 original review archive is preserved and its SHA-256 remains `1f6d27a0c8704cd6a5cba07309a9f96e90d705f94ecf5f290b9af4b988fa0ad5`.

## Assets

- `benchmarks/archives/inventory-forecasting-v2.1-review.7z`
- `benchmarks/archives/inventory-forecasting-v2.1-review.7z.sha256`
- `benchmarks/archives/inventory-forecasting-v2-review.7z`
- Frozen model artifact: `data-planning-global/m5_sku_store_v2_1/`

## Boundaries

- M5 contains no real inventory quantity or procurement parameters; all replenishment quantities are simulated.
- FreshRetailNet has no latent-demand label; observed sales under stockouts are not true demand.
- Retail Stocks attributes are anonymous and demand is sparse; weeks 43–46 were already inspected in V2.
- This is a historical benchmark release, not a production purchase-order system.
