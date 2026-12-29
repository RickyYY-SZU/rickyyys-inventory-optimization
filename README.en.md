# Risk-aware Analytics & Inventory Optimization Agent

[中文 README](README.md) · [V2.1 report](docs/FORECASTING_V2.1_REPORT.md) · [Experiment index](docs/EXPERIMENT_INDEX.md) · [Dataset provenance](benchmarks/datasets/README.md)

[Comprehensive visual comparison report (16 charts)](docs/ALL_COMPARISON_REPORT.md) · [PDF](docs/ALL_COMPARISON_REPORT.pdf)

An open, reproducible Analytics and inventory-decision Agent built with FastAPI, LangGraph, React, Global LightGBM and OR-Tools. It combines general Text-to-SQL/chart tools with dynamic DAG execution, verifiable evidence, probabilistic demand forecasts, cold-start experiments, Conformal/CQR calibration and constrained multi-scenario CP-SAT/CVaR replenishment.

> **Scope:** This is a historical benchmark and engineering demonstration, not a production purchase-order system. M5 has no real inventory or procurement parameters; FreshRetailNet has no latent-demand label; Retail Stocks uses anonymized product attributes. Simulated inventory, MOQ, costs, capacity and budgets must not be used as production purchase instructions.

## Architecture

```mermaid
flowchart LR
    UI["React / SSE"] --> API["FastAPI"]
    API --> ROUTER{"Complexity router"}
    ROUTER -->|simple| REACT["ReAct tools"]
    ROUTER -->|complex| DAG["Plan-and-Execute DAG"]
    DAG --> EXEC["Parallel executor + checkpoints"]
    REACT --> TOOLS["Controlled tools"]
    EXEC --> TOOLS
    TOOLS --> SQL["SQLGlot AST guard + lineage"]
    TOOLS --> CHART["Deterministic charts + evidence"]
    TOOLS --> FORECAST["ETS / Global LightGBM / Quantiles / CQR"]
    TOOLS --> OPT["Deterministic / Stochastic CP-SAT + CVaR"]
    FORECAST --> VERIFY["Verifier + constraints + risk routing"]
    OPT --> VERIFY
    VERIFY --> API
    DATA["M5 / Retail Stocks / FreshRetailNet<br/>independent benchmarks, never pooled"] -.-> FORECAST
    DATA -.-> OPT
```

## Agent workflow and trusted evidence

- **Dual execution paths:** simple requests use ReAct; complex requests produce a dynamic DAG with dependency resolution, parallel execution, failure propagation and local replanning.
- **Durable workflow:** content-hashed evidence and atomic JSON checkpoints allow completed nodes to be skipped on resume.
- **Planner-Executor-Verifier:** executors call allowlisted tools only; the verifier checks intent coverage, SQL safety, lineage and evidence hashes.
- **SQL gate:** SQLGlot AST validation rejects writes, multi-statements and unsafe constructs. Unsafe SQL, lineage mismatches and tampered evidence fail closed.
- **Compatible SKU integration:** existing ETS and inventory tools remain available. New tools are `sku_demand_forecast`, `sku_inventory_plan` and `global_sku_catalog`.
- **Artifact management:** V2.1 artifacts contain SHA-256 manifests, model version, train/calibration/inference time ranges and deployment scope (`2.1.0-benchmark`).

## Three independent datasets

The datasets are trained and evaluated independently; they are never concatenated into one corpus.

| Dataset | Role | Protocol |
|---|---|---|
| [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | Long-history demand and annual seasonality; SKU × store global forecasting | Original 30 department × store series plus a V2 stratified 1,750-series SKU × store subset; 273 weeks with separate train/calibration/test |
| [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1) | Product attributes, unseen SKUs, simulated cold start, quantiles/CQR and inventory simulation | 46 complete weeks, rolling backtests, time/SKU/group isolation; real initial stock plus explicit simulated procurement assumptions |
| [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | Short-horizon observed sales and stockout-censoring diagnostics | 90 train days + 7 evaluation days, stockout-hour strata; normalized observed sales only, no fabricated latent demand |

Official routes, licenses, file sizes, SHA-256 values, audits and preprocessing assumptions are documented in [benchmarks/datasets/README.md](benchmarks/datasets/README.md). Raw large files are not committed.

## Forecasting and baselines

### M5 global SKU × store

The V2 experiment selects 25 series from each of 70 store × department strata using a stable ID hash, yielding 1,750 series. Targets are weekly unit sums. Training uses weeks 1–217, calibration 218–269 and test 270–273. Prices are known only as of the forecast origin.

| Model | WAPE | RMSE | Bias |
|---|---:|---:|---:|
| Naive | 0.4715 | 8.3160 | -3.37% |
| Mean4 | 0.4194 | 7.2760 | -1.54% |
| Seasonal Naive 52 | 0.6587 | 12.0872 | -14.43% |
| B: history + time + price + store | 0.4000 | 8.0772 | -7.13% |
| C: B + item ID | 0.4065 | 8.1183 | -10.48% |
| **D: B + product hierarchy** | **0.3976** | **8.0576** | **-7.01%** |
| E: D + item ID | 0.4073 | 8.2654 | -10.67% |

D reduces WAPE by about `15.7%` versus Naive and `5.2%` versus Mean4. Its gain over B is only about `0.59%`, and the paired bootstrap 95% CI contains zero. The supported conclusion is a small product-attribute benefit, not a large ablation win. Source: `benchmarks/m5_sku_store/global_forecast_metrics.json`.

### Retail Stocks sparse demand

The V2 L1 model severely underforecast: matched Bias `-91.66%` and old final-window Bias `-83.69%`. V2.1 fits on weeks 1–18, selects on internal weeks 19–22, and rejects models whose absolute Bias exceeds 25%. Tweedie is selected with internal Bias `+3.06%` and WAPE `1.8097`.

On the previously inspected retrospective weeks 43–46, Tweedie produces Bias `+1.24%` and WAPE `1.5230`. WAPE remains above the Zero baseline of `1.0`; this fixes near-zero prediction but is not a generally accurate demand model. Source: `benchmarks/v21/retail_stocks/demand_v21_metrics.json`.

### FreshRetailNet observed sales

| Model | Overall WAPE | Severe stockout WAPE |
|---|---:|---:|
| Last value | 0.4340 | 0.9327 |
| Seven-day mean | 0.3660 | 0.9095 |
| Global LightGBM | **0.3481** | **0.8782** |

LightGBM improves observed-sales WAPE by about `4.90%` versus the seven-day mean. Severe-stockout error remains high, and the target is not unconstrained demand. Source: `benchmarks/frn50k/stockout_metrics.json`.

## Cold start and uncertainty

V2.1 fixes the cold-start `history_weeks > 0` overwrite bug by exact scenario matching. Inventory attributes, prices, costs and candidate pairs are selected as of the forecast origin. A counterfactual regression mutates post-origin values and future products, then verifies that origin features and candidates are unchanged.

| Protocol | Model | WAPE | Bias |
|---|---|---:|---:|
| Seen category / unseen SKU | Category-curve baseline | **1.1074** | -81.13% |
| Seen category / unseen SKU | KNN similar products | 1.1893 | -60.61% |
| Seen category / unseen SKU | LightGBM + KNN features | 1.0277 | -94.14% |
| Whole category unseen | Division-curve baseline | 2.1672 | +34.48% |
| Whole category unseen | KNN similar products | **1.8630** | **-3.80%** |
| Whole category unseen | LightGBM + KNN features | 1.0002 | -99.98% |

KNN helps relative to the division curve in the whole-category protocol, but does not beat the category baseline in the seen-category protocol. Near-zero LightGBM predictions with WAPE close to one are explicitly not presented as useful forecasts. Source: `benchmarks/v21/retail_stocks/cold_start_v21_metrics.json`.

Quantile models predict P2.5/P10/P50/P90/P95/P97.5 plus a separate conditional mean. CQR uses an independent time calibration block.

- M5 95% interval: coverage `95.73%`, mean width `16.162`; CQR adjustment is zero.
- Retail V2.1: overall coverage `97.52%`, width `1.160`, Interval Score `1.868`. Coverage ranges from `99.06%` for intermittent demand to `92.54%` for more regular demand; CQR adjustment is zero.

Prediction interval coverage is distinct from inventory cycle service level and Fill Rate. The release does not claim that CQR always improves calibration.

## Inventory optimization

The system compares Newsvendor and Base-stock policies, including constrained projections onto the same MOQ, budget and capacity set, with deterministic CP-SAT, stochastic CP-SAT and stochastic CP-SAT + CVaR. Alerts return infeasibility cores and do not relax user constraints.

V2.1 evaluates three Retail Stores stores and 36 products over 60 shared correlated scenarios. Initial stock is the observed cleaned week-42 Retail Stocks quantity; costs, MOQ, lead time, budget and capacity are explicit simulated assumptions.

| Strategy / forecast | Mean scenario Fill | Aggregate unit Fill | Expected cost | CVaR-90 | Constraint violations |
|---|---:|---:|---:|---:|---:|
| Stochastic CP-SAT + CVaR / LightGBM Tweedie | 96.48% | **95.92%** | 196.28 | 393.55 | 0 |
| Same optimizer / TSB | 96.48% | 95.92% | 196.28 | 393.55 | 0 |
| Same optimizer / Mean4 | **97.42%** | **97.53%** | 1133.85 | **1238.15** | 0 |

Current high initial inventory and sparse demand make zero ordering optimal for CP-SAT. Mean4 overforecasts and buys inventory, increasing Fill Rate at much higher cost. This does not show risk-aware optimization is ineffective or effective in low-stock stores.

The preserved V2 M5 30-series benchmark reports a different experiment: risk-aware optimization reduced lost sales by `79.52%`, raised Fill Rate from `97.49%` to `99.49%`, and increased total operating cost by `7.13%`. It is not mixed directly with the V2.1 multi-store scale. Source: `benchmarks/m5/REPORT.md`.

### Final engineering scenario supplement

After the V2.1 freeze, a supplementary experiment reuses the same frozen Tweedie forecast, Retail Stocks data and existing deterministic CP-SAT. It retrains no forecasting model and preserves CVaR as a historical implementation. Base-stock is projected onto the same MOQ, budget, lead-time and capacity constraints; No-reorder is a diagnostic reference.

| Scenario | CP-SAT orders | Fill Rate | Total cost | Reference |
|---|---:|---:|---:|---|
| Normal stock (~2 forecast weeks) | 5 | **25.00%** | **4345.90** | No-reorder 18.42% / 4571.30 |
| Low stock (~0.5 forecast week) | 15 | **23.68%** | **4779.26** | No-reorder 3.95% / 5457.13 |
| High stock (~4 forecast weeks) | 0 | 32.89% | 3723.65 | All methods agree: do not reorder |
| Tight budget | 0 | 18.42% | 4571.30 | Infeasible MOQ purchases are not fabricated |
| Tight capacity | 0 | 18.42% | 4571.30 | No extra warehouse slots; zero violations |
| Independent simulated +50% demand | 5 | **45.83%** | **1460.30** | No-reorder 33.33% / 1501.74 |

Base-stock projects to zero orders in every scenario because sparse fractional reviews frequently fall below MOQ 5. This is a real limitation of the simple baseline under discrete batches. All CP-SAT runs are `OPTIMAL`, with zero capacity, budget and MOQ violations. Full details: [inventory scenario report](benchmarks/inventory_scenarios/REPORT.md).

## Quick start

Requirements: Python 3.11+, `uv`, Node.js 20+ and `pnpm`.

```bash
git clone https://github.com/RickyYY-SZU/rickyyys-inventory-optimization.git
cd rickyyys-inventory-optimization

uv sync --locked
cp .env.example .env
cp config.yaml.example config.yaml

cd frontend
pnpm install
pnpm build
cd ..

uv run analytics-agent bootstrap
uv run analytics-agent start
```

Open <http://localhost:8000>. API keys, local `config.yaml`, databases and datasets are ignored by Git.

## Agent examples

```text
Forecast FOODS_1_001 at WI_2 for the next four weeks.
Create a simulated 95% service-level replenishment plan with risk weight 0.5.
Check which products are overstocked in the current verified inventory snapshot.
```

```python
global_sku_catalog()
sku_demand_forecast(
    product_id="FOODS_1_001",
    store_id="WI_2",
    horizon_weeks=4,
    service_level=0.95,
)
sku_inventory_plan(
    product_id="FOODS_1_001",
    store_id="WI_2",
    mode="stochastic",
    service_level=0.95,
    risk_weight=0.5,
)
```

`sku_inventory_plan` returns the forecast, correlated quantile scenarios, CP-SAT/CVaR orders, post-solve constraint verification and independent resampled checks. M5 results are always marked `simulated` and `not_for_production_purchase`.

## Frozen evidence and reproduction

- [V2.1 report](docs/FORECASTING_V2.1_REPORT.md)
- [V2 report](docs/FORECASTING_V2_REPORT.md)
- [Comprehensive visual comparison report](docs/ALL_COMPARISON_REPORT.md)
- [Comprehensive visual comparison report PDF](docs/ALL_COMPARISON_REPORT.pdf)
- [V2.1 metrics](benchmarks/v21/metrics_v21.json)
- [V2.1 6 protocol checks](benchmarks/v21/V21_PROTOCOL_CHECKS.json)
- [V2 13 protocol checks](benchmarks/PROTOCOL_CHECKS.json)
- [V2.1 code diffs](benchmarks/v21/diffs/CODE_DIFF_SUMMARY.md)
- [Final inventory scenario report](benchmarks/inventory_scenarios/REPORT.md) and [metrics](benchmarks/inventory_scenarios/metrics.json)
- [Agent integration checks](benchmarks/AGENT_INTEGRATION_CHECKS.json)
- [Version history](CHANGELOG.md) and [release notes](docs/RELEASE_NOTES_V2.1.md)

Dataset download and verification routes are in [benchmarks/datasets/README.md](benchmarks/datasets/README.md); full reproduction commands are in [benchmarks/README.md](benchmarks/README.md).

## Tests

```bash
uv run pytest tests/unit -q
uv run pytest benchmarks/v21/retail_stocks/tests/test_cold_start_v21.py -q
```

Frozen V2.1 result: `9 passed` for targeted planning/Agent tests, `310 passed` for the full unit suite with seven existing Alembic deprecation warnings, and `6/6` V2.1 protocol checks. The report is stored in `docs/test-results/v2.1-unit-tests.txt`.

## Limitations

- M5 lacks real inventory, MOQ, lead time, supplier cost and capacity. The global model covers only the frozen 1,750-series subset.
- Retail Stocks uses anonymous attributes, sparse demand and incomplete inventory intervals. Weeks 43–46 were already inspected in V2 and are not a fresh external blind test.
- FreshRetailNet sales are normalized by an unknown factor. Stockout hours are not stock quantities, and latent demand is unavailable.
- CQR has no unconditional coverage guarantee under temporal dependence or distribution shift, and is not forced to improve.
- M5 replenishment is benchmark-only. Real production purchase orders require verified inventory, costs and supplier constraints.
- V1, V2 and V2.1 records are preserved. Leakage-affected V2 cold-start metrics are invalid and retained only for the audit trail.

## License

Application code is Apache-2.0. Dataset licenses and sources are recorded separately in [benchmarks/datasets/README.md](benchmarks/datasets/README.md).
