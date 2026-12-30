# Risk-aware Analytics & Inventory Optimization Agent

[中文 README](README.md) · [Final forecasting PDF report](docs/FORECASTING_FINAL_REPORT.pdf) · [Experiment index](docs/EXPERIMENT_INDEX.md) · [Dataset provenance](benchmarks/datasets/README.md)

A reproducible natural-language analytics and inventory-decision Agent built with FastAPI, LangGraph, React, statistical/LightGBM forecasting and OR-Tools. It combines general Text-to-SQL and chart tools with Plan-and-Execute dynamic DAGs, Planner-Executor-Verifier checks, SQLGlot read-only guards, lineage and evidence hashes.

> **Scope:** This is a historical benchmark and engineering demonstration, not a production purchase-order system. M5 has no real inventory or procurement parameters; FreshRetailNet contains censored observed sales rather than latent demand; Retail Stocks uses anonymized product attributes. Simulated inventory, MOQ, costs, capacity and budgets must not be used as production purchasing instructions.

## Architecture

```mermaid
flowchart LR
    UI["React / SSE Chat"] --> API["FastAPI"]
    API --> ROUTER{"Complexity router"}
    ROUTER -->|simple| REACT["ReAct tool calling"]
    ROUTER -->|complex| DAG["Plan-and-Execute dynamic DAG"]
    DAG --> EXEC["Parallel executor + checkpoint"]
    REACT --> TOOLS["Controlled tool layer"]
    EXEC --> TOOLS
    TOOLS --> SQL["SQLGlot AST guard / lineage"]
    TOOLS --> CHART["Deterministic charts / evidence hashes"]
    TOOLS --> ROUTE["Unified forecast route<br/>Naive / Mean / ETS / TSB / Tweedie / KNN"]
    ROUTE --> INTERVAL["Residual Conformal / Quantile + CQR"]
    INTERVAL --> OPT["Deterministic CP-SAT"]
    OPT --> VERIFY["Verifier / constraint checks"]
    VERIFY --> API
    DATA["M5 / Retail Stocks / FreshRetailNet<br/>independent training and evaluation"] -.-> ROUTE
    DATA -.-> OPT
```

## Agent workflow and trusted evidence

- **Dual paths:** simple requests use ReAct; complex requests produce a dynamic DAG with dependency resolution, parallel execution, failure propagation and local replanning.
- **Durable execution:** content hashes, atomic JSON checkpoints and completed-node resume are implemented in [`dag_runtime.py`](backend/src/analytics_agent/agent/dag_runtime.py).
- **Planner-Executor-Verifier:** executors only call allowlisted tools; the verifier checks SQL safety, lineage, inputs, outputs and numerical evidence.
- **Fail-closed behavior:** SQLGlot rejects writes, multiple statements and dangerous functions; lineage mismatches, tampered evidence and constraint conflicts return errors rather than fabricated success.
- **Unified forecast routing:** every forecast response reports the selected model, validation basis, point forecast and interval method. Deterministic CP-SAT is the default inventory optimizer.
- **Compatible tools:** `forecast_demand`, `optimize_inventory`, `analyze_inventory_health`, `sku_demand_forecast`, `sku_inventory_plan` and `global_sku_catalog` remain available.

## Three independent datasets

Models are trained, validated and evaluated separately; the datasets are never pooled.

| Dataset | Fixed role | Final time protocol |
|---|---|---|
| [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | Long-history demand, annual seasonality and direct 1–4 week SKU-store forecasts | Train weeks 1–217; validation 218–269; weeks 270–273 are a previously inspected retrospective window |
| [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1) | Anonymous attributes, intermittent demand, simulated cold start, interval calibration and inventory optimization | 46 full weeks; internal validation and retrospective weeks 43–46 |
| [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | 1–7 day observed sales and stockout-censoring robustness | 90 train/validation days followed by seven official evaluation days |

Official download routes, licenses, file sizes, SHA-256 values, audits and preprocessing assumptions are in [`benchmarks/datasets/README.md`](benchmarks/datasets/README.md). Raw large files are excluded from Git.

### Final model matrix

| Model | M5 | Retail Stocks | FreshRetailNet |
|---|---|---|---|
| Naive | yes | yes | yes |
| Mean4 / Mean7 | Mean4 | Mean4 | Mean7 |
| ETS | yes | yes | — |
| TSB | yes | yes | — |
| Global LightGBM Tweedie | yes | yes | yes |
| KNN + product attributes | — | yes | — |
| Native quantile regression + CQR | yes | yes | — |

The predeclared selection policy first requires historical validation `|Bias| ≤ 25%`, then minimizes `0.50*WAPE + 0.25*|Bias| + 0.25*RMSE/mean(actual)`. Test windows never participate in selection or calibration.

| Dataset | Final point model | Interval method |
|---|---|---|
| M5 | **ETS** | Validation residual Conformal |
| Retail Stocks | **Global LightGBM Tweedie** | LightGBM Quantile + CQR |
| FreshRetailNet-50K | **Global LightGBM Tweedie** | Not required by the final matrix |

Machine-readable route: [`data-planning-global/final_forecast_routes.json`](data-planning-global/final_forecast_routes.json).

## Point forecasts

### M5: unified validation selects ETS

The frozen subset contains 1,750 SKU-store series stratified across 70 store×department groups. Every candidate passed the Bias gate; ETS had the lowest composite score.

| Model | Validation WAPE | Validation RMSE | Validation Bias | Retrospective test WAPE |
|---|---:|---:|---:|---:|
| Naive | 0.4938 | 8.0763 | -3.28% | 0.4715 |
| Mean4 | 0.4463 | 7.3773 | -2.01% | 0.4043 |
| **ETS** | **0.4327** | **7.1499** | **-1.55%** | **0.3941** |
| TSB | 0.4613 | 7.4681 | -4.35% | 0.4172 |
| Global LightGBM Tweedie | 0.4383 | 7.8534 | -7.14% | 0.4074 |

ETS validation WAPE is `12.37%` lower than Naive. Weeks 270–273 are previously inspected retrospective targets, not a fresh blind test. Source: [`benchmarks/final_selection/m5_selection_metrics.json`](benchmarks/final_selection/m5_selection_metrics.json).

### Retail Stocks: Tweedie controls severe underforecasting

| Model | Validation WAPE | Validation Bias | Weeks 43–46 WAPE | Weeks 43–46 Bias |
|---|---:|---:|---:|---:|
| Naive | 1.9718 | +35.20% | 1.3676 | -14.14% |
| Mean4 | 1.8906 | +31.83% | 1.4016 | -3.55% |
| ETS | 1.8195 | +17.72% | 1.3843 | -12.33% |
| TSB | 2.2486 | +69.19% | 1.3316 | -22.65% |
| **Global LightGBM Tweedie** | **1.8097** | **+3.06%** | **1.5230** | **+1.24%** |

Only ETS and Tweedie passed the Bias gate; Tweedie had the lower composite score. WAPE remains above the Zero diagnostic baseline of `1.0`; this fixes severe underforecasting rather than establishing a universally accurate sparse-demand model. Source: [`benchmarks/final_selection/retail_selection_metrics.json`](benchmarks/final_selection/retail_selection_metrics.json).

### FreshRetailNet: the required Tweedie supplement

The experiment reuses the original sampling, features, time split and fixed hyperparameters. Only the objective changes to Tweedie; no model or tuning search is added.

| Model | Validation WAPE | Test WAPE | Test Bias | Severe-stockout test WAPE |
|---|---:|---:|---:|---:|
| Naive | 0.4295 | 0.4340 | -1.85% | 0.9327 |
| Mean7 | 0.3709 | 0.3660 | +0.55% | 0.9095 |
| **Global LightGBM Tweedie** | **0.3514** | **0.3509** | **-5.08%** | **0.8657** |

Tweedie reduces test WAPE by `4.14%` relative to Mean7. Severe-stockout error and bias remain high, and the target is censored observed sales rather than latent demand. Source: [`benchmarks/final_selection/frn_selection_metrics.json`](benchmarks/final_selection/frn_selection_metrics.json).

## Cold-start forecasting

Cold start uses **KNN + product attributes** for Zero-shot and 1/2/4-week Few-shot. V2.1 fixed the exact `history_weeks == h` history mask and limited price, cost, attributes and candidate pairs to each forecast origin.

| Protocol | KNN overall WAPE | Curve baseline WAPE | Conclusion |
|---|---:|---:|---|
| Seen category / unseen SKU | 1.1893 | 1.1074 | KNN did not beat the category curve |
| Whole category unseen | **1.8630** | 2.1672 | KNN improved both WAPE and Bias |

The gain depends on the protocol and is not a universal win. Complete 0/1/2/4-week evidence is in [`benchmarks/final_selection/retail_selection_metrics.json`](benchmarks/final_selection/retail_selection_metrics.json).

## Probability forecasts and calibration

### M5: ETS residual Conformal

| Metric | Before | After |
|---|---:|---:|
| 95% coverage | 83.77% | **95.49%** |
| Mean width | 11.1628 | 15.5850 |
| Interval Score | 28.8771 | 38.1778 |

Calibration improves coverage but widens intervals and worsens Interval Score. Validation weeks 218–269 are reused for selection and calibration; no unconditional time-series guarantee is claimed.

### Retail Stocks: Quantile + CQR

| Method | 95% coverage | Mean width | Interval Score |
|---|---:|---:|---:|
| Uncalibrated quantiles | 97.52% | 1.1600 | 1.8683 |
| Residual Conformal | 94.96% | 1.0591 | 2.1936 |
| CQR | 97.52% | 1.1600 | 1.8683 |

The CQR adjustment is `qhat=0`, so it has zero increment. Prediction-interval coverage, inventory cycle service level and Fill Rate are different metrics and are not treated as interchangeable.

## Inventory optimization

The final default route contains:

- **Primary algorithm:** existing OR-Tools Deterministic CP-SAT.
- **Baseline:** Constrained Base-stock.
- **Diagnostic reference:** No Reorder.

The inventory input is the Retail Stocks Tweedie conditional mean selected by the unified route. All methods share initial inventory, evaluated demand, costs, MOQ, lead time, budget and capacity.

| Scenario | CP-SAT orders | CP-SAT cost | No-reorder cost | CP-SAT Fill | No-reorder Fill |
|---|---:|---:|---:|---:|---:|
| Normal stock | 5 | 4345.90 | 4571.30 | **25.00%** | 18.42% |
| Low stock | 15 | 4779.26 | 5457.13 | **23.68%** | 3.95% |
| High stock | 0 | 3723.64 | 3723.64 | 32.89% | 32.89% |
| Tight budget | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% |
| Tight capacity | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% |
| Simulated +50% demand | 5 | 1460.30 | 1501.74 | **45.83%** | 33.33% |

Every deterministic CP-SAT solve returned `OPTIMAL`, with zero capacity, budget and MOQ violations. No order in high-stock or tight-constraint cases is a valid constrained result. Sparse forecasts frequently project below MOQ 5, so the simple Base-stock baseline orders zero in every scenario. Full metrics: [`benchmarks/final_selection/inventory/metrics.json`](benchmarks/final_selection/inventory/metrics.json).

## Agent examples

```text
Forecast FOODS_1_001 at WI_2 for the next four weeks.
Create a simulated 95% service-level replenishment plan for FOODS_1_001 / WI_2.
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
    mode="auto",  # deterministic CP-SAT in the final route
    service_level=0.95,
    horizon_weeks=4,
)
```

Responses include the selected model, selection evidence, calibrated intervals, replenishment plan and constraint checks. Results retain `simulated` and `not_for_production_purchase` markers. `mode="stochastic"` is an explicit historical-compatibility path and is not the default.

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

Open <http://localhost:8000>. API keys, local configuration, databases and large datasets are ignored by Git.

## Final reproduction and evidence

```powershell
uv run python benchmarks/final_selection/run_m5_selection.py
uv run python benchmarks/final_selection/run_retail_selection.py
uv run python benchmarks/final_selection/run_frn_selection.py
uv run python benchmarks/final_selection/build_final_routes.py
uv run python benchmarks/final_selection/run_final_inventory_scenarios.py
uv run python benchmarks/final_selection/build_forecasting_final_report.py
```

Set `M5_CALENDAR`, `FRN_RAW_DIR` and, when needed, `RETAIL_PANEL_PATH` to local data paths. Raw datasets are not committed.

- [Final forecasting PDF report (Chinese)](docs/FORECASTING_FINAL_REPORT.pdf)
- [Final forecasting Markdown report (Chinese)](docs/FORECASTING_FINAL_REPORT.md)
- [Dataset-level vs product-level routing comparison PDF (Chinese)](docs/PRODUCT_VS_DATASET_SELECTION_REPORT.pdf)
- [Dataset-level vs product-level routing comparison Markdown (Chinese)](docs/PRODUCT_VS_DATASET_SELECTION_REPORT.md)
- [Historical report archive](docs/archive/README.md)
- [Frozen route](data-planning-global/final_forecast_routes.json)
- [Final inventory metrics](benchmarks/final_selection/inventory/metrics.json)
- [Experiment index](docs/EXPERIMENT_INDEX.md)
- [Changelog](CHANGELOG.md)

## Tests and CI

```bash
uv run pytest tests/unit -q
uv run ruff check backend/src tests
uv run ruff format --check backend/src tests
uv run mypy backend/src/analytics_agent
```

Frozen local checks:

- unit tests: `322 passed, 8 warnings`
- MCP transport integration tests: `6 passed, 4 warnings`
- Ruff lint and format: passed
- Mypy: no issues in 60 source files
- frontend TypeScript/Vite build: passed; ESLint `0 errors, 8 warnings`
- all six CP-SAT scenarios: `OPTIMAL`, zero capacity/budget/MOQ violations

## Historical experiments

Croston, SBA, LightGBM L1/L2/Poisson, Hurdle, Seasonal Naive 52, Stochastic CP-SAT, CVaR and Newsvendor retain their source, metrics and reproduction records but are outside the default simplified route.

- [V1 upgrade](docs/archive/v1/ADVANCED_UPGRADE.md)
- [V2 report](docs/archive/v2/FORECASTING_V2_REPORT.md)
- [V2.1 report](docs/archive/v2.1/FORECASTING_V2.1_REPORT.md)
- [Historical comprehensive PDF](docs/archive/v2.1.1/ALL_COMPARISON_REPORT.pdf)
- [V2.1 inventory scenario report](benchmarks/inventory_scenarios/REPORT.md)

## Limitations

- All reported windows have been inspected in prior versions and are not fresh external blind tests.
- M5 has no real inventory, MOQ, lead time, supplier cost or capacity; Agent replenishment is explicitly simulated.
- Retail Stocks has anonymized attributes, sparse demand and missing inventory intervals.
- FreshRetailNet sales are normalized by an unknown factor; stockout status is not inventory quantity and latent demand is unavailable.
- Time-series Conformal/CQR does not provide an unconditional strict coverage guarantee.
- The project is frozen at this final simplified scope; no further tuning or scenario expansion is planned.

## License

Application code is Apache-2.0. Dataset licenses and provenance are recorded in [`benchmarks/datasets/README.md`](benchmarks/datasets/README.md).
