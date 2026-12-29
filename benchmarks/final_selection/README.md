# Final simplified selection and inventory supplement

This directory contains only the experiments needed to freeze the final route:

- Naive, Mean4/Mean7, ETS, TSB, Global LightGBM Tweedie and KNN + attributes.
- Unified validation selection using a fixed `|Bias| <= 0.25` gate and composite score.
- Matched residual Conformal or quantile/CQR intervals.
- Deterministic CP-SAT, constrained Base-stock and No-reorder across six existing scenarios.

No historical model or result is deleted. Croston, SBA, LightGBM L1/L2/Poisson,
Hurdle, Stochastic CP-SAT, CVaR and Newsvendor remain in their original archive
locations and are excluded from the default route.

## Inputs

- `M5_CALENDAR`: local official M5 `calendar.csv`.
- `FRN_RAW_DIR`: directory containing FreshRetailNet `train.parquet` and `eval.parquet`.
- `RETAIL_PANEL_PATH`: optional local Retail Stocks weekly panel when raw data is absent from Git.

The frozen M5 LightGBM artifact and the Retail V2.1 prediction artifact are
versioned in the repository. Large raw datasets are not.

## Reproduction order

```powershell
python benchmarks/final_selection/run_m5_selection.py
python benchmarks/final_selection/run_retail_selection.py
python benchmarks/final_selection/run_frn_selection.py
python benchmarks/final_selection/build_final_routes.py
python benchmarks/final_selection/run_final_inventory_scenarios.py
python benchmarks/final_selection/build_forecasting_final_figures.py
python benchmarks/final_selection/build_forecasting_final_report.py
```

All scripts use seed 42. Model selection touches validation metrics only. The
last windows are reported as retrospective evidence because earlier versions
already inspected them.
