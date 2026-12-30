# Product-level routing comparison

This experiment compares the frozen dataset-level model route with an
experimental product-level routing overlay.

The product route is selected per product ID using pooled validation targets
across stores. It keeps the predeclared `|Bias| <= 0.25` gate and composite
score, and falls back to the frozen dataset-level model when validation
evidence is insufficient.

The experiment does not change:

- the frozen dataset-level route;
- point-forecast model parameters;
- the existing Agent default route;
- the existing inventory optimization results.

Candidate prediction matrices in `artifacts/` are local, reproducible
intermediates and are intentionally excluded from Git.

## Outputs

- `m5_product_routing_metrics.json`
- `retail_product_routing_metrics.json`
- `frn_product_routing_metrics.json`
- `figures/`
- `../../docs/PRODUCT_VS_DATASET_SELECTION_REPORT.md`
- `../../docs/PRODUCT_VS_DATASET_SELECTION_REPORT.pdf`
- `../../data-planning-global/product_level_routes.json`
- `../../backend/src/analytics_agent/planning/product_routes.py`

## Reproduction

```powershell
$env:M5_CALENDAR = "path/to/M5/calendar.csv"
$env:RETAIL_PANEL_PATH = "path/to/weekly_panel.parquet"
$env:FRN_RAW_DIR = "path/to/freshretailnet/raw"

uv run python benchmarks/product_selection/run_m5_product_routing.py
uv run python benchmarks/product_selection/run_retail_candidate_generation.py
uv run python benchmarks/product_selection/run_retail_product_routing.py
uv run python benchmarks/product_selection/run_frn_candidate_generation.py
uv run python benchmarks/product_selection/run_frn_product_routing.py
uv run python benchmarks/product_selection/build_product_route_manifest.py
uv run python benchmarks/product_selection/build_product_routing_report.py
```

The retrospective evaluation windows were already inspected in earlier
versions. They are not fresh blind test sets.
