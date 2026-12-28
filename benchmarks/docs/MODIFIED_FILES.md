# V2 修改文件清单

## 新增离线实验与交付

- `benchmarks/retail_stocks/build_panel.py`
- `benchmarks/retail_stocks/run_ordinary_forecast.py`
- `benchmarks/retail_stocks/run_cold_start.py`
- `benchmarks/retail_stocks/run_quantile_cqr.py`
- `benchmarks/retail_stocks/run_inventory_policies.py`
- `benchmarks/frn50k/run_stockout_forecast.py`
- `benchmarks/m5_sku_store/run_m5_sku_store.py`
- `benchmarks/verify_agent_integration.py`
- `benchmarks/verify_v2_protocols.py`
- `benchmarks/bootstrap_statistics.py`
- `benchmarks/assemble_v2_review.py`
- `benchmarks/run_all_v2_experiments.py`
- `benchmarks/package_v2_review.py`
- `benchmarks/docs/FORECASTING_V2_REPORT.md`
- `benchmarks/docs/MODIFIED_FILES.md`
- `benchmarks/metrics.json`
- `benchmarks/PROTOCOL_CHECKS.json`
- `benchmarks/BOOTSTRAP_ANALYSIS.json`
- `benchmarks/AGENT_INTEGRATION_CHECKS.json`
- `benchmarks/REVIEW_MANIFEST.json`
- `benchmarks/experiment_logs/`
- `benchmarks/figures/`

各数据集目录下的 `SOURCE.json`、审计脚本/报告、指标 JSON 和预测/订单样例 CSV 均为新增。最终 7z 压缩包排除原始数据和大型中间 Parquet，逐文件大小与 SHA-256 记录在 `REVIEW_MANIFEST.json`。

## Agent 集成新增

- `backend/src/analytics_agent/planning/global_planning.py`
- `tests/unit/test_global_planning.py`
- `docs/GLOBAL_PLANNING_AGENT_INTEGRATION.md`
- `data-planning-global/m5_sku_store_v2_1/` 冻结模型、运行时历史、特征元数据与 SHA-256 清单

## Agent 集成更新

- `backend/src/analytics_agent/planning/tools.py`
- `backend/src/analytics_agent/agent/graph.py`
- `backend/src/analytics_agent/agent/advanced_graph.py`
- `backend/src/analytics_agent/prompts/system_prompt.md`
- `backend/src/analytics_agent/api/settings.py`
- `tests/unit/test_planning.py`
- `pyproject.toml`

## 明确未修改

- M5 原始 CSV/Parquet 和原有 `benchmarks/m5/` 30 条聚合实验源码、报告、结果；
- Retail Stocks 与 FreshRetailNet 原始文件；
- 原有 `forecast_demand`、`optimize_inventory`、`analyze_inventory_health` 函数签名与默认路由；
- 既有 Agent 数据源连接与 SQL 安全门禁。
