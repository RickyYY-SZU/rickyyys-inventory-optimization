# M5 全局 SKU 需求预测与补货 Agent 集成说明

> 最终路线修订：本文保留 V2.1 集成记录。冻结的最终默认预测已由统一验证改为
> ETS + 残差 Conformal，默认库存优化改为 Deterministic CP-SAT；详见
> [`FINAL_MODEL_REVIEW_REPORT.md`](FINAL_MODEL_REVIEW_REPORT.md) 与
> [`final_forecast_routes.json`](../data-planning-global/final_forecast_routes.json)。
> V2.1 Tweedie/CQR/CVaR 路径仅作为显式历史兼容模式保留。

> V2.1 更新：当前默认 artifact 为 `data-planning-global/m5_sku_store_v2_1/`，
> `model_version=2.1.0-benchmark`。V2 artifact 保留不变。所有响应都返回
> M5 数据时间范围、模型版本和 `historical_benchmark_demonstration_only`
> 范围；补货结果明确 `not_for_production_purchase=true`。

## 1. 目标与边界

本次集成把离线验证过的 Global LightGBM、LightGBM Quantile Regression、CQR、风险路由和 CP-SAT/CVaR 决策接到现有库存优化 Agent，同时保持原有 department × warehouse ETS/库存优化接口不变。

模型范围是 M5 中按 ID 哈希分层选择的 1,750 条 SKU × 门店序列，覆盖全部 10 家门店和 7 个部门。模型冻结在 M5 第 269 周 origin，用于预测第 270–273 周。M5 不包含真实库存数量、MOQ、采购成本、提前期或容量；工具返回的这些数量全部标记为 simulation assumption。

## 2. 接口兼容策略

原有函数和工具保持原签名、返回结构与默认路由：

- `analytics_agent.planning.forecast.forecast_demand`
- `analytics_agent.planning.optimization.optimize_inventory`
- `analytics_agent.planning.probabilistic.probability_forecast`
- `analytics_agent.planning.tools.forecast_demand`
- `analytics_agent.planning.tools.optimize_inventory`
- `analytics_agent.planning.tools.analyze_inventory_health`

新增独立模块 `analytics_agent.planning.global_planning`：

- `global_catalog()`：返回冻结模型覆盖范围、origin 与示例 SKU/门店。
- `global_sku_forecast(product_id, store_id, horizon_weeks, service_level)`：返回共同行的 `rows`、条件均值、分位数、CQR 上下界、风险宽度、风险路由与 lineage。
- `global_sku_replenish(...)`：执行预测、需求场景生成、CP-SAT/CVaR 优化、独立重采样和约束检查。

新增 Agent 工具：

- `sku_demand_forecast`
- `sku_inventory_plan`
- `global_sku_catalog`

工具已加入 `get_planning_tools()`、基础 Agent 提示词、Planner/Executor/Verifier 的 safe tool 白名单与设置页工具列表。未提供 `product_id`/`store_id` 的原请求继续使用原有 ETS 计划工具。

## 3. 冻结模型 artifact

目录：

```text
data-planning-global/m5_sku_store/
  artifact.json
  checksums.json
  runtime_history.npz
  models/
    conditional_mean.txt
    q025.txt
    q100.txt
    q500.txt
    q900.txt
    q950.txt
    q975.txt
```

运行时先验证 `checksums.json` 中每个文件的 SHA-256，再加载模型；任何模型或历史文件篡改都会失败关闭。Windows 中文路径下 LightGBM C++ 无法直接读写模型文件，因此运行时用 Python 读取 UTF-8 模型文本并交给 `Booster(model_str=...)`。

`artifact.json` 保存：

- 训练目标周、校准目标周与 runtime origin；
- 完整特征名顺序、类别特征和分位数定义；
- CQR 95% 与 90% 校准量；
- 1,750 条序列的静态编码；
- 第 270–273 周的 M5 已知日历特征；
- 模型文件相对路径与限制说明。

Artifact 使用实验预注册的完整 E 特征集合，没有根据测试结果改选 D。离线消融中 D 略优于 E，这一发现保留为后续训练期验证的改进方向；当前冻结模型的意义是验证可复现推理与 Agent 链路，不声称 E 是测试最优模型。

批量离线测试与运行时特征逐点核对：`CA_1 / FOODS_1_019` 四周边际均值的最大差异小于 0.00005 件。

## 4. 需求与风险链路

1. 读取冻结 origin 之前的周销量与历史价格，构造 lag、rolling、非零率、增长、销售年龄、价格变化、日历、门店与商品层级特征。
2. 用 Global LightGBM Tweedie 模型输出条件均值。
3. 用六个 LightGBM Quantile 模型输出 P2.5、P10、P50、P90、P95、P97.5，按行排序消除分位交叉。
4. 应用独立验证集校准的 CQR 区间；返回覆盖率限制和分布式余量，不宣称无条件严格覆盖。
5. 以模型分位数构造共享时间秩场景，保留跨周分布关系，并让场景样本均值对齐条件均值。
6. `risk_route` 按最大相对区间宽度 0.50 阈值选择 deterministic 或 stochastic 路径。

## 5. 单 SKU 补货模拟

`sku_inventory_plan` 使用以下显式模拟参数；除 M5 历史需求与历史价格外均为假设：

- 初始库存默认等于优化场景第一周需求的 95% 分位，用于覆盖提前期；M5 本身没有库存量。
- 单位采购成本 = 最新历史售价 × 0.60。
- 持有成本 = 售价 × 0.15% / 件 / 周。
- 缺货成本 = 售价 × 1.20 / 件。
- 固定订货成本 = 100；MOQ = 10；提前期 = 1 周。
- 容量、预算与上述成本由工具在响应中逐年/逐字段返回。

优化模型保持：

- 跨场景共同订单，订单不根据未来场景实现调整；
- MOQ 激活约束；
- 提前期到货；
- 逐期库存平衡与容量约束；
- 预算约束；
- 每场景服务水平约束；
- 期望成本与 CVaR-90 的加权目标。

求解后用另一组独立种子重采样模型分位数场景，检查容量、服务水平、成本和 Fill Rate。该重采样仍不是观测未来需求，结果明确标记为 simulated。

## 6. 端到端验证

运行：

```powershell
cd rickyyys-inventory-optimization
uv run pytest tests/unit/test_planning.py tests/unit/test_global_planning.py -q
```

当前结果：

```text
7 passed（目标 planning/global tests）
308 passed, 7 warnings（完整 tests/unit）
```

真实工具链输入 `FOODS_1_001 @ WI_2`：

- `sku_demand_forecast` 返回 Global LightGBM + Quantile + CQR 四周边际结果；
- `sku_inventory_plan` 自动选择 stochastic，CP-SAT 返回 `OPTIMAL`；
- 计划为第一周 17 件、后续三周 0 件；
- 独立重采样 Fill Rate 约 99.83%，容量违规为 0；
- 所有库存与成本字段均标记为 simulation assumption。

机器可读结果在 `benchmarks/AGENT_INTEGRATION_CHECKS.json`。

## 7. 修改文件清单

新增：

- `backend/src/analytics_agent/planning/global_planning.py`
- `tests/unit/test_global_planning.py`
- `docs/GLOBAL_PLANNING_AGENT_INTEGRATION.md`
- `data-planning-global/m5_sku_store/` 冻结模型 artifact

更新：

- `backend/src/analytics_agent/planning/tools.py`
- `backend/src/analytics_agent/agent/graph.py`
- `backend/src/analytics_agent/agent/advanced_graph.py`
- `backend/src/analytics_agent/prompts/system_prompt.md`
- `backend/src/analytics_agent/api/settings.py`
- `tests/unit/test_planning.py`
- `pyproject.toml`

未修改原有 M5 30 条聚合实验源码、结果或原始数据。

## 8. 已知限制

- 冻结模型只覆盖训练集外的 1,750 条 SKU × 门店序列；不在集合中的 SKU 会返回明确的不可用错误。
- CQR 使用滚动验证残差，时间相关与分布漂移下不保证严格覆盖率。
- M5 无真实库存和采购约束，因此当前工具用于可复现的模拟决策，不可直接作为生产采购指令。
- 当前只集成了通过离线验证的 M5 全局组件；Retail Stocks 与 FreshRetailNet 实验模块仍作为可复现 benchmark，不自动参与生产路由。

## 9. V2.1 模型版本、服务水平与无解处理

- 模型版本：`2.1.0-benchmark`，由 V2 artifact 逐文件复制并增加版本、数据时间范围和 deployment scope 元数据，V2 目录保持不变。
- 数据时间范围：观测区间 `2011-01-29` 至 `2016-04-16`；训练目标周 1–217，校准周 218–269，冻结推理目标周 270–273。
- 模型注册表同时保留 Retail Stocks V2.1 状态为 `benchmark_only_not_routed`：内部验证虽用 Tweedie 取代 L1 来控制 Bias，但回顾性 WAPE 仍高于 Zero baseline，因此不接入生产路由。
- 服务水平：全局 SKU 预测支持 0.90 与 0.95 两个经 CQR 校准的水平；其他水平明确拒绝，避免把未校准分位数误标为任意覆盖率。
- 无可行解：当初始库存/预算/服务水平冲突时返回 `INFEASIBLE`、冲突核心与显式重规划选项，不自动放宽约束。
- 端到端校验：CP-SAT 后用独立分位数重采样场景重新检查容量与服务，并由测试覆盖最优解、无解、两个服务水平和旧接口兼容。
- 历史 benchmark 演示与生产采购严格分离；模拟库存、MOQ、成本、容量和预算不能作为真实采购单。
