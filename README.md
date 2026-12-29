# Risk-aware Analytics & Inventory Optimization Agent

[English README](README.en.md) · [V2.1 报告](docs/FORECASTING_V2.1_REPORT.md) · [实验索引](docs/EXPERIMENT_INDEX.md) · [数据集说明](benchmarks/datasets/README.md)

[全量对比实验综合报告（16 张可视化图表）](docs/ALL_COMPARISON_REPORT.md) · [PDF 版](docs/ALL_COMPARISON_REPORT.pdf)

一个基于 FastAPI、LangGraph、React、Global LightGBM 与 OR-Tools 的自然语言数据分析、需求预测和库存决策 Agent。系统保留通用 Text-to-SQL/图表工具，并增加动态 DAG、可信证据链、概率预测、冷启动、Conformal/CQR 区间校准和多场景 CP-SAT/CVaR 补货决策。

> **边界声明：** 当前项目是可复现的 benchmark 与历史演示，不是生产采购系统。M5 不包含真实库存或采购参数；FreshRetailNet 没有潜在需求标签；Retail Stocks 的商品属性为匿名编码。Agent 返回的任何模拟库存、MOQ、成本、容量和预算均不能直接作为真实采购单。

## 系统架构

```mermaid
flowchart LR
    UI["React / SSE Chat"] --> API["FastAPI"]
    API --> ROUTER{"请求复杂度路由"}
    ROUTER -->|简单任务| REACT["ReAct Tool Calling"]
    ROUTER -->|复杂任务| DAG["Plan-and-Execute 动态 DAG"]
    DAG --> EXEC["并行 Executor + Checkpoint"]
    REACT --> TOOLS["受控工具层"]
    EXEC --> TOOLS
    TOOLS --> SQL["SQLGlot AST 门禁 / 数据血缘"]
    TOOLS --> CHART["确定性图表与证据绑定"]
    TOOLS --> FORECAST["ETS / Global LightGBM / Quantile / CQR"]
    TOOLS --> OPT["Deterministic / Stochastic CP-SAT + CVaR"]
    FORECAST --> VERIFY["Verifier / 约束校验 / 风险路由"]
    OPT --> VERIFY
    VERIFY --> API
    DATA["M5 / Retail Stocks / FreshRetailNet<br/>独立 benchmark，不跨集合并"] -.-> FORECAST
    DATA -.-> OPT
```

## Agent 工作流与可信证据链

- **双路径工作流：** 简单问题进入 ReAct；复杂问题由 Planner 生成动态 DAG，解析依赖、并行执行、传播失败，并支持局部重规划。
- **持久化与事务防护：** 节点执行状态、内容哈希证据和原子 JSON Checkpoint 持久化；相同任务可跳过已完成节点恢复执行。
- **Planner-Executor-Verifier：** Executor 只调用白名单工具；Verifier 检查意图覆盖、SQL 安全、数据血缘、任务输入输出哈希和数值证据。
- **SQL 只读门禁：** SQLGlot AST 校验拒绝写操作、多语句和危险结构；血缘不匹配、证据篡改或约束冲突时失败关闭。
- **兼容式 SKU 集成：** 保留 ETS `forecast_demand`、`optimize_inventory` 和 `analyze_inventory_health`；新增 `sku_demand_forecast`、`sku_inventory_plan` 与 `global_sku_catalog`。
- **模型版本管理：** V2.1 artifact 带 SHA-256 清单、训练/校准/推理时间范围、模型版本与 deployment scope；当前为 `2.1.0-benchmark`。

## 三个独立数据集

三个数据集分别训练、分别划分、分别评估，**不进行跨数据集拼接**。

| 数据集 | 独立用途 | 主要协议 |
|---|---|---|
| [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | 长期历史、年度季节性、SKU × 门店全局预测 | 原 30 条 department × store 系列；V2 新增 1,750 条分层 SKU × store 系列；273 周，训练/校准/测试严格分开 |
| [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1) | 商品层级属性、未见 SKU、模拟冷启动、分位数/CQR、库存仿真 | 46 个完整周；时间滚动回测；冷启动同时隔离时间、SKU 与商品组；库存使用真实初始库存和显式模拟采购参数 |
| [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | 短周期观测销量、缺货截断补充实验 | 90 天训练 + 7 天评估；按缺货小时分层；只预测归一化观测销量，不构造潜在需求 |

官方下载方式、许可、原始文件大小、SHA-256、字段审计与预处理假设均记录在 [benchmarks/datasets/README.md](benchmarks/datasets/README.md)。大型原始文件不进入 Git。

## 预测模型与基线

### M5：SKU × 门店全局预测

- 从 30,490 条原始序列中，仅在 70 个 store × department 层按稳定 ID 哈希各取 25 条，共 1,750 条。
- 周销量由七个日销量求和；训练目标第 1–217 周，校准 218–269 周，测试 270–273 周。
- B–E 为 Global LightGBM Tweedie；概率模型为原生分位数回归 + CQR。价格只使用 origin 时点及以前的已知值。

| 模型 | WAPE | RMSE | Bias |
|---|---:|---:|---:|
| Naive | 0.4715 | 8.3160 | -3.37% |
| Mean4 | 0.4194 | 7.2760 | -1.54% |
| Seasonal Naive 52 | 0.6587 | 12.0872 | -14.43% |
| B：历史 + 时间 + 价格 + 门店 | 0.4000 | 8.0772 | -7.13% |
| C：B + item ID | 0.4065 | 8.1183 | -10.48% |
| **D：B + 商品层级属性** | **0.3976** | **8.0576** | **-7.01%** |
| E：D + item ID | 0.4073 | 8.2654 | -10.67% |

D 相对 Naive、Mean4 的 WAPE 分别降低约 `15.7%`、`5.2%`；相对 B 的改善仅约 `0.59%`，且 bootstrap 95% CI 包含 0。结论是**商品层级属性有轻微价值，但不能夸大消融收益**。数据来源：`benchmarks/m5_sku_store/global_forecast_metrics.json`。

### Retail Stocks：稀疏需求与内部模型选择

- V2 的 L1 LightGBM 出现严重低估：旧最终窗口 Bias 为 `-83.69%`，整体匹配样本 Bias `-91.66%`。
- V2.1 使用训练目标 1–18 周、内部验证 19–22 周；加入“绝对 Bias ≤ 25%”门槛后排除 L1，选择 Tweedie。
- Tweedie 内部验证 Bias 为 `+3.06%`，WAPE `1.8097`。在已查看过的 43–46 周回顾性窗口上，Bias `+1.24%`、WAPE `1.5230`。
- WAPE 仍高于全零基线的 `1.0`，因此这只是修复“几乎不预测”的问题，不能称为通用高精度模型。数据来源：`benchmarks/v21/retail_stocks/demand_v21_metrics.json`。

### FreshRetailNet：缺货截断下的观测销量

| 模型 | 总体 WAPE | 严重缺货组 WAPE |
|---|---:|---:|
| 最后一天值 | 0.4340 | 0.9327 |
| 七日均值 | 0.3660 | 0.9095 |
| Global LightGBM | **0.3481** | **0.8782** |

LightGBM 相对七日均值的总体观测销量 WAPE 降低约 `4.90%`。严重缺货组误差仍高，且目标不是无约束需求。数据来源：`benchmarks/frn50k/stockout_metrics.json`。

## 冷启动预测与区间校准

### V2.1 冷启动修复

- 修复 `history_weeks > 0` 覆盖 1/2 周历史的泄漏；每个场景只使用精确 `history_weeks == h`。
- 库存属性、价格、成本和候选商品-门店对均按 origin as-of 选择。
- 未来数据篡改测试把 origin 之后的价格/成本改为异常值、修改属性并加入未来商品；origin 时点特征与候选集合完全不变。
- 两条独立协议：**同类别未见 SKU**（子类组隔离）与**整类别未见**（类别组隔离）。

| 冷启动协议 | 模型 | WAPE | Bias |
|---|---|---:|---:|
| 同类别未见 SKU | 类别曲线基线 | **1.1074** | -81.13% |
| 同类别未见 SKU | KNN 相似商品 | 1.1893 | -60.61% |
| 同类别未见 SKU | LightGBM + KNN 特征 | 1.0277 | -94.14% |
| 整类别未见 | division 曲线 | 2.1672 | +34.48% |
| 整类别未见 | KNN 相似商品 | **1.8630** | **-3.80%** |
| 整类别未见 | LightGBM + KNN 特征 | 1.0002 | -99.98% |

KNN 在整类别未见协议上比 division 曲线更合理，但在同类别协议上未超过类别曲线；LightGBM 在整类别协议上接近零预测，不能仅凭 WAPE≈1 声称有效。数据来源：`benchmarks/v21/retail_stocks/cold_start_v21_metrics.json`。

### 分位数与 CQR

- 模型输出 P2.5、P10、P50、P90、P95、P97.5，并单独预测条件均值；分位交叉按行排序处理。
- CQR 使用独立时间校准集；最终测试周不参与训练或校准。
- M5：95% 区间覆盖 `95.73%`、平均宽度 `16.162`；CQR 校准增量为 `0`。
- Retail V2.1：总体覆盖 `97.52%`、平均宽度 `1.160`、Interval Score `1.868`；低频需求组覆盖 `99.06%`，高频组仅 `92.54%`；CQR 增量为 `0`。
- 全零/稀疏目标会令某些区间看起来覆盖率很高，不能把预测区间覆盖率直接等同于库存周期服务水平或 Fill Rate。

## 多场景库存优化

### 方法

- 经典策略：Newsvendor、Base-stock，并提供满足相同 MOQ、预算和容量约束的投影版本。
- 优化策略：Deterministic CP-SAT、Stochastic CP-SAT、Stochastic CP-SAT + CVaR。
- 约束：MOQ、提前期、预算、服务水平、仓库容量；冲突时返回冲突核心与显式重规划选项。
- 公平实验分别固定预测输入比较优化器、固定 CVaR 优化器比较预测器，并在相同评估场景下报告平均场景 Fill Rate、总体销量 Fill Rate 和 item-week 服务率。

### V2.1 多门店闭环结果

范围为 3 家门店、36 个商品；共同评估使用 60 个历史相关四块场景。初始库存来自 Retail Stocks 第 42 周的真实清洗库存；成本、MOQ、提前期、预算和容量为显式模拟假设。

| 策略/预测输入 | 平均场景 Fill | 总体销量 Fill | 期望成本 | CVaR-90 | MOQ/预算/容量违规 |
|---|---:|---:|---:|---:|---:|
| Stochastic CP-SAT + CVaR / LightGBM Tweedie | 96.48% | **95.92%** | 196.28 | 393.55 | 0 / 0 / 0 |
| 同一优化器 / TSB | 96.48% | 95.92% | 196.28 | 393.55 | 0 / 0 / 0 |
| 同一优化器 / Mean4 | **97.42%** | **97.53%** | 1133.85 | **1238.15** | 0 / 0 / 0 |

当前高初始库存与稀疏需求使 CP-SAT 选择零订货；Mean4 的过度预测会诱发订货并提高 Fill Rate，但成本显著上升。该结果既不能证明风险模型在低库存门店无效，也不能证明其带来收益。

V2 原有的 30 条 M5 聚合库存基准继续保留：风险感知策略将测试期缺货量降低 `79.52%`，Fill Rate 从 `97.49%` 提升到 `99.49%`，总运营成本增加 `7.13%`。这是历史 V2 结果，实验尺度与 V2.1 多门店结果不同，不直接混合比较。来源：`benchmarks/m5/REPORT.md`。

### 最终工程场景补充实验

在 V2.1 冻结后，使用同一份冻结的 Tweedie 预测、相同 Retail Stocks 数据和现有 Deterministic CP-SAT，补充六个工程场景；不重新训练预测，也不删除 CVaR 历史实现。Base-stock 投影到完全相同的 MOQ、预算、提前期和容量约束，No-reorder 仅作诊断。

| 场景 | CP-SAT 订货 | Fill Rate | 总成本 | 对照 |
|---|---:|---:|---:|---|
| 正常库存（约2周预测） | 5 | **25.00%** | **4345.90** | No-reorder 18.42% / 4571.30 |
| 低库存（约0.5周预测） | 15 | **23.68%** | **4779.26** | No-reorder 3.95% / 5457.13 |
| 高库存（约4周预测） | 0 | 32.89% | 3723.65 | 三种方法一致，不重复采购 |
| 预算受限 | 0 | 18.42% | 4571.30 | 遵守极紧预算，不制造不可行订单 |
| 容量受限 | 0 | 18.42% | 4571.30 | 无额外库位，约束违规为 0 |
| 独立模拟需求突增50% | 5 | **45.83%** | **1460.30** | No-reorder 33.33% / 1501.74 |

Base-stock 因稀疏预测下的大量目标低于 MOQ 5 件，在相同约束投影后全部选择零订货；这是基线在离散批次条件下的真实局限。全部 CP-SAT 返回 `OPTIMAL`，容量、预算和 MOQ 评估违规均为 0。完整报告、图表、指标与脚本见 [最终库存场景报告](benchmarks/inventory_scenarios/REPORT.md)。

## 快速启动

环境要求：Python 3.11+、`uv`、Node.js 20+、`pnpm`。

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

访问 <http://localhost:8000>。API Key、`config.yaml`、数据库和本地数据不会被提交。

## Agent 示例

自然语言示例：

```text
预测 FOODS_1_001 在 WI_2 未来 4 周的需求。
用模拟库存给 FOODS_1_001 / WI_2 生成补货计划，服务水平 95%，风险权重 0.5。
检查当前真实库存快照中哪些商品可能过剩。
```

对应工具：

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

`sku_inventory_plan` 会先返回预测，再生成共享时间秩的需求场景，求解 CP-SAT/CVaR，最后用独立分位数重采样检查约束。M5 没有真实库存参数，结果始终标记为 `simulated` 和 `not_for_production_purchase`。

## 实验复现

原始数据下载与校验见 [benchmarks/datasets/README.md](benchmarks/datasets/README.md)，完整命令见 [benchmarks/README.md](benchmarks/README.md) 和 V2.1 报告。

核心冻结输出：

- [V2.1 报告](docs/FORECASTING_V2.1_REPORT.md)
- [V2 报告](docs/FORECASTING_V2_REPORT.md)
- [全量对比实验综合报告](docs/ALL_COMPARISON_REPORT.md)
- [全量对比实验综合报告 PDF](docs/ALL_COMPARISON_REPORT.pdf)
- [V2.1 指标](benchmarks/v21/metrics_v21.json)
- [V2.1 6 项协议检查](benchmarks/v21/V21_PROTOCOL_CHECKS.json)
- [V2 13 项协议检查](benchmarks/PROTOCOL_CHECKS.json)
- [V2.1 代码差异](benchmarks/v21/diffs/CODE_DIFF_SUMMARY.md)
- [最终库存工程场景报告](benchmarks/inventory_scenarios/REPORT.md) 与 [完整指标](benchmarks/inventory_scenarios/metrics.json)
- [Agent 集成验证](benchmarks/AGENT_INTEGRATION_CHECKS.json)
- [版本历史](CHANGELOG.md) 与 [Release 说明](docs/RELEASE_NOTES_V2.1.md)

发布流程不重新训练模型或修改指标。

## 测试

```bash
uv run pytest tests/unit -q
uv run pytest benchmarks/v21/retail_stocks/tests/test_cold_start_v21.py -q
```

V2.1 冻结回归结果：

- 目标 planning/Agent 测试：`9 passed`
- 完整单元测试：`310 passed`，7 个既有 Alembic 依赖弃用警告
- V2.1 协议检查：`6/6 passed`

测试报告保存在 `docs/test-results/v2.1-unit-tests.txt`，Agent 校验结果保存在 `benchmarks/AGENT_INTEGRATION_CHECKS.json`。

## 局限性与 Benchmark-only 边界

- M5 没有真实库存、MOQ、提前期、供应商成本与仓库容量；全局模型只覆盖冻结的 1,750 条序列。
- Retail Stocks 具有匿名商品属性、稀疏需求和缺失库存区间；43–46 周已经在前序 V2 中查看，不是新的外部盲测集。
- FreshRetailNet 的销量经过未知因子归一化，缺货状态不是实际库存数量，且没有潜在需求标签。
- CQR 在时间相关和分布迁移下不提供无条件严格覆盖保证；本发布不声称 CQR 一定改善。
- Agent 的 M5 补货工具仅用于历史 benchmark 演示。没有真实企业库存与采购参数前，不应产生真实采购指令。
- V1、V2、V2.1 的记录均保留；V2 中受泄漏影响的冷启动指标被明确标记为失效，不得用于效果宣传。

## License

应用代码采用 Apache-2.0；数据集许可与来源独立记录于 [benchmarks/datasets/README.md](benchmarks/datasets/README.md)。
