# Risk-aware Analytics & Inventory Optimization Agent

[English README](README.en.md) 路 [预测模块最终 PDF 报告](docs/FORECASTING_FINAL_REPORT.pdf) 路 [实验索引](docs/EXPERIMENT_INDEX.md) 路 [数据集说明](benchmarks/datasets/README.md)

一个面向自然语言数据分析、需求预测和库存决策的 Agent 工程，使用 FastAPI、LangGraph、React、统计与 LightGBM 预测模型和 OR-Tools。系统保留通用 Text-to-SQL 与图表工具，通过 Plan-and-Execute 动态 DAG、Planner-Executor-Verifier、SQLGlot 只读门禁、数据血缘和证据哈希形成可验证链路。

> **边界声明：** 当前项目是可复现的 benchmark 与历史演示，不是生产采购系统。M5 不含真实库存和采购参数；FreshRetailNet 的目标是被缺货截断的观测销量，不是潜在需求；Retail Stocks 的商品属性为匿名编码。Agent 返回的模拟库存、MOQ、成本、容量和预算不能直接作为真实采购单。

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
    TOOLS --> ROUTE["统一预测路由<br/>Naive / Mean / ETS / TSB / Tweedie / KNN"]
    ROUTE --> INTERVAL["残差 Conformal / Quantile + CQR"]
    INTERVAL --> OPT["Deterministic CP-SAT"]
    OPT --> VERIFY["Verifier / 约束校验"]
    VERIFY --> API
    DATA["M5 / Retail Stocks / FreshRetailNet<br/>独立训练与评估，不跨集合合并"] -.-> ROUTE
    DATA -.-> OPT
```

## Agent 工作流与可信证据链

- **双路径工作流：** 简单请求进入 ReAct；复杂请求由 Planner 生成动态 DAG，支持依赖解析、并发执行、失败传播和局部重规划。
- **持久化与事务防护：** 节点输入输出哈希、原子 JSON Checkpoint 和已完成节点恢复机制保存在 [`dag_runtime.py`](backend/src/analytics_agent/agent/dag_runtime.py)。
- **Planner-Executor-Verifier：** Executor 只能调用白名单工具；Verifier 检查 SQL 安全、数据血缘、任务输出和数值证据。
- **失败关闭：** SQLGlot AST 门禁拒绝写操作、多语句和危险函数；血缘不匹配、证据篡改或约束冲突时返回错误，不伪造成功结果。
- **统一预测路由：** 模型选择、验证依据、预测值和区间方法随工具响应返回；默认库存优化为 Deterministic CP-SAT。
- **兼容原有接口：** 保留 `forecast_demand`、`optimize_inventory`、`analyze_inventory_health`、`sku_demand_forecast`、`sku_inventory_plan` 和 `global_sku_catalog`。

## 三数据集与最终实验矩阵

三个数据集独立训练、独立验证、独立评估，不进行跨数据集拼接。

| 数据集 | 固定用途 | 最终时间口径 |
|---|---|---|
| [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) | 长期历史需求、年度季节性、1–4 周 SKU×门店预测 | 训练 1–217 周；验证 218–269 周；270–273 周为已查看回顾性窗口 |
| [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1) | 商品属性、间歇性需求、模拟冷启动、区间校准、库存优化 | 46 个完整周；内部验证与 43–46 周回顾性窗口 |
| [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | 1–7 天观测销量与缺货截断鲁棒性 | 90 天训练+验证；随后 7 天官方评估数据 |

官方下载方式、许可证、文件大小、SHA-256、审计和预处理流程见
[`benchmarks/datasets/README.md`](benchmarks/datasets/README.md)。大型原始文件不进入 Git。

### 最终模型矩阵

| 模型 | M5 | Retail Stocks | FreshRetailNet |
|---|---|---|---|
| Naive | 支持 | 支持 | 支持 |
| Mean4 / Mean7 | 支持 Mean4 | 支持 Mean4 | 支持 Mean7 |
| ETS | 支持 | 支持 | — |
| TSB | 支持 | 支持 | — |
| Global LightGBM Tweedie | 支持 | 支持 | 支持 |
| KNN + 商品属性 | — | 支持 | — |
| 分位数回归 + CQR | 支持 | 支持 | — |

最终选模规则在测试前固定：先要求历史验证 `|Bias| ≤ 25%`，再最小化
`0.50*WAPE + 0.25*|Bias| + 0.25*RMSE/mean(actual)`。测试窗口不参与选模或校准。

最终冻结结果为：

| 数据集 | 最终点预测 | 区间方法 |
|---|---|---|
| M5 | **ETS** | Validation residual Conformal |
| Retail Stocks | **Global LightGBM Tweedie** | LightGBM Quantile + CQR |
| FreshRetailNet-50K | **Global LightGBM Tweedie** | 最终矩阵不要求区间 |

可机读路由：[`data-planning-global/final_forecast_routes.json`](data-planning-global/final_forecast_routes.json)。

## 点预测结果

### M5：统一验证选择 ETS

M5 使用 70 个 store×department 层内按稳定 ID 哈希抽取的 1,750 条 SKU×门店序列。所有候选均通过 Bias 门槛，ETS 复合分最低：

| 模型 | 验证 WAPE | 验证 RMSE | 验证 Bias | 回顾性测试 WAPE |
|---|---:|---:|---:|---:|
| Naive | 0.4938 | 8.0763 | -3.28% | 0.4715 |
| Mean4 | 0.4463 | 7.3773 | -2.01% | 0.4043 |
| **ETS** | **0.4327** | **7.1499** | **-1.55%** | **0.3941** |
| TSB | 0.4613 | 7.4681 | -4.35% | 0.4172 |
| Global LightGBM Tweedie | 0.4383 | 7.8534 | -7.14% | 0.4074 |

ETS 的验证 WAPE 相对 Naive 降低 `12.37%`。270–273 周结果来自已查看窗口，不是全新盲测集。来源：[`benchmarks/final_selection/m5_selection_metrics.json`](benchmarks/final_selection/m5_selection_metrics.json)。

### Retail Stocks：Tweedie 控制严重低估

| 模型 | 验证 WAPE | 验证 Bias | 43–46 周 WAPE | 43–46 周 Bias |
|---|---:|---:|---:|---:|
| Naive | 1.9718 | +35.20% | 1.3676 | -14.14% |
| Mean4 | 1.8906 | +31.83% | 1.4016 | -3.55% |
| ETS | 1.8195 | +17.72% | 1.3843 | -12.33% |
| TSB | 2.2486 | +69.19% | 1.3316 | -22.65% |
| **Global LightGBM Tweedie** | **1.8097** | **+3.06%** | **1.5230** | **+1.24%** |

只有 ETS 和 Tweedie 通过 Bias 门槛，Tweedie 复合分更低。WAPE 仍高于 Zero 诊断基线的 `1.0`，因此结论是修复严重低估，而不是获得通用的高精度稀疏需求模型。来源：[`benchmarks/final_selection/retail_selection_metrics.json`](benchmarks/final_selection/retail_selection_metrics.json)。

### FreshRetailNet：矩阵要求的 Tweedie 补充实验

实验复用原有抽样、特征、时间切分和固定超参数，只把目标函数改为 Tweedie，没有增加新模型或调参。

| 模型 | 验证 WAPE | 测试 WAPE | 测试 Bias | 严重缺货测试 WAPE |
|---|---:|---:|---:|---:|
| Naive | 0.4295 | 0.4340 | -1.85% | 0.9327 |
| Mean7 | 0.3709 | 0.3660 | +0.55% | 0.9095 |
| **Global LightGBM Tweedie** | **0.3514** | **0.3509** | **-5.08%** | **0.8657** |

Tweedie 测试 WAPE 相对 Mean7 降低 `4.14%`；严重缺货组仍有较高误差和偏差，且目标是被缺货截断的观测销量。来源：[`benchmarks/final_selection/frn_selection_metrics.json`](benchmarks/final_selection/frn_selection_metrics.json)。

## 冷启动预测

冷启动统一使用 **KNN + 商品属性**，覆盖 Zero-shot、1、2、4 周 Few-shot。V2.1 已修复每个历史场景必须精确匹配 `history_weeks == h` 的泄漏问题，并将价格、成本和候选集合限制在预测时点之前。

| 协议 | KNN 总体 WAPE | 简单曲线 WAPE | 结论 |
|---|---:|---:|---|
| 同类别未见 SKU | 1.1893 | 1.1074 | KNN 未超过类别曲线 |
| 整类别未见 | **1.8630** | 2.1672 | KNN 同时改善 WAPE 与 Bias |

KNN 的收益依赖协议，不能表述为全面胜出。完整 0/1/2/4 周结果在
[`benchmarks/final_selection/retail_selection_metrics.json`](benchmarks/final_selection/retail_selection_metrics.json)。

## 概率预测与区间校准

### M5：ETS 残差 Conformal

| 指标 | 校准前 | 校准后 |
|---|---:|---:|
| 95% 覆盖率 | 83.77% | **95.49%** |
| 平均区间宽度 | 11.1628 | 15.5850 |
| Interval Score | 28.8771 | 38.1778 |

校准提高覆盖率，但扩大区间并恶化 Interval Score。验证窗口 218–269 同时用于选模和校准，未声称时间序列上的无条件严格覆盖。

### Retail Stocks：Quantile + CQR

| 方案 | 95% 覆盖率 | 平均宽度 | Interval Score |
|---|---:|---:|---:|
| 未校准分位数 | 97.52% | 1.1600 | 1.8683 |
| 残差 Conformal | 94.96% | 1.0591 | 2.1936 |
| CQR | 97.52% | 1.1600 | 1.8683 |

CQR 的 `qhat=0`，增量为零；项目不声称 CQR 必然改善。预测区间覆盖率、库存周期服务水平和 Fill Rate 是不同指标，不直接等同。

## 库存优化

默认路线只使用：

- **主算法：** 现有 OR-Tools Deterministic CP-SAT。
- **补货基线：** Constrained Base-stock。
- **诊断参考：** No Reorder。

输入为 Retail Stocks 最终统一路由选中的 Tweedie 条件均值预测。三种方法共享相同的初始库存、实际或独立模拟需求、成本、MOQ、提前期、预算和容量。

| 场景 | CP-SAT 订货 | CP-SAT 成本 | No-reorder 成本 | CP-SAT Fill | No-reorder Fill |
|---|---:|---:|---:|---:|---:|
| 正常库存 | 5 | 4345.90 | 4571.30 | **25.00%** | 18.42% |
| 低库存 | 15 | 4779.26 | 5457.13 | **23.68%** | 3.95% |
| 高库存 | 0 | 3723.64 | 3723.64 | 32.89% | 32.89% |
| 预算受限 | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% |
| 容量受限 | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% |
| 独立模拟需求突增 50% | 5 | 1460.30 | 1501.74 | **45.83%** | 33.33% |

全部场景确定性 CP-SAT 返回 `OPTIMAL`，容量、预算和 MOQ 违规为零。高库存与强约束场景不强行订货是合理结果。Base-stock 因稀疏预测对应的离散采购量常低于 MOQ 5，在投影后全部为零订单。完整指标见
[`benchmarks/final_selection/inventory/metrics.json`](benchmarks/final_selection/inventory/metrics.json)。

## Agent 使用

自然语言示例：

```text
预测 FOODS_1_001 在 WI_2 未来 4 周的需求。
用模拟库存给 FOODS_1_001 / WI_2 生成 95% 服务水平的补货计划。
检查当前已校验库存快照中的过库商品。
```

Python 工具示例：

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
    mode="auto",  # final default: deterministic CP-SAT
    service_level=0.95,
    horizon_weeks=4,
)
```

`sku_demand_forecast` 返回模型名称、选模依据、最终区间和预测行。`sku_inventory_plan` 返回补货计划、预算/MOQ/提前期/容量校验结果，以及 `simulated` 和 `not_for_production_purchase` 标记。`mode="stochastic"` 仅作为显式历史兼容路径，不是默认路线。

## 快速启动

要求 Python 3.11+、`uv`、Node.js 20+ 和 `pnpm`。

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

访问 <http://localhost:8000>。API Key、`config.yaml`、数据库和大型数据集不会提交。

## 最终复现

```powershell
uv run python benchmarks/final_selection/run_m5_selection.py
uv run python benchmarks/final_selection/run_retail_selection.py
uv run python benchmarks/final_selection/run_frn_selection.py
uv run python benchmarks/final_selection/build_final_routes.py
uv run python benchmarks/final_selection/run_final_inventory_scenarios.py
uv run python benchmarks/final_selection/build_forecasting_final_report.py
```

M5 与 FreshRetailNet 原始数据按 [`benchmarks/datasets/README.md`](benchmarks/datasets/README.md) 获取，并分别通过 `M5_CALENDAR`、`FRN_RAW_DIR` 指向本地路径。Retail Stocks 周面板可通过 `RETAIL_PANEL_PATH` 指向已清洗文件。

最终交付：

- [预测模块最终 PDF 报告](docs/FORECASTING_FINAL_REPORT.pdf)
- [预测模块最终 Markdown 报告](docs/FORECASTING_FINAL_REPORT.md)
- [数据集级 vs 物品级选模对比 PDF](docs/PRODUCT_VS_DATASET_SELECTION_REPORT.pdf)
- [数据集级 vs 物品级选模对比 Markdown](docs/PRODUCT_VS_DATASET_SELECTION_REPORT.md)
- [历史报告归档索引](docs/archive/README.md)
- [统一路由](data-planning-global/final_forecast_routes.json)
- [最终库存实验指标](benchmarks/final_selection/inventory/metrics.json)
- [实验索引](docs/EXPERIMENT_INDEX.md)
- [版本记录](CHANGELOG.md)

## 测试与 CI

```bash
uv run pytest tests/unit -q
uv run ruff check backend/src tests
uv run ruff format --check backend/src tests
uv run mypy backend/src/analytics_agent
```

最终冻结检查：

- 单元测试：`322 passed, 8 warnings`
- MCP 传输集成测试：`6 passed, 4 warnings`
- Ruff lint：通过
- Ruff format：通过
- Mypy：60 个源文件无错误
- Frontend TypeScript/Vite build：通过；ESLint `0 errors, 8 warnings`
- 六场景 CP-SAT：全部 `OPTIMAL`，容量/预算/MOQ 零违规

## 历史模型与失败记录

Croston、SBA、LightGBM L1/L2/Poisson、Hurdle、Seasonal Naive 52，以及 Stochastic CP-SAT、CVaR、Newsvendor 全部保留源码、历史指标和复现能力，但不再进入默认精简流程。参见：

- [V1 升级记录](docs/archive/v1/ADVANCED_UPGRADE.md)
- [V2 报告](docs/archive/v2/FORECASTING_V2_REPORT.md)
- [V2.1 报告](docs/archive/v2.1/FORECASTING_V2.1_REPORT.md)
- [历史全量对比报告](docs/archive/v2.1.1/ALL_COMPARISON_REPORT.pdf)
- [V2.1 库存场景报告](benchmarks/inventory_scenarios/REPORT.md)

## 局限

- 所有测试窗口均已在前序版本中查看，不属于新的外部盲测。
- M5 没有真实库存、MOQ、提前期、供应商成本或容量；Agent 补货仅为显式模拟。
- Retail Stocks 为匿名属性、稀疏需求，并存在缺失库存区间。
- FreshRetailNet 销量经过未知因子归一化，缺货状态不是库存数量，也没有潜在需求标签。
- 时间序列 Conformal/CQR 不提供无条件严格覆盖保证。
- 本项目到此冻结，不继续调参或新增实验场景。

## License

应用代码采用 Apache-2.0。数据许可与来源见 [`benchmarks/datasets/README.md`](benchmarks/datasets/README.md)。
