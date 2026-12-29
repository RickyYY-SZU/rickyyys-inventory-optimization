# 库存优化 Agent 最终预测与库存实验报告

> **冻结边界：** 本报告只展示最终精简技术路线。M5、Retail Stocks、FreshRetailNet-50K 独立训练、独立验证、独立评估，没有跨数据集合并。所有库存、MOQ、成本、容量、预算均为明确标注的模拟参数，不能作为生产采购指令。

## 1. 最终结论

最终路线以预先固定的规则选模：先要求内部验证 `|Bias| ≤ 25%`，再最小化
`0.50*WAPE + 0.25*|Bias| + 0.25*RMSE/mean(actual)`。测试窗口只用于选模后的回顾性报告，不参与反向调参。

| 数据集 | 最终点预测 | 最终区间 | 回顾性结果 |
|---|---|---|---|
| M5 | **ETS** | Validation residual Conformal | WAPE `0.3941`，Bias `-1.84%` |
| Retail Stocks | **Global_LightGBM_Tweedie** | LightGBM Quantile + CQR | WAPE `1.5230`，Bias `1.24%` |
| FreshRetailNet-50K | **Global_LightGBM_Tweedie** | 最终矩阵不要求区间 | WAPE `0.3509`，Bias `-5.08%` |

结论有三点需要同时保留：

1. **没有强制使用 LightGBM。** M5 的统一验证选择 ETS；Retail Stocks 与 FreshRetailNet 选择 Global LightGBM Tweedie。
2. **没有夸大校准收益。** M5 的 Conformal 覆盖改善，但区间宽度和 Interval Score 变差；Retail CQR 的 `qhat=0`，增量为零。
3. **没有夸大库存算法优势。** 六个固定场景中，Deterministic CP-SAT 在正常、低库存和需求突增场景降低短缺成本并提升 Fill Rate；高库存、预算和容量受限场景三种方法趋同。Base-stock 因稀疏预测低于 MOQ 而全部投影为零订单，这是基线的真实局限。

## 2. 数据集与最终实验矩阵

![最终数据集与模型矩阵](../../../benchmarks/final_selection/figures/01_dataset_model_matrix.png)

### 2.1 三个数据集的分工

- **M5 Forecasting Accuracy：** 长期历史需求、年度季节性与 1–4 周 SKU×门店预测；使用冻结的 1,750 条分层 SKU×门店序列。
- **Retail Transactions and Stocks Data：** 匿名商品属性、间歇性需求、未见商品泛化、1/2/4 周模拟冷启动、区间校准和库存优化；使用 46 个完整周。
- **FreshRetailNet-50K：** 1–7 天短周期归一化观测销量与缺货分层诊断；不构造潜在需求。

原始大型数据不进入 Git；官方来源、许可证、文件大小、SHA-256、数据审计和预处理假设保存在
[`benchmarks/datasets/README.md`](../../../benchmarks/datasets/README.md)。

### 2.2 退出默认流程的模型

Croston、SBA、LightGBM L1/L2/Poisson、Hurdle、Seasonal Naive 52 以及 Stochastic CP-SAT、CVaR、Newsvendor 的源码、指标和复现记录全部保留，但不再出现在默认预测和补货路线中。Zero 只作为稀疏需求诊断基线。

## 3. 点预测对比

### 3.1 M5：统一验证选择 ETS

![M5 统一验证选模](../../../benchmarks/final_selection/figures/02_m5_validation.png)

| 模型 | 验证 WAPE | 验证 RMSE | 验证 Bias | 复合分 |
|---|---:|---:|---:|---:|
| Naive | 0.4938 | 8.0763 | -3.28% | 0.533476 |
| Mean4 | 0.4463 | 7.3773 | -2.01% | 0.482508 |
| ETS | 0.4327 | 7.1499 | -1.55% | 0.466686 |
| TSB | 0.4613 | 7.4681 | -4.35% | 0.498941 |
| Global_LightGBM_Tweedie | 0.4383 | 7.8534 | -7.14% | 0.507737 |

所有候选均通过 25% Bias 门槛。**ETS** 的复合分最低；其验证 WAPE 相对 Naive 降低
`12.37%`，相对 Mean4 降低 `3.06%`。Global LightGBM Tweedie 的验证 WAPE 略高于 ETS，且 RMSE、Bias 与复合分更差，因此不因“模型更复杂”而自动入选。

![M5 回顾性测试](../../../benchmarks/final_selection/figures/03_m5_retrospective_test.png)

| 模型 | 回顾性 WAPE | RMSE | Bias | 预测总量 |
|---|---:|---:|---:|---:|
| Naive | 0.4715 | 8.3160 | -3.37% | 53796.00 |
| Mean4 | 0.4043 | 7.1517 | -0.74% | 55260.00 |
| ETS | 0.3941 | 6.9124 | -1.84% | 54645.07 |
| TSB | 0.4172 | 7.2254 | -5.56% | 52573.91 |
| Global_LightGBM_Tweedie | 0.4074 | 8.2669 | -10.69% | 49721.29 |

在已查看的 270–273 周，ETS 的 WAPE 为 `0.3941`，较 Naive 降低
`16.43%`。该窗口不是全新盲测集；分类口径为冻结的 1,750 条 SKU×门店序列。

### 3.2 Retail Stocks：Tweedie 控制低估并通过门槛

![Retail 点预测统一选模](../../../benchmarks/final_selection/figures/04_retail_point_selection.png)

| 模型 | 内部验证 WAPE | 验证 RMSE | 验证 Bias | 复合分 |
|---|---:|---:|---:|---:|
| Naive | 1.9718 | 0.4463 | 35.20% | — |
| Mean4 | 1.8906 | 0.3413 | 31.83% | — |
| ETS | 1.8195 | 0.3367 | 17.72% | 2.02077275 |
| TSB | 2.2486 | 0.3246 | 69.19% | — |
| Global_LightGBM_Tweedie | 1.8097 | 0.3121 | 3.06% | 1.8605825 |

只有 ETS 与 Global LightGBM Tweedie 通过 `|Bias| ≤ 25%`。Tweedie 的内部验证 Bias 为
`3.06%`，复合分 `1.8606`，低于 ETS 的
`2.0208`，因此入选。Naive、Mean4、TSB 均因 Bias 超过门槛被排除。

| 模型 | 43–46 周 WAPE | RMSE | Bias |
|---|---:|---:|---:|
| Naive | 1.3676 | 0.5903 | -14.14% |
| Mean4 | 1.4016 | 0.5119 | -3.55% |
| ETS | 1.3843 | 0.5081 | -12.33% |
| TSB | 1.3316 | 0.4823 | -22.65% |
| Global_LightGBM_Tweedie | 1.5230 | 0.4640 | 1.24% |

在已查看的 43–46 周，Tweedie WAPE 为 `1.5230`、Bias 为
`1.24%`。WAPE 仍高于稀疏诊断基线 `1.0`，因此结论是“修复严重低估并控制总量偏差”，不是“高精度完成”。

### 3.3 FreshRetailNet：仅补充矩阵要求的 Tweedie

沿用原 V2 的抽样、特征、时间切分和固定超参数，只把目标函数改为最终矩阵要求的 Tweedie；没有新增模型或调参。

![FreshRetailNet 点预测](../../../benchmarks/final_selection/figures/05_freshretailnet_selection.png)

| 模型 | 验证 WAPE | 测试 WAPE | 测试 Bias | 严重缺货测试 WAPE |
|---|---:|---:|---:|---:|
| Naive | 0.4295 | 0.4340 | -1.85% | 0.9327 |
| Mean7 | 0.3709 | 0.3660 | 0.55% | 0.9095 |
| Global_LightGBM_Tweedie | 0.3514 | 0.3509 | -5.08% | 0.8657 |

Global_LightGBM_Tweedie 的验证复合分为 `0.3512`，在三个批准候选中最低。回顾性测试 WAPE 为
`0.3509`，相对 Mean7 的 `0.3660` 降低
`4.14%`。严重缺货组 WAPE 仍为
`0.8657`，Bias 为
`60.75%`；目标是被缺货截断的观测销量，不是潜在需求。

## 4. 冷启动预测

Retail Stocks 冷启动统一使用 **KNN + 商品属性**。V2.1 已修复 1/2/4 周历史被四周历史覆盖的泄漏，并将价格、成本、属性和候选集合限制在预测时点之前。

![冷启动 Zero-shot 与 1/2/4 周 Few-shot](../../../benchmarks/final_selection/figures/06_cold_start_history.png)

| 协议 | 历史周 | KNN WAPE | 类别/division 曲线 WAPE | KNN Bias |
|---|---:|---:|---:|---:|
| 同类别未见 SKU | 0 | 1.0934 | 1.0455 | -71.16% |
| 同类别未见 SKU | 1 | 1.2224 | 1.1118 | -55.06% |
| 同类别未见 SKU | 2 | 1.2918 | 1.1793 | -48.01% |
| 同类别未见 SKU | 4 | 1.5627 | 1.3959 | -29.59% |
| 整类别未见 | 0 | 1.6514 | 2.5702 | -29.75% |
| 整类别未见 | 1 | 1.9218 | 2.1261 | 1.51% |
| 整类别未见 | 2 | 1.8066 | 2.0172 | -8.32% |
| 整类别未见 | 4 | 2.0761 | 1.9516 | 21.78% |

同类别未见 SKU 协议中，KNN 总体 WAPE 为
`1.1893`，未超过类别曲线基线的
`1.1074`。整类别未见协议中，KNN WAPE 为
`1.8630`，优于 division 基线的
`2.1672`，Bias 也更接近零。

这说明 KNN 对整类别未见更合理，但不是所有冷启动协议都优于简单曲线。该实验是对未见 SKU 和模拟冷启动的回顾性评估，不等于真实新品上市前的盲测。

## 5. 概率预测与区间校准

### 5.1 M5：ETS 使用残差 Conformal

![M5 区间校准前后](../../../benchmarks/final_selection/figures/07_m5_interval_calibration.png)

| 指标 | 校准前 | 校准后 |
|---|---:|---:|
| 95% 覆盖率 | 83.77% | 95.49% |
| 平均区间宽度 | 11.1628 | 15.5850 |
| Interval Score | 28.8771 | 38.1778 |

校准后覆盖率从 `83.77%` 提升至
`95.49%`，但平均宽度从 `11.1628` 增至
`15.5850`，Interval Score 也变差。残差 Conformal 的价值是覆盖可靠性，而不是无条件缩小区间。
校准 `qhat` 为 `10.831192`；验证窗口同时用于选模和校准，项目没有剩余未接触的校准窗口，因此不声称时间序列上的无条件严格覆盖。

### 5.2 Retail Stocks：CQR 无额外增量

![Retail 分位数与 CQR](../../../benchmarks/final_selection/figures/08_retail_interval_calibration.png)

| 方案 | 95% 覆盖率 | 平均宽度 | Interval Score |
|---|---:|---:|---:|
| 未校准分位数 | 97.52% | 1.1600 | 1.8683 |
| 残差 Conformal | 94.96% | 1.0591 | 2.1936 |
| CQR | 97.52% | 1.1600 | 1.8683 |

CQR 的校准量 `qhat=0`，因此与未校准分位数完全相同；没有覆盖或宽度增量。残差 Conformal 覆盖率接近名义值，但 Interval Score 更差。预测区间覆盖率、库存周期服务水平和 Fill Rate 是三个不同概念，本报告不将它们等同。

## 6. 库存优化与六场景对照

库存决策输入统一使用 Retail Stocks 最终路由选中的 Tweedie 预测。固定参数为 4 周决策期、提前期 1 周、MOQ 5 件、持有成本率 `0.01`、缺货成本倍数 `2.0`、固定随机种子 `42`。三种方法共享相同初始库存、成本、需求、MOQ、预算和容量。

只有三个方法进入最终对照：

- **Deterministic CP-SAT：** 主优化算法。
- **Constrained Base-stock：** 补货策略基线。
- **No Reorder：** 诊断参考。

![六场景成本与 Fill Rate](../../../benchmarks/final_selection/figures/09_inventory_cost_fill.png)

| 场景 | CP-SAT 订货 | CP-SAT 成本 | No-reorder 成本 | CP-SAT Fill | No-reorder Fill | Base-stock 订货 | 违规 | 求解秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal_inventory | 5 | 4345.90 | 4571.30 | 25.00% | 18.42% | 0 | 0 | 0.0371 |
| low_inventory | 15 | 4779.26 | 5457.13 | 23.68% | 3.95% | 0 | 0 | 0.0410 |
| high_inventory | 0 | 3723.64 | 3723.64 | 32.89% | 32.89% | 0 | 0 | 0.0402 |
| budget_constrained | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% | 0 | 0 | 0.0398 |
| capacity_constrained | 0 | 4571.30 | 4571.30 | 18.42% | 18.42% | 0 | 0 | 0.0265 |
| demand_surge_50pct | 5 | 1460.30 | 1501.74 | 45.83% | 33.33% | 0 | 0 | 0.0419 |

CP-SAT 在正常库存场景比 No-reorder 降低总成本
`225.40`、Fill Rate 提升
`6.58` 个百分点；低库存场景降低成本
`677.87`、Fill Rate 提升
`19.74` 个百分点；需求突增场景降低成本
`41.44`、Fill Rate 提升
`12.50` 个百分点。

高库存、预算受限和容量受限场景中，CP-SAT 不为了“有动作”而强行采购。全部场景返回 `OPTIMAL`，容量、预算和 MOQ 违规均为零。Base-stock 在全部场景投影为零订单，原因是稀疏预测对应的离散补货量经常低于 MOQ 5；这暴露了简单基线在离散批次约束下的局限。

![订货量与求解耗时](../../../benchmarks/final_selection/figures/10_inventory_orders_runtime.png)

## 7. Agent 集成与统一路由

冻结路由文件为 [`data-planning-global/final_forecast_routes.json`](../../../data-planning-global/final_forecast_routes.json)。Agent 保持原有双路径、动态 DAG、Planner-Executor-Verifier、SQL 安全门禁与证据链，并新增以下最终路由语义：

1. `sku_demand_forecast` 返回模型名称、验证选择依据、ETS 规格、点预测、校准区间和时间范围。
2. `sku_inventory_plan` 默认 `auto` 直接走 Deterministic CP-SAT，返回补货计划、预算/MOQ/提前期/容量校验结果。
3. `mode="stochastic"` 仅作为历史兼容路径，显式调用旧 LightGBM/CQR/CVaR 实现，不再由默认流程自动触发。
4. 每个响应都保留 `historical_benchmark_demonstration_only`、`not_for_production_purchase` 和模拟库存假设标记。

端到端检查覆盖自然语言工具链 JSON、M5 单品预测、补货计划、不可行冲突诊断和显式历史 stochastic 模式。

## 8. 测试、CI 与复现

- 完整单元测试：`318 passed, 8 warnings`，没有跳过或弱化校验。
- MCP 传输集成测试：`6 passed, 4 warnings`。
- Ruff lint：通过。
- Ruff format check：通过。
- Mypy：`60 source files` 无错误。
- Frontend TypeScript/Vite build：通过；ESLint 为 `0 errors, 8 warnings`。
- 最终六场景库存检查：全部 CP-SAT `OPTIMAL`，容量/预算/MOQ 零违规。

复现命令：

```powershell
uv run python benchmarks/final_selection/run_m5_selection.py
uv run python benchmarks/final_selection/run_retail_selection.py
uv run python benchmarks/final_selection/run_frn_selection.py
uv run python benchmarks/final_selection/build_final_routes.py
uv run python benchmarks/final_selection/run_final_inventory_scenarios.py
uv run python benchmarks/final_selection/build_final_report.py
```

M5 与 FreshRetailNet 的原始数据需要先按 `benchmarks/datasets/README.md` 下载，并通过环境变量
`M5_CALENDAR`、`FRN_RAW_DIR` 指向本地路径；大型原始数据不提交 Git。

## 9. 失败实验、局限与冻结结论

- Retail Stocks 最终 Tweedie 的 WAPE 仍高于全零诊断基线；它解决的是严重低估，不是把稀疏预测变成高精度问题。
- FreshRetailNet 严重缺货组误差和偏差仍然很高；缺货状态不是真实库存数量，观测销量不是潜在需求。
- M5 校准提高了覆盖率，但扩大了区间并恶化 Interval Score；验证窗口被复用于选模和校准。
- CQR 在 M5 与 Retail 的 `qhat` 均为零；项目没有声称 CQR 必然改善。
- KNN 冷启动只在整类别未见协议上明显优于 division 曲线，在同类别未见协议上弱于类别曲线。
- CP-SAT 在部分高库存和强约束场景不订货是约束下的合理结果；实验不预设优化器必须优于基线。
- 所有回溯测试窗口均已被前序版本查看，不是新的外部盲测集。

本项目到此冻结：不新增算法、数据集、实验场景或功能，也不为了追求更好看的结果继续调参。
