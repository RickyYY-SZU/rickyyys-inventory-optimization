# 库存优化 Agent V2.1：第二轮审查定向修复报告

生成日期：2026-12-28
固定随机种子：`42`
V2 原始报告、指标、脚本副本和压缩包均保留；V2.1 在独立 `benchmarks/v21/` 目录运行。

## 1. 修复前后结论

- **P0 冷启动泄漏已修复并重跑。** 旧脚本的 `history_weeks > 0` 会把 1/2 周历史覆盖成 4 周；V2 冷启动指标现标记为探索性失效。V2.1 使用精确 `history_weeks == h`，价格/成本/属性按 origin as-of，候选集合也按 origin 可知库存过滤。新增未来数据篡改测试通过。
- **冷启动模型结论发生变化且更保守。** 同类别未见 SKU：类别曲线 F WAPE 1.1074，真实 KNN 1.1893；整类别未见：division 曲线 2.1672，KNN 1.8630 且 Bias 从 34.48% 改善到 -3.80%。KNN 并未在两套协议全面胜出。
- **P1 严重低估得到控制，但没有得到“全面更优”。** 内部验证中旧 L1 的 Bias 为 -98.96%，被 ±25% 硬门槛排除；Tweedie 以 Bias 3.06%、WAPE 1.8097 入选。回顾性 43–46 周上，Tweedie 预测 2041.0/2016，Bias 1.24%、WAPE 1.5230；相对旧 V2 L1 在相近窗口的 Bias -83.69% 有明显改善，但 WAPE 仍高于 Zero baseline 的 1.0。
- **P2 没有强制 CQR 变好。** V2.1 CQR 95% 覆盖 97.52%、宽度 1.160、Interval Score 1.868；CQR 校准量仍为 0。需求频率分层覆盖从 99.06% 到 92.54%，不能把整体 95% 覆盖解释为每个 SKU 或每个补货周期都满足 95% 服务水平。
- **P3 库存闭环已变为公平、多门店、约束可核对实验。** 范围从 V2 单店 21 商品扩展为 3 家门店、36 个商品，固定 60 个共同评估场景，分别完成优化器消融和预测器消融；经典 Newsvendor/Base-stock 均投影到相同 MOQ、预算、容量约束，违规为 0。当前真实初始库存较高、未来需求稀疏，CP-SAT 选择不订货仍是期望成本最优；Mean4 会过度预测并购买更多库存以换取略高 Fill Rate。
- **P4 Agent 版本化集成通过。** 默认 artifact 切到 `m5_sku_store_v2_1`，版本 `2.1.0-benchmark`，返回 M5 时间范围和生产边界。支持 0.90/0.95 两个校准服务水平；无可行解返回冲突核心与重规划建议。目标测试 `9 passed in 2.79s`，完整单元测试 `310 passed, 7 warnings in 31.03s`。

## 2. P0：冷启动数据泄漏修复

### 2.1 历史场景掩码

- 旧逻辑：`mask = result["history_weeks"].to_numpy() > 0`，所有 1/2/4 周场景都写入同一四周历史块，最终 4 周赋值覆盖 1/2 周。
- V2.1：`mask = result["history_weeks"] == history_weeks`，每个场景只处理当前 `h` 对应的历史列。
- 回归测试 `test_exact_history_masks_keep_one_two_and_four_week_blocks` 使用确定序列验证：
  - 1 周历史：count=1、total=10、mean=10；
  - 2 周历史：count=2、total=19、mean=9.5；
  - 4 周历史：count=4、total=34、mean=8.5。

### 2.2 as-of-origin 与特征级未来篡改测试

- 商品描述、Division/Category/Subcategory/Segment/Supplier、售价、单位成本只使用 `week_index <= origin_week` 的最新记录向前填充；13 周均值只取 `origin-12..origin`。
- 候选商品-门店对要求 origin 当时或之前已有库存记录；origin 之后才出现的 pair 被删除。
- `test_future_mutation_does_not_change_asof_features_or_candidates` 把 origin 之后的售价/成本改成 `99999/88888`、描述/Division/供应商改为篡改值，并加入只在未来出现的商品；修复前后的 origin 时点特征逐行完全相等，未来商品未进入候选。
- 测试结果：`3 passed`（`benchmarks/v21/retail_stocks/tests/test_cold_start_v21.py`）。

### 2.3 两套独立冷启动协议

协议 A：`seen_category_unseen_sku` 按 Product Subcategory 隔离商品组，类别可重叠；协议 B：`whole_category_unseen` 按 Product Category 整组隔离。两者都同时满足时间、商品 ID、组 ID 不重叠。

| 协议 | 模型 | n | 预测总量 | WAPE | RMSE | Bias |
| --- | --- | --- | --- | --- | --- | --- |
| seen_category_unseen_sku | F_category_curve_baseline | 4370 | 237.75254 | 1.1074 | 0.7015 | -81.13% |
| seen_category_unseen_sku | K_knn_similarity | 4370 | 496.262535 | 1.1893 | 0.6771 | -60.61% |
| seen_category_unseen_sku | G_attributes_time_history | 4370 | 39.648488 | 1.0155 | 0.7175 | -96.85% |
| seen_category_unseen_sku | H_knn_history | 4370 | 73.879306 | 1.0277 | 0.7134 | -94.14% |
| whole_category_unseen | F_division_curve_baseline | 39597 | 3438.749357 | 2.1672 | 0.2843 | 34.48% |
| whole_category_unseen | K_knn_similarity | 39597 | 2459.776391 | 1.8630 | 0.2923 | -3.80% |
| whole_category_unseen | G_attributes_time_history | 39597 | 0.707285 | 1.0003 | 0.2910 | -99.97% |
| whole_category_unseen | H_knn_history | 39597 | 0.45507 | 1.0002 | 0.2910 | -99.98% |

- 协议 A 中 F 仍优于 KNN 与 G/H；G 虽 WAPE 1.0155 接近 1，但 Bias -96.85%，属于近零预测，不代表业务可用。
- 协议 B 中 KNN 比 division 曲线有更合理的 Bias 和 WAPE，但 WAPE 仍 1.8630；整类别未见对现有匿名属性非常困难。
- KNN 使用排除未来字段后的 division、supplier、组别、as-of 价格、季节和可用描述 token 距离，K=25；它不是类别均值改名。

冷启动 95% 区间：

| 协议 | 方法 | 覆盖率 | 平均宽度 | Interval Score |
| --- | --- | --- | --- | --- |
| seen_category_unseen_sku | uncalibrated | 93.07% | 1.002 | 4.068 |
| seen_category_unseen_sku | residual_conformal | 57.07% | 0.041 | 11.212 |
| seen_category_unseen_sku | cqr | 93.07% | 1.002 | 4.068 |
| whole_category_unseen | uncalibrated | 94.37% | 0.015 | 2.576 |
| whole_category_unseen | residual_conformal | 98.42% | 1.000 | 1.329 |
| whole_category_unseen | cqr | 95.57% | 1.013 | 1.343 |

CQR 在两套协议分别覆盖 93.07% 与 95.57%；整类别协议下残差 Conformal 覆盖反而更高，不能只看某一套协议宣传 CQR。

## 3. P1：需求模型选择与低估修复

### 3.1 内部分层协议

- 队列定义只用第 1–18 周；内部训练目标 1–18 周，内部验证目标 19–22 周。19–22 周在 V2 中属于训练区域，没有作为 V2 最终测试。
- 选择规则固定为：先要求内部验证 `abs(total Bias) <= 0.25`，再最小化 `0.50*WAPE + 0.25*abs(Bias) + 0.25*RMSE/mean(actual)`。加入 Bias 门槛是因为不加门槛时 L1 仍以 Bias -98.96% 入选。
- 最终 43–46 周仍是 V2 已查看窗口；V2.1 不声称它是新的外部未见测试。选择只看 19–22，最终窗口只做回顾性诊断。

| 模型 | WAPE | RMSE | Bias | P50 Pinball | 综合分 | 通过Bias门槛 |
| --- | --- | --- | --- | --- | --- | --- |
| Zero | 1.0000 | 0.3271 | -100.00% | 0.0412 | 1.7435 | 否 |
| Naive | 1.9718 | 0.4463 | 35.20% | 0.0811 | 2.4293 | 否 |
| Mean4 | 1.8906 | 0.3413 | 31.83% | 0.0778 | 2.0616 | 否 |
| SES | 1.8195 | 0.3367 | 17.72% | 0.0718 | 2.0208 | 是 |
| Croston | 2.4706 | 0.3339 | 93.77% | 0.1017 | 2.4840 | 否 |
| SBA | 2.3953 | 0.3299 | 84.08% | 0.0986 | 2.4100 | 否 |
| TSB | 2.2486 | 0.3246 | 69.19% | 0.0925 | 2.2832 | 否 |
| LGBM_L1 | 1.0037 | 0.3261 | -98.96% | 0.0413 | 1.7398 | 否 |
| LGBM_L2 | 1.9748 | 0.3127 | 25.00% | 0.0813 | 1.9997 | 是 |
| LGBM_Poisson | 1.9512 | 0.3115 | 21.08% | 0.0803 | 1.9744 | 是 |
| LGBM_Tweedie | 1.8097 | 0.3121 | 3.06% | 0.0745 | 1.8606 | 是 |
| Hurdle | 1.9624 | 0.3122 | 22.26% | 0.0808 | 1.9852 | 是 |

最终选择：`LGBM_Tweedie`。未加门槛时会选 `LGBM_L1`；加入门槛后 L1 被排除，Tweedie 在合格候选中 WAPE 与 Bias 综合最佳。

### 3.2 回顾性最终窗口

| 模型 | 实际总量 | 预测总量 | WAPE | RMSE | Bias |
| --- | --- | --- | --- | --- | --- |
| Zero | 2016.0 | 0.0 | 1.0000 | 0.5310 | -100.00% |
| Naive | 2016.0 | 1731.0 | 1.3676 | 0.5903 | -14.14% |
| Mean4 | 2016.0 | 1944.333333 | 1.4016 | 0.5119 | -3.55% |
| SES | 1990.0 | 1744.681513 | 1.3843 | 0.5081 | -12.33% |
| Croston | 2016.0 | 1768.984749 | 1.4295 | 0.4792 | -12.25% |
| SBA | 2016.0 | 1680.535512 | 1.4062 | 0.4786 | -16.64% |
| TSB | 2016.0 | 1559.375027 | 1.3316 | 0.4823 | -22.65% |
| LGBM_L1 | 2016.0 | 351.333218 | 1.0060 | 0.4968 | -82.57% |
| LGBM_L2 | 2016.0 | 2400.596129 | 1.6161 | 0.4644 | 19.08% |
| LGBM_Poisson | 2016.0 | 2291.400504 | 1.6085 | 0.4641 | 13.66% |
| LGBM_Tweedie | 2016.0 | 2040.982611 | 1.5230 | 0.4640 | 1.24% |
| Hurdle | 2016.0 | 2331.501524 | 1.6036 | 0.4656 | 15.65% |

Tweedie 解决的是“几乎不预测”（旧 Bias -91.66%）问题，而不是把 WAPE 降低到 1 以下。其 1.24% Bias 与 1.5230 WAPE 同时表明：模型开始预测销量，但稀疏长尾仍使单位误差较大。Tweedie 的 RMSE 0.4640 也高于 Zero 的 0.5310，没有隐藏失败指标。

## 4. P2：概率预测、频率分层与口径区分

概率模型在目标 1–38 周训练，39–42 周独立校准，43–46 周测试；条件均值采用内部选择的 Tweedie。

| 95% 方法 | 覆盖率 | 平均宽度 | Interval Score |
| --- | --- | --- | --- |
| uncalibrated | 97.52% | 1.160 | 1.868 |
| residual_conformal | 94.96% | 1.059 | 2.194 |
| cqr | 97.52% | 1.160 | 1.868 |

| 需求频率组 | n | CQR覆盖率 | 宽度 | Interval Score | Tweedie WAPE |
| --- | --- | --- | --- | --- | --- |
| intermittent_lt_0p1 | 7272 | 99.06% | 1.031 | 1.385 | 1.4233 |
| low_0p1_to_0p3 | 3131 | 95.59% | 1.160 | 1.990 | 1.3363 |
| regular_ge_0p3 | 1046 | 92.54% | 2.057 | 4.864 | 1.1083 |

- 低频组覆盖 99.06%，高频组只有 92.54%；总体 97.52% 掩盖了频率异质性。
- 1–4 步 CQR 覆盖分别为 97.88%、96.20%、98.23%、97.85%。
- 预测区间覆盖率回答“实际需求落在区间内的比例”；库存周期服务水平回答“一个需求周期是否完全满足”；Fill Rate 是“已满足件数/需求件数”。三者产生机制不同，未互相替代。

## 5. P3：公平库存闭环实验

### 5.1 范围、场景与共同参数

- 选择训练期 demand 最高的 3 家合格门店：STR-1198, STR-1044, STR-1006；每店最多 12 个商品，共 36 个商品-门店对。
- 商品按训练期需求/第42周期末库存排序；第43–46周只用于完整库存覆盖 mask，不按测试销量排序。该覆盖筛选并非随机试验，结论存在选择偏差。
- 共同评估：60 个 bootstrap 四块（weeks 31–42 真正未截断历史），所有优化器和预测器共享同一评估矩阵。
- 预测器优化场景：由 weeks 13–28 共享残差比率块乘各自点预测得到；点预测质量差异保留，误差相关性共享。
- 初始库存为真实清洗后 week-42 库存；单位成本/售价为训练中位数；持有率 1.00%、缺货倍数 2.0、MOQ 5、提前期 1 周、服务约束 90.00% 均为明确模拟假设。

### 5.2 固定改进概率预测：优化器对比

| 策略 | 状态 | 平均场景Fill | 总体销量Fill | Item-Week服务 | 期望成本 | CVaR-90 | 容量违规 | 预算违规 | MOQ违规 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deterministic_CP_SAT | OPTIMAL | 0.9648 | 0.9592 | 0.9918 | 196.28 | 393.55 | 0.0 | 0.0 | 0.0 |
| Stochastic_CP_SAT | OPTIMAL | 0.9648 | 0.9592 | 0.9918 | 196.28 | 393.55 | 0.0 | 0.0 | 0.0 |
| Stochastic_CP_SAT_CVaR | OPTIMAL | 0.9648 | 0.9592 | 0.9918 | 196.28 | 393.55 | 0.0 | 0.0 | 0.0 |
| Constrained_Newsvendor | OPTIMAL | 0.9648 | 0.9592 | 0.9918 | 662.32 | 859.60 | 0.0 | 0.0 | 0.0 |
| Constrained_BaseStock | OPTIMAL | 0.9648 | 0.9592 | 0.9918 | 196.28 | 393.55 | 0.0 | 0.0 | 0.0 |

- 当前初始库存和低需求下，Deterministic、Stochastic、CVaR 三种 CP-SAT 都返回 OPTIMAL 并选择零订货；三者在共同评估上完全一致。V2.1 不把“三模型结果相同”包装成算法提升，而是指出当前参数下不存在订货收益。
- Constrained Newsvendor 满足全部约束但成本 662.32，高于 CP-SAT 196.28：它购买 20 件额外库存，但没有提升共同评估 Fill Rate。
- Constrained Base-stock 与 CP-SAT 同为零订货；经典策略违规为 0，修复了 V2 中原始 Newsvendor/Base-stock 违反 MOQ 的问题。

### 5.3 固定 CVaR 优化器：预测输入对比

| 预测输入 | 求解状态 | 平均场景Fill | 总体销量Fill | 期望成本 | CVaR-90 | 平均缺货件数 |
| --- | --- | --- | --- | --- | --- | --- |
| Mean4 | OPTIMAL | 0.9742 | 0.9753 | 1133.85 | 1238.15 | 0.717 |
| Intermittent_TSB | OPTIMAL | 0.9648 | 0.9592 | 196.28 | 393.55 | 1.183 |
| LightGBM_Tweedie_Probability | OPTIMAL | 0.9648 | 0.9592 | 196.28 | 393.55 | 1.183 |

Mean4 过度预测诱发 10 件订货，Fill Rate 略高，但期望成本从 196.28 增至 1133.85。TSB 与改进 LightGBM 都因整箱订货成本高于期望缺货损失而选择零订货。该结果表明：在当前高库存假设下，更激进的预测会“提高服务”，但不能据此声称预测更准确。

### 5.4 保留观测销量 43–46 周

| 策略 | Fill Rate | 总成本 | 缺货量 | 容量违规 | 预算违规 | MOQ违规 |
| --- | --- | --- | --- | --- | --- | --- |
| Deterministic_CP_SAT | 1.0000 | 103.12 | 0.0 | 0.0 | 0.0 | 0.0 |
| Stochastic_CP_SAT | 1.0000 | 103.12 | 0.0 | 0.0 | 0.0 | 0.0 |
| Stochastic_CP_SAT_CVaR | 1.0000 | 103.12 | 0.0 | 0.0 | 0.0 | 0.0 |
| Constrained_Newsvendor | 1.0000 | 569.16 | 0.0 | 0.0 | 0.0 | 0.0 |
| Constrained_BaseStock | 1.0000 | 103.12 | 0.0 | 0.0 | 0.0 | 0.0 |

保留观测窗口内所有策略的 Fill Rate 都为 1；这是真实观测结果，但同时存在库存截断：未被库存满足的潜在需求不会出现在销量中。因此它只用于辅助检查，不作为潜在需求真值。

### 5.5 敏感性

| 配置 | 服务水平 | MOQ | 提前期 | 容量倍率 | 平均场景Fill | 期望成本 | CVaR-90 | 容量违规 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high_stockout_cost_x4 | 0.9 | 5 | 1 | 1.0 | 0.9648 | 271.71 | 688.64 | 0.0 |
| high_holding_cost_x2 | 0.9 | 5 | 1 | 1.0 | 0.9648 | 317.12 | 492.02 | 0.0 |
| service_level_0p95 | 0.95 | 5 | 1 | 1.0 | 0.9648 | 196.28 | 393.55 | 0.0 |
| capacity_stress_0p9 | 0.9 | 5 | 1 | 0.9 | 0.9648 | 196.28 | 393.55 | 0.0 |
| lead_time_2_weeks | 0.9 | 5 | 2 | 1.0 | 0.9648 | 196.28 | 393.55 | 0.0 |
| moq_1_unit | 0.9 | 1 | 1 | 1.0 | 0.9648 | 196.28 | 393.55 | 0.0 |

提高缺货成本、持有率、服务水平、改变容量/提前期/MOQ 后，CP-SAT 仍选择零订货，因为初始库存已覆盖当前低需求场景，新增整箱库存的确定性成本高于尾部改善；MOQ=1 也未改变结论。敏感性说明结果由“真实高初始库存 + 稀疏需求”主导，不能外推到低库存或高需求门店。

## 6. P4：Agent V2.1 集成

- V2 artifact 原目录保持不变；V2.1 生成 `data-planning-global/m5_sku_store_v2_1/`，模型文件逐字节复制并增加版本、时间范围、deployment scope 与模型注册表。
- `global_sku_forecast`/`sku_demand_forecast` 返回：模型版本 `2.1.0-benchmark`、M5 观测范围 `2011-01-29` 至 `2016-04-16`、训练/校准/推理周、CQR 服务水平、lineage。
- 服务水平测试覆盖 0.90 与 0.95；未校准到其他水平时明确拒绝，避免误标覆盖率。
- 无解测试：初始库存 0、预算 0、服务水平 95% 返回 `INFEASIBLE`，冲突核心为 `['service_level scenario=0']`，并返回重规划选项，不自动放宽约束。
- 端到端 `FOODS_1_001 @ WI_2` 工具链状态 `OPTIMAL`，独立重采样约束验证 `passed`。所有返回明确 `not_for_production_purchase=true`；这是历史 M5 benchmark 演示，不是真实企业采购。
- Retail Stocks Tweedie 虽在内部验证解决 Bias，但回顾性 WAPE 仍高于 Zero，模型注册表标为 `benchmark_only_not_routed`，未强行接入 Agent 路由。

## 7. 测试、协议检查与代码差异

- 冷启动回归测试：3 passed（精确历史掩码、未来数据篡改、组切分唯一）。
- Agent 目标测试：`9 passed in 2.79s`；完整单元测试：`310 passed, 7 warnings in 31.03s`。
- 机器协议检查：6 项全部通过=true，见 `V21_PROTOCOL_CHECKS.json`。
- V2 原始压缩包未被覆盖，SHA-256 仍为 `1f6d27a0c8704cd6a5cba07309a9f96e90d705f94ecf5f290b9af4b988fa0ad5`。
- V2 → V2.1 代码统一 diff 位于 `diffs/`；摘要见 `diffs/CODE_DIFF_SUMMARY.md`。主要差异：冷启动重构、内部验证模型、概率频率评估、多门店库存闭环、版本化 Agent artifact、无解与服务水平测试。

## 8. 复现命令

```powershell
uv run python benchmarks/v21/retail_stocks/run_cold_start_v21.py
uv run pytest benchmarks/v21/retail_stocks/tests/test_cold_start_v21.py -q
uv run python benchmarks/v21/retail_stocks/run_demand_models_v21.py
uv run python benchmarks/v21/retail_stocks/run_probability_v21.py
uv run python benchmarks/v21/retail_stocks/run_inventory_closed_loop_v21.py
uv run python benchmarks/m5_sku_store/run_m5_sku_store.py
uv run python benchmarks/v21/prepare_agent_artifact_v21.py
uv run python benchmarks/verify_agent_integration.py
uv run python benchmarks/v21/verify_v21_protocols.py
```

## 9. 失败项、已知局限与交付

1. **最终 43–46 周不是新测试集。** 它已在 V2 查看，V2.1 只把它作为冻结选择规则后的回顾性诊断；内部 19–22 也来自同一数据集。
2. **改进模型仍不能称为好模型。** Tweedie 控制了 Bias，但 WAPE 仍高于 Zero，Tweedie RMSE 也高于 Zero；没有足够新数据支持上线。
3. **CQR 没有改善覆盖。** CQR qhat=0，且高频组覆盖低于低频组；不能强行写成提升。
4. **冷启动 KNN 仅在整类别 BM 的 Bias/WAPE 上优于 division 曲线，在两套协议均未稳定优于类别基线。**
5. **库存比较受高初始库存主导。** CP-SAT 不订货是经济最优，三种风险目标与 MOQ=1 都未产生差异；这不能证明算法在低库存/高波动门店无效，也不能证明有效。
6. **真实采购仍被阻塞。** M5 没有库存/采购参数；Retail Stocks 有部分真实库存但匿名、稀疏且库存区间不完整。Agent 的库存补货均为模拟。

交付文件：

- 报告归档副本：`docs/archive/v2.1/benchmark-review/FORECASTING_V2.1_REPORT.md`
- 统一指标：`metrics_v21.json`
- 协议检查：`V21_PROTOCOL_CHECKS.json`
- Agent 集成结果：`../AGENT_INTEGRATION_CHECKS.json`
- 代码差异：`diffs/`
- 图形：`figures/` 6 张 PNG + PDF
- V2.1 压缩包：工作区根目录 `inventory-forecasting-v2.1-review.7z`

本压缩包不包含原始大数据、大型中间 Parquet 或解码后的完整面板。
