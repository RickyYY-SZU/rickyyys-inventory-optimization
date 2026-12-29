# 全量对比实验综合报告

生成日期：2026-12-29
固定随机种子：`42`
数据来源：M5 Forecasting Accuracy、Retail Transactions and Stocks Data、FreshRetailNet-50K；三套数据集独立训练与评估，不做跨数据集拼接。

> 本报告只读取仓库中已冻结的 V1/V2/V2.1 指标和最终库存场景结果生成，不重新训练、不调参、不修改任何历史指标。

## 1. 阅读说明与基准边界

报告中每个实验组都同时提供 PNG 与 PDF 图表。所有图表均直接由下列 JSON/CSV 文件生成：

- M5 原 30 条聚合实验：`benchmarks/m5/forecast_benchmark.json`、`component_ablation.json`、`optimization_comparison.json`。
- M5 全局 1,750 条 SKU × 门店序列：`benchmarks/m5_sku_store/global_forecast_metrics.json`。
- Retail Stocks：`benchmarks/retail_stocks/*.json` 与 `benchmarks/v21/retail_stocks/*.json`。
- FreshRetailNet-50K：`benchmarks/frn50k/stockout_metrics.json`。
- 最终库存工程场景：`benchmarks/inventory_scenarios/metrics.json`。

不同数据集的绝对金额、WAPE 和 Fill Rate **不直接跨集合并表**；只有在同一数据集、同一时间口径、同一评估场景下才比较优劣。

## 2. M5：原 30 条聚合基准

M5 原实验覆盖 30 条 department × store 序列和 120 个测试点。ETS 基线使用 SES、Holt 和 damped Holt；升级路径增加 Naive、Mean4、Seasonal Naive、52 周加法与乘法 Holt-Winters，并保留滚动选模和 Conformal 校准。

![M5 original forecast](../benchmarks/comparison_report/figures/01_m5_original_forecast.png)

基线 ETS 的 WAPE 为 7.98%，升级 Conformal 为 8.05%；Seasonal Naive 对照为 13.43%。升级路径把 RMSE 从 790.19 降至 729.77，但 WAPE 基本持平、区间宽度明显增加。

![M5 original ablation](../benchmarks/comparison_report/figures/02_m5_original_ablation.png)

多季节滚动选模把 WAPE 从 8.26% 降到 8.05%；Conformal 把 95% 区间覆盖率从 72.50% 提升到 88.33%，平均宽度从 1309.33 增至 2440.78。

![M5 original inventory](../benchmarks/comparison_report/figures/03_m5_original_inventory.png)

在 M5 实现的测试需求上，风险感知策略将缺货量从 16,869 降到 3,455，Fill Rate 从 97.49% 提升到 99.49%，总成本从 812,468.31 增加到 870,368.60。这是服务水平换成本的权衡，不是全面降本。

## 3. M5：SKU × 门店全局预测

全局实验从 30,490 条序列中按稳定 ID 哈希分层选择 1,750 条。B–E 使用 Global LightGBM Tweedie；D 为商品层级属性模型，E 在 D 上加入 item ID。

![M5 global point ablation](../benchmarks/comparison_report/figures/04_m5_global_point_ablation.png)

D 的 WAPE 为 39.76%，低于 Naive 的 47.15% 和 Mean4 的 41.94%；相对 Naive、Mean4 分别降低约 15.68% 和 5.20%。但 C/E 加入 item ID 没有变好，说明属性消融增益有限，不能把 WAPE 改善全部归因于深度学习式表示。

![M5 global intervals](../benchmarks/comparison_report/figures/05_m5_global_intervals.png)

M5 全局 CQR 95% 覆盖率为 95.73%、平均宽度 16.16；CQR 校准增量为 `0.0`，与未校准分位数相同。残差 Conformal 的 Interval Score 更差，不能因为宽度更窄就认为尾部覆盖更好。

## 4. Retail Stocks：普通需求预测与模型选择

Retail Stocks V2 以 46 个完整周、11,097 个商品-门店对构造周面板。A–E 消融使用三次滚动窗口，匹配样本为 55,873 行。

![Retail ordinary A-E](../benchmarks/comparison_report/figures/06_retail_ordinary_ablation.png)

Retail V2 的 B WAPE 为 100.62%，但 Bias 为 -91.66%，存在严重低估；C/D/E 均未稳定超过 B。该结果保留为失败实验，不能用较高“准确率”展示。

Retail V2.1 内部验证只使用第 19–22 周，选择时不看第 43–46 周。未加门槛时会选择 L1；加入“Bias 绝对值不超过 25%”后，Tweedie 入选。

![Retail V2.1 model selection](../benchmarks/comparison_report/figures/08_retail_v21_demand_selection.png)

Tweedie 在内部验证上的 Bias 为 3.06%，WAPE 为 1.8097。图中橙色柱为最终选择模型，红色虚线为预设 Bias 门槛。

![Retail V2.1 retrospective](../benchmarks/comparison_report/figures/09_retail_v21_demand_retrospective.png)

在已被前序版本查看过的 43–46 周回顾性窗口，Tweedie 的 WAPE 为 1.5230、Bias 为 1.24%。该窗口不是新的外部盲测集。

## 5. Retail Stocks：分位数、CQR 与频率分层

V2 原分位数区间对三个方法做时间隔离比较：

![Retail quantile CQR](../benchmarks/comparison_report/figures/07_retail_quantile_cqr.png)

未校准、残差 Conformal 和 CQR 的覆盖率分别为 97.88%、93.73%、97.88%。CQR 没有收缩区间，仍保持较宽覆盖。

V2.1 按训练期需求频率和预测步长进一步拆分：

![Retail V2.1 probability](../benchmarks/comparison_report/figures/10_retail_v21_probability.png)

CQR 整体覆盖为 97.52%，低频组覆盖 99.06%，高频组覆盖 92.54%。覆盖率不是库存周期服务水平，也不是 Fill Rate，三者在报告中分别定义。

## 6. Retail Stocks：冷启动与未见 SKU

V2 冷启动存在明确泄漏：`history_weeks > 0` 覆盖了 1/2 周历史，且价格/成本使用了完整窗口聚合。因此 V2 的冷启动指标（原 WAPE 记录保留）**无效，不作为效果结论**。

V2.1 修复后分别执行“同类别未见 SKU”和“整类别未见”两条独立协议；两条协议都隔离时间、SKU 和商品组。

![Cold start protocols](../benchmarks/comparison_report/figures/11_cold_start_protocols.png)

同类别未见协议中，类别曲线基线的 WAPE 为 1.1074，KNN 为 1.1893；整类别未见协议中，division 曲线为 2.1672，KNN 为 1.8630，且 KNN Bias 从 34.48% 改善到 -3.80%。结论是“依赖场景、有限收益”，不是 KNN 全面胜出。

## 7. FreshRetailNet-50K：短周期与缺货分层

FreshRetailNet 只预测归一化观测销量，不构造潜在需求。测试数据共 34,783 行、4,969 条哈希序列。

![FreshRetailNet comparison](../benchmarks/comparison_report/figures/12_freshretailnet_stockout.png)

LightGBM 总体 WAPE 为 34.81%，Mean7 为 36.60%，相对改善约 4.90%。严重缺货组 LightGBM WAPE 仍为 87.82%，该组观测销量受到缺货截断，不能解释为无约束需求预测效果。

## 8. 库存策略对比

### 8.1 Retail V2 五策略

![Retail V2 inventory](../benchmarks/comparison_report/figures/13_retail_v2_inventory.png)

V2 主配置中，确定性/随机期望 CP-SAT 选择零订货，CVaR CP-SAT 增加订货以降低尾部风险；经典 Newsvendor 和 Base-stock 没有约束可行性保护，MOQ 违规被显式保留。图表同时展示成本与 Fill Rate，避免只看成本。

### 8.2 Retail V2.1 公平消融

![Retail V2.1 inventory ablations](../benchmarks/comparison_report/figures/14_retail_v21_inventory_ablations.png)

V2.1 在 3 家门店、36 个商品和 60 个共同场景上分别固定预测/比较优化器、固定 CVaR 比较预测输入。当前高初始库存与稀疏需求使多个随机 CP-SAT 选择零订货，Mean4 会过度预测并增加库存；这说明风险模型的效果依赖库存与需求结构，不能跨配置直接宣称普遍优于经典策略。

### 8.3 最终确定性 CP-SAT 工程场景

![Final scenarios](../benchmarks/comparison_report/figures/15_final_inventory_scenarios.png)

正常库存场景 CP-SAT 总成本 4345.90、Fill Rate 25.00%，优于 No-reorder；低库存场景 Fill Rate 从 3.95% 提升到 23.68%；50% 需求突增压力测试下 CP-SAT Fill Rate 为 45.83%。高库存和极紧预算/容量下 CP-SAT 选择不订货或遵守约束，未违规。

![Final cost breakdown](../benchmarks/comparison_report/figures/16_final_inventory_cost_breakdown.png)

最终模型全部 CP-SAT 状态为 `OPTIMAL`，容量、预算和 MOQ 违规为 0；Base-stock 在稀疏预测和 MOQ 5 约束下投影为零订货，这是基线自身的离散批次局限。

## 9. 跨实验总结

1. **预测层：** M5 全局 D 的小幅属性增益和日更预测的低 WAPE 结果支持“全球模型 + 冻结基准”；但 Retail 的稀疏需求和 FreshRetailNet 的缺货截断必须分别评价。
2. **概率层：** 分位数与 CQR 在区间覆盖上有效，但覆盖率和区间宽度必须和 Interval Score、频率分层一起看；不能把高覆盖直接当作高业务价值。
3. **冷启动层：** V2.1 修复泄漏后，KNN 在整类别未见场景有合理 Bias，但在同类别未见场景未超过类别基线；不制造真实新品结论。
4. **库存层：** 库存优化对初始库存、MOQ、预算、容量和预测误差高度敏感；CP-SAT 在正常、低库存、需求突增下体现价值，在极紧约束和高库存下不订货是正确行为。
5. **数据边界：** M5 无真实库存与采购参数；Retail 的属性匿名且部分库存区间缺失；FreshRetailNet 无潜在需求标签。三套数据集的数字不合并成单一“综合提升率”。

## 10. 图表清单与复现

```bash
uv run python benchmarks/build_all_comparison_report.py
```

运行脚本会重新读取冻结 JSON 并生成 `benchmarks/comparison_report/figures/` 下 16 张 PNG + PDF 图表；本次报告不训练模型、不改变配置，只重新渲染已有实验数据。
