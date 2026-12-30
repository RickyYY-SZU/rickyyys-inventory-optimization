# 数据集级选模与物品级路由对比实验报告

> **实验性质：** 本报告比较冻结的数据集级统一选模与新增的物品级路由实验层。未新增模型、未调整模型超参数、未修改既有冻结指标。物品级路由只改变每个商品使用哪个既有候选模型，并在验证证据不足时回退到数据集级模型。

## 1. 结论摘要

实验不支持“物品级路由全面优于数据集级”：

- **M5：** 物品级 WAPE `0.3965`，相对数据集级 `0.3941` 变差 `-0.62%`；RMSE 改善 `2.96%`。
- **Retail Stocks：** 物品级 WAPE 改善 `0.88%`，但 RMSE 变差 `8.15%`，且只有 `208/1246` 个商品满足覆盖条件。
- **FreshRetailNet-50K：** 物品级 WAPE 变差 `1.98%`，RMSE 改善 `0.67%`，绝对 Bias 有所下降。

因此，物品级路由保留为**实验性叠加层**，不替换当前 Agent 和库存优化的数据集级默认路由。

## 2. 路由设计

### 2.1 路由单元

三个数据集都按 `product_id / item_id / product_no` 聚合所有门店的验证行：

- 同一商品的所有门店共享同一模型；
- 商品级模型只在该商品的验证预测上选择；
- 不在商品乘以门店粒度对每个门店单独切换模型，避免更碎的模型分布和过拟合。

### 2.2 固定选择规则

对每个商品：

1. 汇总其所有门店、所有预测步长的验证目标和候选预测；
2. 先要求验证样本量达到最低要求，并至少有两个非零验证目标；
3. 排除 `|Bias| > 25%` 的候选；
4. 在合格候选中最小化 `0.50×WAPE + 0.25×|Bias| + 0.25×RMSE/mean(actual)`；
5. 若样本不足、非零目标不足或没有候选通过门槛，回退到数据集级默认模型。

M5、Retail Stocks、FreshRetailNet-50K 的最低验证行数分别为 `4`、`4`、`7`；最低非零目标数均为 `2`。

## 3. 总体对比

![路由覆盖率](../benchmarks/product_selection/figures/01_route_coverage.png)

| 数据集 | 默认模型 | 物品级覆盖 | 回退 | 数据集 WAPE | 物品级 WAPE | WAPE 变化 | RMSE | Bias | 逐商品改善/持平/变差 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| M5 | ETS | 1203/1281 | 78 | 0.3941 | 0.3965 | -0.62% | 6.9124 → 6.7077 | -1.84% → -2.77% | 451/367/412 |
| Retail Stocks | Global_LightGBM_Tweedie | 208/1246 | 1038 | 1.5230 | 1.5096 | +0.88% | 0.4640 → 0.5018 | 1.24% → -1.53% | 84/304/24 |
| FreshRetailNet-50K | Global_LightGBM_Tweedie | 447/524 | 77 | 0.3509 | 0.3578 | -1.98% | 0.6845 → 0.6799 | -5.08% → -3.31% | 82/332/110 |

说明：WAPE 变化为正值表示物品级更好，负值表示更差；逐商品统计只包含测试期有实际销量的商品。

## 4. 模型分布

![物品级模型分布](../benchmarks/product_selection/figures/02_model_distribution.png)

| 数据集 | Naive | Mean4 | Mean7 | ETS | TSB | Global Tweedie |
|---|---:|---:|---:|---:|---:|---:|
| M5 | 114 | 193 | 0 | 316 | 302 | 356 |
| Retail Stocks | 20 | 39 | 0 | 47 | 55 | 1085 |
| FreshRetailNet-50K | 67 | 0 | 125 | 0 | 0 | 332 |

### M5

- 1,281 个商品中 1,203 个获得物品级覆盖，78 个回退；
- 最终使用模型最多的是 Global Tweedie `356` 个、ETS `316` 个、TSB `302` 个；
- 78 个回退中 74 个因没有候选通过 Bias 门槛，4 个因非零验证目标不足。

M5 的物品级 WAPE 略差，但 RMSE 更低，说明路由降低了部分大误差，同时改变了总量误差结构。不能只根据 RMSE 改善就宣称路由更优。

### Retail Stocks

- 1,246 个商品中仅 208 个满足物品级覆盖条件，1,038 个回退到 Tweedie；
- 回退原因包括 882 个商品非零验证目标不足、129 个商品无模型通过 Bias 门槛和 27 个商品验证行数不足；
- WAPE 小幅改善 `0.88%`，但 RMSE 变差 `8.15%`，绝对 Bias 也略有增加；
- 逐商品上看，84 个改善、304 个持平、24 个变差，346 个商品在测试期没有有效销量，无法判断 WAPE。

Retail 的覆盖比例很低，说明在 4 周验证窗口下，大多数商品没有足够稀疏需求证据支持切换到非 Tweedie 模型。

### FreshRetailNet-50K

- 524 个商品中 447 个获得物品级覆盖，77 个回退；
- Global Tweedie `332` 个、Mean7 `125` 个、Naive `67` 个；
- WAPE 变差 `1.98%`，但 RMSE 小幅改善 `0.67%`；
- 逐商品结果中 82 个改善、332 个持平、110 个变差。

7 天验证窗口对商品级选模偏短，Tweedie 的全局优势不能稳定转化为逐商品优势。

## 5. 指标与逐商品结果

![指标对比](../benchmarks/product_selection/figures/03_metric_comparison.png)

![逐商品结果](../benchmarks/product_selection/figures/04_product_outcomes.png)

![回退原因](../benchmarks/product_selection/figures/05_fallback_reasons.png)

物品级路由在 M5 中使 451 个商品的 WAPE 改善，但同样使 412 个商品变差；Retail Stocks 中改善 84 个、变差 24 个、持平 304 个；FreshRetailNet-50K 中改善 82 个、变差 110 个、持平 332 个。改善与退化并存，说明逐商品选择存在明显的选择方差。

## 6. 逐步长表现

![逐步长 WAPE](../benchmarks/product_selection/figures/06_horizon_wape.png)

- M5 的物品级路由在短期步长没有稳定超过数据集级，较长步长表现随步长变化；
- Retail Stocks 的部分短期步长 WAPE 改善，但并非所有步长同时改善；
- FreshRetailNet-50K 的多个步长 WAPE 出现退化。

因此，物品级路由应按步长和商品分层使用，而不是直接把所有商品切换到独立模型。

## 7. 工程与科学边界

1. **回顾性测试窗口已查看：** M5 270–273 周、Retail 43–46 周、FreshRetailNet 91–97 天均在前序版本中被查看，不是全新的外部盲测。
2. **物品级选择存在选择方差：** 验证窗口越短、零值越多，商品级模型选择的方差越大。
3. **按商品聚合跨门店：** 同一个商品的所有门店共享模型，可能掩盖门店间差异；它比商品×门店级更稳定，但不是最细粒度方案。
4. **区间尚未物品级重校准：** 本实验只比较点预测路由；如果把不同模型混入同一数据集，需要为每个商品匹配对应的 CQR/残差 Conformal 校准，当前没有直接改写现有最终报告中的区间结论。
5. **库存优化仍使用数据集级冻结输入：** 为避免把未通过总体评估的路由直接扩散到补货决策，CP-SAT 库存场景保持既有冻结结果。
6. **不能根据测试集重选模型：** 本报告只报告固定验证规则后的回顾性表现，不使用最终测试集反向调整门槛。

## 8. 产物与复现

路由清单：

- `data-planning-global/product_level_routes.json`
- `backend/src/analytics_agent/planning/product_routes.py`（按数据集和商品解析覆盖、回退与默认模型）

实验指标：

- `benchmarks/product_selection/m5_product_routing_metrics.json`
- `benchmarks/product_selection/retail_product_routing_metrics.json`
- `benchmarks/product_selection/frn_product_routing_metrics.json`

复现命令：

```powershell
uv run python benchmarks/product_selection/run_m5_product_routing.py
uv run python benchmarks/product_selection/run_retail_candidate_generation.py
uv run python benchmarks/product_selection/run_retail_product_routing.py
uv run python benchmarks/product_selection/run_frn_candidate_generation.py
uv run python benchmarks/product_selection/run_frn_product_routing.py
uv run python benchmarks/product_selection/build_product_route_manifest.py
uv run python benchmarks/product_selection/build_product_routing_report.py
```

原始数据需要通过 `M5_CALENDAR`、`RETAIL_PANEL_PATH`、`FRN_RAW_DIR` 指向本地路径；大型原始数据不进入 Git。

## 9. 建议

1. 保留当前数据集级模型作为最终默认路线；
2. 保留物品级路由清单作为可审计的实验层，供后续 shadow evaluation 使用；
3. 只有在更长验证窗、足够非零目标、稳定的商品级收益和独立时间窗口验证后，才把物品级路由提升为 Agent 默认路径或库存优化输入；
4. 若继续研究，应在报告新模型或新路由时同时报告区间校准和库存结果，不能只迁移点预测。
