# 预测模块最终实验报告

> **报告范围：** 仅覆盖基础预测、ETS、TSB、Global LightGBM Tweedie、冷启动 KNN 与 Conformal/CQR 六个最终模块。三个数据集独立训练、独立验证、独立评估，不跨数据集合并。本报告只整理已冻结的有效结果，不新增模型、实验或指标。

## 1. 数据集介绍

### 1.1 数据集规模与时间范围

| 数据集 | 规模 | 时间跨度 | 本报告用途 |
| --- | --- | --- | --- |
| M5 Forecasting Accuracy | 30,490 条商品×门店序列；最终全局实验按稳定 ID 哈希分层选取 1,750 条 | 273 个完整周：2011-01-29 至 2016-04-16 | 长期历史需求、年度季节性、1–4 周直接预测 |
| Retail Transactions and Stocks Data | 125,751 行销售、2,326 个匿名 SKU、40 家门店、7,491 行退货；库存 284,755 个有效区间 | 源数据 2025-06-01 至 2026-04-24、326 个有销售日期；预测面板使用 46 个完整周 | 商品属性、稀疏/间歇性需求、模拟冷启动、分位数与 CQR |
| FreshRetailNet-50K | 训练 4,500,000 行、评估 350,000 行；50,000 条门店×商品序列；按 ID 哈希抽取 4,969 条 | 训练 2024-03-28 至 2024-06-25（90 天）；评估 2024-06-26 至 2024-07-02（7 天） | 1–7 天归一化观测销量、缺货截断条件下的稳健性 |

### 1.2 实际使用字段

- **M5：** `id / item_id / dept_id / cat_id / store_id / state_id`、日销量 `d_1…d_1969`、日历字段（周、月、季度、节假日、SNAP）和截至预测时点的 `sell_price`。最终目标为 7 个日销量汇总得到的周销量。
- **Retail Stocks：** 销售侧使用 `Product No`、`Store`、`Transaction Date`、`Qty Sold`、`Is Return`、销售类型等；库存与商品侧使用商品描述、Division/Category/Subcategory/Segment、Supplier、单位售价/成本、库存数量和有效日期区间。属性为匿名编码，不能映射为真实品牌。
- **FreshRetailNet：** `city_id`、`store_id`、`product_id`、`dt`、`sale_amount`、`discount`、`holiday_flag`、历史 `stock_hour6_22_cnt` 及商品层级编码。`sale_amount` 是未知全局因子归一化后的观测销量，不是物理件数；缺货小时不是库存数量。

三个数据集分别使用独立时间轴、ID、特征和评估文件，未拼接训练语料。数据许可、官方下载方式、文件大小和校验值见 [`benchmarks/datasets/README.md`](../benchmarks/datasets/README.md)。

![最终数据集与模型矩阵](../benchmarks/final_selection/forecasting_final_figures/01_dataset_model_matrix.png)

## 2. 模型原理

### 2.1 基础预测：Naive、Mean4 / Mean7

- **Naive：** 将最近一期观测值作为未来各步预测，适合短期稳定序列，也是判断复杂模型是否真正有效的底线。
- **Mean4 / Mean7：** 分别使用最近 4 周或 7 天均值，降低单点噪声。M5 与 Retail 使用 Mean4；FreshRetailNet 使用 Mean7。
- **输入：** 单个序列的未来可知历史观测，不需要额外属性。
- **用途：** 低复杂度基线，便于检查模型是否只是复现近期水平。

### 2.2 趋势与季节性预测：ETS

- **原理：** 指数平滑状态空间模型，对历史观测赋予衰减权重。M5 统一选模在每个序列内部于简单指数平滑（SES）、加性趋势 Holt 和阻尼趋势 Holt 之间选择；Retail 的 ETS 候选实现为 SES，在 `0.05–0.95` 的 19 个平滑系数中按历史平方误差选择。
- **M5 冻结配置分布：** SES `694` 条、Holt `681` 条、阻尼 Holt `375` 条。
- **参数配置：** statsmodels 使用优化估计和 `remove_bias=True`；最终选择阶段未加入 52 周季节性状态项，M5 的年度季节信息主要由 Global LightGBM 的日历特征学习。
- **输入：** 单变量历史销量。
- **适用：** 有平稳水平或短期趋势、序列足够长的需求；对强周期短期波动需要年度/星期特征补充。

### 2.3 间歇性需求预测：TSB

- **原理：** TSB（Teunter-Syntetos-Babek）将需求发生概率与发生时的正需求规模分开更新，预测值为两者乘积。
- **参数：** 需求概率平滑系数 `α=0.1`，需求规模平滑系数 `β=0.1`；初始概率由历史非零比例给出。
- **输入：** 单变量历史销量与非零事件序列。
- **适用：** 大量零值、偶发正需求；仅依赖近期水平和均值的模型容易同时出现高频误报或系统性低估。

### 2.4 全局机器学习：Global LightGBM Tweedie

- **原理：** 多条 SKU/门店序列共享一棵全局梯度提升模型，以 Tweedie 损失直接建模非负、零膨胀且右偏的需求均值，避免把条件中位数当作补货所需的均值。
- **直接多步：** `horizon` 作为输入，分别预测未来 1–4 周或 1–7 天，不递归传递上一时刻预测误差。
- **M5 特征：** 历史非零次数；lag `1/2/4/8/13/26/52`；4/13 周均值、标准差和非零比例；增长率、已观察销售时长；预测时点已知价格及 13 周价格变化；horizon、周/月/季度、sin/cos、节假日、SNAP；门店、品类、部门和商品编码。
- **Retail 特征：** lag `1/2/4/8/13/26`、4/13 周均值与标准差、非零比例、增长率、销售年龄、价格与价格变化、促销/非全价比例、时间与 horizon。
- **FreshRetailNet 特征：** horizon、lag `1/2/7`、4/7/14 日均值、7 日标准差、14 日零销量率、历史缺货小时、折扣、目标日星期/月份/节假日及商品层级编码；目标日缺货小时绝不进入特征。
- **冻结参数：**
  - M5：Tweedie `variance_power=1.5`、240 棵树、学习率 `0.04`、63 叶、`min_child_samples=100`。
  - Retail：Tweedie `1.5`、240 棵树、学习率 `0.04`、63 叶、`min_child_samples=80`。
  - FreshRetailNet：Tweedie `1.5`、180 棵树、学习率 `0.05`、63 叶、`min_child_samples=100`；沿用原 V2 抖动、列采样、正则和随机种子，仅按矩阵要求改变损失函数。
- **适用：** 多商品共享规律、存在价格/折扣/日历/商品属性等横截面信号，以及需要均值型点预测的场景。

### 2.5 冷启动预测：KNN + 商品属性

- **原理：** 从训练商品中寻找 `k=25` 个历史相似商品，用相似商品在上市后相同周龄的加权销售曲线预测新商品。
- **距离与特征：** Division/Supplier/商品组不一致惩罚、预测时点已知价格距离、上市季节距离，以及可用商品描述 token 的余弦距离；权重为距离倒数平滑。
- **输入：** 商品静态属性、预测时点可见价格与描述、上市季节；Zero-shot 不使用目标商品销量，Few-shot 只使用精确匹配的 1/2/4 周历史。
- **适用：** 新 SKU 历史不足，但存在可比较商品组和历史上市曲线。

### 2.6 区间校准：Conformal / CQR

- **残差 Conformal：** 对点预测残差绝对值取独立校准集上的有限样本分位数 `q̂`，形成 `[max(0, ŷ−q̂), ŷ+q̂]`。M5 最终 ETS 使用该方式，90%/95% 的 `q̂` 分别为 `7.021403` / `10.831192`。
- **CQR：** LightGBM 原生分位数回归预测 P2.5、P10、P50、P90、P95、P97.5，再在校准集上用分位数区间非一致性分数学习 `q̂`；最终均值由独立 Tweedie 模型提供，不把 P50 当作均值。
- **有限样本与时间序列限制：** Conformal 假设校准与测试样本可交换；时间依赖和分布漂移下不提供无条件严格覆盖保证。

## 3. 实验设计

### 3.1 预测周期与时间划分

| 数据集 | 预测周期 | 训练 | 验证/校准 | 回顾性测试 | 滚动设置 |
| --- | --- | --- | --- | --- | --- |
| M5 | 未来 1–4 周 | 目标周 1–217，共 287,000 行 | 218–269，七个内部 origin：218/226/234/242/250/258/265 | 270–273，7,000 行，已查看窗口 | 每 8 周滚动一次 |
| Retail Stocks | 未来 1–4 周 | 普通预测目标 1–18；概率模型训练至第 38 周 | 普通预测内部验证 19–22；概率校准 39–42 | 43–46，11,449 行，已查看窗口 | 普通预测使用 28,441 个验证目标；概率训练 154,471 行、校准 14,578 行 |
| FreshRetailNet | 未来 1–7 天 | 目标日 1–83 | 84–90，34,783 个评估目标 | 官方评估日 91–97，已在前序 V2 查看 | 直接多步 horizon；抽样仅依赖 ID 哈希 |

![实验时间划分与滚动设计](../benchmarks/final_selection/forecasting_final_figures/02_experiment_timeline.png)

### 3.2 模型选择规则

选模规则在测试前固定：

1. 先比较历史验证 `|Bias|`，只保留 `|Bias| ≤ 25%` 的模型；
2. 在合格候选中最小化 `0.50×WAPE + 0.25×|Bias| + 0.25×RMSE/mean(actual)`；
3. 不因模型更复杂、使用 LightGBM 或测试结果更好而更换模型。

最终选择：

- M5：**ETS**；
- Retail Stocks：**Global LightGBM Tweedie**；
- FreshRetailNet：**Global LightGBM Tweedie**。

### 3.3 评价指标

- **WAPE：** `Σ|预测−实际| / Σ|实际|`，解释为总量误差比例；稀疏数据中 WAPE>1 表示绝对误差总量超过实际总量。
- **RMSE：** 对大误差更敏感，用于防止只看低 WAPE 而选择接近全零的模型。
- **Bias：** `Σ(预测−实际) / Σ实际`；正值表示高估，负值表示低估。
- **Coverage / Width / Interval Score：** 分别评价预测区间是否覆盖、平均宽度和区间失配代价；不把预测区间 Coverage 等同于服务水平或 Fill Rate。

### 3.4 防数据泄漏机制

- 三个数据集严格按时间顺序划分，历史特征只使用预测时点及以前的数据。
- M5 价格只使用 origin 时点可见价格及之前 13 周均值；未来价格不进入特征。
- Retail 冷启动使用精确 `history_weeks == h` 掩码；商品属性、价格、成本和候选邻居均按 origin as-of 约束，并用修改 origin 之后数据的反事实测试验证不变性。
- Retail 概率模型的校准集 39–42 周与测试 43–46 周独立，测试集不参与 CQR/残差校准。
- FreshRetailNet 抽样只由 `store_id|product_id` 的 SHA-256 决定；目标日缺货小时只用于评价分层，不作为已知特征或潜在需求标签。
- 所有最终测试窗口均已在前序版本中查看，本报告仅作选模后的回顾性评价，不宣称为全新盲测。

## 4. 预测结果

### 4.1 M5：ETS 获得最低统一复合分

| 模型 | 验证 WAPE | 验证 RMSE | 验证 Bias | 较 Naive WAPE | 较 Mean4 WAPE |
| --- | --- | --- | --- | --- | --- |
| Naive | 0.4938 | 8.0763 | -3.28% | — | -10.63% |
| Mean4 | 0.4463 | 7.3773 | -2.01% | +9.60% | +0.00% |
| **ETS** | 0.4327 | 7.1499 | -1.55% | +12.37% | +3.06% |
| TSB | 0.4613 | 7.4681 | -4.35% | +6.58% | -3.35% |
| Global_LightGBM_Tweedie | 0.4383 | 7.8534 | -7.14% | +11.23% | +1.79% |

ETS 的验证 WAPE 为 `0.4327`，较 Naive 改善 `+12.37%`，较 Mean4 改善 `+3.06%`。Global LightGBM Tweedie 的验证 WAPE 更高、RMSE 更大、Bias 负向更强，因此未因模型复杂度入选。

![M5 统一验证选模](../benchmarks/final_selection/forecasting_final_figures/03_m5_validation.png)

| 模型 | 270–273 周 WAPE | RMSE | Bias | 较 Naive WAPE |
| --- | --- | --- | --- | --- |
| Naive | 0.4715 | 8.3160 | -3.37% | — |
| Mean4 | 0.4043 | 7.1517 | -0.74% | +14.26% |
| **ETS** | 0.3941 | 6.9124 | -1.84% | +16.43% |
| TSB | 0.4172 | 7.2254 | -5.56% | +11.53% |
| Global_LightGBM_Tweedie | 0.4074 | 8.2669 | -10.69% | +13.60% |

在已查看的 270–273 周，ETS WAPE 为 `0.3941`、Bias `-1.84%`。该结果验证了 ETS 的总体优势，但不是新的盲测成绩。

![M5 回顾性测试](../benchmarks/final_selection/forecasting_final_figures/04_m5_retrospective.png)

### 4.2 Retail Stocks：Tweedie 修复严重总量低估

| 模型 | 验证 WAPE | 验证 RMSE | 验证 Bias | 较 Naive WAPE |
| --- | --- | --- | --- | --- |
| Naive | 1.9718 | 0.4463 | 35.20% | — |
| Mean4 | 1.8906 | 0.3413 | 31.83% | +4.12% |
| ETS | 1.8195 | 0.3367 | 17.72% | +7.72% |
| TSB | 2.2486 | 0.3246 | 69.19% | -14.04% |
| **Global_LightGBM_Tweedie** | 1.8097 | 0.3121 | 3.06% | +8.22% |

只有 ETS 与 Global LightGBM Tweedie 通过 Bias 门槛。Tweedie 的验证 Bias 为 `3.06%`，复合分低于 ETS，因此入选；Naive、Mean4、TSB 均因验证 Bias 超过 25% 被排除。

![Retail Stocks 点预测统一选模](../benchmarks/final_selection/forecasting_final_figures/05_retail_validation.png)

| 模型 | 43–46 周 WAPE | RMSE | Bias | 较 Naive WAPE |
| --- | --- | --- | --- | --- |
| Naive | 1.3676 | 0.5903 | -14.14% | — |
| Mean4 | 1.4016 | 0.5119 | -3.55% | -2.49% |
| ETS | 1.3843 | 0.5081 | -12.33% | -1.23% |
| TSB | 1.3316 | 0.4823 | -22.65% | +2.63% |
| **Global_LightGBM_Tweedie** | 1.5230 | 0.4640 | 1.24% | -11.36% |

Tweedie 的回顾性 Bias 为 `1.24%`，解决了历史 L1 约 `-92%` 的严重低估；但其 WAPE `1.5230` 仍高于全零诊断基线的 `1.0`，说明稀疏长尾预测仍有明显误差。Naive 的回顾性 WAPE 更低，但其验证 Bias 不合格，不能用于事后替换预注册选模结果。

![Retail Stocks 43–46 周回顾性对比](../benchmarks/final_selection/forecasting_final_figures/06_retail_retrospective.png)

### 4.3 FreshRetailNet：Tweedie 优于 Naive 与 Mean7

| 模型 | 验证 WAPE | 测试 WAPE | 测试 RMSE | 测试 Bias | 测试 WAPE 较 Mean7 |
| --- | --- | --- | --- | --- | --- |
| Naive | 0.4295 | 0.4340 | 0.8010 | -1.85% | -18.58% |
| Mean7 | 0.3709 | 0.3660 | 0.6791 | 0.55% | — |
| **Global_LightGBM_Tweedie** | 0.3514 | 0.3509 | 0.6845 | -5.08% | +4.14% |

Tweedie 的验证和回顾性测试复合规则均通过；测试 WAPE `0.3509`，相对 Mean7 改善 `+4.14%`。严重缺货组（目标日缺货 9–16 小时）WAPE 仍为 `0.8657`、Bias `60.75%`，说明观测销量被缺货截断时仍很难准确预测。

![FreshRetailNet 短周期预测](../benchmarks/final_selection/forecasting_final_figures/07_frn_overall.png)

![FreshRetailNet 缺货分层对比](../benchmarks/final_selection/forecasting_final_figures/08_frn_stockout.png)

### 4.4 数据集适用模型结论

- **M5：** ETS 在长期、平滑的聚合需求上验证最优；Global LightGBM Tweedie 可学习日历和横截面特征，但本冻结口径下误差更大，因此作为备选保留。
- **Retail Stocks：** Global LightGBM Tweedie 对稀疏、零膨胀需求的总量偏差控制最好；ETS 是第二合格候选。TSB 在该数据上高估明显，不适合作为默认。
- **FreshRetailNet：** Global LightGBM Tweedie 在短周期观测销量上优于 Mean7 和 Naive；严重缺货层需要单独监控，不能把整体 WAPE 直接套用到缺货层。

## 5. 冷启动实验

### 5.1 协议与隔离

- **同类别未见 SKU：** 按商品 subcategory 分组隔离，训练、校准、测试的商品与子类别均不重叠，但类别信息可共享。
- **整类别未见：** 按产品 category 分组隔离，测试类别及其全部商品在训练阶段均未出现，评估更严格的零历史泛化。
- 两个协议均包含 Zero-shot、1、2、4 周 Few-shot；目标为未来 1–4 周，数值单位沿用 Retail Stocks 观测销量。
- 测试使用 4,370 个目标行（同类别协议）和 39,597 个目标行（整类别协议）；没有真实上市日期，首次销售周作为上市代理，因此属于回顾性模拟冷启动。

![冷启动协议总体对比](../benchmarks/final_selection/forecasting_final_figures/09_cold_start_overall.png)

![冷启动 Zero-shot 与 1/2/4 周 Few-shot 轨迹](../benchmarks/final_selection/forecasting_final_figures/10_cold_start_fewshot.png)

### 5.2 结果

| 协议 | 可用历史周 | KNN WAPE | 类别/Division 曲线 WAPE | KNN Bias | KNN 较曲线 WAPE |
| --- | --- | --- | --- | --- | --- |
| 同类别未见 SKU | 0 | 1.0934 | 1.0455 | -71.16% | -4.58% |
| 同类别未见 SKU | 1 | 1.2224 | 1.1118 | -55.06% | -9.94% |
| 同类别未见 SKU | 2 | 1.2918 | 1.1793 | -48.01% | -9.53% |
| 同类别未见 SKU | 4 | 1.5627 | 1.3959 | -29.59% | -11.95% |
| 整类别未见 | 0 | 1.6514 | 2.5702 | -29.75% | +35.75% |
| 整类别未见 | 1 | 1.9218 | 2.1261 | 1.51% | +9.61% |
| 整类别未见 | 2 | 1.8066 | 2.0172 | -8.32% | +10.44% |
| 整类别未见 | 4 | 2.0761 | 1.9516 | 21.78% | -6.38% |

- 同类别未见 SKU 的总体 KNN WAPE 为 `1.1893`，未超过类别曲线基线 `1.1074`；KNN 的优势并不稳定。
- 整类别未见的总体 KNN WAPE 为 `1.8630`，优于 division 曲线 `2.1672`，Bias 也更接近零。
- Few-shot 历史增加通常能降低预测不确定性，但 KNN 在不同协议上并非单调优于曲线；整类别未见仍需依赖合理的相似商品描述和历史上市曲线。

## 6. 区间校准实验

### 6.1 M5：ETS 残差 Conformal

| 指标 | 校准前（训练残差正态区间） | 校准后（残差 Conformal） | 变化 |
| --- | --- | --- | --- |
| 95% 覆盖率 | 83.77% | 95.49% | +11.71 pp |
| 平均区间宽度 | 11.1628 | 15.5850 | +4.4221 |
| Interval Score | 28.8771 | 38.1778 | +9.3007 |

残差 Conformal 将覆盖率从 `83.77%` 提升到 `95.49%`，但平均区间宽度增加 `4.4221`，Interval Score 增大 `9.3007`。因此应表述为“覆盖改善、宽度代价上升”，而不是“校准后所有指标都更好”。

![M5 区间校准前后](../benchmarks/final_selection/forecasting_final_figures/11_m5_interval_calibration.png)

### 6.2 Retail Stocks：LightGBM Quantile 与 CQR

| 方案 | 95% 覆盖率 | 平均宽度 | Interval Score | q̂ |
| --- | --- | --- | --- | --- |
| 未校准分位数 | 97.52% | 1.1600 | 1.8683 | — |
| 残差 Conformal | 94.96% | 1.0591 | 2.1936 | 0.951968 |
| CQR | 97.52% | 1.1600 | 1.8683 | 0.000000 |

CQR 的 `q̂=0`，因此覆盖率、宽度和 Interval Score 与未校准分位数完全相同，没有额外增量；残差 Conformal 覆盖率更接近 95%，但区间更窄且 Interval Score 更差。该结果保留为“CQR 未必改善”的真实证据。

![Retail Stocks 分位数与 CQR](../benchmarks/final_selection/forecasting_final_figures/12_retail_interval_calibration.png)

### 6.3 M5 历史 LightGBM+CQR 对照

M5 既有 LightGBM 概率对照（不是最终选中的 ETS 点模型）在 7,000 个回顾性目标上：

| 方案 | 95% 覆盖率 | 平均宽度 | Interval Score |
| --- | --- | --- | --- |
| 未校准分位数 | 95.73% | 16.1622 | 23.0822 |
| 残差 Conformal | 95.21% | 15.4813 | 41.1080 |
| CQR | 95.73% | 16.1622 | 23.0822 |

该对照中 CQR 的 `q̂` 同样为 `0.0`，说明 LightGBM 原生 2.5%/97.5% 分位数已在该验证窗上覆盖约 95.73%；不将其误写为“CQR 将覆盖率提升到 95.73%”。

![M5 LightGBM 历史 CQR 对照](../benchmarks/final_selection/forecasting_final_figures/13_m5_cqr_comparator.png)

## 7. 结论

| 问题 | 冻结结论 |
|---|---|
| M5 最适合哪个模型？ | 当前统一滚动验证与复合分选择 **ETS**；它在验证和回顾性窗口均取得最低总体误差。 |
| Retail Stocks 最适合哪个模型？ | **Global LightGBM Tweedie** 通过 Bias 门槛并取得最低复合分；ETS 也通过门槛，但 Tweedie 的偏差更小。 |
| FreshRetailNet 最适合哪个模型？ | **Global LightGBM Tweedie** 相比 Naive 与 Mean7 取得更低 WAPE，但严重缺货组仍不可靠。 |
| TSB 什么时候仍有价值？ | 作为间歇性需求的明确候选保留；在本冻结的 Retail 口径中未通过 Bias 门槛，因此不默认启用。 |
| 冷启动应使用什么？ | **KNN + 商品属性**；整类别未见时优于 division 曲线，同类别未见时未稳定超过类别曲线。 |
| 区间校准是否一定改善？ | **不一定。** M5 覆盖率上升但宽度和 Interval Score 变差；Retail CQR 增量为零；结果必须按覆盖与宽度共同解释。 |

### 7.1 预测模块局限

1. **数据截断：** FreshRetailNet 的观测销量受缺货截断，没有潜在需求标签；Retail Stocks 的缺货/零库存时期也不能无条件视为真实零需求。
2. **窗口非全新盲测：** M5 270–273、Retail 43–46 和 FreshRetailNet 评估日都在前序版本中被查看，只能作为冻结后的回顾性结果。
3. **稀疏需求 WAPE 偏高：** Retail Tweedie 修复了总量低估，但 WAPE 仍高于 Zero 基线；不应将其宣传为高精度稀疏需求预测器。
4. **冷启动依赖商品属性：** Retail 属性是匿名编码且没有真实新品上市日期；冷启动是回顾性模拟，评估结果依赖协议和相似商品集合。
5. **区间方法有假设：** Conformal/CQR 不提供时间依赖和分布漂移下的无条件严格覆盖；窄区间可能伴随较低覆盖，宽区间可能改善覆盖但增加成本。
6. **未加入时序深度模型：** 当前结果基于成熟统计、全局树模型与 Conformal 方法；这降低了数据需求和复杂度，但不能解决所有长周期或强交互需求规律。

### 7.2 指标来源

| 模块 | 有效实验文件 |
| --- | --- |
| M5 最终选模 | `benchmarks/final_selection/m5_selection_metrics.json` |
| Retail 最终选模 | `benchmarks/final_selection/retail_selection_metrics.json` |
| FreshRetailNet 最终选模 | `benchmarks/final_selection/frn_selection_metrics.json` |
| Retail 冷启动 | `benchmarks/v21/retail_stocks/cold_start_v21_metrics.json` |
| Retail 概率与 CQR | `benchmarks/v21/retail_stocks/probability_v21_metrics.json` |
| M5 LightGBM/CQR 历史对照 | `benchmarks/m5_sku_store/global_forecast_metrics.json` |
| 数据来源与审计 | `benchmarks/datasets/README.md`、`benchmarks/retail_stocks/AUDIT.md`、`benchmarks/frn50k/AUDIT.md` |

本报告未新增模型、未重新训练、未修改任何实验指标。历史 V1、V2、V2.1、V2.1.1、V2.1.2 报告及重复图表已移至 [`docs/archive/`](archive/README.md)。
