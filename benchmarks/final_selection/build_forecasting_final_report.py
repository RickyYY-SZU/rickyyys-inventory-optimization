"""Build the single final Chinese forecasting report in Markdown and PDF.

This script only reads frozen metrics and existing prediction figures. It does
not train models, rerun experiments, or change reported metrics.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown
from build_forecasting_final_figures import generate as generate_figures

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FIGURES = ROOT / "figures"
REPORT_MD = REPO / "docs" / "FORECASTING_FINAL_REPORT.md"
REPORT_PDF = REPO / "docs" / "FORECASTING_FINAL_REPORT.pdf"


def read(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def improvement(current: float, baseline: float) -> str:
    value = 100 * (float(baseline) - float(current)) / float(baseline)
    return f"{value:+.2f}%"


def signed_points(current: float, previous: float) -> str:
    return f"{100 * (float(current) - float(previous)):+.2f} pp"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_markdown(
    m5: dict,
    retail: dict,
    frn: dict,
    cold: dict,
    probability: dict,
    m5_global: dict,
    ets_specs: dict[str, str],
) -> str:
    m5_validation = m5["validation"]
    m5_test = m5["test"]
    retail_validation = retail["internal_validation"]
    retail_test = retail["retrospective_final_window"]
    frn_validation = frn["validation"]
    frn_test = frn["test"]
    m5_interval = m5["uncertainty"]
    retail_interval = probability["overall"]["interval_95"]
    m5_cqr = m5_global["probabilistic"]["intervals_95"]

    m5_val_rows = []
    for model, values in m5_validation.items():
        m5_val_rows.append(
            [
                f"**{model}**" if model == m5["selected_model"] else model,
                f"{values['wape']:.4f}",
                f"{values['rmse']:.4f}",
                pct(values["bias"]),
                (
                    improvement(values["wape"], m5_validation["Naive"]["wape"])
                    if model != "Naive"
                    else "—"
                ),
                improvement(values["wape"], m5_validation["Mean4"]["wape"]),
            ]
        )
    m5_test_rows = [
        [
            f"**{model}**" if model == m5["selected_model"] else model,
            f"{values['wape']:.4f}",
            f"{values['rmse']:.4f}",
            pct(values["bias"]),
            (improvement(values["wape"], m5_test["Naive"]["wape"]) if model != "Naive" else "—"),
        ]
        for model, values in m5_test.items()
    ]
    retail_val_rows = [
        [
            f"**{model}**" if model == retail["selected_model"] else model,
            f"{values['wape']:.4f}",
            f"{values['rmse']:.4f}",
            pct(values["bias"]),
            (
                improvement(values["wape"], retail_validation["Naive"]["wape"])
                if model != "Naive"
                else "—"
            ),
        ]
        for model, values in retail_validation.items()
    ]
    retail_test_rows = [
        [
            f"**{model}**" if model == retail["selected_model"] else model,
            f"{values['wape']:.4f}",
            f"{values['rmse']:.4f}",
            pct(values["bias"]),
            (
                improvement(values["wape"], retail_test["Naive"]["wape"])
                if model != "Naive"
                else "—"
            ),
        ]
        for model, values in retail_test.items()
    ]
    frn_rows = [
        [
            f"**{model}**" if model == frn["selected_model"] else model,
            f"{frn_validation[model]['wape']:.4f}",
            f"{frn_test[model]['wape']:.4f}",
            f"{frn_test[model]['rmse']:.4f}",
            pct(frn_test[model]["bias"]),
            (
                improvement(
                    frn_test[model]["wape"],
                    frn_test["Mean7"]["wape"],
                )
                if model != "Mean7"
                else "—"
            ),
        ]
        for model in frn_validation
    ]

    cold_rows = []
    for protocol, protocol_label in (
        ("seen_category_unseen_sku", "同类别未见 SKU"),
        ("whole_category_unseen", "整类别未见"),
    ):
        item = retail["cold_start"]["protocols"][protocol]
        for history in ("0", "1", "2", "4"):
            knn = item["knn_by_history"][history]
            baseline = item["baseline_by_history"][history]
            cold_rows.append(
                [
                    protocol_label,
                    history,
                    f"{knn['wape']:.4f}",
                    f"{baseline['wape']:.4f}",
                    pct(knn["bias"]),
                    improvement(knn["wape"], baseline["wape"]),
                ]
            )

    m5_ets_counts = {
        name: sum(value == name for value in ets_specs.values())
        for name in ("ses", "holt_additive", "holt_damped")
    }
    selected_m5_test = m5_test[m5["selected_model"]]
    selected_retail_test = retail_test[retail["selected_model"]]
    selected_frn_test = frn_test[frn["selected_model"]]
    frn_severe = frn["test_by_target_stockout_group"][frn["selected_model"]]["severe_9_16h"]
    m5_before = m5_interval["pre_calibration"]
    m5_after = m5_interval["after_calibration"]

    return f"""# 预测模块最终实验报告

> **报告范围：** 仅覆盖基础预测、ETS、TSB、Global LightGBM Tweedie、冷启动 KNN 与 Conformal/CQR 六个最终模块。三个数据集独立训练、独立验证、独立评估，不跨数据集合并。本报告只整理已冻结的有效结果，不新增模型、实验或指标。

## 1. 数据集介绍

### 1.1 数据集规模与时间范围

{
        table(
            ["数据集", "规模", "时间跨度", "本报告用途"],
            [
                [
                    "M5 Forecasting Accuracy",
                    "30,490 条商品×门店序列；最终全局实验按稳定 ID 哈希分层选取 1,750 条",
                    "273 个完整周：2011-01-29 至 2016-04-16",
                    "长期历史需求、年度季节性、1–4 周直接预测",
                ],
                [
                    "Retail Transactions and Stocks Data",
                    "125,751 行销售、2,326 个匿名 SKU、40 家门店、7,491 行退货；库存 284,755 个有效区间",
                    "源数据 2025-06-01 至 2026-04-24、326 个有销售日期；预测面板使用 46 个完整周",
                    "商品属性、稀疏/间歇性需求、模拟冷启动、分位数与 CQR",
                ],
                [
                    "FreshRetailNet-50K",
                    "训练 4,500,000 行、评估 350,000 行；50,000 条门店×商品序列；按 ID 哈希抽取 4,969 条",
                    "训练 2024-03-28 至 2024-06-25（90 天）；评估 2024-06-26 至 2024-07-02（7 天）",
                    "1–7 天归一化观测销量、缺货截断条件下的稳健性",
                ],
            ],
        )
    }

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
- **M5 冻结配置分布：** SES `{m5_ets_counts["ses"]}` 条、Holt `{
        m5_ets_counts["holt_additive"]
    }` 条、阻尼 Holt `{m5_ets_counts["holt_damped"]}` 条。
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

- **残差 Conformal：** 对点预测残差绝对值取独立校准集上的有限样本分位数 `q̂`，形成 `[max(0, ŷ−q̂), ŷ+q̂]`。M5 最终 ETS 使用该方式，90%/95% 的 `q̂` 分别为 `{
        m5_interval["calibration_qhat_90"]:.6f}` / `{m5_interval["calibration_qhat_95"]:.6f}`。
- **CQR：** LightGBM 原生分位数回归预测 P2.5、P10、P50、P90、P95、P97.5，再在校准集上用分位数区间非一致性分数学习 `q̂`；最终均值由独立 Tweedie 模型提供，不把 P50 当作均值。
- **有限样本与时间序列限制：** Conformal 假设校准与测试样本可交换；时间依赖和分布漂移下不提供无条件严格覆盖保证。

## 3. 实验设计

### 3.1 预测周期与时间划分

{
        table(
            ["数据集", "预测周期", "训练", "验证/校准", "回顾性测试", "滚动设置"],
            [
                [
                    "M5",
                    "未来 1–4 周",
                    "目标周 1–217，共 287,000 行",
                    "218–269，七个内部 origin：218/226/234/242/250/258/265",
                    "270–273，7,000 行，已查看窗口",
                    "每 8 周滚动一次",
                ],
                [
                    "Retail Stocks",
                    "未来 1–4 周",
                    "普通预测目标 1–18；概率模型训练至第 38 周",
                    "普通预测内部验证 19–22；概率校准 39–42",
                    "43–46，11,449 行，已查看窗口",
                    "普通预测使用 28,441 个验证目标；概率训练 154,471 行、校准 14,578 行",
                ],
                [
                    "FreshRetailNet",
                    "未来 1–7 天",
                    "目标日 1–83",
                    "84–90，34,783 个评估目标",
                    "官方评估日 91–97，已在前序 V2 查看",
                    "直接多步 horizon；抽样仅依赖 ID 哈希",
                ],
            ],
        )
    }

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

{
        table(
            ["模型", "验证 WAPE", "验证 RMSE", "验证 Bias", "较 Naive WAPE", "较 Mean4 WAPE"],
            m5_val_rows,
        )
    }

ETS 的验证 WAPE 为 `{m5_validation["ETS"]["wape"]:.4f}`，较 Naive 改善 `{
        improvement(m5_validation["ETS"]["wape"], m5_validation["Naive"]["wape"])
    }`，较 Mean4 改善 `{
        improvement(m5_validation["ETS"]["wape"], m5_validation["Mean4"]["wape"])
    }`。Global LightGBM Tweedie 的验证 WAPE 更高、RMSE 更大、Bias 负向更强，因此未因模型复杂度入选。

![M5 统一验证选模](../benchmarks/final_selection/forecasting_final_figures/03_m5_validation.png)

{
        table(
            ["模型", "270–273 周 WAPE", "RMSE", "Bias", "较 Naive WAPE"],
            m5_test_rows,
        )
    }

在已查看的 270–273 周，ETS WAPE 为 `{selected_m5_test["wape"]:.4f}`、Bias `{
        pct(selected_m5_test["bias"])
    }`。该结果验证了 ETS 的总体优势，但不是新的盲测成绩。

![M5 回顾性测试](../benchmarks/final_selection/forecasting_final_figures/04_m5_retrospective.png)

### 4.2 Retail Stocks：Tweedie 修复严重总量低估

{
        table(
            ["模型", "验证 WAPE", "验证 RMSE", "验证 Bias", "较 Naive WAPE"],
            retail_val_rows,
        )
    }

只有 ETS 与 Global LightGBM Tweedie 通过 Bias 门槛。Tweedie 的验证 Bias 为 `{
        pct(retail_validation[retail["selected_model"]]["bias"])
    }`，复合分低于 ETS，因此入选；Naive、Mean4、TSB 均因验证 Bias 超过 25% 被排除。

![Retail Stocks 点预测统一选模](../benchmarks/final_selection/forecasting_final_figures/05_retail_validation.png)

{
        table(
            ["模型", "43–46 周 WAPE", "RMSE", "Bias", "较 Naive WAPE"],
            retail_test_rows,
        )
    }

Tweedie 的回顾性 Bias 为 `{
        pct(selected_retail_test["bias"])
    }`，解决了历史 L1 约 `-92%` 的严重低估；但其 WAPE `{
        selected_retail_test[
            "wape"
        ]:.4f}` 仍高于全零诊断基线的 `1.0`，说明稀疏长尾预测仍有明显误差。Naive 的回顾性 WAPE 更低，但其验证 Bias 不合格，不能用于事后替换预注册选模结果。

![Retail Stocks 43–46 周回顾性对比](../benchmarks/final_selection/forecasting_final_figures/06_retail_retrospective.png)

### 4.3 FreshRetailNet：Tweedie 优于 Naive 与 Mean7

{
        table(
            ["模型", "验证 WAPE", "测试 WAPE", "测试 RMSE", "测试 Bias", "测试 WAPE 较 Mean7"],
            frn_rows,
        )
    }

Tweedie 的验证和回顾性测试复合规则均通过；测试 WAPE `{
        selected_frn_test["wape"]:.4f}`，相对 Mean7 改善 `{
        improvement(selected_frn_test["wape"], frn_test["Mean7"]["wape"])
    }`。严重缺货组（目标日缺货 9–16 小时）WAPE 仍为 `{frn_severe["wape"]:.4f}`、Bias `{
        pct(frn_severe["bias"])
    }`，说明观测销量被缺货截断时仍很难准确预测。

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

{
        table(
            [
                "协议",
                "可用历史周",
                "KNN WAPE",
                "类别/Division 曲线 WAPE",
                "KNN Bias",
                "KNN 较曲线 WAPE",
            ],
            cold_rows,
        )
    }

- 同类别未见 SKU 的总体 KNN WAPE 为 `{
        retail["cold_start"]["protocols"]["seen_category_unseen_sku"]["knn_overall"][
            "wape"
        ]:.4f}`，未超过类别曲线基线 `{
        retail["cold_start"]["protocols"]["seen_category_unseen_sku"]["baseline_overall"][
            "wape"
        ]:.4f}`；KNN 的优势并不稳定。
- 整类别未见的总体 KNN WAPE 为 `{
        retail["cold_start"]["protocols"]["whole_category_unseen"]["knn_overall"][
            "wape"
        ]:.4f}`，优于 division 曲线 `{
        retail["cold_start"]["protocols"]["whole_category_unseen"]["baseline_overall"][
            "wape"
        ]:.4f}`，Bias 也更接近零。
- Few-shot 历史增加通常能降低预测不确定性，但 KNN 在不同协议上并非单调优于曲线；整类别未见仍需依赖合理的相似商品描述和历史上市曲线。

## 6. 区间校准实验

### 6.1 M5：ETS 残差 Conformal

{
        table(
            ["指标", "校准前（训练残差正态区间）", "校准后（残差 Conformal）", "变化"],
            [
                [
                    "95% 覆盖率",
                    pct(m5_before["empirical_coverage"]),
                    pct(m5_after["empirical_coverage"]),
                    signed_points(
                        m5_after["empirical_coverage"],
                        m5_before["empirical_coverage"],
                    ),
                ],
                [
                    "平均区间宽度",
                    f"{m5_before['mean_width']:.4f}",
                    f"{m5_after['mean_width']:.4f}",
                    f"{m5_after['mean_width'] - m5_before['mean_width']:+.4f}",
                ],
                [
                    "Interval Score",
                    f"{m5_before['interval_score']:.4f}",
                    f"{m5_after['interval_score']:.4f}",
                    f"{m5_after['interval_score'] - m5_before['interval_score']:+.4f}",
                ],
            ],
        )
    }

残差 Conformal 将覆盖率从 `{pct(m5_before["empirical_coverage"])}` 提升到 `{
        pct(m5_after["empirical_coverage"])
    }`，但平均区间宽度增加 `{
        m5_after["mean_width"] - m5_before["mean_width"]:.4f}`，Interval Score 增大 `{
        m5_after["interval_score"]
        - m5_before[
            "interval_score"
        ]:.4f}`。因此应表述为“覆盖改善、宽度代价上升”，而不是“校准后所有指标都更好”。

![M5 区间校准前后](../benchmarks/final_selection/forecasting_final_figures/11_m5_interval_calibration.png)

### 6.2 Retail Stocks：LightGBM Quantile 与 CQR

{
        table(
            ["方案", "95% 覆盖率", "平均宽度", "Interval Score", "q̂"],
            [
                [
                    "未校准分位数",
                    pct(retail_interval["uncalibrated"]["empirical_coverage"]),
                    f"{retail_interval['uncalibrated']['mean_width']:.4f}",
                    f"{retail_interval['uncalibrated']['interval_score']:.4f}",
                    "—",
                ],
                [
                    "残差 Conformal",
                    pct(retail_interval["residual_conformal"]["empirical_coverage"]),
                    f"{retail_interval['residual_conformal']['mean_width']:.4f}",
                    f"{retail_interval['residual_conformal']['interval_score']:.4f}",
                    f"{probability['protocol']['residual_conformal_qhat_95']:.6f}",
                ],
                [
                    "CQR",
                    pct(retail_interval["cqr"]["empirical_coverage"]),
                    f"{retail_interval['cqr']['mean_width']:.4f}",
                    f"{retail_interval['cqr']['interval_score']:.4f}",
                    f"{probability['protocol']['cqr_qhat_95']:.6f}",
                ],
            ],
        )
    }

CQR 的 `q̂=0`，因此覆盖率、宽度和 Interval Score 与未校准分位数完全相同，没有额外增量；残差 Conformal 覆盖率更接近 95%，但区间更窄且 Interval Score 更差。该结果保留为“CQR 未必改善”的真实证据。

![Retail Stocks 分位数与 CQR](../benchmarks/final_selection/forecasting_final_figures/12_retail_interval_calibration.png)

### 6.3 M5 历史 LightGBM+CQR 对照

M5 既有 LightGBM 概率对照（不是最终选中的 ETS 点模型）在 7,000 个回顾性目标上：

{
        table(
            ["方案", "95% 覆盖率", "平均宽度", "Interval Score"],
            [
                [
                    "未校准分位数",
                    pct(m5_cqr["uncalibrated_quantiles"]["empirical_coverage"]),
                    f"{m5_cqr['uncalibrated_quantiles']['mean_width']:.4f}",
                    f"{m5_cqr['uncalibrated_quantiles']['interval_score']:.4f}",
                ],
                [
                    "残差 Conformal",
                    pct(m5_cqr["residual_conformal"]["empirical_coverage"]),
                    f"{m5_cqr['residual_conformal']['mean_width']:.4f}",
                    f"{m5_cqr['residual_conformal']['interval_score']:.4f}",
                ],
                [
                    "CQR",
                    pct(m5_cqr["cqr"]["empirical_coverage"]),
                    f"{m5_cqr['cqr']['mean_width']:.4f}",
                    f"{m5_cqr['cqr']['interval_score']:.4f}",
                ],
            ],
        )
    }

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

{
        table(
            ["模块", "有效实验文件"],
            [
                ["M5 最终选模", "`benchmarks/final_selection/m5_selection_metrics.json`"],
                ["Retail 最终选模", "`benchmarks/final_selection/retail_selection_metrics.json`"],
                [
                    "FreshRetailNet 最终选模",
                    "`benchmarks/final_selection/frn_selection_metrics.json`",
                ],
                ["Retail 冷启动", "`benchmarks/v21/retail_stocks/cold_start_v21_metrics.json`"],
                [
                    "Retail 概率与 CQR",
                    "`benchmarks/v21/retail_stocks/probability_v21_metrics.json`",
                ],
                [
                    "M5 LightGBM/CQR 历史对照",
                    "`benchmarks/m5_sku_store/global_forecast_metrics.json`",
                ],
                [
                    "数据来源与审计",
                    "`benchmarks/datasets/README.md`、`benchmarks/retail_stocks/AUDIT.md`、`benchmarks/frn50k/AUDIT.md`",
                ],
            ],
        )
    }

本报告未新增模型、未重新训练、未修改任何实验指标。历史 V1、V2、V2.1、V2.1.1、V2.1.2 报告及重复图表已移至 [`docs/archive/`](archive/README.md)。
"""


def find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)
    raise FileNotFoundError("No Chromium-based browser found for PDF rendering.")


def render_pdf() -> None:
    source = REPORT_MD.read_text(encoding="utf-8")
    body = markdown.markdown(
        source,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"permalink": False, "toc_depth": "2-3"}},
    )

    def resolve_image(match: re.Match[str]) -> str:
        alt, relative = match.group(1), match.group(2)
        resolved = (REPORT_MD.parent / relative).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Missing report image: {resolved}")
        return (
            f'<figure><img src="{resolved.as_uri()}" '
            f'alt="{html.escape(alt)}" />'
            f"<figcaption>{html.escape(alt)}</figcaption></figure>"
        )

    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)" /></p>',
        resolve_image,
        body,
    )
    css = """
    @page { size: A4; margin: 14mm 13mm 16mm; }
    * { box-sizing: border-box; }
    body { font-family: "Microsoft YaHei", "SimSun", "Noto Sans CJK SC", sans-serif;
           color:#17242e; font-size:9.3pt; line-height:1.58; margin:0; }
    h1 { color:#173e59; font-size:22pt; text-align:center; margin:3mm 0 6mm;
         padding-bottom:4mm; border-bottom:2px solid #3e6a8a; }
    h2 { color:#173e59; font-size:15pt; margin-top:3mm; padding:2mm 0 1.5mm;
         border-bottom:1px solid #9eb4c4; break-before:page; break-after:avoid; }
    h1 + h2 { break-before:auto; }
    h3 { color:#2f5873; font-size:11.4pt; margin-top:4mm; break-after:avoid; }
    h4 { color:#2f5873; font-size:10.3pt; margin-top:3mm; break-after:avoid; }
    p { margin:2mm 0; } ul,ol { margin:2mm 0 2mm 6mm; padding-left:4mm; }
    li { margin:.7mm 0; }
    blockquote { border-left:3px solid #d49a3a; background:#fff8ea;
                 margin:3mm 0; padding:2mm 3mm; color:#5b4a26; }
    code { font-family:"Cascadia Mono","Consolas",monospace; background:#eef2f5;
           border-radius:2px; padding:.2mm 1mm; font-size:8.2pt; }
    table { border-collapse:collapse; width:100%; margin:3mm 0 4mm;
            font-size:7.4pt; break-inside:avoid; }
    th,td { border:1px solid #b7c3cc; padding:1.25mm 1.35mm; vertical-align:top; }
    th { background:#e7eef3; color:#173e59; font-weight:700; }
    tr:nth-child(even) td { background:#f8fafb; }
    figure { margin:4mm 0 6mm; break-inside:avoid; text-align:center; }
    figure img { display:block; width:100%; max-height:190mm;
                 object-fit:contain; border:1px solid #d4dde3; background:white; }
    figcaption { color:#536572; font-size:8pt; margin-top:1.2mm; }
    a { color:#265f87; text-decoration:none; }
    """
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>预测模块最终实验报告</title>
<style>{css}</style></head><body>{body}</body></html>"""
    browser = find_browser()
    with tempfile.TemporaryDirectory(prefix="forecasting_final_report_") as temporary:
        html_path = Path(temporary) / "report.html"
        html_path.write_text(document, encoding="utf-8")
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={REPORT_PDF}",
            html_path.as_uri(),
        ]
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0 or not REPORT_PDF.exists():
            output = completed.stdout.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"PDF rendering failed ({completed.returncode}): {output}")


def main() -> None:
    generate_figures()
    m5 = read("m5_selection_metrics.json")
    retail = read("retail_selection_metrics.json")
    frn = read("frn_selection_metrics.json")
    cold = json.loads(
        (REPO / "benchmarks/v21/retail_stocks/cold_start_v21_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    probability = json.loads(
        (REPO / "benchmarks/v21/retail_stocks/probability_v21_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    m5_global = json.loads(
        (REPO / "benchmarks/m5_sku_store/global_forecast_metrics.json").read_text(encoding="utf-8")
    )
    ets_specs = json.loads(
        (REPO / "data-planning-global/final_m5_ets_specs.json").read_text(encoding="utf-8")
    )
    markdown_text = build_markdown(
        m5,
        retail,
        frn,
        cold,
        probability,
        m5_global,
        ets_specs,
    )
    REPORT_MD.write_text(markdown_text, encoding="utf-8")
    render_pdf()
    print(
        json.dumps(
            {
                "markdown": REPORT_MD.relative_to(REPO).as_posix(),
                "pdf": REPORT_PDF.relative_to(REPO).as_posix(),
                "pdf_bytes": REPORT_PDF.stat().st_size,
                "figures": len(re.findall(r"!\[", markdown_text)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
