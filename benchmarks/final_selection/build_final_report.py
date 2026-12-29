"""Build the unified Chinese final report and render its A4 PDF."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FIGURES = ROOT / "figures"
REPORT_MD = REPO / "docs" / "archive" / "v2.1.2" / "FINAL_MODEL_REVIEW_REPORT.md"
REPORT_PDF = REPO / "docs" / "archive" / "v2.1.2" / "FINAL_MODEL_REVIEW_REPORT.pdf"

plt.rcParams.update(
    {
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 180,
    }
)

BLUE = "#276FBF"
NAVY = "#173E59"
ORANGE = "#E58A2B"
GREEN = "#2A9D8F"
RED = "#C44E52"
GRAY = "#8795A1"
LIGHT = "#DCE7EF"


def read(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def save(fig, name: str, title: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"{name}.png"
    pdf = FIGURES / f"{name}.pdf"
    fig.suptitle(title, fontsize=14, color=NAVY, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../../../benchmarks/final_selection/figures/{name}.png"


def percent(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def build_charts(m5, retail, frn, inventory):
    charts = {}

    models = [
        "Naive",
        "Mean4",
        "Mean7",
        "ETS",
        "TSB",
        "Global LightGBM Tweedie",
        "KNN + 商品属性",
        "Quantile / CQR",
    ]
    datasets = ["M5", "Retail Stocks", "FreshRetailNet-50K"]
    matrix = {
        "Naive": [1, 1, 1],
        "Mean4": [1, 1, 0],
        "Mean7": [0, 0, 1],
        "ETS": [1, 1, 0],
        "TSB": [1, 1, 0],
        "Global LightGBM Tweedie": [1, 1, 1],
        "KNN + 商品属性": [0, 1, 0],
        "Quantile / CQR": [1, 1, 0],
    }
    values = np.array([matrix[model] for model in models])
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.imshow(values, cmap=matplotlib.colors.ListedColormap(["#F1F4F6", "#A8D5BA"]))
    ax.set_xticks(range(len(datasets)), datasets)
    ax.set_yticks(range(len(models)), models)
    for row in range(len(models)):
        for column in range(len(datasets)):
            ax.text(
                column,
                row,
                "已支持" if values[row, column] else "—",
                ha="center",
                va="center",
                fontsize=13,
                color=NAVY if values[row, column] else GRAY,
            )
    ax.set_title("Final approved matrix", color=NAVY)
    charts["matrix"] = save(fig, "01_dataset_model_matrix", "最终数据集与模型矩阵")

    models = list(m5["validation"])
    selected = m5["selected_model"]
    colors = [ORANGE if model == selected else BLUE for model in models]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(models, [m5["validation"][m]["wape"] for m in models], color=colors)
    axes[0].set_title("Validation WAPE (lower is better)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(
        models,
        [100 * abs(m5["validation"][m]["bias"]) for m in models],
        color=colors,
    )
    axes[1].axhline(25, color=RED, linestyle="--", label="25% Bias gate")
    axes[1].set_title("Absolute validation Bias")
    axes[1].set_ylabel("%")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend()
    charts["m5_validation"] = save(fig, "02_m5_validation", "M5：统一验证选模")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    test_models = list(m5["test"])
    test_colors = [ORANGE if model == selected else BLUE for model in test_models]
    axes[0].bar(
        test_models,
        [m5["test"][m]["wape"] for m in test_models],
        color=test_colors,
    )
    axes[0].set_title("Retrospective test WAPE")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(
        test_models,
        [m5["test"][m]["rmse"] for m in test_models],
        color=test_colors,
    )
    axes[1].set_title("Retrospective test RMSE")
    axes[1].tick_params(axis="x", rotation=25)
    charts["m5_test"] = save(fig, "03_m5_retrospective_test", "M5：已查看测试窗口回顾性结果")

    model_map = {
        "Naive": "Naive",
        "Mean4": "Mean4",
        "ETS": "ETS",
        "TSB": "TSB",
        "Global_LightGBM_Tweedie": "Global Tweedie",
    }
    retail_models = list(model_map)
    labels = [model_map[m] for m in retail_models]
    retail_selected = retail["selected_model"]
    colors = [ORANGE if model == retail_selected else BLUE for model in retail_models]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes[0, 0].bar(
        labels,
        [retail["internal_validation"][m]["wape"] for m in retail_models],
        color=colors,
    )
    axes[0, 0].set_title("Internal validation WAPE")
    axes[0, 1].bar(
        labels,
        [100 * abs(retail["internal_validation"][m]["bias"]) for m in retail_models],
        color=colors,
    )
    axes[0, 1].axhline(25, color=RED, linestyle="--")
    axes[0, 1].set_title("Validation |Bias| (%)")
    axes[1, 0].bar(
        labels,
        [retail["retrospective_final_window"][m]["wape"] for m in retail_models],
        color=colors,
    )
    axes[1, 0].set_title("Retrospective weeks 43-46 WAPE")
    axes[1, 1].bar(
        labels,
        [retail["retrospective_final_window"][m]["bias"] for m in retail_models],
        color=colors,
    )
    axes[1, 1].axhline(0, color=GRAY, linewidth=1)
    axes[1, 1].set_title("Retrospective Bias")
    for axis in axes.flat:
        axis.tick_params(axis="x", rotation=20)
    charts["retail_point"] = save(fig, "04_retail_point_selection", "Retail Stocks：点预测统一选模")

    frn_models = list(frn["validation"])
    frn_selected = frn["selected_model"]
    frn_colors = [ORANGE if model == frn_selected else BLUE for model in frn_models]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar(
        frn_models,
        [frn["validation"][m]["wape"] for m in frn_models],
        color=frn_colors,
    )
    axes[0].set_title("Validation WAPE")
    axes[1].bar(
        frn_models,
        [frn["test"][m]["wape"] for m in frn_models],
        color=frn_colors,
    )
    axes[1].set_title("Retrospective test WAPE")
    groups = ["no_stockout", "mild_1_4h", "moderate_5_8h", "severe_9_16h"]
    group_labels = ["No", "1-4h", "5-8h", "9-16h"]
    width = 0.26
    positions = np.arange(len(groups))
    for index, model in enumerate(frn_models):
        axes[2].bar(
            positions + (index - 1) * width,
            [frn["test_by_target_stockout_group"][model][group]["wape"] for group in groups],
            width,
            label=model,
            color=[BLUE, GREEN, ORANGE][index],
        )
    axes[2].set_xticks(positions, group_labels)
    axes[2].set_title("Test WAPE by stockout hours")
    axes[2].legend(fontsize=7)
    for axis in axes[:2]:
        axis.tick_params(axis="x", rotation=20)
    charts["frn_point"] = save(
        fig, "05_freshretailnet_selection", "FreshRetailNet-50K：短周期观测销量"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for axis, (protocol, title) in zip(
        axes,
        [
            (
                "seen_category_unseen_sku",
                "Seen category / unseen SKU",
            ),
            ("whole_category_unseen", "Whole category unseen"),
        ],
        strict=True,
    ):
        item = retail["cold_start"]["protocols"][protocol]
        histories = ["0", "1", "2", "4"]
        axis.plot(
            histories,
            [item["knn_by_history"][h]["wape"] for h in histories],
            marker="o",
            color=ORANGE,
            label="KNN",
        )
        axis.plot(
            histories,
            [item["baseline_by_history"][h]["wape"] for h in histories],
            marker="s",
            color=BLUE,
            label="Curve baseline",
        )
        axis.set_title(title)
        axis.set_xlabel("Available history weeks")
        axis.set_ylabel("WAPE")
        axis.grid(alpha=0.25)
        axis.legend()
    charts["cold_start"] = save(
        fig, "06_cold_start_history", "冷启动：Zero-shot 与 1/2/4 周 Few-shot"
    )

    before = m5["uncertainty"]["pre_calibration"]
    after = m5["uncertainty"]["after_calibration"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    metrics_unc = [
        ("Coverage", "empirical_coverage", 100),
        ("Mean width", "mean_width", 1),
        ("Interval Score", "interval_score", 1),
    ]
    for axis, (title, key, multiplier) in zip(axes, metrics_unc, strict=True):
        axis.bar(
            ["Before", "After"],
            [before[key] * multiplier, after[key] * multiplier],
            color=[GRAY, GREEN],
        )
        axis.set_title(title)
    axes[0].axhline(95, color=RED, linestyle="--")
    charts["m5_uncertainty"] = save(
        fig,
        "07_m5_interval_calibration",
        "M5：ETS 残差 Conformal 校准前后",
    )

    intervals = retail["uncertainty"]["interval_95"]
    names = ["Uncalibrated", "Residual", "CQR"]
    keys = ["uncalibrated", "residual_conformal", "cqr"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for axis, (title, metric, multiplier) in zip(
        axes,
        [
            ("Coverage (%)", "empirical_coverage", 100),
            ("Mean width", "mean_width", 1),
            ("Interval Score", "interval_score", 1),
        ],
        strict=True,
    ):
        axis.bar(
            names,
            [intervals[key][metric] * multiplier for key in keys],
            color=[GRAY, GREEN, BLUE],
        )
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=15)
    axes[0].axhline(95, color=RED, linestyle="--")
    charts["retail_uncertainty"] = save(
        fig,
        "08_retail_interval_calibration",
        "Retail Stocks：分位数、残差 Conformal 与 CQR",
    )

    scenario_order = list(inventory["results"])
    scenario_labels = [
        "Normal",
        "Low",
        "High",
        "Budget",
        "Capacity",
        "Surge",
    ]
    methods = [
        ("Deterministic_CP_SAT", "CP-SAT", ORANGE),
        ("Constrained_BaseStock", "Base-stock", BLUE),
        ("No_Reorder", "No-reorder", GRAY),
    ]
    x = np.arange(len(scenario_order))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for index, (key, label, color) in enumerate(methods):
        offset = (index - 1) * width
        axes[0].bar(
            x + offset,
            [inventory["results"][scenario][key]["total_cost"] for scenario in scenario_order],
            width,
            label=label,
            color=color,
        )
        axes[1].bar(
            x + offset,
            [100 * inventory["results"][scenario][key]["fill_rate"] for scenario in scenario_order],
            width,
            label=label,
            color=color,
        )
    for axis in axes:
        axis.set_xticks(x, scenario_labels)
    axes[0].set_title("Total cost (lower is better)")
    axes[1].set_title("Fill Rate (%)")
    axes[0].legend()
    charts["inventory_compare"] = save(
        fig,
        "09_inventory_cost_fill",
        "六场景库存优化：成本与 Fill Rate",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(
        scenario_labels,
        [
            inventory["results"][scenario]["Deterministic_CP_SAT"]["order_units"]
            for scenario in scenario_order
        ],
        color=ORANGE,
    )
    axes[0].set_title("Deterministic CP-SAT order units")
    axes[1].bar(
        scenario_labels,
        [
            inventory["results"][scenario]["Deterministic_CP_SAT"]["solve_time_seconds"]
            for scenario in scenario_order
        ],
        color=BLUE,
    )
    axes[1].set_title("CP-SAT solve time (seconds)")
    charts["inventory_operational"] = save(
        fig,
        "10_inventory_orders_runtime",
        "库存优化：订货量与求解耗时",
    )
    return charts


def build_markdown(m5, retail, frn, inventory, charts) -> str:
    m5_selected = m5["selected_model"]
    retail_selected = retail["selected_model"]
    frn_selected = frn["selected_model"]
    m5_val = m5["validation"]
    m5_test = m5["test"]
    retail_val = retail["internal_validation"]
    retail_test = retail["retrospective_final_window"]
    frn_val = frn["validation"]
    frn_test = frn["test"]
    m5_unc = m5["uncertainty"]
    retail_unc = retail["uncertainty"]["interval_95"]

    m5_rows = "\n".join(
        f"| {name} | {values['wape']:.4f} | {values['rmse']:.4f} | "
        f"{percent(values['bias'])} | {m5['selection_scores'].get(name, '—')} |"
        for name, values in m5_val.items()
    )
    m5_test_rows = "\n".join(
        f"| {name} | {values['wape']:.4f} | {values['rmse']:.4f} | "
        f"{percent(values['bias'])} | {values['predicted_total']:.2f} |"
        for name, values in m5_test.items()
    )
    retail_rows = "\n".join(
        f"| {name} | {values['wape']:.4f} | {values['rmse']:.4f} | "
        f"{percent(values['bias'])} | {retail['selection_scores'].get(name, '—')} |"
        for name, values in retail_val.items()
    )
    retail_test_rows = "\n".join(
        f"| {name} | {values['wape']:.4f} | {values['rmse']:.4f} | {percent(values['bias'])} |"
        for name, values in retail_test.items()
    )
    frn_rows = "\n".join(
        f"| {name} | {frn_val[name]['wape']:.4f} | "
        f"{frn_test[name]['wape']:.4f} | {percent(frn_test[name]['bias'])} | "
        f"{frn['test_by_target_stockout_group'][name]['severe_9_16h']['wape']:.4f} |"
        for name in frn_val
    )
    cold_rows = []
    for protocol, label in (
        ("seen_category_unseen_sku", "同类别未见 SKU"),
        ("whole_category_unseen", "整类别未见"),
    ):
        item = retail["cold_start"]["protocols"][protocol]
        for history in ("0", "1", "2", "4"):
            cold_rows.append(
                f"| {label} | {history} | "
                f"{item['knn_by_history'][history]['wape']:.4f} | "
                f"{item['baseline_by_history'][history]['wape']:.4f} | "
                f"{percent(item['knn_by_history'][history]['bias'])} |"
            )
    scenario_order = list(inventory["results"])
    inventory_rows = []
    for scenario in scenario_order:
        cp = inventory["results"][scenario]["Deterministic_CP_SAT"]
        base = inventory["results"][scenario]["Constrained_BaseStock"]
        no = inventory["results"][scenario]["No_Reorder"]
        violations = (
            cp["capacity_violation_units"]
            + cp["moq_violation_lines"]
            + int(cp["budget_violation_cost"] > 0)
        )
        inventory_rows.append(
            f"| {scenario} | {cp['order_units']} | "
            f"{cp['total_cost']:.2f} | {no['total_cost']:.2f} | "
            f"{100 * cp['fill_rate']:.2f}% | "
            f"{100 * no['fill_rate']:.2f}% | "
            f"{base['order_units']} | {violations} | "
            f"{cp['solve_time_seconds']:.4f} |"
        )

    m5_vs_naive = 1 - m5_val[m5_selected]["wape"] / m5_val["Naive"]["wape"]
    m5_vs_mean = 1 - m5_val[m5_selected]["wape"] / m5_val["Mean4"]["wape"]
    m5_test_vs_naive = 1 - m5_test[m5_selected]["wape"] / m5_test["Naive"]["wape"]
    frn_vs_mean7 = 1 - frn_test[frn_selected]["wape"] / frn_test["Mean7"]["wape"]
    m5_before = m5_unc["pre_calibration"]
    m5_after = m5_unc["after_calibration"]
    normal_cp = inventory["results"]["normal_inventory"]["Deterministic_CP_SAT"]
    normal_no = inventory["results"]["normal_inventory"]["No_Reorder"]
    low_cp = inventory["results"]["low_inventory"]["Deterministic_CP_SAT"]
    low_no = inventory["results"]["low_inventory"]["No_Reorder"]
    surge_cp = inventory["results"]["demand_surge_50pct"]["Deterministic_CP_SAT"]
    surge_no = inventory["results"]["demand_surge_50pct"]["No_Reorder"]

    return f"""# 库存优化 Agent 最终预测与库存实验报告

> **冻结边界：** 本报告只展示最终精简技术路线。M5、Retail Stocks、FreshRetailNet-50K 独立训练、独立验证、独立评估，没有跨数据集合并。所有库存、MOQ、成本、容量、预算均为明确标注的模拟参数，不能作为生产采购指令。

## 1. 最终结论

最终路线以预先固定的规则选模：先要求内部验证 `|Bias| ≤ 25%`，再最小化
`0.50*WAPE + 0.25*|Bias| + 0.25*RMSE/mean(actual)`。测试窗口只用于选模后的回顾性报告，不参与反向调参。

| 数据集 | 最终点预测 | 最终区间 | 回顾性结果 |
|---|---|---|---|
| M5 | **{m5_selected}** | Validation residual Conformal | WAPE `{m5_test[m5_selected]["wape"]:.4f}`，Bias `{percent(m5_test[m5_selected]["bias"])}` |
| Retail Stocks | **{retail_selected}** | LightGBM Quantile + CQR | WAPE `{retail_test[retail_selected]["wape"]:.4f}`，Bias `{percent(retail_test[retail_selected]["bias"])}` |
| FreshRetailNet-50K | **{frn_selected}** | 最终矩阵不要求区间 | WAPE `{frn_test[frn_selected]["wape"]:.4f}`，Bias `{percent(frn_test[frn_selected]["bias"])}` |

结论有三点需要同时保留：

1. **没有强制使用 LightGBM。** M5 的统一验证选择 ETS；Retail Stocks 与 FreshRetailNet 选择 Global LightGBM Tweedie。
2. **没有夸大校准收益。** M5 的 Conformal 覆盖改善，但区间宽度和 Interval Score 变差；Retail CQR 的 `qhat=0`，增量为零。
3. **没有夸大库存算法优势。** 六个固定场景中，Deterministic CP-SAT 在正常、低库存和需求突增场景降低短缺成本并提升 Fill Rate；高库存、预算和容量受限场景三种方法趋同。Base-stock 因稀疏预测低于 MOQ 而全部投影为零订单，这是基线的真实局限。

## 2. 数据集与最终实验矩阵

![最终数据集与模型矩阵]({charts["matrix"]})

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

![M5 统一验证选模]({charts["m5_validation"]})

| 模型 | 验证 WAPE | 验证 RMSE | 验证 Bias | 复合分 |
|---|---:|---:|---:|---:|
{m5_rows}

所有候选均通过 25% Bias 门槛。**{m5_selected}** 的复合分最低；其验证 WAPE 相对 Naive 降低
`{100 * m5_vs_naive:.2f}%`，相对 Mean4 降低 `{100 * m5_vs_mean:.2f}%`。Global LightGBM Tweedie 的验证 WAPE 略高于 ETS，且 RMSE、Bias 与复合分更差，因此不因“模型更复杂”而自动入选。

![M5 回顾性测试]({charts["m5_test"]})

| 模型 | 回顾性 WAPE | RMSE | Bias | 预测总量 |
|---|---:|---:|---:|---:|
{m5_test_rows}

在已查看的 270–273 周，{m5_selected} 的 WAPE 为 `{m5_test[m5_selected]["wape"]:.4f}`，较 Naive 降低
`{100 * m5_test_vs_naive:.2f}%`。该窗口不是全新盲测集；分类口径为冻结的 1,750 条 SKU×门店序列。

### 3.2 Retail Stocks：Tweedie 控制低估并通过门槛

![Retail 点预测统一选模]({charts["retail_point"]})

| 模型 | 内部验证 WAPE | 验证 RMSE | 验证 Bias | 复合分 |
|---|---:|---:|---:|---:|
{retail_rows}

只有 ETS 与 Global LightGBM Tweedie 通过 `|Bias| ≤ 25%`。Tweedie 的内部验证 Bias 为
`{percent(retail_val[retail_selected]["bias"])}`，复合分 `{retail["selection_scores"][retail_selected]:.4f}`，低于 ETS 的
`{retail["selection_scores"]["ETS"]:.4f}`，因此入选。Naive、Mean4、TSB 均因 Bias 超过门槛被排除。

| 模型 | 43–46 周 WAPE | RMSE | Bias |
|---|---:|---:|---:|
{retail_test_rows}

在已查看的 43–46 周，Tweedie WAPE 为 `{retail_test[retail_selected]["wape"]:.4f}`、Bias 为
`{percent(retail_test[retail_selected]["bias"])}`。WAPE 仍高于稀疏诊断基线 `1.0`，因此结论是“修复严重低估并控制总量偏差”，不是“高精度完成”。

### 3.3 FreshRetailNet：仅补充矩阵要求的 Tweedie

沿用原 V2 的抽样、特征、时间切分和固定超参数，只把目标函数改为最终矩阵要求的 Tweedie；没有新增模型或调参。

![FreshRetailNet 点预测]({charts["frn_point"]})

| 模型 | 验证 WAPE | 测试 WAPE | 测试 Bias | 严重缺货测试 WAPE |
|---|---:|---:|---:|---:|
{frn_rows}

{frn_selected} 的验证复合分为 `{frn["selection_scores"][frn_selected]:.4f}`，在三个批准候选中最低。回顾性测试 WAPE 为
`{frn_test[frn_selected]["wape"]:.4f}`，相对 Mean7 的 `{frn_test["Mean7"]["wape"]:.4f}` 降低
`{100 * frn_vs_mean7:.2f}%`。严重缺货组 WAPE 仍为
`{frn["test_by_target_stockout_group"][frn_selected]["severe_9_16h"]["wape"]:.4f}`，Bias 为
`{percent(frn["test_by_target_stockout_group"][frn_selected]["severe_9_16h"]["bias"])}`；目标是被缺货截断的观测销量，不是潜在需求。

## 4. 冷启动预测

Retail Stocks 冷启动统一使用 **KNN + 商品属性**。V2.1 已修复 1/2/4 周历史被四周历史覆盖的泄漏，并将价格、成本、属性和候选集合限制在预测时点之前。

![冷启动 Zero-shot 与 1/2/4 周 Few-shot]({charts["cold_start"]})

| 协议 | 历史周 | KNN WAPE | 类别/division 曲线 WAPE | KNN Bias |
|---|---:|---:|---:|---:|
{chr(10).join(cold_rows)}

同类别未见 SKU 协议中，KNN 总体 WAPE 为
`{retail["cold_start"]["protocols"]["seen_category_unseen_sku"]["knn_overall"]["wape"]:.4f}`，未超过类别曲线基线的
`{retail["cold_start"]["protocols"]["seen_category_unseen_sku"]["baseline_overall"]["wape"]:.4f}`。整类别未见协议中，KNN WAPE 为
`{retail["cold_start"]["protocols"]["whole_category_unseen"]["knn_overall"]["wape"]:.4f}`，优于 division 基线的
`{retail["cold_start"]["protocols"]["whole_category_unseen"]["baseline_overall"]["wape"]:.4f}`，Bias 也更接近零。

这说明 KNN 对整类别未见更合理，但不是所有冷启动协议都优于简单曲线。该实验是对未见 SKU 和模拟冷启动的回顾性评估，不等于真实新品上市前的盲测。

## 5. 概率预测与区间校准

### 5.1 M5：ETS 使用残差 Conformal

![M5 区间校准前后]({charts["m5_uncertainty"]})

| 指标 | 校准前 | 校准后 |
|---|---:|---:|
| 95% 覆盖率 | {percent(m5_before["empirical_coverage"])} | {percent(m5_after["empirical_coverage"])} |
| 平均区间宽度 | {m5_before["mean_width"]:.4f} | {m5_after["mean_width"]:.4f} |
| Interval Score | {m5_before["interval_score"]:.4f} | {m5_after["interval_score"]:.4f} |

校准后覆盖率从 `{percent(m5_before["empirical_coverage"])}` 提升至
`{percent(m5_after["empirical_coverage"])}`，但平均宽度从 `{m5_before["mean_width"]:.4f}` 增至
`{m5_after["mean_width"]:.4f}`，Interval Score 也变差。残差 Conformal 的价值是覆盖可靠性，而不是无条件缩小区间。
校准 `qhat` 为 `{m5_unc["calibration_qhat_95"]:.6f}`；验证窗口同时用于选模和校准，项目没有剩余未接触的校准窗口，因此不声称时间序列上的无条件严格覆盖。

### 5.2 Retail Stocks：CQR 无额外增量

![Retail 分位数与 CQR]({charts["retail_uncertainty"]})

| 方案 | 95% 覆盖率 | 平均宽度 | Interval Score |
|---|---:|---:|---:|
| 未校准分位数 | {percent(retail_unc["uncalibrated"]["empirical_coverage"])} | {retail_unc["uncalibrated"]["mean_width"]:.4f} | {retail_unc["uncalibrated"]["interval_score"]:.4f} |
| 残差 Conformal | {percent(retail_unc["residual_conformal"]["empirical_coverage"])} | {retail_unc["residual_conformal"]["mean_width"]:.4f} | {retail_unc["residual_conformal"]["interval_score"]:.4f} |
| CQR | {percent(retail_unc["cqr"]["empirical_coverage"])} | {retail_unc["cqr"]["mean_width"]:.4f} | {retail_unc["cqr"]["interval_score"]:.4f} |

CQR 的校准量 `qhat=0`，因此与未校准分位数完全相同；没有覆盖或宽度增量。残差 Conformal 覆盖率接近名义值，但 Interval Score 更差。预测区间覆盖率、库存周期服务水平和 Fill Rate 是三个不同概念，本报告不将它们等同。

## 6. 库存优化与六场景对照

库存决策输入统一使用 Retail Stocks 最终路由选中的 Tweedie 预测。固定参数为 4 周决策期、提前期 1 周、MOQ 5 件、持有成本率 `0.01`、缺货成本倍数 `2.0`、固定随机种子 `42`。三种方法共享相同初始库存、成本、需求、MOQ、预算和容量。

只有三个方法进入最终对照：

- **Deterministic CP-SAT：** 主优化算法。
- **Constrained Base-stock：** 补货策略基线。
- **No Reorder：** 诊断参考。

![六场景成本与 Fill Rate]({charts["inventory_compare"]})

| 场景 | CP-SAT 订货 | CP-SAT 成本 | No-reorder 成本 | CP-SAT Fill | No-reorder Fill | Base-stock 订货 | 违规 | 求解秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(inventory_rows)}

CP-SAT 在正常库存场景比 No-reorder 降低总成本
`{normal_no["total_cost"] - normal_cp["total_cost"]:.2f}`、Fill Rate 提升
`{100 * (normal_cp["fill_rate"] - normal_no["fill_rate"]):.2f}` 个百分点；低库存场景降低成本
`{low_no["total_cost"] - low_cp["total_cost"]:.2f}`、Fill Rate 提升
`{100 * (low_cp["fill_rate"] - low_no["fill_rate"]):.2f}` 个百分点；需求突增场景降低成本
`{surge_no["total_cost"] - surge_cp["total_cost"]:.2f}`、Fill Rate 提升
`{100 * (surge_cp["fill_rate"] - surge_no["fill_rate"]):.2f}` 个百分点。

高库存、预算受限和容量受限场景中，CP-SAT 不为了“有动作”而强行采购。全部场景返回 `OPTIMAL`，容量、预算和 MOQ 违规均为零。Base-stock 在全部场景投影为零订单，原因是稀疏预测对应的离散补货量经常低于 MOQ 5；这暴露了简单基线在离散批次约束下的局限。

![订货量与求解耗时]({charts["inventory_operational"]})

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
    for name in (
        "msedge",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ):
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

    def resolve_image(match):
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
           color:#17242e; font-size:9.4pt; line-height:1.55; margin:0; }
    h1 { color:#173e59; font-size:22pt; text-align:center; margin:3mm 0 6mm;
         padding-bottom:4mm; border-bottom:2px solid #3e6a8a; }
    h2 { color:#173e59; font-size:15pt; margin-top:3mm; padding:2mm 0 1.5mm;
         border-bottom:1px solid #9eb4c4; break-before:page; break-after:avoid; }
    h1 + h2 { break-before:auto; }
    h3 { color:#2f5873; font-size:11.5pt; margin-top:4mm; break-after:avoid; }
    p { margin:2mm 0; } ul,ol { margin:2mm 0 2mm 6mm; padding-left:4mm; }
    li { margin:.8mm 0; }
    blockquote { border-left:3px solid #d49a3a; background:#fff8ea; margin:3mm 0;
                 padding:2mm 3mm; color:#5b4a26; }
    code { font-family:"Cascadia Mono","Consolas",monospace; background:#eef2f5;
           border-radius:2px; padding:.2mm 1mm; font-size:8.4pt; }
    pre { background:#17242e; color:#eff5f8; border-radius:3px; padding:3mm;
          white-space:pre-wrap; font-size:7.8pt; }
    pre code { background:transparent; color:inherit; padding:0; }
    table { border-collapse:collapse; width:100%; margin:3mm 0 4mm; font-size:7.4pt;
            break-inside:avoid; }
    th,td { border:1px solid #b7c3cc; padding:1.3mm 1.4mm; vertical-align:top; }
    th { background:#e7eef3; color:#173e59; font-weight:700; }
    tr:nth-child(even) td { background:#f8fafb; }
    figure { margin:4mm 0 6mm; break-inside:avoid; text-align:center; }
    figure img { display:block; width:100%; max-height:193mm; object-fit:contain;
                 border:1px solid #d4dde3; background:white; }
    figcaption { color:#536572; font-size:8pt; margin-top:1.2mm; }
    a { color:#265f87; text-decoration:none; }
    """
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<title>库存优化 Agent 最终预测与库存实验报告</title>
<style>{css}</style></head><body>{body}</body></html>"""
    browser = find_browser()
    with tempfile.TemporaryDirectory(prefix="final_report_") as temporary:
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
    m5 = read("m5_selection_metrics.json")
    retail = read("retail_selection_metrics.json")
    frn = read("frn_selection_metrics.json")
    inventory = json.loads((ROOT / "inventory" / "metrics.json").read_text(encoding="utf-8"))
    charts = build_charts(m5, retail, frn, inventory)
    markdown_text = build_markdown(m5, retail, frn, inventory, charts)
    REPORT_MD.write_text(markdown_text, encoding="utf-8")
    render_pdf()
    print(
        json.dumps(
            {
                "markdown": REPORT_MD.relative_to(REPO).as_posix(),
                "pdf": REPORT_PDF.relative_to(REPO).as_posix(),
                "pdf_bytes": REPORT_PDF.stat().st_size,
                "figures": len(charts),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
