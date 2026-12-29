"""Create one comprehensive visual comparison report from frozen JSON metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
OUT = ROOT / "comparison_report"
FIGURES = OUT / "figures"
DOCS = REPO / "docs"
SEED = 42


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def save(fig, name, title):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def grouped_bars(
    ax,
    labels,
    series,
    ylabel,
    *,
    percent=False,
    rotate=25,
):
    x = np.arange(len(labels))
    width = 0.8 / max(1, len(series))
    for index, (name, values, color) in enumerate(series):
        values = np.asarray(values, dtype=float)
        display = values * 100 if percent else values
        ax.bar(
            x + (index - (len(series) - 1) / 2) * width,
            display,
            width=width,
            label=name,
            color=color,
        )
    ax.set_xticks(x, labels, rotation=rotate, ha="right")
    ax.set_ylabel(ylabel)


def build_charts():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.23,
            "figure.facecolor": "white",
        }
    )
    C = {
        "blue": "#3E6A8A",
        "orange": "#D49A3A",
        "red": "#B5654D",
        "green": "#4F8065",
        "purple": "#776B9D",
        "gray": "#8C9AA8",
        "rose": "#A45C75",
    }
    palette = list(C.values())

    m5 = read("m5/forecast_benchmark.json")
    m5_ablation = read("m5/component_ablation.json")
    m5_opt = read("m5/optimization_comparison.json")
    m5_global = read("m5_sku_store/global_forecast_metrics.json")
    retail = read("retail_stocks/ordinary_metrics.json")
    retail_q = read("retail_stocks/quantile_cqr_metrics.json")
    retail_inv = read("retail_stocks/inventory_strategy_metrics.json")
    v21_demand = read("v21/retail_stocks/demand_v21_metrics.json")
    v21_cold = read("v21/retail_stocks/cold_start_v21_metrics.json")
    v21_prob = read("v21/retail_stocks/probability_v21_metrics.json")
    v21_inv = read("v21/retail_stocks/inventory_closed_loop_v21_metrics.json")
    frn = read("frn50k/stockout_metrics.json")
    final_inv = read("inventory_scenarios/metrics.json")

    # 01 M5 original forecast comparison
    labels = ["Baseline ETS", "Seasonal Naive", "Upgrade Conformal"]
    items = [
        m5["baseline_ets"],
        m5["seasonal_naive_reference"],
        m5["upgrade_conformal"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    axes[0].bar(labels, [x["wape"] * 100 for x in items], color=palette[:3])
    axes[0].set_ylabel("WAPE (%)")
    axes[0].set_title("Point accuracy")
    axes[1].bar(labels, [x["rmse"] for x in items], color=palette[:3])
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Error magnitude")
    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
    save(fig, "01_m5_original_forecast", "M5 original 30-series forecast comparison")

    # 02 M5 original model selection and interval calibration
    recent = m5_ablation["rolling_model_selection"]["recent_selection"]
    multi = m5_ablation["rolling_model_selection"]["multi_season_rolling_selection"]
    normal_i = m5_ablation["interval_calibration"]["normal_interval"]
    conf_i = m5_ablation["interval_calibration"]["conformal_interval"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    axes[0].bar(
        ["Recent", "Multi-season"],
        [recent["wape"] * 100, multi["wape"] * 100],
        color=[C["gray"], C["blue"]],
    )
    axes[0].set_ylabel("WAPE (%)")
    axes[0].set_title("Rolling selection: WAPE")
    axes[1].bar(
        ["Recent", "Multi-season"],
        [recent["rmse"], multi["rmse"]],
        color=[C["gray"], C["blue"]],
    )
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Rolling selection: RMSE")
    axes[2].bar(
        ["Normal", "Conformal"],
        [normal_i["interval_coverage"] * 100, conf_i["interval_coverage"] * 100],
        color=[C["gray"], C["green"]],
    )
    axes[2].axhline(95, linestyle="--", color="#333333", linewidth=1)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("95% interval coverage (%)")
    axes[2].set_title("Interval calibration")
    save(fig, "02_m5_original_ablation", "M5 component ablations")

    # 03 M5 original inventory comparison
    base_i = m5_opt["realized_test_metrics"]["baseline_deterministic"]
    risk_i = m5_opt["realized_test_metrics"]["risk_aware"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    names = ["Deterministic", "Risk-aware"]
    axes[0].bar(names, [base_i["lost"], risk_i["lost"]], color=[C["gray"], C["red"]])
    axes[0].set_title("Lost-sales units")
    axes[0].set_ylabel("Units")
    axes[1].bar(
        names,
        [base_i["fill_rate"] * 100, risk_i["fill_rate"] * 100],
        color=[C["gray"], C["green"]],
    )
    axes[1].set_ylim(95, 100)
    axes[1].set_title("Fill Rate (%)")
    axes[2].bar(
        names,
        [base_i["total_cost"], risk_i["total_cost"]],
        color=[C["gray"], C["orange"]],
    )
    axes[2].set_title("Total operating cost")
    axes[2].set_ylabel("Cost")
    save(fig, "03_m5_original_inventory", "M5 realized-test inventory policies")

    # 04 M5 global point ablation
    m5_names = [
        "A_naive",
        "A_mean4",
        "A_seasonal_naive_52",
        "B_history_time_price",
        "C_plus_item_id",
        "D_plus_product_attributes",
        "E_attributes_plus_item_id",
    ]
    m5_labels = ["Naive", "Mean4", "SN52", "B", "C", "D", "E"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, key, title in zip(
        axes,
        ["wape", "rmse", "bias"],
        ["WAPE", "RMSE", "Forecast Bias"],
        strict=True,
    ):
        values = [m5_global["overall"][name][key] for name in m5_names]
        if key == "bias":
            values = [v * 100 for v in values]
        ax.bar(m5_labels, values, color=palette[: len(m5_labels)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
    axes[0].set_ylabel("Rate")
    axes[2].set_ylabel("Bias (%)")
    save(fig, "04_m5_global_point_ablation", "M5 global SKU-store point forecasting")

    # 05 M5 global intervals
    intervals = m5_global["probabilistic"]["intervals_95"]
    methods = ["uncalibrated_quantiles", "residual_conformal", "cqr"]
    method_labels = ["Uncalibrated", "Residual conformal", "CQR"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, key, title in zip(
        axes,
        ["empirical_coverage", "mean_width", "interval_score"],
        ["95% Coverage", "Mean Width", "Interval Score"],
        strict=True,
    ):
        values = [intervals[m][key] for m in methods]
        if key == "empirical_coverage":
            values = [v * 100 for v in values]
            ax.axhline(95, linestyle="--", color="#333333", linewidth=1)
            ax.set_ylim(85, 100)
        ax.bar(method_labels, values, color=palette[:3])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
    save(fig, "05_m5_global_intervals", "M5 global interval calibration")

    # 06 Retail ordinary A-E
    r_names = [
        "A_naive",
        "A_mean4",
        "A_ses",
        "B_history_time",
        "C_history_time_id",
        "D_history_time_attrs",
        "E_attrs_id",
    ]
    r_labels = ["Naive", "Mean4", "SES", "B", "C", "D", "E"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, key, title in zip(
        axes,
        ["wape", "rmse", "bias"],
        ["WAPE", "RMSE", "Forecast Bias"],
        strict=True,
    ):
        values = [retail["matched_common_subset"][name][key] for name in r_names]
        if key == "bias":
            values = [v * 100 for v in values]
        ax.bar(r_labels, values, color=palette[: len(r_labels)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35)
    axes[2].set_ylabel("Bias (%)")
    save(fig, "06_retail_ordinary_ablation", "Retail Stocks A-E ordinary forecasting")

    # 07 Retail V2 quantile/CQR
    q_methods = ["uncalibrated_quantiles", "residual_conformal", "cqr"]
    q_labels = ["Uncalibrated", "Residual conformal", "CQR"]
    q_over = retail_q["overall"]["interval_95"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, key, title in zip(
        axes,
        ["empirical_coverage", "mean_width", "interval_score"],
        ["95% Coverage", "Mean Width", "Interval Score"],
        strict=True,
    ):
        values = [q_over[m][key] for m in q_methods]
        if key == "empirical_coverage":
            values = [v * 100 for v in values]
            ax.axhline(95, linestyle="--", color="#333333", linewidth=1)
            ax.set_ylim(85, 100)
        ax.bar(q_labels, values, color=palette[:3])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
    save(fig, "07_retail_quantile_cqr", "Retail V2 quantile and CQR comparison")

    # 08 Retail V2.1 demand selection
    candidates = v21_demand["candidates"]
    internal = v21_demand["internal_validation"]
    selected = v21_demand["selected_model"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = [C["orange"] if x == selected else C["gray"] for x in candidates]
    axes[0].bar(candidates, [internal[x]["wape"] for x in candidates], color=colors)
    axes[0].axhline(1.0, linestyle="--", color="#333333", linewidth=1)
    axes[0].set_ylabel("WAPE")
    axes[0].set_title("Internal validation 19-22")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(candidates, [internal[x]["bias"] * 100 for x in candidates], color=colors)
    axes[1].axhline(25, linestyle="--", color=C["red"], linewidth=1)
    axes[1].axhline(-25, linestyle="--", color=C["red"], linewidth=1)
    axes[1].set_ylabel("Bias (%)")
    axes[1].set_title("Bias gate ±25%")
    axes[1].tick_params(axis="x", rotation=45)
    save(fig, "08_retail_v21_demand_selection", "Retail V2.1 model selection")

    # 09 Retail V2.1 retrospective demand
    retro = v21_demand["retrospective_final_window"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = [C["orange"] if x == selected else C["gray"] for x in candidates]
    axes[0].bar(candidates, [retro[x]["wape"] for x in candidates], color=colors)
    axes[0].axhline(1.0, linestyle="--", color="#333333", linewidth=1)
    axes[0].set_ylabel("WAPE")
    axes[0].set_title("Retrospective weeks 43-46")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].bar(candidates, [retro[x]["bias"] * 100 for x in candidates], color=colors)
    axes[1].axhline(0, color="#333333", linewidth=1)
    axes[1].set_ylabel("Bias (%)")
    axes[1].set_title("Retrospective Bias")
    axes[1].tick_params(axis="x", rotation=45)
    save(fig, "09_retail_v21_demand_retrospective", "Retail V2.1 retrospective demand comparison")

    # 10 Retail V2.1 probability by frequency
    freq_groups = list(v21_prob["by_history_frequency"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for method, label, color in zip(
        ["uncalibrated", "residual_conformal", "cqr"],
        ["Uncalibrated", "Residual conformal", "CQR"],
        palette[:3],
        strict=True,
    ):
        values = [
            v21_prob["by_history_frequency"][group]["interval_95"][method][
                "empirical_coverage"
            ]
            * 100
            for group in freq_groups
        ]
        axes[0].plot(freq_groups, values, marker="o", label=label, color=color)
    axes[0].axhline(95, linestyle="--", color="#333333", linewidth=1)
    axes[0].set_ylim(85, 100)
    axes[0].set_ylabel("95% coverage (%)")
    axes[0].set_title("Coverage by demand frequency")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend()
    cqr_by_h = [
        v21_prob["by_horizon"][str(h)]["interval_95"]["cqr"][
            "empirical_coverage"
        ]
        * 100
        for h in range(1, 5)
    ]
    axes[1].plot(["1", "2", "3", "4"], cqr_by_h, marker="s", color=C["green"])
    axes[1].axhline(95, linestyle="--", color="#333333", linewidth=1)
    axes[1].set_ylim(95, 99)
    axes[1].set_ylabel("CQR coverage (%)")
    axes[1].set_xlabel("Horizon (weeks)")
    axes[1].set_title("Coverage by horizon")
    save(fig, "10_retail_v21_probability", "Retail V2.1 probability calibration")

    # 11 Cold start protocols
    protocols = list(v21_cold["protocols"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, protocol in zip(axes, protocols, strict=True):
        payload = v21_cold["protocols"][protocol]["test"]
        names = list(payload)
        short = ["F curve", "KNN", "G LGBM", "H LGBM+KNN"][
            : len(names)
        ] if len(names) == 4 else [x.split("_")[0] for x in names]
        ax.bar(short, [payload[name]["wape"] for name in names], color=palette[: len(names)])
        ax.set_ylabel("WAPE")
        ax.set_title(
            "Seen category / unseen SKU"
            if "seen_category" in protocol
            else "Whole category unseen"
        )
        ax.tick_params(axis="x", rotation=20)
    save(fig, "11_cold_start_protocols", "V2.1 leakage-free cold-start protocols")

    # 12 FreshRetailNet
    f_names = ["A_last_value", "A_mean_7", "B_lightgbm_observed_sales"]
    f_labels = ["Last value", "Mean7", "LightGBM"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(f_labels, [frn["test"][x]["wape"] for x in f_names], color=palette[:3])
    axes[0].set_ylabel("WAPE")
    axes[0].set_title("Overall observed sales")
    groups = ["no_stockout", "mild_1_4h", "moderate_5_8h", "severe_9_16h"]
    grouped_bars(
        axes[1],
        ["0h", "1-4h", "5-8h", "9-16h"],
        [
            ("Mean7", [frn["test_by_target_stockout_group"]["A_mean_7"][g]["wape"] for g in groups], C["gray"]),
            ("LightGBM", [frn["test_by_target_stockout_group"]["B_lightgbm_observed_sales"][g]["wape"] for g in groups], C["blue"]),
        ],
        "WAPE",
        rotate=15,
    )
    axes[1].set_title("Stockout-hour strata")
    axes[1].legend()
    save(fig, "12_freshretailnet_stockout", "FreshRetailNet observed-sales and stockout strata")

    # 13 Retail V2 inventory policies
    v2_policies = list(retail_inv["baseline"]["policies"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    grouped_bars(
        axes[0],
        v2_policies,
        [
            ("Total cost", [retail_inv["baseline"]["policies"][p]["total_cost"] for p in v2_policies], C["blue"]),
            ("CVaR-90", [retail_inv["baseline"]["policies"][p]["cvar_10_total_cost"] for p in v2_policies], C["red"]),
        ],
        "Cost",
        rotate=25,
    )
    axes[0].set_title("V2 Retail inventory policies")
    axes[0].legend()
    axes[1].bar(
        v2_policies,
        [retail_inv["baseline"]["policies"][p]["fill_rate"] * 100 for p in v2_policies],
        color=palette[: len(v2_policies)],
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Fill Rate (%)")
    axes[1].set_title("Service")
    axes[1].tick_params(axis="x", rotation=25)
    save(fig, "13_retail_v2_inventory", "Retail V2 five-policy inventory comparison")

    # 14 Retail V2.1 optimizer and forecaster ablations
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    opt_names = list(v21_inv["baseline"]["optimizers_fixed_forecast"])
    opt_labels = ["Det CP", "Stoch CP", "CVaR CP", "Newsvendor", "Base-stock"]
    axes[0, 0].bar(
        opt_labels,
        [
            v21_inv["baseline"]["optimizers_fixed_forecast"][x][
                "evaluation_scenarios"
            ]["expected_cost"]
            for x in opt_names
        ],
        color=palette[: len(opt_names)],
    )
    axes[0, 0].set_ylabel("Expected cost")
    axes[0, 0].set_title("Fixed forecast: optimizer cost")
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 1].bar(
        opt_labels,
        [
            100
            * v21_inv["baseline"]["optimizers_fixed_forecast"][x][
                "evaluation_scenarios"
            ]["mean_scenario_fill_rate"]
            for x in opt_names
        ],
        color=palette[: len(opt_names)],
    )
    axes[0, 1].set_ylim(90, 100)
    axes[0, 1].set_ylabel("Mean scenario Fill Rate (%)")
    axes[0, 1].set_title("Fixed forecast: optimizer service")
    axes[0, 1].tick_params(axis="x", rotation=25)
    forecast_names = list(v21_inv["baseline"]["forecasters_fixed_optimizer"])
    forecast_labels = ["Mean4", "TSB", "LGBM Tweedie"]
    axes[1, 0].bar(
        forecast_labels,
        [
            v21_inv["baseline"]["forecasters_fixed_optimizer"][x][
                "evaluation_scenarios"
            ]["expected_cost"]
            for x in forecast_names
        ],
        color=palette[: len(forecast_names)],
    )
    axes[1, 0].set_ylabel("Expected cost")
    axes[1, 0].set_title("Fixed CVaR: forecast input cost")
    axes[1, 1].bar(
        forecast_labels,
        [
            100
            * v21_inv["baseline"]["forecasters_fixed_optimizer"][x][
                "evaluation_scenarios"
            ]["mean_scenario_fill_rate"]
            for x in forecast_names
        ],
        color=palette[: len(forecast_names)],
    )
    axes[1, 1].set_ylim(90, 100)
    axes[1, 1].set_ylabel("Mean scenario Fill Rate (%)")
    axes[1, 1].set_title("Fixed CVaR: forecast input service")
    save(fig, "14_retail_v21_inventory_ablations", "Retail V2.1 fair inventory ablations")

    # 15 Final scenario Fill Rate
    scenarios = list(final_inv["scenarios"])
    scenario_labels = ["Normal", "Low stock", "High stock", "Budget", "Capacity", "Surge +50%"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    methods = ["Deterministic_CP_SAT", "Constrained_BaseStock", "No_Reorder"]
    method_labels = ["Det. CP-SAT", "Base-stock", "No reorder"]
    grouped_bars(
        axes[0],
        scenario_labels,
        [
            (
                label,
                [final_inv["results"][s][m]["fill_rate"] for s in scenarios],
                color,
            )
            for label, m, color in zip(method_labels, methods, palette[:3], strict=True)
        ],
        "Fill Rate",
        percent=True,
        rotate=30,
    )
    axes[0].set_title("Final inventory: Fill Rate")
    axes[0].legend()
    grouped_bars(
        axes[1],
        scenario_labels,
        [
            (
                label,
                [final_inv["results"][s][m]["total_cost"] for s in scenarios],
                color,
            )
            for label, m, color in zip(method_labels, methods, palette[:3], strict=True)
        ],
        "Total Cost",
        rotate=30,
    )
    axes[1].set_title("Final inventory: Total Cost")
    axes[1].legend()
    save(fig, "15_final_inventory_scenarios", "Final six-scenario inventory comparison")

    # 16 Final scenario CP-SAT cost breakdown
    purchase = np.array(
        [final_inv["results"][s]["Deterministic_CP_SAT"]["purchase_cost"] for s in scenarios]
    )
    holding = np.array(
        [final_inv["results"][s]["Deterministic_CP_SAT"]["holding_cost"] for s in scenarios]
    )
    shortage = np.array(
        [final_inv["results"][s]["Deterministic_CP_SAT"]["shortage_cost"] for s in scenarios]
    )
    x = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x, purchase, label="Purchase", color=C["blue"])
    ax.bar(x, holding, bottom=purchase, label="Holding", color=C["orange"])
    ax.bar(x, shortage, bottom=purchase + holding, label="Shortage", color=C["rose"])
    ax.set_xticks(x, scenario_labels, rotation=20)
    ax.set_ylabel("Cost")
    ax.set_title("Cost breakdown")
    ax.legend()
    save(fig, "16_final_inventory_cost_breakdown", "Final inventory CP-SAT cost composition")


def generate_markdown():
    # Load only values used in prose to keep prose traceable to JSON.
    m5 = read("m5/forecast_benchmark.json")
    m5_ablation = read("m5/component_ablation.json")
    m5_opt = read("m5/optimization_comparison.json")
    m5_global = read("m5_sku_store/global_forecast_metrics.json")
    retail = read("retail_stocks/ordinary_metrics.json")
    retail_q = read("retail_stocks/quantile_cqr_metrics.json")
    v21_demand = read("v21/retail_stocks/demand_v21_metrics.json")
    v21_cold = read("v21/retail_stocks/cold_start_v21_metrics.json")
    v21_prob = read("v21/retail_stocks/probability_v21_metrics.json")
    frn = read("frn50k/stockout_metrics.json")
    final_inv = read("inventory_scenarios/metrics.json")

    def pct(value):
        return f"{100 * float(value):.2f}%"

    d_m5 = m5_global["overall"]["D_plus_product_attributes"]
    naive = m5_global["overall"]["A_naive"]
    mean4 = m5_global["overall"]["A_mean4"]
    normal = final_inv["results"]["normal_inventory"]
    low = final_inv["results"]["low_inventory"]
    surge = final_inv["results"]["demand_surge_50pct"]

    report = f"""# 全量对比实验综合报告

生成日期：2026-12-29
固定随机种子：`{SEED}`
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

基线 ETS 的 WAPE 为 {pct(m5["baseline_ets"]["wape"])}，升级 Conformal 为 {pct(m5["upgrade_conformal"]["wape"])}；Seasonal Naive 对照为 {pct(m5["seasonal_naive_reference"]["wape"])}。升级路径把 RMSE 从 {m5["baseline_ets"]["rmse"]:.2f} 降至 {m5["upgrade_conformal"]["rmse"]:.2f}，但 WAPE 基本持平、区间宽度明显增加。

![M5 original ablation](../benchmarks/comparison_report/figures/02_m5_original_ablation.png)

多季节滚动选模把 WAPE 从 {pct(m5_ablation["rolling_model_selection"]["recent_selection"]["wape"])} 降到 {pct(m5_ablation["rolling_model_selection"]["multi_season_rolling_selection"]["wape"])}；Conformal 把 95% 区间覆盖率从 {pct(m5_ablation["interval_calibration"]["normal_interval"]["interval_coverage"])} 提升到 {pct(m5_ablation["interval_calibration"]["conformal_interval"]["interval_coverage"])}，平均宽度从 {m5_ablation["interval_calibration"]["normal_interval"]["mean_interval_width"]:.2f} 增至 {m5_ablation["interval_calibration"]["conformal_interval"]["mean_interval_width"]:.2f}。

![M5 original inventory](../benchmarks/comparison_report/figures/03_m5_original_inventory.png)

在 M5 实现的测试需求上，风险感知策略将缺货量从 {m5_opt["realized_test_metrics"]["baseline_deterministic"]["lost"]:,} 降到 {m5_opt["realized_test_metrics"]["risk_aware"]["lost"]:,}，Fill Rate 从 {pct(m5_opt["realized_test_metrics"]["baseline_deterministic"]["fill_rate"])} 提升到 {pct(m5_opt["realized_test_metrics"]["risk_aware"]["fill_rate"])}，总成本从 {m5_opt["realized_test_metrics"]["baseline_deterministic"]["total_cost"]:,.2f} 增加到 {m5_opt["realized_test_metrics"]["risk_aware"]["total_cost"]:,.2f}。这是服务水平换成本的权衡，不是全面降本。

## 3. M5：SKU × 门店全局预测

全局实验从 30,490 条序列中按稳定 ID 哈希分层选择 1,750 条。B–E 使用 Global LightGBM Tweedie；D 为商品层级属性模型，E 在 D 上加入 item ID。

![M5 global point ablation](../benchmarks/comparison_report/figures/04_m5_global_point_ablation.png)

D 的 WAPE 为 {pct(d_m5["wape"])}，低于 Naive 的 {pct(naive["wape"])} 和 Mean4 的 {pct(mean4["wape"])}；相对 Naive、Mean4 分别降低约 {100 * (1 - d_m5["wape"] / naive["wape"]):.2f}% 和 {100 * (1 - d_m5["wape"] / mean4["wape"]):.2f}%。但 C/E 加入 item ID 没有变好，说明属性消融增益有限，不能把 WAPE 改善全部归因于深度学习式表示。

![M5 global intervals](../benchmarks/comparison_report/figures/05_m5_global_intervals.png)

M5 全局 CQR 95% 覆盖率为 {pct(m5_global["probabilistic"]["intervals_95"]["cqr"]["empirical_coverage"])}、平均宽度 {m5_global["probabilistic"]["intervals_95"]["cqr"]["mean_width"]:.2f}；CQR 校准增量为 `{m5_global["probabilistic"]["cqr_qhat_95"]}`，与未校准分位数相同。残差 Conformal 的 Interval Score 更差，不能因为宽度更窄就认为尾部覆盖更好。

## 4. Retail Stocks：普通需求预测与模型选择

Retail Stocks V2 以 46 个完整周、11,097 个商品-门店对构造周面板。A–E 消融使用三次滚动窗口，匹配样本为 {retail["sample_counts"]["matched_rows_with_all_models"]:,} 行。

![Retail ordinary A-E](../benchmarks/comparison_report/figures/06_retail_ordinary_ablation.png)

Retail V2 的 B WAPE 为 {pct(retail["matched_common_subset"]["B_history_time"]["wape"])}，但 Bias 为 {pct(retail["matched_common_subset"]["B_history_time"]["bias"])}，存在严重低估；C/D/E 均未稳定超过 B。该结果保留为失败实验，不能用较高“准确率”展示。

Retail V2.1 内部验证只使用第 19–22 周，选择时不看第 43–46 周。未加门槛时会选择 L1；加入“Bias 绝对值不超过 25%”后，Tweedie 入选。

![Retail V2.1 model selection](../benchmarks/comparison_report/figures/08_retail_v21_demand_selection.png)

Tweedie 在内部验证上的 Bias 为 {pct(v21_demand["internal_validation"]["LGBM_Tweedie"]["bias"])}，WAPE 为 {v21_demand["internal_validation"]["LGBM_Tweedie"]["wape"]:.4f}。图中橙色柱为最终选择模型，红色虚线为预设 Bias 门槛。

![Retail V2.1 retrospective](../benchmarks/comparison_report/figures/09_retail_v21_demand_retrospective.png)

在已被前序版本查看过的 43–46 周回顾性窗口，Tweedie 的 WAPE 为 {v21_demand["retrospective_final_window"]["LGBM_Tweedie"]["wape"]:.4f}、Bias 为 {pct(v21_demand["retrospective_final_window"]["LGBM_Tweedie"]["bias"])}。该窗口不是新的外部盲测集。

## 5. Retail Stocks：分位数、CQR 与频率分层

V2 原分位数区间对三个方法做时间隔离比较：

![Retail quantile CQR](../benchmarks/comparison_report/figures/07_retail_quantile_cqr.png)

未校准、残差 Conformal 和 CQR 的覆盖率分别为 {pct(retail_q["overall"]["interval_95"]["uncalibrated_quantiles"]["empirical_coverage"])}、{pct(retail_q["overall"]["interval_95"]["residual_conformal"]["empirical_coverage"])}、{pct(retail_q["overall"]["interval_95"]["cqr"]["empirical_coverage"])}。CQR 没有收缩区间，仍保持较宽覆盖。

V2.1 按训练期需求频率和预测步长进一步拆分：

![Retail V2.1 probability](../benchmarks/comparison_report/figures/10_retail_v21_probability.png)

CQR 整体覆盖为 {pct(v21_prob["overall"]["interval_95"]["cqr"]["empirical_coverage"])}，低频组覆盖 {pct(v21_prob["by_history_frequency"]["intermittent_lt_0p1"]["interval_95"]["cqr"]["empirical_coverage"])}，高频组覆盖 {pct(v21_prob["by_history_frequency"]["regular_ge_0p3"]["interval_95"]["cqr"]["empirical_coverage"])}。覆盖率不是库存周期服务水平，也不是 Fill Rate，三者在报告中分别定义。

## 6. Retail Stocks：冷启动与未见 SKU

V2 冷启动存在明确泄漏：`history_weeks > 0` 覆盖了 1/2 周历史，且价格/成本使用了完整窗口聚合。因此 V2 的冷启动指标（原 WAPE 记录保留）**无效，不作为效果结论**。

V2.1 修复后分别执行“同类别未见 SKU”和“整类别未见”两条独立协议；两条协议都隔离时间、SKU 和商品组。

![Cold start protocols](../benchmarks/comparison_report/figures/11_cold_start_protocols.png)

同类别未见协议中，类别曲线基线的 WAPE 为 {v21_cold["protocols"]["seen_category_unseen_sku"]["test"]["F_category_curve_baseline"]["wape"]:.4f}，KNN 为 {v21_cold["protocols"]["seen_category_unseen_sku"]["test"]["K_knn_similarity"]["wape"]:.4f}；整类别未见协议中，division 曲线为 {v21_cold["protocols"]["whole_category_unseen"]["test"]["F_division_curve_baseline"]["wape"]:.4f}，KNN 为 {v21_cold["protocols"]["whole_category_unseen"]["test"]["K_knn_similarity"]["wape"]:.4f}，且 KNN Bias 从 {pct(v21_cold["protocols"]["whole_category_unseen"]["test"]["F_division_curve_baseline"]["bias"])} 改善到 {pct(v21_cold["protocols"]["whole_category_unseen"]["test"]["K_knn_similarity"]["bias"])}。结论是“依赖场景、有限收益”，不是 KNN 全面胜出。

## 7. FreshRetailNet-50K：短周期与缺货分层

FreshRetailNet 只预测归一化观测销量，不构造潜在需求。测试数据共 {frn["sample_counts"]["test"]:,} 行、4,969 条哈希序列。

![FreshRetailNet comparison](../benchmarks/comparison_report/figures/12_freshretailnet_stockout.png)

LightGBM 总体 WAPE 为 {pct(frn["test"]["B_lightgbm_observed_sales"]["wape"])}，Mean7 为 {pct(frn["test"]["A_mean_7"]["wape"])}，相对改善约 {100 * (1 - frn["test"]["B_lightgbm_observed_sales"]["wape"] / frn["test"]["A_mean_7"]["wape"]):.2f}%。严重缺货组 LightGBM WAPE 仍为 {pct(frn["test_by_target_stockout_group"]["B_lightgbm_observed_sales"]["severe_9_16h"]["wape"])}，该组观测销量受到缺货截断，不能解释为无约束需求预测效果。

## 8. 库存策略对比

### 8.1 Retail V2 五策略

![Retail V2 inventory](../benchmarks/comparison_report/figures/13_retail_v2_inventory.png)

V2 主配置中，确定性/随机期望 CP-SAT 选择零订货，CVaR CP-SAT 增加订货以降低尾部风险；经典 Newsvendor 和 Base-stock 没有约束可行性保护，MOQ 违规被显式保留。图表同时展示成本与 Fill Rate，避免只看成本。

### 8.2 Retail V2.1 公平消融

![Retail V2.1 inventory ablations](../benchmarks/comparison_report/figures/14_retail_v21_inventory_ablations.png)

V2.1 在 3 家门店、36 个商品和 60 个共同场景上分别固定预测/比较优化器、固定 CVaR 比较预测输入。当前高初始库存与稀疏需求使多个随机 CP-SAT 选择零订货，Mean4 会过度预测并增加库存；这说明风险模型的效果依赖库存与需求结构，不能跨配置直接宣称普遍优于经典策略。

### 8.3 最终确定性 CP-SAT 工程场景

![Final scenarios](../benchmarks/comparison_report/figures/15_final_inventory_scenarios.png)

正常库存场景 CP-SAT 总成本 {normal["Deterministic_CP_SAT"]["total_cost"]:.2f}、Fill Rate {pct(normal["Deterministic_CP_SAT"]["fill_rate"])}，优于 No-reorder；低库存场景 Fill Rate 从 {pct(low["No_Reorder"]["fill_rate"])} 提升到 {pct(low["Deterministic_CP_SAT"]["fill_rate"])}；50% 需求突增压力测试下 CP-SAT Fill Rate 为 {pct(surge["Deterministic_CP_SAT"]["fill_rate"])}。高库存和极紧预算/容量下 CP-SAT 选择不订货或遵守约束，未违规。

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
"""
    (DOCS / "ALL_COMPARISON_REPORT.md").write_text(report, encoding="utf-8")

    index = {
        "report": "docs/ALL_COMPARISON_REPORT.md",
        "seed": SEED,
        "chart_count": 16,
        "charts": [
            {
                "file": path.name,
                "source": "frozen benchmark metrics in benchmarks/",
            }
            for path in sorted(FIGURES.glob("*.png"))
        ],
        "no_model_retrained": True,
    }
    (OUT / "chart_manifest.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    build_charts()
    generate_markdown()
    print(
        json.dumps(
            {
                "report": str(DOCS / "ALL_COMPARISON_REPORT.md"),
                "figures": len(list(FIGURES.glob("*.png"))),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
