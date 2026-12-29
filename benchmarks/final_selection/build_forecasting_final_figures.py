"""Generate the dedicated figures used by FORECASTING_FINAL_REPORT.

Only frozen metrics are read. No model is trained and no result is changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
OUT = ROOT / "forecasting_final_figures"
SEED = 42

NAVY = "#173E59"
BLUE = "#3178B7"
TEAL = "#2A9D8F"
ORANGE = "#E58A2B"
RED = "#C44E52"
GRAY = "#8996A3"
LIGHT = "#E8EFF4"
PALE_GREEN = "#DDEFE7"
PALE_RED = "#F7E3E5"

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
        "savefig.dpi": 200,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#C9D4DC",
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": "#334A59",
        "ytick.color": "#334A59",
        "grid.color": "#D7E0E6",
        "grid.linewidth": 0.8,
    }
)


def read(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pretty_model(name: str) -> str:
    return {
        "Naive": "Naive",
        "Mean4": "Mean4",
        "Mean7": "Mean7",
        "ETS": "ETS",
        "TSB": "TSB",
        "Global_LightGBM_Tweedie": "Global LightGBM Tweedie",
    }.get(name, name)


def save(fig, name: str, title: str, subtitle: str = "") -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=15.5, fontweight="bold", color=NAVY, y=0.985)
    if subtitle:
        subtitle_y = 0.985 - (26 / 72) / fig.get_figheight()
        fig.text(0.5, subtitle_y, subtitle, ha="center", va="center", color=GRAY, fontsize=8.8)
        top = subtitle_y - (18 / 72) / fig.get_figheight()
    else:
        top = 0.94
    fig.tight_layout(rect=(0.015, 0.015, 0.985, top))
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"benchmarks/final_selection/forecasting_final_figures/{name}.png"


def style_axis(ax, axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=axis, alpha=0.7, linestyle="--")
    ax.set_axisbelow(True)


def horizontal_metric(
    ax,
    models: list[str],
    values: list[float],
    selected: str,
    title: str,
    xlabel: str,
    formatter,
    *,
    pass_model=None,
    top_note=None,
    lower_bound=None,
):
    labels = [pretty_model(model) for model in models]
    numeric = np.asarray(values, dtype=float)
    colors = []
    for model in models:
        if model == selected:
            colors.append(ORANGE)
        elif pass_model is not None and not pass_model(model):
            colors.append(RED)
        else:
            colors.append(BLUE)
    y = np.arange(len(models))
    ax.barh(y, numeric, color=colors, height=0.68, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_xlim(left=lower_bound)
    style_axis(ax, "x")
    finite = numeric[np.isfinite(numeric)]
    if len(finite):
        span = max(float(np.max(np.abs(finite))), 1e-6)
        if float(np.min(finite)) < 0:
            ax.axvline(0, color=GRAY, linewidth=1)
        for index, (value, model) in enumerate(zip(numeric, models, strict=True)):
            note = formatter(value)
            if top_note is not None:
                extra = top_note(model, value)
                if extra:
                    note += f"  {extra}"
            if value >= 0:
                text_x = value + 0.025 * span
                alignment = "left"
            else:
                text_x = value - 0.025 * span
                alignment = "right"
            ax.text(
                text_x,
                index,
                note,
                va="center",
                ha=alignment,
                fontsize=8.2,
                color=ORANGE if model == selected else NAVY,
                fontweight="bold" if model == selected else "normal",
            )
    for index, model in enumerate(models):
        if model == selected:
            ax.get_yticklabels()[index].set_color(ORANGE)
            ax.get_yticklabels()[index].set_fontweight("bold")


def bias_panel(ax, models: list[str], values: list[float], selected: str, title: str):
    labels = [pretty_model(model) for model in models]
    numeric = 100 * np.asarray(values, dtype=float)
    colors = [
        ORANGE if model == selected else (BLUE if abs(value) <= 0.25 else RED)
        for model, value in zip(models, values, strict=True)
    ]
    y = np.arange(len(models))
    ax.axvspan(-25, 25, color=PALE_GREEN, alpha=0.75, label="合格区间 ±25%")
    ax.axvline(-25, color=RED, linestyle="--", linewidth=1.2)
    ax.axvline(25, color=RED, linestyle="--", linewidth=1.2)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.barh(y, numeric, color=colors, height=0.68, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left")
    ax.set_xlabel("Forecast Bias (%)")
    style_axis(ax, "x")
    span = max(abs(float(np.min(numeric))), abs(float(np.max(numeric))), 25.0)
    ax.set_xlim(-span * 1.28, span * 1.28)
    for index, (value, model) in enumerate(zip(numeric, models, strict=True)):
        offset = 1.2 if value >= 0 else -1.2
        ax.text(
            value + offset,
            index,
            f"{value:+.2f}%",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8.2,
            color=ORANGE if model == selected else NAVY,
            fontweight="bold" if model == selected else "normal",
        )
    for index, value in enumerate(values):
        if abs(value) > 0.25:
            ax.get_yticklabels()[index].set_color(RED)


def signed_bar_labels(ax, bars, fmt: str) -> None:
    for bar in bars:
        value = bar.get_width()
        offset = 0.015 * max(1.0, abs(value))
        ax.text(
            value + (offset if value >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            fmt.format(value),
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )


def dataset_matrix_chart() -> str:
    models = [
        "Naive",
        "Mean4 / Mean7",
        "ETS",
        "TSB",
        "Global LightGBM Tweedie",
        "KNN + 商品属性",
        "Quantile + CQR",
    ]
    datasets = ["M5", "Retail Stocks", "FreshRetailNet"]
    matrix = np.array(
        [
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 0],
            [1, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
            [1, 1, 0],
        ]
    )
    fig, ax = plt.subplots(figsize=(10.6, 5.3))
    ax.imshow(
        matrix,
        cmap=matplotlib.colors.ListedColormap([LIGHT, PALE_GREEN]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    ax.set_xticks(np.arange(3), datasets, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(models)), models)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    for row in range(len(models)):
        for col in range(3):
            ax.text(
                col,
                row,
                "支持" if matrix[row, col] else "—",
                ha="center",
                va="center",
                fontsize=11,
                color=TEAL if matrix[row, col] else GRAY,
                fontweight="bold" if matrix[row, col] else "normal",
            )
    ax.set_title("最终批准矩阵", pad=14)
    ax.set_xlabel("三个数据集独立训练与评估", labelpad=11, fontweight="bold")
    return save(
        fig,
        "01_dataset_model_matrix",
        "最终数据集与模型矩阵",
        "橙色最终选择：M5 → ETS；Retail → Tweedie；FreshRetailNet → Tweedie；“—”表示最终矩阵未要求",
    )


def timeline_chart() -> str:
    fig, axes = plt.subplots(4, 1, figsize=(12.8, 6.4), sharex=True)
    rows = [
        (
            "M5",
            [
                ("训练 1–217 周", 217, BLUE),
                ("验证 218–269", 52, TEAL),
                ("测试 270–273", 4, ORANGE),
            ],
        ),
        (
            "Retail 普通",
            [
                ("训练 1–18", 18, BLUE),
                ("验证 19–22", 4, TEAL),
                ("未用于选模 23–42", 20, LIGHT),
                ("回顾 43–46", 4, ORANGE),
            ],
        ),
        (
            "Retail 概率",
            [
                ("训练目标 1–38", 38, BLUE),
                ("校准 39–42", 4, TEAL),
                ("回顾 43–46", 4, ORANGE),
            ],
        ),
        (
            "FreshRetailNet",
            [
                ("训练 1–83 天", 83, BLUE),
                ("验证 84–90", 7, TEAL),
                ("评估 91–97", 7, ORANGE),
            ],
        ),
    ]
    for ax, (name, segments) in zip(axes, rows, strict=True):
        total = sum(length for _, length, _ in segments)
        left = 0.0
        for label, length, color in segments:
            width = 100 * length / total
            ax.barh(0, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=2)
            if width >= 7:
                ax.text(
                    left + width / 2,
                    0,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if color in {BLUE, TEAL, ORANGE} else NAVY,
                    fontweight="bold",
                )
            left += width
        ax.set_yticks([0], [name], fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, 0.55)
        ax.grid(axis="x", linestyle="--", alpha=0.55)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("各自时间序列的相对位置（%）")
    axes[-1].set_xticks([0, 20, 40, 60, 80, 100], ["0%", "20%", "40%", "60%", "80%", "100%"])
    return save(
        fig,
        "02_experiment_timeline",
        "实验时间划分与滚动设计",
        "每个数据集独立归一化；所有测试/回顾窗口均已在前序版本查看",
    )


def point_forecast_charts(m5, retail, frn) -> dict[str, str]:
    charts = {}

    models = ["Naive", "Mean4", "ETS", "TSB", "Global_LightGBM_Tweedie"]
    validation = m5["validation"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
    horizontal_metric(
        axes[0],
        models,
        [validation[m]["wape"] for m in models],
        "ETS",
        "验证 WAPE（越低越好）",
        "WAPE",
        lambda value: f"{value:.4f}",
    )
    bias_panel(
        axes[1], models, [validation[m]["bias"] for m in models], "ETS", "验证 Bias 与 ±25% 门槛"
    )
    charts["m5_validation"] = save(
        fig,
        "03_m5_validation",
        "M5：统一滚动验证与 Bias 门槛",
        "49,000 个验证目标；橙色为最终选择，红色柱为未通过门槛的候选",
    )

    retrospective = m5["test"]

    def m5_note(model, value):
        if model == "Naive":
            return ""
        improvement = (
            100 * (retrospective["Naive"]["wape"] - value) / retrospective["Naive"]["wape"]
        )
        return f"较 Naive {improvement:+.1f}%"

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.1, 0.9, 0.95]}
    )
    horizontal_metric(
        axes[0],
        models,
        [retrospective[m]["wape"] for m in models],
        "ETS",
        "回顾性 WAPE",
        "WAPE",
        lambda value: f"{value:.4f}",
        top_note=m5_note,
    )
    horizontal_metric(
        axes[1],
        models,
        [retrospective[m]["rmse"] for m in models],
        "ETS",
        "回顾性 RMSE",
        "RMSE",
        lambda value: f"{value:.3f}",
    )
    horizontal_metric(
        axes[2],
        models,
        [100 * retrospective[m]["bias"] for m in models],
        "ETS",
        "回顾性 Bias",
        "Bias (%)",
        lambda value: f"{value:+.2f}%",
        lower_bound=-15,
    )
    charts["m5_test"] = save(
        fig,
        "04_m5_retrospective",
        "M5：270–273 周回顾性点预测对比",
        "已查看窗口，仅用于选模后的回看；橙色为 ETS",
    )

    retail_models = ["Naive", "Mean4", "ETS", "TSB", "Global_LightGBM_Tweedie"]
    retail_val = retail["internal_validation"]
    selected_retail = retail["selected_model"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3), gridspec_kw={"width_ratios": [1.05, 1]})
    horizontal_metric(
        axes[0],
        retail_models,
        [retail_val[m]["wape"] for m in retail_models],
        selected_retail,
        "内部验证 WAPE（19–22 周）",
        "WAPE",
        lambda value: f"{value:.4f}",
    )
    bias_panel(
        axes[1],
        retail_models,
        [retail_val[m]["bias"] for m in retail_models],
        selected_retail,
        "内部验证 Bias 与 ±25% 门槛",
    )
    charts["retail_validation"] = save(
        fig,
        "05_retail_validation",
        "Retail Stocks：稀疏需求验证与偏差门槛",
        "橙色为最终选择；Naive、Mean4、TSB 均因 Bias 超过 25% 被排除",
    )

    retail_test = retail["retrospective_final_window"]

    def retail_note(model, value):
        if model == "Naive":
            return ""
        improvement = 100 * (retail_test["Naive"]["wape"] - value) / retail_test["Naive"]["wape"]
        return f"较 Naive {improvement:+.1f}%"

    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.1, 0.9, 0.95]}
    )
    horizontal_metric(
        axes[0],
        retail_models,
        [retail_test[m]["wape"] for m in retail_models],
        selected_retail,
        "43–46 周 WAPE",
        "WAPE",
        lambda value: f"{value:.4f}",
        top_note=retail_note,
    )
    horizontal_metric(
        axes[1],
        retail_models,
        [retail_test[m]["rmse"] for m in retail_models],
        selected_retail,
        "43–46 周 RMSE",
        "RMSE",
        lambda value: f"{value:.3f}",
    )
    horizontal_metric(
        axes[2],
        retail_models,
        [100 * retail_test[m]["bias"] for m in retail_models],
        selected_retail,
        "43–46 周 Bias",
        "Bias (%)",
        lambda value: f"{value:+.2f}%",
        lower_bound=-30,
    )
    charts["retail_test"] = save(
        fig,
        "06_retail_retrospective",
        "Retail Stocks：43–46 周回顾性对比",
        "Tweedie 大幅改善 Bias，但 WAPE 仍高于 Naive 与 Zero 诊断基线",
    )

    frn_models = ["Naive", "Mean7", "Global_LightGBM_Tweedie"]
    frn_val = frn["validation"]
    frn_test = frn["test"]
    selected_frn = frn["selected_model"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))
    horizontal_metric(
        axes[0, 0],
        frn_models,
        [frn_val[m]["wape"] for m in frn_models],
        selected_frn,
        "验证 WAPE（84–90 天）",
        "WAPE",
        lambda value: f"{value:.4f}",
    )
    horizontal_metric(
        axes[0, 1],
        frn_models,
        [frn_test[m]["wape"] for m in frn_models],
        selected_frn,
        "测试 WAPE（91–97 天）",
        "WAPE",
        lambda value: f"{value:.4f}",
        top_note=lambda model, value: (
            ""
            if model == "Mean7"
            else (
                f"较 Mean7 高 {abs(100 * (frn_test['Mean7']['wape'] - value) / frn_test['Mean7']['wape']):.1f}%"
                if model == "Naive"
                else f"较 Mean7 {100 * (frn_test['Mean7']['wape'] - value) / frn_test['Mean7']['wape']:+.1f}%"
            )
        ),
    )
    horizontal_metric(
        axes[1, 0],
        frn_models,
        [frn_test[m]["rmse"] for m in frn_models],
        selected_frn,
        "测试 RMSE",
        "RMSE",
        lambda value: f"{value:.3f}",
    )
    horizontal_metric(
        axes[1, 1],
        frn_models,
        [100 * frn_test[m]["bias"] for m in frn_models],
        selected_frn,
        "测试 Bias",
        "Bias (%)",
        lambda value: f"{value:+.2f}%",
        lower_bound=-10,
    )
    charts["frn_overall"] = save(
        fig,
        "07_frn_overall",
        "FreshRetailNet：验证与短周期测试对比",
        "目标是被缺货截断的归一化观测销量，不是潜在需求",
    )

    groups = ["no_stockout", "mild_1_4h", "moderate_5_8h", "severe_9_16h"]
    group_labels = ["无缺货", "缺货 1–4h", "缺货 5–8h", "缺货 9–16h"]
    x = np.arange(len(groups))
    width = 0.25
    model_colors = [BLUE, TEAL, ORANGE]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for index, (model, color) in enumerate(zip(frn_models, model_colors, strict=True)):
        wape_values = [
            frn["test_by_target_stockout_group"][model][group]["wape"] for group in groups
        ]
        bias_values = [
            100 * frn["test_by_target_stockout_group"][model][group]["bias"] for group in groups
        ]
        bars = axes[0].bar(
            x + (index - 1) * width, wape_values, width, label=pretty_model(model), color=color
        )
        axes[1].bar(
            x + (index - 1) * width, bias_values, width, label=pretty_model(model), color=color
        )
        for bar in bars:
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    axes[0].set_xticks(x, group_labels)
    axes[1].set_xticks(x, group_labels)
    axes[0].set_title("各缺货层 WAPE", loc="left")
    axes[1].set_title("各缺货层 Bias", loc="left")
    axes[0].set_ylabel("WAPE")
    axes[1].set_ylabel("Bias (%)")
    axes[1].axhline(0, color=GRAY, linewidth=1)
    axes[0].legend(fontsize=7.5)
    style_axis(axes[0], "y")
    style_axis(axes[1], "y")
    charts["frn_stockout"] = save(
        fig,
        "08_frn_stockout",
        "FreshRetailNet：缺货截断下的分层对比",
        "严重缺货组仍存在明显误差与高估；缺货小时只用于评价分层",
    )
    return charts


def cold_start_charts(cold) -> dict[str, str]:
    charts = {}
    protocol_order = [
        ("seen_category_unseen_sku", "同类别未见 SKU"),
        ("whole_category_unseen", "整类别未见"),
    ]
    knn = [cold["protocols"][key]["test"]["K_knn_similarity"] for key, _ in protocol_order]
    baseline = [
        cold["protocols"][key]["test"][
            "F_category_curve_baseline"
            if key == "seen_category_unseen_sku"
            else "F_division_curve_baseline"
        ]
        for key, _ in protocol_order
    ]
    labels = [label for _, label in protocol_order]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(2)
    width = 0.32
    wape_knn = axes[0].bar(
        x - width / 2, [v["wape"] for v in knn], width, label="KNN + 商品属性", color=ORANGE
    )
    wape_base = axes[0].bar(
        x + width / 2, [v["wape"] for v in baseline], width, label="简单曲线基线", color=BLUE
    )
    bias_knn = axes[1].bar(
        x - width / 2, [100 * v["bias"] for v in knn], width, label="KNN", color=ORANGE
    )
    bias_base = axes[1].bar(
        x + width / 2, [100 * v["bias"] for v in baseline], width, label="曲线基线", color=BLUE
    )
    for bars in (wape_knn, wape_base):
        for bar in bars:
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.025,
                f"{bar.get_height():.3f}",
                ha="center",
                fontsize=8,
            )
    for bars in (bias_knn, bias_base):
        for bar in bars:
            value = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                value + (2 if value >= 0 else -4),
                f"{value:+.1f}%",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=8,
            )
    axes[0].set_xticks(x, labels)
    axes[1].set_xticks(x, labels)
    axes[0].set_title("总体 WAPE", loc="left")
    axes[1].set_title("总体 Bias", loc="left")
    axes[0].set_ylabel("WAPE")
    axes[1].set_ylabel("Bias (%)")
    axes[1].axhline(0, color=GRAY, linewidth=1)
    axes[0].legend()
    style_axis(axes[0], "y")
    style_axis(axes[1], "y")
    charts["cold_overall"] = save(
        fig,
        "09_cold_start_overall",
        "冷启动：两种隔离协议的总体对比",
        "KNN 在整类别未见场景改善明显；同类别未见场景未稳定超过曲线基线",
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.3))
    history = [0, 1, 2, 4]
    history_labels = ["0周", "1周", "2周", "4周"]
    for column, (key, label) in enumerate(protocol_order):
        item = cold["protocols"][key]
        baseline_name = (
            "F_category_curve_baseline"
            if key == "seen_category_unseen_sku"
            else "F_division_curve_baseline"
        )
        knn_wape = [item["test_by_history"][str(h)]["K_knn_similarity"]["wape"] for h in history]
        base_wape = [item["test_by_history"][str(h)][baseline_name]["wape"] for h in history]
        knn_bias = [
            100 * item["test_by_history"][str(h)]["K_knn_similarity"]["bias"] for h in history
        ]
        base_bias = [100 * item["test_by_history"][str(h)][baseline_name]["bias"] for h in history]
        top = axes[0, column]
        bottom = axes[1, column]
        top.plot(history, knn_wape, marker="o", linewidth=2.2, color=ORANGE, label="KNN + 商品属性")
        top.plot(history, base_wape, marker="s", linewidth=2.2, color=BLUE, label="简单曲线基线")
        bottom.plot(history, knn_bias, marker="o", linewidth=2.2, color=ORANGE, label="KNN")
        bottom.plot(history, base_bias, marker="s", linewidth=2.2, color=BLUE, label="曲线基线")
        for values, axis, is_bias in (
            (knn_wape, top, False),
            (base_wape, top, False),
            (knn_bias, bottom, True),
            (base_bias, bottom, True),
        ):
            for h, value in zip(history, values, strict=True):
                text = f"{value:+.0f}%" if is_bias else f"{value:.2f}"
                axis.annotate(
                    text,
                    (h, value),
                    textcoords="offset points",
                    xytext=(0, 8 if is_bias and value >= 0 else -14),
                    ha="center",
                    fontsize=7.2,
                )
        top.set_title(f"{label}：WAPE", loc="left")
        bottom.set_title(f"{label}：Bias", loc="left")
        top.set_xticks(history, history_labels)
        bottom.set_xticks(history, history_labels)
        top.set_ylabel("WAPE")
        bottom.set_ylabel("Bias (%)")
        top.grid(alpha=0.55, linestyle="--")
        bottom.grid(alpha=0.55, linestyle="--")
        bottom.axhline(0, color=GRAY, linewidth=1)
        top.legend(fontsize=7.8)
    charts["cold_fewshot"] = save(
        fig,
        "10_cold_start_fewshot",
        "冷启动：Zero-shot 与 1/2/4 周 Few-shot 轨迹",
        "每个场景严格使用 history_weeks == h；Bias 为测试集总量偏差",
    )
    return charts


def interval_charts(m5, retail, probability, m5_global) -> dict[str, str]:
    charts = {}

    before = m5["uncertainty"]["pre_calibration"]
    after = m5["uncertainty"]["after_calibration"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    coverage = [100 * before["empirical_coverage"], 100 * after["empirical_coverage"]]
    width = [before["mean_width"], after["mean_width"]]
    score = [before["interval_score"], after["interval_score"]]
    for axis, values, title, fmt in (
        (axes[0], coverage, "95% 覆盖率", lambda v: f"{v:.2f}%"),
        (axes[1], width, "平均区间宽度", lambda v: f"{v:.3f}"),
        (axes[2], score, "Interval Score", lambda v: f"{v:.3f}"),
    ):
        bars = axis.bar(["校准前", "校准后"], values, color=[GRAY, ORANGE], width=0.58)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                fmt(value),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=8.5,
            )
        axis.set_title(title, loc="left")
        style_axis(axis, "y")
    axes[0].axhline(95, color=RED, linestyle="--", linewidth=1.2, label="名义 95%")
    axes[0].set_ylim(78, 100)
    axes[0].legend(fontsize=8)
    axes[1].set_ylim(0, max(width) * 1.25)
    axes[2].set_ylim(0, max(score) * 1.25)
    charts["m5_interval"] = save(
        fig,
        "11_m5_interval_calibration",
        "M5 ETS：残差 Conformal 校准前后",
        f"qhat_95 = {m5['uncertainty']['calibration_qhat_95']:.4f}；覆盖率改善，但宽度与 Interval Score 上升",
    )

    intervals = probability["overall"]["interval_95"]
    methods = [
        ("uncalibrated", "未校准分位数", GRAY),
        ("residual_conformal", "残差 Conformal", TEAL),
        ("cqr", "CQR", ORANGE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
    for axis, metric, title, multiplier, fmt in (
        (axes[0], "empirical_coverage", "95% 覆盖率", 100, lambda v: f"{v:.2f}%"),
        (axes[1], "mean_width", "平均宽度", 1, lambda v: f"{v:.3f}"),
        (axes[2], "interval_score", "Interval Score", 1, lambda v: f"{v:.3f}"),
    ):
        values = [intervals[key][metric] * multiplier for key, _, _ in methods]
        bars = axis.bar(
            [label for _, label, _ in methods],
            values,
            color=[color for _, _, color in methods],
            width=0.58,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                fmt(value),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=8.5,
            )
        axis.set_title(title, loc="left")
        style_axis(axis, "y")
    axes[0].axhline(95, color=RED, linestyle="--", linewidth=1.2, label="名义 95%")
    axes[0].set_ylim(92, 100)
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", rotation=12)
    axes[1].tick_params(axis="x", rotation=12)
    axes[2].tick_params(axis="x", rotation=12)
    charts["retail_interval"] = save(
        fig,
        "12_retail_interval_calibration",
        "Retail Tweedie：Quantile、Conformal 与 CQR",
        "CQR qhat_95 = 0，覆盖与宽度均无增量；残差 Conformal 覆盖更接近 95%，但 Interval Score 更差",
    )

    cqr = m5_global["probabilistic"]["intervals_95"]
    methods_cqr = [
        ("uncalibrated_quantiles", "未校准分位数", GRAY),
        ("residual_conformal", "残差 Conformal", TEAL),
        ("cqr", "CQR", ORANGE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for axis, metric, title, multiplier, fmt in (
        (axes[0], "empirical_coverage", "95% 覆盖率", 100, lambda v: f"{v:.2f}%"),
        (axes[1], "mean_width", "平均宽度", 1, lambda v: f"{v:.3f}"),
        (axes[2], "interval_score", "Interval Score", 1, lambda v: f"{v:.3f}"),
    ):
        values = [cqr[key][metric] * multiplier for key, _, _ in methods_cqr]
        bars = axis.bar(
            [label for _, label, _ in methods_cqr],
            values,
            color=[color for _, _, color in methods_cqr],
            width=0.58,
        )
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value,
                fmt(value),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=8.5,
            )
        axis.set_title(title, loc="left")
        style_axis(axis, "y")
    axes[0].axhline(95, color=RED, linestyle="--", linewidth=1.2)
    axes[0].set_ylim(92, 100)
    for axis in axes:
        axis.tick_params(axis="x", rotation=12)
    charts["m5_cqr"] = save(
        fig,
        "13_m5_cqr_comparator",
        "M5 LightGBM：历史 CQR 对照（非最终点模型）",
        f"历史 CQR qhat_95 = {m5_global['probabilistic']['cqr_qhat_95']}；覆盖约 95.73% 来自原生分位数而非额外校准",
    )
    return charts


def generate() -> dict:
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
    generated = {
        "dataset_matrix": dataset_matrix_chart(),
        "timeline": timeline_chart(),
        **point_forecast_charts(m5, retail, frn),
        **cold_start_charts(cold),
        **interval_charts(m5, retail, probability, m5_global),
    }
    manifest = {
        "seed": SEED,
        "source": "frozen forecasting metrics; no model retrained",
        "chart_count": len(generated),
        "charts": generated,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    manifest = generate()
    print(
        json.dumps(
            {
                "figures": manifest["chart_count"],
                "output": OUT.relative_to(REPO).as_posix(),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
