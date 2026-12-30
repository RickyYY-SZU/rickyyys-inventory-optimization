"""Build the product-level versus dataset-level routing comparison report."""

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
REPO = ROOT.parents[1]
FIGURES = ROOT / "figures"
REPORT_MD = REPO / "docs" / "PRODUCT_VS_DATASET_SELECTION_REPORT.md"
REPORT_PDF = REPO / "docs" / "PRODUCT_VS_DATASET_SELECTION_REPORT.pdf"

NAVY = "#173E59"
BLUE = "#3178B7"
TEAL = "#2A9D8F"
ORANGE = "#E58A2B"
RED = "#C44E52"
GRAY = "#8996A3"
LIGHT = "#DCE7EF"

MODEL_COLORS = {
    "Naive": "#A8B5C0",
    "Mean4": "#6AAED6",
    "Mean7": "#6AAED6",
    "ETS": "#2A9D8F",
    "TSB": "#8E7CC3",
    "Global_LightGBM_Tweedie": "#E58A2B",
}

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
        "savefig.dpi": 190,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "axes.edgecolor": "#C9D4DC",
        "grid.color": "#D7E0E6",
        "grid.linewidth": 0.8,
    }
)


def read(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pct(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def signed_pct(value: float) -> str:
    return f"{float(value):+.2f}%"


def pretty_model(name: str) -> str:
    return "Global LightGBM Tweedie" if name == "Global_LightGBM_Tweedie" else name


def save(fig, name: str, title: str, subtitle: str = "") -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.suptitle(title, fontsize=15.5, fontweight="bold", color=NAVY, y=0.985)
    if subtitle:
        subtitle_y = 0.985 - (26 / 72) / fig.get_figheight()
        fig.text(0.5, subtitle_y, subtitle, ha="center", color=GRAY, fontsize=8.8)
        top = subtitle_y - (18 / 72) / fig.get_figheight()
    else:
        top = 0.94
    fig.tight_layout(rect=(0.015, 0.015, 0.985, top))
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../benchmarks/product_selection/figures/{name}.png"


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", linestyle="--", alpha=0.65)
    axis.set_axisbelow(True)


def make_charts(m5: dict, retail: dict, frn: dict) -> dict[str, str]:
    charts = {}
    items = [
        ("M5", m5),
        ("Retail Stocks", retail),
        ("FreshRetailNet-50K", frn),
    ]

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    labels = [name for name, _ in items]
    overrides = [item["route_summary"]["override_count"] for _, item in items]
    fallbacks = [item["route_summary"]["fallback_count"] for _, item in items]
    y = np.arange(len(items))
    ax.barh(y, overrides, color=TEAL, label="物品级覆盖")
    ax.barh(y, fallbacks, left=overrides, color=GRAY, label="数据集级回退")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("物品级覆盖与回退")
    ax.set_xlabel("商品数量")
    style(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.65)
    for index, (override, fallback) in enumerate(zip(overrides, fallbacks, strict=True)):
        ax.text(
            override / 2,
            index,
            str(override),
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        ax.text(
            override + fallback / 2,
            index,
            str(fallback),
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax.legend()
    charts["coverage"] = save(
        fig,
        "01_route_coverage",
        "物品级路由覆盖率",
        "只有通过验证门槛的商品才覆盖数据集级模型，其余自动回退",
    )

    all_models = [
        "Naive",
        "Mean4",
        "Mean7",
        "ETS",
        "TSB",
        "Global_LightGBM_Tweedie",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    left = np.zeros(len(items))
    for model in all_models:
        counts = np.array(
            [item["route_summary"]["selection_counts"].get(model, 0) for _, item in items]
        )
        ax.barh(
            np.arange(len(items)),
            counts,
            left=left,
            color=MODEL_COLORS[model],
            label=pretty_model(model),
        )
        for index, count in enumerate(counts):
            if count > 35:
                ax.text(
                    left[index] + count / 2,
                    index,
                    str(count),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                )
        left += counts
    ax.set_yticks(np.arange(len(items)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("商品数量")
    ax.set_title("最终路由模型分布（含回退）")
    ax.legend(ncol=3, fontsize=7.7, loc="lower right")
    style(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.65)
    charts["model_mix"] = save(
        fig,
        "02_model_distribution",
        "物品级路由的模型分布",
        "同一商品在所有门店使用同一模型；回退商品采用各自数据集级默认模型",
    )

    fig, axes = plt.subplots(3, 3, figsize=(15.2, 9.2))
    for row, (dataset, item) in enumerate(items):
        base = item["evaluation"]["dataset_level"]
        routed = item["evaluation"]["product_level"]
        panels = [
            ("WAPE", base["wape"], routed["wape"], "WAPE"),
            ("RMSE", base["rmse"], routed["rmse"], "RMSE"),
            ("|Bias|", abs(base["bias"]), abs(routed["bias"]), "|Bias| (%)"),
        ]
        for col, (metric, base_value, routed_value, title) in enumerate(panels):
            axis = axes[row, col]
            values = [base_value, routed_value]
            bars = axis.bar(["数据集级", "物品级"], values, color=[BLUE, ORANGE], width=0.6)
            for bar, value in zip(bars, values, strict=True):
                text = f"{100 * value:.2f}%" if metric == "|Bias|" else f"{value:.4f}"
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    value,
                    text,
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
            axis.set_title(f"{dataset} · {title}")
            style(axis)
            if metric == "|Bias|":
                axis.set_ylim(0, max(values) * 1.35)
    charts["metrics"] = save(
        fig,
        "03_metric_comparison",
        "数据集级与物品级点预测指标对比",
        "回顾性窗口；不同数据集绝对量级不同，应以同一数据集内两根柱比较",
    )

    outcome_names = [
        ("improved", "商品 WAPE 改善", TEAL),
        ("equal", "持平", LIGHT),
        ("worsened", "变差", RED),
        ("insufficient", "无有效测试销量", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    bottom = np.zeros(len(items))
    for field, label, color in outcome_names:
        counts = np.array(
            [item["evaluation"]["product_improvement"][field] for _, item in items],
            dtype=float,
        )
        totals = counts + bottom
        ax.bar(np.arange(len(items)), counts, bottom=bottom, color=color, label=label, width=0.62)
        for index, (value, total) in enumerate(zip(counts, totals, strict=True)):
            if value > 0:
                ax.text(
                    index,
                    total - value / 2,
                    f"{int(value)}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if color != LIGHT else NAVY,
                    fontweight="bold",
                )
        bottom = totals
    ax.set_xticks(np.arange(len(items)), labels)
    ax.set_ylabel("商品数量")
    ax.set_title("物品级路由相对数据集级的逐商品结果")
    ax.legend(ncol=2, fontsize=8)
    style(ax)
    charts["outcomes"] = save(
        fig,
        "04_product_outcomes",
        "逐商品改善、持平、变差与无效样本",
        "按商品汇总测试期预测；无有效测试销量的商品无法判断 WAPE",
    )

    reason_labels = {
        "nonzero_targets_below_2": "非零验证目标 < 2",
        "no_model_passed_bias_gate_0.25": "无模型通过 ±25% Bias 门槛",
        "validation_rows_below_4": "验证行数不足",
    }
    reasons = list(reason_labels)
    reason_colors = [TEAL, GRAY, ORANGE]
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    left = np.zeros(len(items))
    for reason, color in zip(reasons, reason_colors, strict=True):
        counts = np.array(
            [item["route_summary"]["fallback_reason_counts"].get(reason, 0) for _, item in items]
        )
        ax.barh(np.arange(len(items)), counts, left=left, color=color, label=reason_labels[reason])
        left += counts
    ax.set_yticks(np.arange(len(items)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("回退商品数量")
    ax.set_title("数据集级回退原因")
    ax.legend(fontsize=8)
    style(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.65)
    charts["fallback"] = save(
        fig,
        "05_fallback_reasons",
        "物品级路由回退原因",
        "回退不是失败，而是避免小样本商品产生不稳定的模型切换",
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))
    for axis, (dataset, item) in zip(axes, items, strict=True):
        by_horizon = item["evaluation"]["by_horizon"]
        horizons = sorted(by_horizon, key=lambda value: int(value))
        base = [by_horizon[h]["dataset_level"]["wape"] for h in horizons]
        routed = [by_horizon[h]["product_level"]["wape"] for h in horizons]
        axis.plot(horizons, base, marker="o", color=BLUE, label="数据集级")
        axis.plot(horizons, routed, marker="s", color=ORANGE, label="物品级")
        axis.set_title(dataset)
        axis.set_xlabel("预测步长")
        axis.set_ylabel("WAPE")
        axis.grid(alpha=0.55, linestyle="--")
        axis.legend(fontsize=8)
    charts["horizon"] = save(
        fig,
        "06_horizon_wape",
        "逐步长 WAPE：数据集级 vs 物品级",
        "物品级路由的收益随预测步长变化，不能只看汇总值",
    )
    return charts


def build_markdown(m5: dict, retail: dict, frn: dict, charts: dict[str, str]) -> str:
    items = [
        ("M5", m5),
        ("Retail Stocks", retail),
        ("FreshRetailNet-50K", frn),
    ]
    rows = []
    for dataset, item in items:
        base = item["evaluation"]["dataset_level"]
        routed = item["evaluation"]["product_level"]
        summary = item["route_summary"]
        outcome = item["evaluation"]["product_improvement"]
        rows.append(
            "| "
            + " | ".join(
                [
                    dataset,
                    summary["default_model"],
                    f"{summary['override_count']}/{summary['product_count']}",
                    f"{summary['fallback_count']}",
                    f"{base['wape']:.4f}",
                    f"{routed['wape']:.4f}",
                    signed_pct(item["evaluation"]["wape_improvement_pct"]),
                    f"{base['rmse']:.4f} → {routed['rmse']:.4f}",
                    f"{pct(base['bias'])} → {pct(routed['bias'])}",
                    f"{outcome['improved']}/{outcome['equal']}/{outcome['worsened']}",
                ]
            )
            + " |"
        )
    metric_table = "\n".join(rows)

    model_rows = []
    for dataset, item in items:
        counts = item["route_summary"]["selection_counts"]
        model_rows.append(
            f"| {dataset} | "
            + " | ".join(
                str(counts.get(model, 0))
                for model in (
                    "Naive",
                    "Mean4",
                    "Mean7",
                    "ETS",
                    "TSB",
                    "Global_LightGBM_Tweedie",
                )
            )
            + " |"
        )
    model_table = "\n".join(model_rows)

    return f"""# 数据集级选模与物品级路由对比实验报告

> **实验性质：** 本报告比较冻结的数据集级统一选模与新增的物品级路由实验层。未新增模型、未调整模型超参数、未修改既有冻结指标。物品级路由只改变每个商品使用哪个既有候选模型，并在验证证据不足时回退到数据集级模型。

## 1. 结论摘要

实验不支持“物品级路由全面优于数据集级”：

- **M5：** 物品级 WAPE `{m5["evaluation"]["product_level"]["wape"]:.4f}`，相对数据集级 `{m5["evaluation"]["dataset_level"]["wape"]:.4f}` 变差 `{signed_pct(m5["evaluation"]["wape_improvement_pct"])}`；RMSE 改善 `{m5["evaluation"]["rmse_improvement_pct"]:.2f}%`。
- **Retail Stocks：** 物品级 WAPE 改善 `{retail["evaluation"]["wape_improvement_pct"]:.2f}%`，但 RMSE 变差 `{abs(retail["evaluation"]["rmse_improvement_pct"]):.2f}%`，且只有 `{retail["route_summary"]["override_count"]}/{retail["route_summary"]["product_count"]}` 个商品满足覆盖条件。
- **FreshRetailNet-50K：** 物品级 WAPE 变差 `{abs(frn["evaluation"]["wape_improvement_pct"]):.2f}%`，RMSE 改善 `{frn["evaluation"]["rmse_improvement_pct"]:.2f}%`，绝对 Bias 有所下降。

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
{metric_table}

说明：WAPE 变化为正值表示物品级更好，负值表示更差；逐商品统计只包含测试期有实际销量的商品。

## 4. 模型分布

![物品级模型分布](../benchmarks/product_selection/figures/02_model_distribution.png)

| 数据集 | Naive | Mean4 | Mean7 | ETS | TSB | Global Tweedie |
|---|---:|---:|---:|---:|---:|---:|
{model_table}

### M5

- 1,281 个商品中 1,203 个获得物品级覆盖，78 个回退；
- 最终使用模型最多的是 Global Tweedie `356` 个、ETS `316` 个、TSB `302` 个；
- 78 个回退中 74 个因没有候选通过 Bias 门槛，4 个因非零验证目标不足。

M5 的物品级 WAPE 略差，但 RMSE 更低，说明路由降低了部分大误差，同时改变了总量误差结构。不能只根据 RMSE 改善就宣称路由更优。

### Retail Stocks

- 1,246 个商品中仅 208 个满足物品级覆盖条件，1,038 个回退到 Tweedie；
- 回退原因包括 882 个商品非零验证目标不足、129 个商品无模型通过 Bias 门槛和 27 个商品验证行数不足；
- WAPE 小幅改善 `{retail["evaluation"]["wape_improvement_pct"]:.2f}%`，但 RMSE 变差 `{abs(retail["evaluation"]["rmse_improvement_pct"]):.2f}%`，绝对 Bias 也略有增加；
- 逐商品上看，84 个改善、304 个持平、24 个变差，346 个商品在测试期没有有效销量，无法判断 WAPE。

Retail 的覆盖比例很低，说明在 4 周验证窗口下，大多数商品没有足够稀疏需求证据支持切换到非 Tweedie 模型。

### FreshRetailNet-50K

- 524 个商品中 447 个获得物品级覆盖，77 个回退；
- Global Tweedie `332` 个、Mean7 `125` 个、Naive `67` 个；
- WAPE 变差 `{abs(frn["evaluation"]["wape_improvement_pct"]):.2f}%`，但 RMSE 小幅改善 `{frn["evaluation"]["rmse_improvement_pct"]:.2f}%`；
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
"""


def find_browser() -> Path:
    for candidate in (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
    ):
        if candidate.exists():
            return candidate
    for name in ("msedge", "google-chrome", "chromium"):
        resolved = shutil.which(name)
        if resolved:
            return Path(resolved)
    raise FileNotFoundError("No Chromium browser found")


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
            f'<figure><img src="{resolved.as_uri()}" alt="{html.escape(alt)}" />'
            f"<figcaption>{html.escape(alt)}</figcaption></figure>"
        )

    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" /></p>', resolve_image, body)
    css = """
    @page { size:A4; margin:14mm 13mm 16mm; }
    body { font-family:"Microsoft YaHei","SimSun","Noto Sans CJK SC",sans-serif;
           color:#17242e; font-size:9.3pt; line-height:1.58; margin:0; }
    h1 { color:#173e59; font-size:22pt; text-align:center; margin:3mm 0 6mm;
         padding-bottom:4mm; border-bottom:2px solid #3e6a8a; }
    h2 { color:#173e59; font-size:15pt; margin-top:3mm; padding:2mm 0 1.5mm;
         border-bottom:1px solid #9eb4c4; break-before:page; break-after:avoid; }
    h1 + h2 { break-before:auto; }
    h3 { color:#2f5873; font-size:11.4pt; margin-top:4mm; break-after:avoid; }
    p { margin:2mm 0; } ul,ol { margin:2mm 0 2mm 6mm; padding-left:4mm; }
    li { margin:.7mm 0; }
    blockquote { border-left:3px solid #d49a3a; background:#fff8ea;
                 margin:3mm 0; padding:2mm 3mm; color:#5b4a26; }
    code { font-family:"Cascadia Mono","Consolas",monospace; background:#eef2f5;
           border-radius:2px; padding:.2mm 1mm; font-size:8.2pt; }
    pre { background:#17242e; color:#eff5f8; padding:3mm; white-space:pre-wrap; font-size:7.8pt; }
    pre code { background:transparent; color:inherit; padding:0; }
    table { border-collapse:collapse; width:100%; margin:3mm 0 4mm;
            font-size:7.1pt; break-inside:avoid; }
    th,td { border:1px solid #b7c3cc; padding:1.2mm 1.3mm; vertical-align:top; }
    th { background:#e7eef3; color:#173e59; font-weight:700; }
    tr:nth-child(even) td { background:#f8fafb; }
    figure { margin:4mm 0 6mm; break-inside:avoid; text-align:center; }
    figure img { display:block; width:100%; max-height:190mm; object-fit:contain;
                 border:1px solid #d4dde3; background:white; }
    figcaption { color:#536572; font-size:8pt; margin-top:1.2mm; }
    a { color:#265f87; text-decoration:none; }
    """
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8" />
<title>数据集级选模与物品级路由对比实验报告</title><style>{css}</style></head>
<body>{body}</body></html>"""
    browser = find_browser()
    with tempfile.TemporaryDirectory(prefix="product_routing_report_") as temporary:
        html_path = Path(temporary) / "report.html"
        html_path.write_text(document, encoding="utf-8")
        completed = subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={REPORT_PDF}",
                html_path.as_uri(),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0 or not REPORT_PDF.exists():
            output = completed.stdout.decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"PDF render failed: {output}")


def main() -> None:
    m5 = read("m5_product_routing_metrics.json")
    retail = read("retail_product_routing_metrics.json")
    frn = read("frn_product_routing_metrics.json")
    charts = make_charts(m5, retail, frn)
    REPORT_MD.write_text(
        build_markdown(m5, retail, frn, charts),
        encoding="utf-8",
    )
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
