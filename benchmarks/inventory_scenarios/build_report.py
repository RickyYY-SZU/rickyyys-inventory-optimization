"""Build the final Chinese report and charts from frozen scenario metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ROOT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    scenarios = list(METRICS["scenarios"])
    methods = ["Deterministic_CP_SAT", "Constrained_BaseStock", "No_Reorder"]
    results = METRICS["results"]
    labels = {
        "normal_inventory": "Normal",
        "low_inventory": "Low stock",
        "high_inventory": "High stock",
        "budget_constrained": "Budget tight",
        "capacity_constrained": "Capacity tight",
        "demand_surge_50pct": "Demand +50%",
    }
    method_labels = {
        "Deterministic_CP_SAT": "Det. CP-SAT",
        "Constrained_BaseStock": "Base-stock",
        "No_Reorder": "No reorder",
    }

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
        }
    )
    colors = ["#3E6A8A", "#D19A3D", "#9B6B7B"]
    x = np.arange(len(scenarios))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for index, (method, color) in enumerate(zip(methods, colors, strict=True)):
        values = [
            results[scenario][method]["fill_rate"] for scenario in scenarios
        ]
        ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=method_labels[method],
            color=color,
        )
    ax.set_xticks(
        x,
        [labels[scenario] for scenario in scenarios],
        rotation=18,
    )
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("Fill Rate")
    ax.set_title("Inventory scenarios: Fill Rate")
    ax.legend()
    save(fig, "fill_rate_by_scenario")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for index, (method, color) in enumerate(zip(methods, colors, strict=True)):
        values = [
            results[scenario][method]["total_cost"] for scenario in scenarios
        ]
        ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=method_labels[method],
            color=color,
        )
    ax.set_xticks(
        x,
        [labels[scenario] for scenario in scenarios],
        rotation=18,
    )
    ax.set_ylabel("Total simulated cost")
    ax.set_title("Inventory scenarios: Total Cost")
    ax.legend()
    save(fig, "total_cost_by_scenario")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    purchase = np.array(
        [
            results[scenario]["Deterministic_CP_SAT"]["purchase_cost"]
            for scenario in scenarios
        ]
    )
    holding = np.array(
        [
            results[scenario]["Deterministic_CP_SAT"]["holding_cost"]
            for scenario in scenarios
        ]
    )
    shortage = np.array(
        [
            results[scenario]["Deterministic_CP_SAT"]["shortage_cost"]
            for scenario in scenarios
        ]
    )
    ax.bar(x, purchase, label="Purchase", color="#3E6A8A")
    ax.bar(x, holding, bottom=purchase, label="Holding", color="#D19A3D")
    ax.bar(
        x,
        shortage,
        bottom=purchase + holding,
        label="Shortage",
        color="#9B6B7B",
    )
    ax.set_xticks(x, [labels[scenario] for scenario in scenarios], rotation=18)
    ax.set_ylabel("Cost")
    ax.set_title("Deterministic CP-SAT cost breakdown")
    ax.legend()
    save(fig, "cpsat_cost_breakdown")

    comparison_rows = []
    for scenario in scenarios:
        cp = results[scenario]["Deterministic_CP_SAT"]
        no = results[scenario]["No_Reorder"]
        cost_reduction = 1 - cp["total_cost"] / no["total_cost"]
        comparison_rows.append(
            [
                scenario,
                METRICS["scenario_metadata"][scenario][
                    "initial_inventory_units"
                ],
                cp["order_units"],
                f'{cp["total_cost"]:.2f}',
                f'{cp["purchase_cost"]:.2f}',
                f'{cp["holding_cost"]:.2f}',
                f'{cp["shortage_cost"]:.2f}',
                f'{100 * cp["fill_rate"]:.2f}%',
                f'{100 * no["fill_rate"]:.2f}%',
                f'{100 * cost_reduction:.2f}%',
                cp["solver_status"],
                f'{cp["solve_time_seconds"]:.4f}',
            ]
        )
    detail_rows = []
    for scenario in scenarios:
        for method in methods:
            item = results[scenario][method]
            detail_rows.append(
                [
                    scenario,
                    method,
                    item["order_units"],
                    f'{item["total_cost"]:.2f}',
                    f'{100 * item["fill_rate"]:.2f}%',
                    item["capacity_violation_units"],
                    f'{item["budget_violation_cost"]:.2f}',
                    item["moq_violation_lines"],
                    f'{item["solve_time_seconds"]:.4f}',
                ]
            )
    scenario_rows = []
    for name, params in METRICS["scenarios"].items():
        if name == "budget_constrained":
            definition = "每店预算仅能购买最便宜商品的一条 MOQ"
        elif name == "capacity_constrained":
            definition = "仓库容量等于当前初始库存，无额外库位"
        elif name == "demand_surge_50pct":
            definition = "按原预测优化；独立评估需求为预测的 1.5 倍"
        else:
            definition = (
                f'初始覆盖 {params["initial_forecast_weeks"]:g} 周预测需求'
            )
        scenario_rows.append(
            [
                name,
                definition,
                METRICS["scenario_metadata"][name][
                    "initial_inventory_units"
                ],
                METRICS["scenario_metadata"][name][
                    "forecast_demand_units"
                ],
                METRICS["scenario_metadata"][name][
                    "evaluation_demand_units"
                ],
            ]
        )

    report = f"""# 库存优化模块最终工程场景补充实验

生成日期：2026-12-29
固定随机种子：`42`
冻结边界：本实验不重新训练需求预测、不修改冷启动/CQR、不改动 V2.1 原指标，也不删除 CVaR 等历史实现。

## 1. 实验目标与结论

本补充实验只验证现有 **OR-Tools Deterministic CP-SAT** 在工程库存场景中的适用性，并仅使用现有 Base-stock 与 No-reorder 作对照。

- 正常库存场景，CP-SAT 订货 **{results["normal_inventory"]["Deterministic_CP_SAT"]["order_units"]} 件**，总成本 **{results["normal_inventory"]["Deterministic_CP_SAT"]["total_cost"]:.2f}**、Fill Rate **{100 * results["normal_inventory"]["Deterministic_CP_SAT"]["fill_rate"]:.2f}%**；No-reorder 为 **{results["normal_inventory"]["No_Reorder"]["total_cost"]:.2f} / {100 * results["normal_inventory"]["No_Reorder"]["fill_rate"]:.2f}%**。
- 低库存场景，CP-SAT 订货 **{results["low_inventory"]["Deterministic_CP_SAT"]["order_units"]} 件**，Fill Rate 从 No-reorder 的 **{100 * results["low_inventory"]["No_Reorder"]["fill_rate"]:.2f}%** 提升至 **{100 * results["low_inventory"]["Deterministic_CP_SAT"]["fill_rate"]:.2f}%**，总成本下降 **{100 * (1 - results["low_inventory"]["Deterministic_CP_SAT"]["total_cost"] / results["low_inventory"]["No_Reorder"]["total_cost"]):.2f}%**。
- 高库存场景，CP-SAT 与两个基线均不订货，三者结果完全相同；高库存下“不重复采购”是正确行为。
- 预算极紧场景，CP-SAT 在给定资金内选择不订货，预算、MOQ、容量违规均为 0；没有为了制造正效果而放宽预算。
- 容量等于初始库存的场景，CP-SAT 不订货，容量违规为 0，说明约束能阻止无库位订单，但该场景无法改善服务水平。
- 需求突增 50% 场景，CP-SAT 用原预测做计划，在独立 1.5 倍需求评估下 Fill Rate 为 **{100 * results["demand_surge_50pct"]["Deterministic_CP_SAT"]["fill_rate"]:.2f}%**，高于 No-reorder 的 **{100 * results["demand_surge_50pct"]["No_Reorder"]["fill_rate"]:.2f}%**；成本下降 **{100 * (1 - results["demand_surge_50pct"]["Deterministic_CP_SAT"]["total_cost"] / results["demand_surge_50pct"]["No_Reorder"]["total_cost"]):.2f}%**。
- Base-stock 在全部场景中选择零订货。其原始补货目标经常是低于 MOQ 的少量到整数件，约束投影后只能归零；这是该简单基线在当前稀疏需求和 MOQ 下的真实局限。

## 2. 数据来源与边界

- 真实历史：Retail Transactions and Stocks Data 的清洗周面板；选择训练期 demand 最高的 3 家门店，每店最多 12 个商品，共 {METRICS["selection"]["pair_count"]} 个商品-门店对。
- 预测输入：冻结的 V2.1 `probability_v21_predictions.parquet` 中 `origin_week=42` 的 `conditional_mean`。本实验不训练、不调参。
- 实际观测评估：第 43–46 周明确无库存截断的销量；这些周在 V2/V2.1 已查看，不是全新盲测集。
- 需求突增评估：独立模拟需求为冻结预测的 1.5 倍；它是预测偏差压力测试，不是实际销量或潜在需求标签。
- 库存与成本：初始库存、仓库容量、预算、持有成本和缺货成本为场景假设；单位成本与售价来自训练期历史中位数。

## 3. 固定参数与场景定义

{table(["场景", "定义", "初始库存件数", "预测4周需求", "评估需求"], scenario_rows)}

固定参数：

- 预测步长：4 周；提前期：1 周。
- MOQ：5 件。
- 持有成本：单位成本 × 1% / 件 / 周。
- 缺货成本：单位成本 × 2.0 / 件。
- 需求取整：`floor(forecast + 0.5)`。
- 正常/低/高库存的初始库存分别约覆盖 2 / 0.5 / 4 周冻结预测需求。
- 正常容量为“初始库存 + 4 周冻结预测需求”；预算为按 MOQ 估算需求采购额的 125%。
- 预算受限：每店资金仅够购买最便宜商品的一条 MOQ。
- 容量受限：仓库容量等于当前初始库存。
- 本补充模型不添加额外硬服务水平约束；服务目标通过缺货成本体现，避免在稀疏需求下因前置期首周无货直接导致优化不可行。

## 4. 方法公平性

| 方法 | 决策方式 | 相同约束 |
|---|---|---|
| Deterministic CP-SAT | 读取冻结预测，优化 4 周采购、持有与缺货总成本 | MOQ、提前期、采购预算、仓库容量 |
| Constrained Base-stock | 使用已有 Base-stock 目标，并投影到相同约束；使用零销量最坏容量保证不依赖评估需求 | MOQ、提前期、采购预算、仓库容量 |
| No-reorder | 所有订单为 0，仅作诊断参考 | 无违规 |

三种方法在每个场景中使用完全相同的初始库存、预测/评估需求、单位成本、持有成本、缺货成本、预算与容量。评估需求不进入 CP-SAT 或 Base-stock 决策。

## 5. 主结果：CP-SAT 与 No-reorder

{table(
    ["场景", "初始件数", "订货", "总成本", "采购成本", "持有成本", "缺货成本", "CP Fill", "No Fill", "成本降幅", "状态", "求解秒"],
    comparison_rows,
)}

CP-SAT 在正常、低库存和需求突增场景增加了可用库存、降低总成本并提高 Fill Rate；在高库存、预算极紧和容量受限场景选择零订货。六个场景的状态均为 `OPTIMAL`，容量、预算和 MOQ 评估违规均为 0。

## 6. 三种方法完整对照

{table(
    ["场景", "方法", "订货", "总成本", "Fill Rate", "容量违规", "预算违规", "MOQ违规", "求解秒"],
    detail_rows,
)}

### 6.1 Base-stock 结果说明

Base-stock 的 Lead-time + review 目标只有两周，而冻结预测粒度稀疏，许多原始建议不足 MOQ 5 件；在不破坏相同约束的前提下，投影后订货归零。因此 Base-stock 在全部场景与 No-reorder 相同。结论不是“Base-stock 永远无效”，而是它在当前离散 MOQ 和稀疏预测下无法形成可行补货批次。

### 6.2 预算与容量场景的解释

预算场景的每店资金低于最便宜可行商品 MOQ 组合，CP-SAT 无法形成有效采购批次，故不订货；这证明资源受限时模型会遵守预算，而不是虚构可行采购方案。容量场景没有额外库位，任何 MOQ 到货都会造成容量冲突，最优可行选择同样是不订货。

## 7. 成本构成与图表

![Fill Rate]({ROOT.name}/fill_rate_by_scenario.png)

![Total Cost]({ROOT.name}/total_cost_by_scenario.png)

![CP-SAT Cost Breakdown]({ROOT.name}/cpsat_cost_breakdown.png)

图表与 PDF 同目录保存。所有图表均由 `metrics.json` 直接生成，没有手工修改数值。

## 8. 局限与结论

1. **预测明显低于评估需求。** 选定 36 个商品在评估窗口的实际销量总量为 {METRICS["scenario_metadata"]["normal_inventory"]["evaluation_demand_units"]}，而冻结预测取整合计为 {METRICS["scenario_metadata"]["normal_inventory"]["forecast_demand_units"]}。Fill Rate 绝对值偏低首先来自预测低估，不是 CP-SAT 可以直接修正的问题。
2. **43–46 周不是新的盲测集。** 这些周在前序版本已检查；本实验只使用它们作为没有参与本轮决策的观测评估，不能宣称外部泛化。
3. **库存与采购参数是模拟假设。** 真实企业上线需要 ERP/采购系统中的实际提前期、MOQ、预算、容量、持有和缺货损失。
4. **Base-stock 的零订货受 MOQ 投影影响。** 若企业 MOQ 更小或需求更密集，应重新评估简单策略基线。
5. **本补充实验不重新训练预测。** 已明确暴露的预测低估应回到独立预测研究，不能通过库存优化掩盖。

## 9. 复现

前置：恢复 Retail Stocks 原始大文件并运行 `benchmarks/retail_stocks/build_panel.py`，生成被 Git 忽略的 `benchmarks/retail_stocks/prepared/weekly_panel.parquet`。冻结预测结果已提交。

```bash
uv run python benchmarks/inventory_scenarios/run_inventory_scenario_experiment.py
uv run python benchmarks/inventory_scenarios/build_report.py
```

完整指标：`benchmarks/inventory_scenarios/metrics.json`
逐方法对比：`benchmarks/inventory_scenarios/scenario_comparison.csv`
订单样例：`benchmarks/inventory_scenarios/plan_samples.csv`
"""
    (ROOT / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"report": str(ROOT / "REPORT.md"), "scenarios": len(scenarios)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
