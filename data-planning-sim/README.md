# 模拟库存补货场景

本目录用于验证 OR-Tools 补货整数规划。

需求文件来自真实订单聚合后的 `data-planning/`，没有修改需求历史。只有库存和
仓库容量是模拟的，原因是原始库存严重过剩，补货模型会正确地得出“不补货”。

## 场景设计

对每条 `品类 × 仓库` 序列：

```text
近期周均需求 = 最近 13 周需求平均值
安全库存     = ceil(1.6449 × 最近 13 周需求标准差)
期初可用库存 = ceil(2 × 近期周均需求) + 安全库存
预留库存     = 0
补货阈值     = ceil(近期周均需求 × (提前期 + 2 周) + 安全库存)
```

仓库容量统一使用件数：

```text
仓库模型容量 =
    该仓期初可用库存
    + 该仓周均需求 × (4 周计划期 + 1 周提前期 + 2 周缓冲)
```

这会形成一个约 2 周初始覆盖、容量约 50%～60% 占用的补货场景，使未来 4 周
通常需要产生新的补货订单。

## 文件

- `demand_train.csv`：复制自真实订单聚合训练集
- `demand_validation.csv`：复制自真实验证集
- `demand_forecast_input.csv`：复制自真实预测输入
- `demand_forecast_actual.csv`：复制自真实预测真实值
- `planning_assumptions.csv`：沿用原始规划成本和提前期假设
- `inventory_snapshot.csv`：模拟期初库存
- `warehouse_capacity.csv`：统一为件数的模拟容量
- `manifest.json`：场景设计和数据来源

## 重要说明

本目录是算法验证场景，不是真实经营库存。不能把模拟库存或容量用于真实采购、
清货或财务结论。真实库存分析继续使用 `data-planning/`。

工具调用时：

```text
scenario="sim"     使用本目录的模拟库存，默认用于补货计划
scenario="actual"  使用真实库存，用于过剩库存和覆盖周数诊断
```

## 重新生成

```bash
python data-planning-sim/build_simulation_scenario.py
```
