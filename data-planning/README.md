# 需求预测与库存优化数据集

> **当前活动场景说明（2026-11-30）**
>
> `data-planning/` 当前已切换为原 `data-planning-sim/` 的模拟低库存场景。
> Agent 的 `actual` 库存健康分析和补货优化都会读取这套模拟库存。
> 原始真实库存数据已完整备份到：
>
> ```text
> backups/data-planning-actual-20261130-190521/
> ```
>
> 原始 `data/demo/fiction-retail.db` SQLite 数据库未修改，因此通过 SQL
> 直接查询 `inventory` 表时仍会看到原始库存。只有 ETS/OR-Tools 规划工具
> 使用的 CSV 库存场景已经被替换。

本目录是 Analytics Agent 的压缩规划数据集，用于先跑通以下闭环：

```text
周需求历史
  → Statsmodels 指数平滑（ETS）
  → 未来 4 周需求
  → Google OR-Tools 整数规划
  → 补货计划
```

项目根目录原有的 `data/` 是应用运行数据，本目录使用独立的 `data-planning/`，避免覆盖 `data/dev.db` 和示例数据库。

真实库存适合做过剩库存诊断。若需要验证正常的补货整数规划，请使用独立的
`data-planning-sim/` 模拟库存场景；需求历史仍然相同。

## 数据范围

原始数据来自：

```text
data/demo/fiction-retail.db
```

为了降低预测和优化的复杂度，本数据集没有使用 5000 个商品的原始粒度，而是聚合为：

```text
品类 × 仓库 × 周
```

选择 6 个高销量品类：

- `apparel`
- `electronics`
- `home_goods`
- `books`
- `beauty`
- `food`

选择 5 个代表性仓库：

- Dallas Fulfillment Center
- Newark East Coast Depot
- Chicago Midwest Warehouse
- London Logistics Park
- Munich Distribution Center

最终得到 30 条需求序列。时间范围为 `2023-01-02` 至 `2024-04-28`，共 69 个完整周，即 2070 条完整历史记录。

## 需求定义

第一阶段仅统计状态为 `delivered` 的订单：

```text
demand_units = SUM(order_items.quantity)
order_count  = COUNT(DISTINCT orders.order_id)
```

关联路径：

```text
orders
  → shipments
  → order_items
  → products
```

`shipments.warehouse_id` 用于确定订单所属仓库，`products.category` 用于确定品类。

当前不统计 `canceled`、`pending`、`disputed`、`returned` 等状态。这样定义简单且可重复，但正式生产环境仍需要结合发货时间和退货事件确认最终业务口径。

## 时间划分

所有周从周一开始，到周日结束。源数据开头和结尾不完整的周已排除。

| 数据集 | 日期范围 | 周数 | 行数 |
|---|---|---:|---:|
| 训练集 | 2023-01-02 ～ 2023-12-31 | 52 | 1560 |
| 验证集 | 2024-01-01 ～ 2024-03-31 | 13 | 390 |
| 预测输入 | 2024-04-01 ～ 2024-04-28 | 4 | 120 |
| 预测真实值 | 2024-04-01 ～ 2024-04-28 | 4 | 120 |

验证集用于选择 ETS 参数、回测不同模型和确定服务水平。模型选定后，应使用训练集加验证集重新拟合，再预测 4 月。

`demand_forecast_input.csv` 不包含未来需求；`demand_forecast_actual.csv` 保存未来真实值，只能在预测完成后用于评估，不能参与训练。

## 文件说明

### `demand_train.csv`

训练集，1560 行。

| 字段 | 说明 |
|---|---|
| `week_start` | 周一日期，格式 `YYYY-MM-DD` |
| `category` | 英文品类 ID |
| `category_name_zh` | 中文品类名称 |
| `warehouse_id` | 仓库 ID |
| `warehouse_name` | 仓库名称 |
| `city` | 仓库所在城市 |
| `country` | 仓库所在国家 |
| `demand_units` | 本周已交付需求数量 |
| `order_count` | 本周相关订单数 |

### `demand_validation.csv`

验证集，390 行，字段与训练集相同。

### `demand_forecast_input.csv`

未来 4 周的预测输入，120 行。只包含时间、品类和仓库维度，不包含未来需求。

### `demand_forecast_actual.csv`

未来 4 周真实需求，120 行，字段与训练集相同。用于回测预测误差和库存方案效果。

### `inventory_snapshot.csv`

按 `品类 × 仓库` 聚合的库存快照，共 30 行。

| 字段 | 说明 |
|---|---|
| `on_hand_units` | 在库数量 |
| `reserved_units` | 已预留数量 |
| `available_units` | 可用库存，等于在库数量减预留数量 |
| `reorder_threshold_units` | 原始补货阈值汇总 |
| `latest_restock_date` | 该聚合组最近补货日期 |

示例数据库没有历史库存快照，因此第一版把当前库存表视为 `2024-03-31` 的规划期初库存。这是演示假设，不代表真实的历史库存状态。

### `warehouse_capacity.csv`

5 个仓库的容量数据：

| 字段 | 说明 |
|---|---|
| `warehouse_id` | 仓库 ID |
| `warehouse_name` | 仓库名称 |
| `city` | 城市 |
| `country` | 国家 |
| `source_capacity_value` | 原始 `capacity_units` 数值，仅保留用于追溯 |
| `source_capacity_uom` | 原始容量单位；当前为 `unknown` |
| `target_initial_utilization` | 模型假定的期初利用率，当前为 80% |
| `model_capacity_units` | 统一为库存件数的模型容量 |
| `capacity_basis` | 模型容量的生成依据 |

原始 `warehouses.capacity_units` 与库存件数明显不是同一单位。Chicago 的原始容量
为 123,158，而所选品类在该仓的当前在库件数为 1,422,294，因此不能直接比较。

第一版使用当前所选品类的在库件数校准一个建模专用容量：

```text
model_capacity_units =
    ceil(selected_category_on_hand_units / target_initial_utilization)
```

这只是为了让 OR-Tools 在同一量纲下运行演示，不是对仓库真实容量的重新定义。
真实上线必须由业务提供容量单位，以及托盘/立方英尺到件数的换算关系。

### `planning_assumptions.csv`

OR-Tools 整数规划所需但示例库未直接提供的参数，共 30 行。

当前使用以下显式假设：

- 采购成本 = 品类平均零售价的 60%
- 周持有成本 = 单位采购成本的 0.25%
- 单位缺货成本 = 单位采购成本的 2 倍
- 每次固定订货成本 = 100
- 最小起订量 MOQ = 10
- 补货提前期 = 1 周
- 目标服务水平 = 95%
- 正态分布对应的 `z_score` = 1.6449

这些都是用于打通算法链路的演示参数，不应直接作为真实采购决策依据。

### `manifest.json`

记录数据源、筛选维度、时间范围、行数、非零需求比例和规划假设，便于程序读取和复现实验。

### `build_planning_dataset.py`

可重复生成全部 CSV 和 `manifest.json` 的脚本。

## ETS 使用建议

每条序列的键为：

```text
category + warehouse_id
```

本数据有完整 69 周，但不足以可靠估计年度季节性。第一版建议：

```python
ExponentialSmoothing(
    endog=demand_units,
    trend="add",
    damped_trend=True,
    seasonal=None,
)
```

使用验证集进行滚动回测，至少比较：

- 朴素预测
- 简单指数平滑
- 加性趋势 ETS
- 阻尼趋势 ETS

推荐指标：

- MAE
- RMSE
- WAPE
- 平均预测偏差

不要只使用 MAPE，因为部分序列可能出现零需求。

## OR-Tools 输入与输出

整数规划建议按 `品类 × 仓库 × 周` 建模：

决策变量：

- 每周补货数量，整数
- 每周期末库存，整数
- 每周缺货数量，整数
- 是否发生订货，0/1 变量

主要约束：

- 库存平衡
- 补货提前期
- MOQ
- 仓库容量
- 非负库存
- 服务水平或缺货上限

目标函数：

```text
采购成本 + 固定订货成本 + 持有成本 + 缺货惩罚
```

第一版应使用 ETS 的点预测，加上基于残差和 95% 服务水平计算的安全库存。等单场景结果稳定后，再扩展为多场景需求。

## 智能体工具

本目录的数据已经接入 Analytics Agent 的工具链：

- `forecast_demand`：使用 Statsmodels ETS 预测未来周需求，自动通过验证集 WAPE 在 SES、加性趋势和阻尼趋势模型中选择。
- `optimize_inventory`：在内部调用 ETS 预测，再使用 Google OR-Tools CP-SAT 生成整数补货计划。

可以直接在聊天中提出：

```text
预测服装在 Dallas 未来 4 周的需求
为服装 Dallas 生成未来 4 周补货计划，服务水平 95%
```

品类支持英文 ID 或中文名称；仓库支持 ID、完整名称或城市。两个工具可以在
“设置 → 连接 → 分析工具”中分别关闭。

库存优化会处理库存平衡、补货提前期、MOQ、仓库容量、持有成本、采购成本、
固定订货成本和缺货惩罚。容量约束使用 `model_capacity_units`，原始单位未知的
`source_capacity_value` 不再参与优化。模型仍保留软超容能力和单独的成本拆分，
以便未来接入真实单位换算后继续审计容量异常。

库存优化结果同时包含 `inventory_health`：

- 可用库存
- 未来需求
- 当前库存可覆盖周数
- 目标库存周数
- 目标库存件数
- 超出目标库存的件数
- 正常、过剩、严重过剩或不足的状态
- 暂停补货、促销清货或继续补货等建议方向

如果库存覆盖周数远高于目标，`order_units` 为 0 是正确的补货结果。工具不会在
缺少促销弹性、清货售价和报废成本时伪造清货数量或时间表，而是明确返回
`liquidation_schedule_available=false`。

## 重新生成

在项目根目录运行：

```bash
python data-planning/build_planning_dataset.py
```

脚本只读取 `data/demo/fiction-retail.db`，并覆盖本目录中的生成文件，不会修改原始数据库或应用运行数据库。

## 限制

- 示例数据只到 2024-04-30，不能直接用于真实业务规划。
- 订单状态是当前快照，并非完整的状态变更事件。
- 库存只有当前快照，没有历史库存和入库记录。
- 示例库缺少真实采购价、提前期、MOQ、供应商产能和采购成本。
- 品类聚合后的补货量只是规划原型，不应直接映射为具体 SKU 采购单。
