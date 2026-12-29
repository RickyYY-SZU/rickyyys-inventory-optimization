# Risk-aware Analytics Agent

一个基于 FastAPI、LangGraph、React 和 OR-Tools 的自然语言数据分析与库存决策智能体。
项目组合动态 DAG 工作流、可验证证据链、校准需求预测和多场景随机库存优化，并提供
SQL 查询、指标解释与 Vega-Lite 图表生成能力。

> 当前库存快照均声明为模拟场景，不代表真实企业库存。真实库存无法验证时系统会明确拒绝。
> 实现边界和未完成项见 [升级说明](ADVANCED_UPGRADE.md)。

## 技术亮点

| 技术亮点 | 已实现的主要功能 | 难度 |
|---|---|---|
| Agent Harness | Plan-and-Execute、动态 DAG、并行调度、局部重规划、持久化 Checkpoint | ★★★★★ |
| 可信 Agent 协作 | Planner-Executor-Verifier、SQL AST 校验、数据血缘、证据绑定、确定性图表生成 | ★★★★★ |
| 自适应概率预测 | 五种候选模型、滚动回测、Conformal Prediction、预测步长校准、风险路由 | ★★★★☆ |
| 风险感知库存优化 | 多场景 CP-SAT、CVaR、共享订货决策、约束冲突诊断、独立库存仿真 | ★★★★★ |

### 可复现实验指标

预测 benchmark 使用 120 个周度观测，来自 30 个“品类 × 仓库”序列的 4 周留出区间。

| 指标 | 原 ETS | 升级模型 |
|---|---:|---:|
| 区间覆盖率 | 64.1667% | 93.3333% |
| 平均区间宽度 | 38.3333 | 80.2917 |
| WAPE | 17.8948% | 18.5688% |

区间覆盖率提升 29.17 个百分点，相对提升约 45.45%，但区间宽度约翻倍，点预测
WAPE 略有上升。因此实验结论是“区间可靠性提升且宽度代价增加”，不能表述为整体
预测准确率提升。测试集此前已经查看，不属于独立盲测。复现：

```bash
uv run python scripts/benchmark_upgrade.py
```

![Analytics Agent](../../screenshot-welcome.png)

连接 SQL 数据源后，用户可以用自然语言完成取数、SQL 分析、指标解释和 Vega-Lite
图表生成；复杂问题进入工作流路径，普通问题保留 ReAct 路径。

## 功能

- 支持 DeepSeek、OpenAI、Anthropic、Google、AWS Bedrock 和 OpenAI 兼容接口
- 支持 SQLite、DuckDB、MySQL、PostgreSQL、Hive、Snowflake、BigQuery 和自定义 MCP
- SSE 流式聊天、工具调用、多轮历史、SQL 结果和图表
- 中文界面，可在设置中管理系统提示词、模型、数据源和工具开关
- 支持真实库存与模拟库存规划场景；当前快照只有模拟库存

## 本地启动

环境要求：

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Node.js 20+
- pnpm

```bash
cp .env.example .env
cp config.yaml.example config.yaml
uv sync
cd frontend && pnpm install && pnpm build && cd ..
uv run analytics-agent bootstrap
uv run analytics-agent start
```

访问 <http://localhost:8100>，然后在“设置”中配置模型和数据源。

## 需求预测与库存优化

订单聚合后的压缩规划数据位于 `data-planning/`：

- 训练、验证和预测数据
- 库存快照（当前声明为模拟场景，不代表真实库存）
- 仓库容量语义和规划成本假设

用于补货算法验证的独立模拟库存位于 `data-planning-sim/`。模拟场景只替换期初
库存和容量，需求仍来自原订单数据。

生成数据：

```bash
python data-planning/build_planning_dataset.py
python data-planning-sim/build_simulation_scenario.py
```

聊天示例：

```text
预测服装在 Dallas 未来 4 周的需求
用模拟库存给服装 Dallas 生成未来 4 周补货计划
检查当前库存快照中哪些品类可能过剩
```

详见 [data-planning/README.md](../../../data-planning/README.md) 和
[data-planning-sim/README.md](../../../data-planning-sim/README.md)。

## 测试

```bash
uv run pytest tests/unit -q
cd frontend && pnpm build
```

## 数据与凭据

- `.env`、`config.yaml`、运行数据库、本地虚拟环境和前端依赖不会提交
- 原始 100 MB 示例 SQLite 数据库不会提交到 Git 仓库
- `data-planning/` 和 `data-planning-sim/` 中只包含可复现的小型 CSV 和生成脚本
- 不要把 API Key、OAuth 密钥或真实业务数据提交到仓库

## License

Apache-2.0。原始项目归属和许可信息见 [LICENSE](../../../LICENSE)。
