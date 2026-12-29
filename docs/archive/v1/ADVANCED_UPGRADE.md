# Risk-aware Analytics Agent — 高级升级交付说明

原始快照：`6df7bdefd05fc3db3339a4dfebbeb3157b9770c3`。本升级保留原前端、连接器、数据库迁移、部署文件、原始预测/确定性库存算法和 Apache-2.0 LICENSE。本包是**已实现主要升级、待完整环境联调的源码版**，不是已经生产验收的版本。

## 四项技术实现

| 技术亮点 | 新增／修改 | 实现与边界 |
|---|---|---|
| Plan-and-Execute + 动态 DAG | `agent/dag_runtime.py`, `agent/advanced_graph.py`, `agent/graph.py`, `agent/state.py`, `api/chat.py` | 关键词复杂度路由；Pydantic 计划、任务依赖、并行、超时、失败传播、一次局部重规划、原子 JSON checkpoint、显式相同任务恢复。普通任务保留原 ReAct。不是 LangGraph 原生持久化 checkpointer；不承诺进程崩溃前后的外部工具恰好一次语义。 |
| Planner–Executor–Verifier + Evidence | `agent/dag_runtime.py`, `agent/advanced_graph.py`, `agent/streaming.py`, `engines/sqlalchemy/sql_guard.py`, `planning/lineage.py` | LLM Planner 和独立 Critic 调用、确定性工具执行器、哈希证据、结果直接渲染、基于证据的简单图表、SQLGlot AST 门禁。Executor 是确定性组件，不是独立 LLM Agent。未完整实现 SQL 用户意图的形式化语义验证；SQL 快照与 CSV 不能自动认作同源。SQL 门禁需结合数据库只读账号及访问控制。 |
| Adaptive Forecast + Conformal | `planning/probabilistic.py`, `planning/forecast.py`, `planning/tools.py` | 训练集多季节滚动模型选择（3 个非季节 ETS、52 周加性/乘性 Holt-Winters、Naive、Mean4、Seasonal Naive），按验证集滚动残差校准并绑定预测步长，支持风险路由。旧 ETS 接口作为基线保留。校准非独立同分布，不能承诺精确 95% 理论覆盖。 |
| Stochastic CP-SAT + CVaR + Diagnosis | `planning/stochastic.py`, `planning/tools.py` | 共享非预知订货决策、多需求场景、成本与 CVaR、MOQ、提前期、分序列服务水平、期末容量（包括预留与非选品库存）、assumption 冲突诊断、独立仿真、换种子重采样压力测试。不可行时不自行放宽约束。滚动时域在线再优化、多阶段场景树、真正独立未来场景测试尚未实现；当前为开放环联合优化。 |

## 运行步骤

使用原仓库的 Python 3.11/3.12、Node.js 20+、pnpm、uv 环境。不要将 API Key 提交到 Git。

```bash
cp .env.example .env
cp config.yaml.example config.yaml
uv lock                     # 本版新增 sqlglot，必须联网重新生成锁文件
uv sync --extra dev
cd frontend && pnpm install && pnpm build && cd ..
uv run analytics-agent bootstrap
uv run analytics-agent start
```

打开 `http://localhost:8100`，在设置中配置模型与数据源。模型需要支持 `with_structured_output`；若复杂路径的结构化计划失败，系统返回明确错误而不是自动执行未经验证的计划。

建议试用：

- `预测服装在 Dallas 未来 4 周的需求`（预测工具已升级）
- `联合预测服装在 Dallas 未来4周需求并进行风险感知补货优化`（高级路径）
- `多场景优化服装 Dallas，服务水平0.8`（严格约束可能不可行，需读取诊断）
- `分析真实库存是否过剩`（原 ZIP 两份数据均声明为模拟，应返回真实库存无法验证）

API 工具 `optimize_inventory` 的 `mode` 支持 `auto`、`deterministic`、`stochastic`。`auto` 根据预测相对区间宽度选择。高级求解结果为 `orders`、`scenario_metrics`、`resampled_scenario_metrics`，不同于旧版 `plan` 字段。旧版 `planning.optimization.optimize_inventory` 保留供基线对照。`target_weeks_of_supply` 在新版求解器只是说明性参数，不是约束。

## Checkpoint 与恢复

高级路径在 `ANALYTICS_AGENT_CONFIG_DIR/dag-runs`（默认 `~/.analytics-agent/dag-runs`）保存原子 JSON 文件。每个任务的成功结果、父证据哈希、输入与计划均保存，恢复时按同一个 execution ID 和 context fingerprint 验证；相同计划可跳过已完成任务。API `POST /api/conversations/{conversation_id}/messages` 可附带 `resume_execution_id`（该会话之前相同文本的用户消息 ID）。普通前端仍使用原聊天交互，未增加专门恢复按钮。不要把 checkpoint 目录提交 Git，它包含查询结果。外部 SQL 可能变化，恢复的语义是继续旧任务的已保存产物，不是重新读取最新数据库。

高级路径默认只允许原生查询/规划工具；对于 MCP，部署管理员可在确认工具无副作用后通过环境变量 `ANALYTICS_READONLY_MCP_TOOLS=tool_a,tool_b` 显式允许。原 ReAct 路径沿用原仓库 MCP 行为。请使用最小权限连接账户。SQL AST 拦截覆盖 SQLAlchemy 引擎，不宣称能约束独立第三方 MCP 服务、外部连接器中的副作用。

## 数据限制

收到的 `data-planning` 和 `data-planning-sim` 均为模拟库存。保留原 CSV，不伪造真实库存。若有原始 SQLite 数据库，请先确认来源，再运行 `uv run python data-planning/build_planning_dataset.py` 生成真实快照，随后按需运行模拟场景脚本；新真实数据生成器会明确标记 `actual_inventory`。原始 100MB SQLite 不在用户 ZIP 中。场景标记是来源声明，并非独立审计认证。

## 测试与实验

实际执行：

```bash
PYTHONPATH=backend/src python -m compileall -q backend/src scripts
PYTHONPATH=backend/src pytest -q tests/unit/test_advanced_upgrade.py
PYTHONPATH=backend/src python scripts/benchmark_upgrade.py
```

8 passed / 2 skipped（SQLGlot 和 OR-Tools 不可用）；详见 `upgrade-test-results.txt`。完整依赖无法联网安装，未运行原 293 项测试、LLM LangGraph 端到端、Docker、前端生产构建、Ruff/Mypy 或真实 CP-SAT 求解。`uv.lock` 原样保留，`uv lock --offline` 因缓存缺少依赖而失败；不要使用旧锁执行 `--frozen`。在联网环境执行上述 `uv lock` 后再运行：

```bash
uv run pytest tests/unit/test_advanced_upgrade.py -q
uv run pytest tests/unit -q
uv run ruff check backend/src tests/unit/test_advanced_upgrade.py scripts
uv run mypy backend/src
uv run python scripts/benchmark_upgrade.py
```

预测实验使用原 120 个测试点，详见 `upgrade-benchmark.json`。测试集在此前已查看，不算全新盲测。

| 指标 | 原 ETS | 升级模型 |
|---|---:|---:|
| WAPE | 17.8948% | 18.5688% |
| 区间覆盖率 | 64.1667% | 93.3333% |
| 平均区间宽度 | 38.3333 | 80.2917 |
| 预测总量 | 9,977 | 9,929 |

点预测误差略升、区间覆盖提升且宽度增加。不能声称整体预测准确率提高。当前区间升级指标可以作为实验性结果，不能把未执行的 CP-SAT 或在线 Agent 实验写成已验证成果。

## 后续验收清单

- 真实模型 structured output、图状态/流式事件、模型与工具开关、全链路恢复、SQLGlot 方言和只读账号实际测试。
- 多场景模型与旧确定性基线对比、可行/不可行/超时/冲突诊断、按场景逐序列复核、求解耗时、库存决策成本与服务水平的真实数据回测。
- 加入独立样本外时间窗口、按风险成本校准路由阈值；实现滚动时域状态更新及前端恢复操作后再宣称完整生产级能力。
