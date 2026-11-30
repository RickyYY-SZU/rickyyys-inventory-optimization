# Analytics Agent

一个基于 FastAPI、LangGraph、React 和 FastAPI 静态托管的自然语言数据分析智能体。

![Analytics Agent](docs/screenshot-welcome.png)

连接 SQL 数据源后，用户可以用自然语言完成取数、SQL 分析、指标解释和 Vega-Lite
图表生成。项目还内置了需求预测与库存优化的确定性工具链：

- Statsmodels ETS 周需求预测
- 自动验证集回测与模型选择
- 安全库存和预测区间
- Google OR-Tools CP-SAT 整数补货优化
- 真实库存健康诊断与模拟补货场景

## 功能

- 支持 DeepSeek、OpenAI、Anthropic、Google、AWS Bedrock 和 OpenAI 兼容接口
- 支持 SQLite、DuckDB、MySQL、PostgreSQL、Hive、Snowflake、BigQuery 和自定义 MCP
- SSE 流式聊天、工具调用、多轮历史、SQL 结果和图表
- 中文界面，可在设置中管理系统提示词、模型、数据源和工具开关
- 独立的真实库存与模拟库存规划场景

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

真实订单聚合后的压缩规划数据位于 `data-planning/`：

- 训练、验证和预测数据
- 真实库存健康场景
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
检查真实库存中哪些品类严重过剩
```

详见 [data-planning/README.md](data-planning/README.md) 和
[data-planning-sim/README.md](data-planning-sim/README.md)。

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

Apache-2.0。原始项目归属和许可信息见 [LICENSE](LICENSE)。
