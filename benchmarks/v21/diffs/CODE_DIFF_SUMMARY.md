# V2 → V2.1 代码差异摘要

- `01_cold_start_v2_to_v21.diff`：精确 `history_weeks == h` 掩码；as-of-origin 库存属性、价格与成本；两种冷启动隔离协议；真实 KNN、概率校准与泄漏回归。
- `02_global_planning_v2_to_v21.diff`：默认切换到 V2.1 版本化 artifact；响应加入模型版本、M5 时间范围、benchmark-only scope；保留 0.90/0.95 服务水平和无解诊断。
- `03_global_tests_v2_to_v21.diff`：新增版本/时间范围、0.90 服务水平、无解冲突核心、生产边界断言。
- `04_integration_doc_v2_to_v21.diff`：补充 V2.1 模型注册、版本保留、无解处理和历史 benchmark 边界。

原始 V2 脚本、指标和 7z 压缩包未覆盖；V2.1 冷启动实验在独立目录重建。

| 文件 | 新文件行数 | 新增 diff 行 |
| --- | ---: | ---: |
| `01_cold_start_v2_to_v21.diff` | 1290 | 1142 |
| `02_global_planning_v2_to_v21.diff` | 799 | 24 |
| `03_global_tests_v2_to_v21.diff` | 150 | 50 |
| `04_integration_doc_v2_to_v21.diff` | 167 | 16 |
