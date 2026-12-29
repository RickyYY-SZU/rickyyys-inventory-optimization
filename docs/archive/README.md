# 预测模块历史报告归档

本目录保存 V1、V2、V2.1、V2.1.1 与 V2.1.2 的历史报告和重复派生图表。
归档只调整文档与图表位置，不修改历史实验指标、失败记录、源码或配置。

正式入口为 [`../FORECASTING_FINAL_REPORT.md`](../FORECASTING_FINAL_REPORT.md)
和 [`../FORECASTING_FINAL_REPORT.pdf`](../FORECASTING_FINAL_REPORT.pdf)。

| 版本 | 归档内容 |
|---|---|
| V1 | `v1/`：初始升级说明、V1 README、测试结果与 benchmark 记录 |
| V2 | `v2/`：V2 报告、M5 原始对照报告、benchmark review 副本、7 组 PNG/PDF 图表 |
| V2.1 | `v2.1/`：泄漏修复版报告、review 副本、Release 说明、测试记录、6 组图表 |
| V2.1.1 | `v2.1.1/`：16 图跨版本综合报告及其派生图表；库存模块必要报告保留在 `benchmarks/inventory_scenarios/` |
| V2.1.2 | `v2.1.2/`：精简路线冻结时的综合总览报告 |

## 路径说明

历史文件中的 `benchmarks/REVIEW_MANIFEST.json` 与
`benchmarks/v21/REVIEW_MANIFEST.json` 保留了原始打包路径快照，用于审计当时
review package 的组成，不随文档移动而改写。需要访问当前归档文件时，以本
目录的结构为准。

库存优化原始指标、源码和必要报告、Agent 集成说明以及数据集审计记录均保留
在原位置。V2 冷启动中受泄漏影响的指标仍明确标为失效，仅作为修复审计记录。
