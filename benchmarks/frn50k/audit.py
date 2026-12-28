"""Audit FreshRetailNet-50K without modifying the raw files."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
TRAIN = (RAW / "train.parquet").as_posix()
EVAL = (RAW / "eval.parquet").as_posix()


def clean(value):
    if isinstance(value, float) and value != value:
        return None
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    return value


def rows(con, sql):
    cursor = con.execute(sql)
    names = [item[0] for item in cursor.description]
    return [clean(dict(zip(names, row, strict=True))) for row in cursor.fetchall()]


def one(con, sql):
    return rows(con, sql)[0]


def markdown_table(data):
    if not data:
        return ""
    headers = list(data[0])
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in data:
        lines.append("| " + " | ".join(str(row.get(key, "")) for key in headers) + " |")
    return "\n".join(lines)


def main() -> None:
    con = duckdb.connect()
    split_summary = {}
    missing = {}
    series_lengths = {}
    columns_by_split = {}

    for label, path in (("train", TRAIN), ("eval", EVAL)):
        columns_by_split[label] = [
            item[0]
            for item in con.execute(
                f"describe select * from read_parquet('{path}')"
            ).fetchall()
        ]
        split_summary[label] = one(
            con,
            f"""
            select
                count(*) as rows,
                count(distinct (city_id, store_id, product_id)) as series,
                count(distinct city_id) as cities,
                count(distinct store_id) as stores,
                count(distinct product_id) as products,
                count(distinct dt) as days,
                min(dt) as date_min,
                max(dt) as date_max,
                count(*) - count(distinct (city_id, store_id, product_id, dt))
                    as duplicate_key_rows,
                min(discount) as discount_min,
                max(discount) as discount_max,
                avg(discount) as discount_avg,
                count(*) filter (where discount = 0) as discount_zero_rows,
                count(*) filter (where discount > 1) as discount_gt_one_rows,
                avg(case when stock_hour6_22_cnt > 0 then 1.0 else 0.0 end)
                    as stockout_row_rate,
                avg(case when sale_amount = 0 then 1.0 else 0.0 end)
                    as zero_sale_rate,
                min(sale_amount) as sale_min,
                max(sale_amount) as sale_max,
                sum(sale_amount) as sale_total
            from read_parquet('{path}')
            """,
        )
        missing[label] = {}
        for column in columns_by_split[label]:
            missing[label][column] = con.execute(
                f'select count(*) - count("{column}") from read_parquet(\'{path}\')'
            ).fetchone()[0]
        series_lengths[label] = one(
            con,
            f"""
            with per_series as (
                select city_id, store_id, product_id, count(*) as n
                from read_parquet('{path}')
                group by city_id, store_id, product_id
            )
            select count(*) as series, min(n) as min_days, max(n) as max_days,
                   avg(n) as mean_days
            from per_series
            """,
        )

    overlap = one(
        con,
        f"""
        select count(*) as series_at_eval_start from (
            select city_id, store_id, product_id
            from read_parquet('{TRAIN}')
            group by city_id, store_id, product_id
            intersect
            select city_id, store_id, product_id
            from read_parquet('{EVAL}')
        )
        """,
    )

    hierarchy = one(
        con,
        f"""
        select
            count(distinct management_group_id) as management_groups,
            count(distinct first_category_id) as first_categories,
            count(distinct second_category_id) as second_categories,
            count(distinct third_category_id) as third_categories,
            count(distinct product_id) as products,
            (
                select count(*) from (
                    select product_id
                    from read_parquet('{TRAIN}')
                    group by product_id
                    having count(distinct concat_ws(
                        '|', management_group_id, first_category_id,
                        second_category_id, third_category_id
                    )) > 1
                )
            ) as conflicting_product_hierarchies,
            (
                select count(*) from (
                    select store_id
                    from read_parquet('{TRAIN}')
                    group by store_id
                    having count(distinct city_id) > 1
                )
            ) as conflicting_store_cities
        from read_parquet('{TRAIN}')
        """,
    )

    hourly = one(
        con,
        f"""
        select
            min(list_count(hours_sale)) as hours_sale_len_min,
            max(list_count(hours_sale)) as hours_sale_len_max,
            min(list_count(hours_stock_status)) as stock_status_len_min,
            max(list_count(hours_stock_status)) as stock_status_len_max,
            max(abs(sale_amount - list_sum(hours_sale))) as sale_hour_sum_max_diff,
            count(*) filter (
                where abs(sale_amount - list_sum(hours_sale)) > 1e-6
            ) as sale_hour_sum_mismatch_rows,
            min(stock_hour6_22_cnt) as stock_hours_min,
            max(stock_hour6_22_cnt) as stock_hours_max,
            avg(stock_hour6_22_cnt) as stock_hours_avg,
            max(abs(
                stock_hour6_22_cnt
                - list_sum(list_slice(hours_stock_status, 7, 22))
            ))
                as stock_count_sum_max_diff,
            min(holiday_flag) as holiday_min,
            max(holiday_flag) as holiday_max,
            min(activity_flag) as activity_min,
            max(activity_flag) as activity_max
        from read_parquet('{TRAIN}')
        """,
    )

    censoring = one(
        con,
        f"""
        select
            avg(case when stock_hour6_22_cnt > 0 and sale_amount = 0
                then 1.0 else 0.0 end) as stockout_zero_sale_rate,
            avg(case when stock_hour6_22_cnt = 0 and sale_amount = 0
                then 1.0 else 0.0 end) as available_zero_sale_rate,
            count(*) filter (
                where stock_hour6_22_cnt > 0 and sale_amount > 0
            ) as stockout_but_positive_sales_rows,
            count(*) filter (where stock_hour6_22_cnt > 0) as stockout_rows,
            avg(case when stock_hour6_22_cnt > 0 and sale_amount = 0
                then 1.0 else 0.0 end)
                / nullif(avg(case when stock_hour6_22_cnt > 0
                    then 1.0 else 0.0 end), 0)
                as zero_sale_rate_given_stockout
        from read_parquet('{TRAIN}')
        """,
    )

    normalization = one(
        con,
        f"""
        select
            min(case when sale_amount > 0 then sale_amount end) as min_positive_sale,
            count(distinct sale_amount) as distinct_sale_values,
            count(*) filter (
                where abs(sale_amount * 10 - round(sale_amount * 10)) > 1e-6
            ) as rows_not_on_tenth_grid
        from read_parquet('{TRAIN}')
        """,
    )

    per_product = one(
        con,
        f"""
        with counts as (
            select product_id, count(distinct (city_id, store_id)) as n
            from read_parquet('{TRAIN}')
            group by product_id
        )
        select min(n) as min_stores_per_product,
               max(n) as max_stores_per_product,
               avg(n) as avg_stores_per_product
        from counts
        """,
    )

    weather = one(
        con,
        f"""
        select
            min(precpt) as precipitation_min,
            max(precpt) as precipitation_max,
            min(avg_temperature) as temperature_min,
            max(avg_temperature) as temperature_max,
            min(avg_humidity) as humidity_min,
            max(avg_humidity) as humidity_max,
            min(avg_wind_level) as wind_min,
            max(avg_wind_level) as wind_max
        from read_parquet('{TRAIN}')
        """,
    )

    result = {
        "dataset": "FreshRetailNet-50K",
        "columns": columns_by_split,
        "split_summary": split_summary,
        "series_lengths": series_lengths,
        "series_overlap_at_eval_start": overlap["series_at_eval_start"],
        "missing_counts": missing,
        "hierarchy": hierarchy,
        "series_frequency_per_product": per_product,
        "hourly_consistency": hourly,
        "sales_censoring": censoring,
        "sales_normalization_checks": normalization,
        "weather_ranges": weather,
    }
    (ROOT / "AUDIT.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = f"""# FreshRetailNet-50K 数据审计

## 来源与许可

- 官方地址：https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
- 版本：1.0（2025-05-08 发布；数据文件提交 `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`）
- 许可：CC BY 4.0
- 原始文件：`data/train.parquet`、`data/eval.parquet`
- 物理销售单位：数据集只公开全局归一化销量，未在卡片中给出可直接还原真实件数的系数。

## 划分与规模

{markdown_table([
    {"划分": name, **summary}
    for name, summary in split_summary.items()
])}

- train 为每序列完整 90 天：{series_lengths["train"]}
- eval 为紧随其后的 7 天：{series_lengths["eval"]}
- eval 开始时与 train 重合的门店-商品序列：{overlap["series_at_eval_start"]}
- 主键 `(city_id, store_id, product_id, dt)` 在 train/eval 的重复行分别为
  {split_summary["train"]["duplicate_key_rows"]} /
  {split_summary["eval"]["duplicate_key_rows"]}。

## 字段和含义

- `sale_amount`：日销量，官方定义为全局归一化值，不是原始物理件数。
- `hours_sale`：24 个小时桶的归一化销量。
- `stock_hour6_22_cnt`：缺货小时计数，不是库存数量。
- `hours_stock_status`：小时级缺货状态，不是库存余额。
- `discount`：折扣率，1.0 表示无折扣。
- train 中存在 `discount=0` 的 {split_summary["train"]["discount_zero_rows"]} 行和
  `discount>1` 的 {split_summary["train"]["discount_gt_one_rows"]} 行；建模前需单独审查。
- 价格未直接提供；商品价格不可从该数据集恢复。
- 天气、假日、活动、城市、门店与四级商品分类为可用上下文特征。

## 一致性与缺失

- 所有字段空值计数详见 `AUDIT.json` 的 `missing_counts`。
- 24 个销量小时桶长度：
  {hourly["hours_sale_len_min"]}–{hourly["hours_sale_len_max"]}；
  24 个缺货状态桶长度：
  {hourly["stock_status_len_min"]}–{hourly["stock_status_len_max"]}。
- `sale_amount` 与 `sum(hours_sale)` 最大绝对差：
  {hourly["sale_hour_sum_max_diff"]}；不一致行数：
  {hourly["sale_hour_sum_mismatch_rows"]}。
- `stock_hour6_22_cnt` 与 06:00–21:59 对应状态桶之和的最大绝对差：
  {hourly["stock_count_sum_max_diff"]}。
- 商品层级冲突数：{hierarchy["conflicting_product_hierarchies"]}；
  门店城市冲突数：{hierarchy["conflicting_store_cities"]}。
- 训练集中正销量最小值 {normalization["min_positive_sale"]}，
  不同销量取值数 {normalization["distinct_sale_values"]}，
  未落在 0.1 网格上的行数 {normalization["rows_not_on_tenth_grid"]}。

## 缺货与截断销量

- train 中缺货行比例：{split_summary["train"]["stockout_row_rate"]:.4%}
- 缺货且销量为 0 的行比例：{censoring["stockout_zero_sale_rate"]:.4%}
- 未缺货但销量为 0 的行比例：{censoring["available_zero_sale_rate"]:.4%}
- 缺货记录中仍有正销量的行：{censoring["stockout_but_positive_sales_rows"]}
  / {censoring["stockout_rows"]}

因此，`sale_amount=0` 且发生缺货的记录只能视为被截断的观测销量，
不能直接当作真实零需求。未缺货的零销量才更接近有效范围真实零需求。
当前数据没有独立库存余额字段，也没有真实新品上市日期；可开展：

- 普通已有历史需求预测；
- 基于未见商品/截断历史的模拟冷启动；
- 缺货感知或截断需求建模。

不能将此数据直接称为“真实新品上市前冷启动”或“真实库存数量”。
"""
    (ROOT / "AUDIT.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
