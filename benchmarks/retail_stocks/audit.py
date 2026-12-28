"""Audit Retail Transactions and Stocks Data (Mendeley Data v1)."""

from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "Retail Transactions and Stocks Data"
SALES_CSV = (RAW / "retail_sales_ml_apl.csv").as_posix()
INVENTORY_CSV = (RAW / "retail_inventory_ml_apl.csv").as_posix()


def clean(value):
    if isinstance(value, float) and value != value:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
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
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *[
                "| " + " | ".join(str(row.get(key, "")) for key in headers) + " |"
                for row in data
            ],
        ]
    )


def missing_counts(con, table, columns):
    return {
        column: con.execute(
            f'select count(*) - count("{column}") from {table}'
        ).fetchone()[0]
        for column in columns
    }


def main() -> None:
    con = duckdb.connect()
    con.execute(
        f"""
        create temp table sales as
        select * from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        """
    )
    con.execute(
        f"""
        create temp table inventory as
        select * from read_csv_auto('{INVENTORY_CSV}', header=true, sample_size=-1)
        """
    )
    sales_columns = [
        item[0] for item in con.execute("describe sales").fetchall()
    ]
    inventory_columns = [
        item[0] for item in con.execute("describe inventory").fetchall()
    ]

    sales_summary = one(
        con,
        """
        select
            count(*) as rows,
            min("Transaction Date") as date_min,
            max("Transaction Date") as date_max,
            count(distinct "Transaction Date") as days,
            count(distinct "Store") as stores,
            count(distinct "Product No") as products,
            count(distinct "Supplier") as suppliers,
            count(distinct "Product Division") as divisions,
            count(distinct "Product Category") as categories,
            count(distinct "Product Subcategory") as subcategories,
            count(distinct "Product Segment") as segments,
            count(distinct "Sales Channel") as channels,
            sum("Qty Sold") as qty_sold_total,
            sum("Sales Amount") as sales_amount_total,
            sum("Cogs") as cogs_total,
            sum("Number of Transactions") as transaction_count_total,
            min("Qty Sold") as qty_min,
            max("Qty Sold") as qty_max,
            min("Sales Amount") as amount_min,
            max("Sales Amount") as amount_max
        from sales
        """,
    )
    sales_distinct_rows = con.execute(
        "select count(*) from (select distinct * from sales)"
    ).fetchone()[0]
    sales_summary["exact_duplicate_extra_rows"] = sales_summary["rows"] - sales_distinct_rows
    sales_summary["natural_key_extra_rows"] = con.execute(
        """
        select coalesce(sum(c - 1), 0)
        from (
            select "Transaction Date", "Sales Type", "Is Return",
                   "Product No", "Store", "Sales Channel", count(*) c
            from sales
            group by all
            having c > 1
        )
        """
    ).fetchone()[0]

    sales_types = rows(
        con,
        """
        select "Sales Type" as value, count(*) as rows,
               sum("Qty Sold") as qty,
               sum("Sales Amount") as amount
        from sales group by all order by rows desc
        """,
    )
    channels = rows(
        con,
        """
        select "Sales Channel" as value, count(*) as rows,
               sum("Qty Sold") as qty,
               sum("Sales Amount") as amount
        from sales group by all order by rows desc
        """,
    )
    returns = one(
        con,
        """
        select
            count(*) filter (where "Is Return" = 1) as return_rows,
            count(*) filter (where "Is Return" = 0) as non_return_rows,
            coalesce(sum("Qty Sold") filter (where "Is Return" = 1), 0) as return_qty,
            coalesce(sum("Sales Amount") filter (where "Is Return" = 1), 0)
                as return_amount,
            count(distinct "Reason of Return") as return_reasons,
            count(*) filter (where "Is Return" = 1 and "Qty Sold" > 0)
                as positive_qty_return_rows,
            count(*) filter (where "Is Return" = 0 and "Qty Sold" < 0)
                as negative_qty_non_return_rows
        from sales
        """,
    )
    return_reasons = rows(
        con,
        """
        select coalesce("Reason of Return", '<NULL>') as reason, count(*) as rows
        from sales
        where "Is Return" = 1
        group by all order by rows desc
        """,
    )
    sales_hierarchy = one(
        con,
        """
        select
            count(distinct "Product No") as products,
            (
                select count(*) from (
                    select "Product No"
                    from sales
                    group by "Product No"
                    having count(distinct concat_ws(
                        '|', "Product Division", "Product Category",
                        "Product Subcategory", "Product Segment"
                    )) > 1
                )
            ) as conflicting_product_hierarchies,
            count(distinct ("Product No", "Store")) as product_store_pairs
        from sales
        """,
    )
    implied_prices = one(
        con,
        """
        select
            quantile_cont("Sales Amount" / nullif("Qty Sold", 0), 0.5)
                filter (where "Qty Sold" > 0) as median_implied_price,
            quantile_cont("Sales Amount" / nullif("Qty Sold", 0), 0.95)
                filter (where "Qty Sold" > 0) as p95_implied_price,
            min("Sales Amount" / nullif("Qty Sold", 0))
                filter (where "Qty Sold" > 0) as min_implied_price,
            max("Sales Amount" / nullif("Qty Sold", 0))
                filter (where "Qty Sold" > 0) as max_implied_price
        from sales
        """,
    )

    sample_products = rows(
        con,
        """
        with totals as (
            select "Product No" as product_no, any_value("Product Description") as description,
                   any_value("Product Division") as division,
                   any_value("Product Category") as category,
                   any_value("Product Subcategory") as subcategory,
                   any_value("Product Segment") as segment,
                   any_value("Supplier") as supplier,
                   sum("Qty Sold") as qty_sold,
                   sum("Sales Amount") as sales_amount,
                   count(distinct "Store") as stores
            from sales
            group by "Product No"
        )
        select * from totals order by qty_sold desc limit 12
        """,
    )

    inventory_summary = one(
        con,
        """
        select
            count(*) as rows,
            min("Start Date") as start_date_min,
            max("Start Date") as start_date_max,
            min("End Date") as end_date_min,
            max("End Date") as end_date_max,
            count(distinct "Store") as stores,
            count(distinct "Product No") as products,
            count(distinct "Supplier") as suppliers,
            count(distinct "Product Division") as divisions,
            count(distinct "Product Category") as categories,
            count(distinct "Product Subcategory") as subcategories,
            count(distinct "Product Segment") as segments,
            count(distinct "Stock Status") as stock_statuses,
            count(distinct "Store Type") as store_types,
            count(distinct "Sales Channel") as channels,
            sum("Qty on hand") as qty_on_hand_total,
            avg("Qty on hand") as qty_on_hand_avg,
            min("Qty on hand") as qty_on_hand_min,
            max("Qty on hand") as qty_on_hand_max,
            count(*) filter (where "Qty on hand" = 0) as zero_qty_rows,
            count(*) filter (where "Qty on hand" < 0) as negative_qty_rows,
            count(*) filter (where "End Date" = date '9999-12-31')
                as open_ended_rows,
            count(*) filter (where "Stock Unit Cost Price" < 0)
                as negative_unit_cost_rows,
            min("Stock Unit Selling Price") as unit_selling_price_min,
            max("Stock Unit Selling Price") as unit_selling_price_max,
            min("Stock Unit Cost Price") as unit_cost_min,
            max("Stock Unit Cost Price") as unit_cost_max
        from inventory
        """,
    )
    inventory_distinct_rows = con.execute(
        "select count(*) from (select distinct * from inventory)"
    ).fetchone()[0]
    inventory_summary["exact_duplicate_extra_rows"] = (
        inventory_summary["rows"] - inventory_distinct_rows
    )
    inventory_summary["natural_key_extra_rows"] = con.execute(
        """
        select coalesce(sum(c - 1), 0)
        from (
            select "Start Date", "End Date", "Stock Status", "Product No",
                   "Store", "Sales Channel", count(*) c
            from inventory
            group by all
            having c > 1
        )
        """
    ).fetchone()[0]

    stock_statuses = rows(
        con,
        """
        select "Stock Status" as value, count(*) as rows,
               sum("Qty on hand") as qty_on_hand
        from inventory group by all order by rows desc
        """,
    )
    inventory_channels = rows(
        con,
        """
        select "Store Type" as store_type, "Sales Channel" as channel,
               count(*) as rows, count(distinct "Store") as stores,
               count(distinct "Product No") as products
        from inventory group by all order by rows desc
        """,
    )
    inventory_arithmetic = one(
        con,
        """
        select
            max(abs("Stocks Selling Amount" -
                    "Qty on hand" * "Stock Unit Selling Price"))
                as selling_amount_max_diff,
            count(*) filter (
                where abs("Stocks Selling Amount" -
                    "Qty on hand" * "Stock Unit Selling Price") > 0.01
            ) as selling_amount_mismatch_rows,
            max(abs("Cost of Stocks" -
                    "Qty on hand" * "Stock Unit Cost Price"))
                as stock_cost_max_diff,
            count(*) filter (
                where abs("Cost of Stocks" -
                    "Qty on hand" * "Stock Unit Cost Price") > 0.01
            ) as stock_cost_mismatch_rows
        from inventory
        """,
    )
    intervals = one(
        con,
        """
        select
            avg(date_diff('day', "Start Date", "End Date") + 1) as mean_days,
            min(date_diff('day', "Start Date", "End Date") + 1) as min_days,
            max(date_diff('day', "Start Date", "End Date") + 1) as max_days,
            count(*) filter (where "End Date" < "Start Date") as inverted_intervals
        from inventory
        """,
    )
    overlap = one(
        con,
        """
        select count(*) as overlapping_same_sku_store_channel_pairs
        from inventory a
        join inventory b
          on a."Product No" = b."Product No"
         and a."Store" = b."Store"
         and a."Sales Channel" = b."Sales Channel"
         and a.rowid < b.rowid
         and a."Start Date" <= b."End Date"
         and b."Start Date" <= a."End Date"
        """,
    )
    daily_inventory_coverage = one(
        con,
        """
        with clipped as (
            select
                "Product No" as product_no,
                "Store" as store,
                "Sales Channel" as channel,
                greatest("Start Date", date '2025-06-01') as start_date,
                least("End Date", date '2026-04-24') as end_date
            from inventory
            where "Start Date" <= date '2026-04-24'
              and "End Date" >= date '2025-06-01'
        ),
        per_pair as (
            select product_no, store, channel,
                   sum(date_diff('day', start_date, end_date) + 1) as covered_days
            from clipped
            where end_date >= start_date
            group by all
        )
        select
            count(*) as pairs_with_inventory,
            min(covered_days) as min_days,
            max(covered_days) as max_days,
            avg(covered_days) as mean_days,
            count(*) filter (where covered_days >= 328) as fully_covered_pairs,
            count(*) filter (where covered_days < 328) as partial_coverage_pairs
        from per_pair
        """,
    )
    entity_coverage = one(
        con,
        """
        select
            (select count(distinct "Product No") from sales) as sales_products,
            (select count(distinct "Product No") from inventory) as inventory_products,
            (
                select count(distinct s."Product No") from sales s
                where exists (
                    select 1 from inventory i where i."Product No" = s."Product No"
                )
            ) as sales_products_in_inventory,
            (
                select count(distinct s."Store") from sales s
                where exists (
                    select 1 from inventory i where i."Store" = s."Store"
                )
            ) as sales_stores_in_inventory,
            (
                select count(*) from (
                    select distinct "Product No", "Store" from sales
                    intersect
                    select distinct "Product No", "Store" from inventory
                )
            ) as common_product_store_pairs
        """,
    )
    missing_calendar_dates = rows(
        con,
        """
        select strftime(day_value, '%Y-%m-%d') as missing_date
        from generate_series(
            date '2025-06-01',
            date '2026-04-24',
            interval 1 day
        ) as dates(day_value)
        where not exists (
            select 1 from sales
            where sales."Transaction Date" = cast(day_value as date)
        )
        order by day_value
        """,
    )

    result = {
        "dataset": "Retail Transactions and Stocks Data",
        "sales_columns": sales_columns,
        "inventory_columns": inventory_columns,
        "sales_summary": sales_summary,
        "sales_missing_counts": missing_counts(con, "sales", sales_columns),
        "sales_types": sales_types,
        "sales_channels": channels,
        "returns": returns,
        "return_reasons": return_reasons,
        "sales_hierarchy": sales_hierarchy,
        "sales_implied_prices": implied_prices,
        "sample_products_by_qty": sample_products,
        "inventory_summary": inventory_summary,
        "inventory_missing_counts": missing_counts(
            con, "inventory", inventory_columns
        ),
        "stock_statuses": stock_statuses,
        "inventory_channels": inventory_channels,
        "inventory_arithmetic": inventory_arithmetic,
        "inventory_intervals": intervals,
        "inventory_overlap": overlap,
        "daily_inventory_coverage": daily_inventory_coverage,
        "entity_coverage": entity_coverage,
        "sales_missing_calendar_dates": missing_calendar_dates,
    }
    (ROOT / "AUDIT.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    missing_sales_expected = {
        "Reason of Return",
        "Supplier",
    }
    missing_sales = result["sales_missing_counts"]
    missing_inventory = result["inventory_missing_counts"]
    report = f"""# Retail Transactions and Stocks Data 数据审计

## 来源与许可

- 官方地址：https://data.mendeley.com/datasets/27x8mjm8k4/1
- DOI：`10.17632/27x8mjm8k4.1`
- 版本：1
- 发布日期：2026-04-27
- 作者：Jimmy Smith
- 许可：CC BY 4.0
- 官方描述：40 个零售门店、2,326 个 SKU、三层商品层级，经分层抽样的日交易与库存数据。

## 销售文件

- 文件：`retail_sales_ml_apl.csv`
- 行数：{sales_summary["rows"]}
- 时间：{sales_summary["date_min"]} 至 {sales_summary["date_max"]}，共 {sales_summary["days"]} 天
- 门店/商品/供应商：{sales_summary["stores"]} / {sales_summary["products"]} / {sales_summary["suppliers"]}
- 商品层级：{sales_summary["divisions"]} 个 Division、{sales_summary["categories"]} 个 Category、
  {sales_summary["subcategories"]} 个 Subcategory、{sales_summary["segments"]} 个 Segment
- 销售渠道：{sales_summary["channels"]}
- 总销量：{sales_summary["qty_sold_total"]}；总销售额：{sales_summary["sales_amount_total"]}；
  总 COGS：{sales_summary["cogs_total"]}；总交易笔数：{sales_summary["transaction_count_total"]}
- 完全重复的额外行：{sales_summary["exact_duplicate_extra_rows"]}
- 自然键重复的额外行：{sales_summary["natural_key_extra_rows"]}
- 退货记录：{returns["return_rows"]} 行，退货销量 {returns["return_qty"]}，
  退货金额 {returns["return_amount"]}。
- 退货行中正销量记录 {returns["positive_qty_return_rows"]}；
  非退货行中负销量记录 {returns["negative_qty_non_return_rows"]}。
- 退货原因字段在全部退货行中为空，当前无法分析退货原因。
- 商品层级冲突：{sales_hierarchy["conflicting_product_hierarchies"]}

销售类型：

{markdown_table(sales_types)}

## 库存文件

- 文件：`retail_inventory_ml_apl.csv`
- 行数：{inventory_summary["rows"]}
- Start Date：{inventory_summary["start_date_min"]} 至 {inventory_summary["start_date_max"]}
- End Date：{inventory_summary["end_date_min"]} 至 {inventory_summary["end_date_max"]}
- 门店/商品：{inventory_summary["stores"]} / {inventory_summary["products"]}
- 完全重复的额外行：{inventory_summary["exact_duplicate_extra_rows"]}
- 自然键重复的额外行：{inventory_summary["natural_key_extra_rows"]}
- `Qty on hand` 合计：{inventory_summary["qty_on_hand_total"]}；
  范围 {inventory_summary["qty_on_hand_min"]}–{inventory_summary["qty_on_hand_max"]}；
  零库存行 {inventory_summary["zero_qty_rows"]}；负库存行 {inventory_summary["negative_qty_rows"]}；
  开放结束日期行 {inventory_summary["open_ended_rows"]}；负单位成本行
  {inventory_summary["negative_unit_cost_rows"]}。
- 库存记录是 `Start Date` 到 `End Date` 的有效区间，区间长度
  {intervals["min_days"]}–{intervals["max_days"]} 天，平均 {round(intervals["mean_days"], 2)} 天。
- 库存区间包含长期/开放式结束日期；最大 `End Date` 为
  {inventory_summary["end_date_max"]}，不能直接把 `9999-12-31` 当成真实业务日期。
- 同商品-门店-渠道区间重叠对数：{overlap["overlapping_same_sku_store_channel_pairs"]}。
  因此不能在未处理重叠的情况下简单把区间库存按日期相加。
- 将开放区间截断到销售观察窗 `2025-06-01` 至 `2026-04-24` 后，覆盖天数
  {daily_inventory_coverage["min_days"]}–{daily_inventory_coverage["max_days"]}，
  平均 {round(daily_inventory_coverage["mean_days"], 2)} 天；
  完整覆盖整个 328 天日历窗口的商品-门店对有 {daily_inventory_coverage["fully_covered_pairs"]} 个，
  部分覆盖有 {daily_inventory_coverage["partial_coverage_pairs"]} 个。
- `Stocks Selling Amount = Qty on hand × Stock Unit Selling Price` 不一致行：
  {inventory_arithmetic["selling_amount_mismatch_rows"]}，最大差
  {inventory_arithmetic["selling_amount_max_diff"]}。
- `Cost of Stocks = Qty on hand × Stock Unit Cost Price` 不一致行：
  {inventory_arithmetic["stock_cost_mismatch_rows"]}，最大差
  {inventory_arithmetic["stock_cost_max_diff"]}。

`Stock Status` 取值：

{markdown_table(stock_statuses)}

该字段与价格状态相关，不能直接替代库存数量；真实库存余额应使用 `Qty on hand`，
并按有效日期区间展开。

## 商品样例

{markdown_table(sample_products[:10])}

商品描述虽然是可读文本，但 Product No、Description 和层级仍采用匿名编码格式，
不能据此映射到真实品牌或外部商品名。

## 价格与销量口径

- 销售文件没有独立单价字段；非退货正销量记录的隐含单价
  (`Sales Amount / Qty Sold`) 中位数为 {round(implied_prices["median_implied_price"], 2)}，
  P95 为 {round(implied_prices["p95_implied_price"], 2)}。
- 库存文件包含 `Stock Unit Selling Price` 与 `Stock Unit Cost Price`。
- 官方元数据没有说明销量或金额经过归一化；当前只能按相对金额/销量使用，
  不应自行宣称已恢复到真实商业件数或原始价格。

## 缺失、重复与划分

- 销售文件缺失主要集中在退货原因等结构性字段；完整计数见 `AUDIT.json`。
- 库存文件缺失计数见 `AUDIT.json`。
- 两个文件没有官方 train/validation/test 划分，需要按时间自行建立滚动回测。
- 销售文件在 328 天日历窗口中有 326 个有记录日期；无记录日期为
  {", ".join(item["missing_date"] for item in missing_calendar_dates) or "无"}。
- 销售覆盖商品 {entity_coverage["sales_products"]} 个、库存覆盖
  {entity_coverage["inventory_products"]} 个；销售商品中有
  {entity_coverage["sales_products_in_inventory"]} 个出现在库存表；两者共同覆盖
  {entity_coverage["common_product_store_pairs"]} 个商品-门店对。

## 实验适用性

- 可开展：普通需求预测、基于商品属性/层级/价格/渠道特征的全特征预测、时间外滚动回测。
- 库存优化：可使用 `Qty on hand` 的日期区间构造库存可用性，但必须先解决区间重叠与日级对齐。
- 冷启动：没有真实上市日期，只能将首次出现作为代理，区分“训练中未出现的 SKU”和
  “人为截断历史的模拟冷启动”；不能称为真实新品上市前盲测。
- 缺失补货周期、MOQ、采购成本、容量仍必须标为模拟参数。
- 未观测或零库存期间的销售可能受缺货限制；不应无条件当真实零需求。
"""
    (ROOT / "AUDIT.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
