"""Clean Retail Stocks data, expand inventory intervals, and build a weekly panel."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "Retail Transactions and Stocks Data"
OUT = ROOT / "prepared"
SALES_CSV = (RAW / "retail_sales_ml_apl.csv").as_posix()
INVENTORY_CSV = (RAW / "retail_inventory_ml_apl.csv").as_posix()

WINDOW_START = "2025-06-02"
WINDOW_END = "2026-04-19"
COVERAGE_WEEKS = 18


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inventory_daily_path = (OUT / "inventory_daily.parquet").as_posix()
    weekly_panel_path = (OUT / "weekly_panel.parquet").as_posix()

    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    con.execute(
        f"""
        create temp table sales_raw as
        select * from read_csv_auto('{SALES_CSV}', header=true, sample_size=-1)
        """
    )
    con.execute(
        f"""
        create temp table inventory_raw as
        select * from read_csv_auto('{INVENTORY_CSV}', header=true, sample_size=-1)
        """
    )
    con.execute(
        f"""
        create temp table calendar as
        with days as (
            select cast(day_value as date) as date
            from generate_series(
                date '{WINDOW_START}', date '{WINDOW_END}', interval 1 day
            ) as dates(day_value)
        )
        select
            date,
            cast(floor(date_diff('day', date '{WINDOW_START}', date) / 7) as integer) + 1
                as week_index,
            cast(date '2025-06-02' + cast(
                floor(date_diff('day', date '2025-06-02', date) / 7) as integer
            ) * interval 7 day as date) as week_start,
            cast(date '2025-06-08' + cast(
                floor(date_diff('day', date '2025-06-02', date) / 7) as integer
            ) * interval 7 day as date) as week_end
        from days
        """
    )
    con.execute(
        """
        create temp table calendar_weeks as
        select distinct week_index, week_start, week_end
        from calendar
        """
    )
    week_count = con.execute("select count(distinct week_index) from calendar").fetchone()[0]
    day_count = con.execute("select count(*) from calendar").fetchone()[0]
    if week_count != 46 or day_count != 322:
        raise ValueError(f"Unexpected calendar size: weeks={week_count}, days={day_count}")

    # Expand open/closed inventory intervals to one row per product-store-channel-day.
    # Negative quantities and costs remain visible through explicit flags. They are clipped to
    # zero/null only in derived clean columns, never silently overwritten in raw fields.
    con.execute(
        f"""
        copy (
            with clipped as (
                select
                    "Product No" as product_no,
                    "Store" as store_id,
                    "Sales Channel" as sales_channel,
                    "Supplier" as supplier,
                    "Product Description" as product_description,
                    "Product Division" as product_division,
                    "Product Category" as product_category,
                    "Product Subcategory" as product_subcategory,
                    "Product Segment" as product_segment,
                    "Store Type" as store_type,
                    "Stock Status" as stock_status,
                    greatest("Start Date", date '{WINDOW_START}') as start_date,
                    least("End Date", date '{WINDOW_END}') as end_date,
                    "Qty on hand" as raw_qty_on_hand,
                    "Stocks Selling Amount" as raw_stocks_selling_amount,
                    "Cost of Stocks" as raw_cost_of_stocks,
                    "Stock Unit Selling Price" as raw_unit_selling_price,
                    "Stock Unit Cost Price" as raw_unit_cost_price
                from inventory_raw
                where "Start Date" <= date '{WINDOW_END}'
                  and "End Date" >= date '{WINDOW_START}'
            )
            select
                product_no,
                store_id,
                sales_channel,
                supplier,
                product_description,
                product_division,
                product_category,
                product_subcategory,
                product_segment,
                store_type,
                stock_status,
                cast(day_value as date) as date,
                raw_qty_on_hand,
                raw_stocks_selling_amount,
                raw_cost_of_stocks,
                raw_unit_selling_price,
                raw_unit_cost_price,
                greatest(raw_qty_on_hand, 0) as clean_qty_on_hand,
                case when raw_qty_on_hand < 0 then 1 else 0 end as negative_qty_flag,
                case when raw_qty_on_hand = 0 then 1 else 0 end as zero_qty_flag,
                case when raw_unit_cost_price < 0 then null
                     else raw_unit_cost_price end as clean_unit_cost_price,
                case when raw_unit_cost_price < 0 then null
                     else greatest(raw_qty_on_hand, 0) * raw_unit_cost_price
                end as recomputed_stock_cost
            from clipped,
                 unnest(generate_series(start_date, end_date, interval 1 day))
                    as expanded(day_value)
        ) to '{inventory_daily_path}' (format parquet, compression zstd)
        """
    )
    con.execute(
        f"""
        create temp table inventory_daily as
        select * from read_parquet('{inventory_daily_path}')
        """
    )

    con.execute(
        """
        create temp table sales_weekly as
        select
            s."Product No" as product_no,
            s."Store" as store_id,
            c.week_index,
            sum(case when s."Is Return" = 0 then s."Qty Sold" else 0 end)
                as gross_units,
            sum(case when s."Is Return" = 1 then -s."Qty Sold" else 0 end)
                as return_units,
            sum(s."Qty Sold") as net_units,
            sum(case when s."Is Return" = 0 then s."Sales Amount" else 0 end)
                as gross_sales_amount,
            sum(case when s."Is Return" = 1 then -s."Sales Amount" else 0 end)
                as return_amount,
            sum(s."Sales Amount") as net_sales_amount,
            sum(case when s."Is Return" = 0 then s."Cogs" else 0 end)
                as gross_cogs,
            sum(s."Number of Transactions") as transaction_count,
            count(*) as source_rows,
            count(*) filter (
                where s."Is Return" = 0 and s."Qty Sold" > 0
            ) as gross_sale_rows,
            count(*) filter (where s."Is Return" = 1) as return_rows,
            sum(case when s."Is Return" = 0 and s."Sales Type" <> 'Full Price'
                then s."Qty Sold" else 0 end) as non_full_price_units,
            sum(case when s."Is Return" = 0 and s."Sales Type" = 'Promo'
                then s."Qty Sold" else 0 end) as promo_units,
            sum(case when s."Is Return" = 0 and s."Sales Type" like 'Markdown%'
                then s."Qty Sold" else 0 end) as markdown_units,
            sum(case when s."Is Return" = 0 and s."Sales Type" = 'Clearance'
                then s."Qty Sold" else 0 end) as clearance_units,
            1 as sales_present
        from sales_raw s
        join calendar c on s."Transaction Date" = c.date
        group by s."Product No", s."Store", c.week_index
        """
    )

    con.execute(
        """
        create temp table inventory_weekly as
        select
            i.product_no,
            i.store_id,
            c.week_index,
            count(*) as inventory_days,
            sum(case when i.clean_qty_on_hand > 0 then 1 else 0 end)
                as positive_inventory_days,
            sum(case when i.clean_qty_on_hand = 0 then 1 else 0 end)
                as zero_inventory_days,
            sum(i.negative_qty_flag) as negative_inventory_days,
            avg(i.raw_qty_on_hand) as avg_raw_qty_on_hand,
            avg(i.clean_qty_on_hand) as avg_clean_qty_on_hand,
            min(i.clean_qty_on_hand) as min_clean_qty_on_hand,
            max(i.clean_qty_on_hand) as max_clean_qty_on_hand,
            arg_max(i.raw_qty_on_hand, i.date) as ending_raw_qty_on_hand,
            arg_max(i.clean_qty_on_hand, i.date) as ending_clean_qty_on_hand,
            avg(i.raw_unit_selling_price) as avg_unit_selling_price,
            arg_max(i.raw_unit_selling_price, i.date) as ending_unit_selling_price,
            avg(i.clean_unit_cost_price) as avg_unit_cost_price,
            arg_max(i.clean_unit_cost_price, i.date) as ending_unit_cost_price,
            arg_max(i.stock_status, i.date) as ending_stock_status,
            1 as inventory_present
        from inventory_daily i
        join calendar c on i.date = c.date
        group by i.product_no, i.store_id, c.week_index
        """
    )

    # Static cohort and coverage groups are determined from the first 18 weeks only.
    con.execute(
        f"""
        create temp table pair_features as
        select
            product_no,
            store_id,
            any_value(sales_channel) as sales_channel,
            any_value(supplier) as supplier,
            any_value(product_description) as product_description,
            any_value(product_division) as product_division,
            any_value(product_category) as product_category,
            any_value(product_subcategory) as product_subcategory,
            any_value(product_segment) as product_segment,
            any_value(store_type) as store_type
        from inventory_daily
        group by product_no, store_id
        """
    )
    con.execute(
        f"""
        create temp table pair_cohort as
        with inv_cov as (
            select product_no, store_id, count(distinct date) as covered_days
            from inventory_daily
            join calendar using(date)
            where week_index <= {COVERAGE_WEEKS}
            group by product_no, store_id
        ),
        sales_first18 as (
            select
                product_no,
                store_id,
                count(*) filter (where gross_sale_rows > 0) as sale_weeks,
                sum(gross_units) as gross_units,
                sum(return_units) as return_units,
                sum(gross_sales_amount) as gross_sales_amount
            from sales_weekly
            where week_index <= {COVERAGE_WEEKS}
            group by product_no, store_id
        )
        select
            sf.product_no,
            sf.store_id,
            coalesce(ic.covered_days, 0) as training_inventory_days,
            coalesce(ic.covered_days, 0) / ({COVERAGE_WEEKS * 7}.0)
                as training_inventory_coverage,
            sf.sale_weeks,
            sf.gross_units as first18_gross_units,
            sf.return_units as first18_return_units,
            sf.gross_sales_amount as first18_gross_sales_amount,
            case when coalesce(ic.covered_days, 0) >= 76 then 1 else 0 end
                as coverage_ge_60,
            case when coalesce(ic.covered_days, 0) >= 101 then 1 else 0 end
                as coverage_ge_80,
            case when coalesce(ic.covered_days, 0) >= 114 then 1 else 0 end
                as coverage_ge_90,
            case when coalesce(ic.covered_days, 0) >= 126 then 1 else 0 end
                as coverage_eq_100
        from sales_first18 sf
        left join inv_cov ic using(product_no, store_id)
        """
    )

    con.execute(
        f"""
        copy (
            select
                c.week_index,
                c.week_start,
                c.week_end,
                p.product_no,
                p.store_id,
                p.training_inventory_days,
                p.training_inventory_coverage,
                p.sale_weeks as first18_sale_weeks,
                p.first18_gross_units,
                p.first18_return_units,
                p.first18_gross_sales_amount,
                p.coverage_ge_60,
                p.coverage_ge_80,
                p.coverage_ge_90,
                p.coverage_eq_100,
                f.sales_channel,
                f.supplier,
                f.product_description,
                f.product_division,
                f.product_category,
                f.product_subcategory,
                f.product_segment,
                f.store_type,
                coalesce(sw.sales_present, 0) as sales_present,
                sw.gross_units,
                sw.return_units,
                sw.net_units,
                sw.gross_sales_amount,
                sw.return_amount,
                sw.net_sales_amount,
                sw.gross_cogs,
                sw.transaction_count,
                sw.source_rows,
                sw.gross_sale_rows,
                sw.return_rows,
                sw.non_full_price_units,
                sw.promo_units,
                sw.markdown_units,
                sw.clearance_units,
                case
                    when sw.sales_present = 1 then coalesce(sw.gross_units, 0)
                    when iw.inventory_days = 7
                         and iw.positive_inventory_days = 7 then 0
                    else null
                end as target_gross_units_known,
                case
                    when iw.inventory_days = 7
                         and iw.positive_inventory_days = 7
                        then coalesce(sw.gross_units, 0)
                    else null
                end as target_gross_units_uncensored,
                case
                    when iw.inventory_days = 7
                         and iw.positive_inventory_days = 7 then 1
                    else 0
                end as target_uncensored,
                iw.inventory_days,
                iw.positive_inventory_days,
                iw.zero_inventory_days,
                iw.negative_inventory_days,
                iw.avg_raw_qty_on_hand,
                iw.avg_clean_qty_on_hand,
                iw.min_clean_qty_on_hand,
                iw.max_clean_qty_on_hand,
                iw.ending_raw_qty_on_hand,
                iw.ending_clean_qty_on_hand,
                iw.avg_unit_selling_price,
                iw.ending_unit_selling_price,
                iw.avg_unit_cost_price,
                iw.ending_unit_cost_price,
                iw.ending_stock_status,
                coalesce(iw.inventory_present, 0) as inventory_present
            from calendar_weeks c
            cross join pair_cohort p
            join pair_features f using(product_no, store_id)
            left join sales_weekly sw using(product_no, store_id, week_index)
            left join inventory_weekly iw using(product_no, store_id, week_index)
            where p.coverage_ge_60 = 1
              and p.first18_gross_units > 0
        ) to '{weekly_panel_path}' (format parquet, compression zstd)
        """
    )

    coverage_groups = []
    for name, predicate in (
        ("ge_60", "p.coverage_ge_60 = 1"),
        ("ge_80", "p.coverage_ge_80 = 1"),
        ("ge_90", "p.coverage_ge_90 = 1"),
        ("eq_100", "p.coverage_eq_100 = 1"),
    ):
        row = con.execute(
            f"""
            select
                count(*) as pairs,
                avg(p.first18_gross_units) as mean_first18_gross_units,
                median(p.first18_gross_units) as median_first18_gross_units,
                avg(p.sale_weeks) as mean_first18_sale_weeks,
                avg(p.first18_return_units) as mean_first18_return_units,
                avg(p.first18_gross_sales_amount) as mean_first18_sales_amount,
                avg(p.training_inventory_coverage) as mean_training_inventory_coverage
            from pair_cohort p
            where {predicate} and p.first18_gross_units > 0
            """
        ).fetchdf().to_dict(orient="records")[0]
        division_mix = con.execute(
            f"""
            select f.product_division as division, count(*) as pairs
            from pair_cohort p
            join pair_features f using(product_no, store_id)
            where {predicate} and p.first18_gross_units > 0
            group by all order by pairs desc
            """
        ).fetchdf().to_dict(orient="records")
        coverage_groups.append(
            {
                "group": name,
                "sales_active_pairs": int(row.pop("pairs")),
                **{key: float(value) for key, value in row.items()},
                "division_mix": [
                    {"division": item["division"], "pairs": int(item["pairs"])}
                    for item in division_mix
                ],
            }
        )

    all_pair_counts = {}
    for name, condition in (
        ("all_inventory_pairs", "days > 0"),
        ("ge_60", "days >= 76"),
        ("ge_80", "days >= 101"),
        ("ge_90", "days >= 114"),
        ("eq_100", "days >= 126"),
    ):
        all_pair_counts[name] = con.execute(
            f"""
            with cov as (
                select product_no, store_id, count(distinct date) as days
                from inventory_daily
                join calendar using(date)
                where week_index <= {COVERAGE_WEEKS}
                group by product_no, store_id
            )
            select count(*) from cov where {condition}
            """
        ).fetchone()[0]

    daily_count = con.execute(
        "select count(*) from read_parquet(?)", [inventory_daily_path]
    ).fetchone()[0]
    weekly_count = con.execute(
        "select count(*) from read_parquet(?)", [weekly_panel_path]
    ).fetchone()[0]
    target_counts = con.execute(
        f"""
        select
            count(*) as rows,
            count(target_gross_units_known) as known_target_rows,
            count(target_gross_units_uncensored) as uncensored_target_rows,
            count(*) filter (
                where sales_present = 0 and target_gross_units_known = 0
            ) as confirmed_zero_rows,
            count(*) filter (
                where sales_present = 0 and target_gross_units_known is null
            ) as unknown_target_rows
        from read_parquet('{weekly_panel_path}')
        """
    ).fetchdf().to_dict(orient="records")[0]

    manifest = {
        "window_start": WINDOW_START,
        "window_end": WINDOW_END,
        "complete_weeks": week_count,
        "calendar_days": day_count,
        "coverage_definition": (
            "inventory days / 126 days in the first 18 training weeks; "
            "cohort requires coverage_ge_60 and positive gross sales in those 18 weeks"
        ),
        "cohort_pair_count": int(
            con.execute(
                f"""
                select count(distinct (product_no, store_id))
                from read_parquet('{weekly_panel_path}')
                """
            ).fetchone()[0]
        ),
        "inventory_daily_rows": daily_count,
        "weekly_panel_rows": weekly_count,
        "target_counts": {
            key: int(value) for key, value in target_counts.items()
        },
        "coverage_groups_sales_active": coverage_groups,
        "coverage_counts_all_pairs": {
            key: int(value) for key, value in all_pair_counts.items()
        },
        "cleaning_policy": {
            "negative_inventory": "raw value retained; clean_qty_on_hand clips to zero and flags anomaly",
            "negative_cost": "raw value retained; clean_unit_cost_price is null and flagged",
            "stock_cost": "recomputed from clean quantity x clean unit cost; raw Cost of Stocks retained",
            "missing_sales": (
                "zero is assigned only when inventory covers all 7 days and is positive all 7 days"
            ),
            "returns": "kept as positive return_units; net_units = gross_units - return_units",
        },
    }
    (OUT / "panel_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
