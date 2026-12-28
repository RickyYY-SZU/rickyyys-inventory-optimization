# Retail Transactions and Stocks Data 数据审计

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
- 行数：125751
- 时间：2025-06-01 至 2026-04-24，共 326 天
- 门店/商品/供应商：40 / 2326 / 30
- 商品层级：3 个 Division、27 个 Category、
  51 个 Subcategory、600 个 Segment
- 销售渠道：1
- 总销量：116995.0；总销售额：10482110.250006657；
  总 COGS：5847751.099899548；总交易笔数：131120
- 完全重复的额外行：0
- 自然键重复的额外行：0
- 退货记录：7491 行，退货销量 -7547.0，
  退货金额 -733571.0099999837。
- 退货行中正销量记录 0；
  非退货行中负销量记录 0。
- 退货原因字段在全部退货行中为空，当前无法分析退货原因。
- 商品层级冲突：0

销售类型：

| value | rows | qty | amount |
| --- | --- | --- | --- |
| Full Price | 93929 | 87259.0 | 8896456.660001686 |
| Promo | 23651 | 21845.0 | 1312929.8599998339 |
| Markdown Tier 1 | 4384 | 4025.0 | 177712.43999999814 |
| Markdown Tier 2 | 2434 | 2367.0 | 77602.53000000045 |
| Clearance | 1353 | 1499.0 | 17408.75999999981 |

## 库存文件

- 文件：`retail_inventory_ml_apl.csv`
- 行数：284755
- Start Date：2025-06-01 至 2026-04-24
- End Date：2025-06-01 至 9999-12-31
- 门店/商品：40 / 2326
- 完全重复的额外行：0
- 自然键重复的额外行：0
- `Qty on hand` 合计：653407；
  范围 -9–56；
  零库存行 13869；负库存行 1380；
  开放结束日期行 22701；负单位成本行
  25。
- 库存记录是 `Start Date` 到 `End Date` 的有效区间，区间长度
  1–2912657 天，平均 232207.15 天。
- 库存区间包含长期/开放式结束日期；最大 `End Date` 为
  9999-12-31，不能直接把 `9999-12-31` 当成真实业务日期。
- 同商品-门店-渠道区间重叠对数：0。
  因此不能在未处理重叠的情况下简单把区间库存按日期相加。
- 将开放区间截断到销售观察窗 `2025-06-01` 至 `2026-04-24` 后，覆盖天数
  1–328，
  平均 153.64 天；
  完整覆盖整个 328 天日历窗口的商品-门店对有 491 个，
  部分覆盖有 60477 个。
- `Stocks Selling Amount = Qty on hand × Stock Unit Selling Price` 不一致行：
  0，最大差
  1.1368683772161603e-13。
- `Cost of Stocks = Qty on hand × Stock Unit Cost Price` 不一致行：
  8402，最大差
  245.47。

`Stock Status` 取值：

| value | rows | qty_on_hand |
| --- | --- | --- |
| Full Price | 261899 | 603868 |
| Markdown Tier 1 | 12091 | 23900 |
| Markdown Tier 2 | 6937 | 15440 |
| Clearance | 3798 | 10149 |
| Promo | 30 | 50 |

该字段与价格状态相关，不能直接替代库存数量；真实库存余额应使用 `Qty on hand`，
并按有效日期区间展开。

## 商品样例

| product_no | description | division | category | subcategory | segment | supplier | qty_sold | sales_amount | stores |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PROD-100805 | PROD-102578 SEG-500351 Scholar Footwear Flight Classic Zephyr | Scholar Footwear | Scholar Footwear Flight Classic | Scholar Footwear Flight Classic Zephyr | SEG-500351 Scholar Footwear Flight Classic Zephyr | Vendor 0166 | 1170.0 | 102481.98999999999 | 40 |
| PROD-140871 | PROD-100439 SEG-500064 Scholar Footwear Boot Collection Woodland | Scholar Footwear | Scholar Footwear Boot Collection | Scholar Footwear Boot Collection Woodland | SEG-500064 Scholar Footwear Boot Collection Woodland | Vendor 0246 | 915.0 | 104027.5 | 40 |
| PROD-100804 | PROD-102576 SEG-500351 Scholar Footwear Flight Classic Zephyr | Scholar Footwear | Scholar Footwear Flight Classic | Scholar Footwear Flight Classic Zephyr | SEG-500351 Scholar Footwear Flight Classic Zephyr | Vendor 0166 | 834.0 | 72822.5 | 40 |
| PROD-100803 | PROD-102577 SEG-500351 Scholar Footwear Flight Classic Zephyr | Scholar Footwear | Scholar Footwear Flight Classic | Scholar Footwear Flight Classic Zephyr | SEG-500351 Scholar Footwear Flight Classic Zephyr | Vendor 0166 | 816.0 | 71496.48 | 40 |
| PROD-100802 | PROD-102574 SEG-500351 Scholar Footwear Flight Classic Zephyr | Scholar Footwear | Scholar Footwear Flight Classic | Scholar Footwear Flight Classic Zephyr | SEG-500351 Scholar Footwear Flight Classic Zephyr | Vendor 0166 | 640.0 | 56361.5 | 40 |
| PROD-140870 | PROD-100438 SEG-500064 Scholar Footwear Boot Collection Woodland | Scholar Footwear | Scholar Footwear Boot Collection | Scholar Footwear Boot Collection Woodland | SEG-500064 Scholar Footwear Boot Collection Woodland | Vendor 0246 | 546.0 | 61705.0 | 40 |
| PROD-100801 | PROD-102575 SEG-500351 Scholar Footwear Flight Classic Zephyr | Scholar Footwear | Scholar Footwear Flight Classic | Scholar Footwear Flight Classic Zephyr | SEG-500351 Scholar Footwear Flight Classic Zephyr | Vendor 0166 | 514.0 | 44663.49 | 40 |
| PROD-100439 | PROD-164668 SEG-515333 Scholar Footwear Court Casual Zephyr | Scholar Footwear | Scholar Footwear Court Casual | Scholar Footwear Court Casual Zephyr | SEG-515333 Scholar Footwear Court Casual Zephyr | Vendor 0166 | 499.0 | 36847.11000000013 | 40 |
| PROD-140869 | PROD-100437 SEG-500064 Scholar Footwear Boot Collection Woodland | Scholar Footwear | Scholar Footwear Boot Collection | Scholar Footwear Boot Collection Woodland | SEG-500064 Scholar Footwear Boot Collection Woodland | Vendor 0246 | 483.0 | 55251.9 | 40 |
| PROD-161865 | PROD-101708 SEG-500224 Scholar Footwear Sandals Varied | Scholar Footwear | Scholar Footwear Sandals | Scholar Footwear Sandals Varied | SEG-500224 Scholar Footwear Sandals Varied | Vendor 0054 | 466.0 | 18009.239999999998 | 40 |

商品描述虽然是可读文本，但 Product No、Description 和层级仍采用匿名编码格式，
不能据此映射到真实品牌或外部商品名。

## 价格与销量口径

- 销售文件没有独立单价字段；非退货正销量记录的隐含单价
  (`Sales Amount / Qty Sold`) 中位数为 90.0，
  P95 为 160.0。
- 库存文件包含 `Stock Unit Selling Price` 与 `Stock Unit Cost Price`。
- 官方元数据没有说明销量或金额经过归一化；当前只能按相对金额/销量使用，
  不应自行宣称已恢复到真实商业件数或原始价格。

## 缺失、重复与划分

- 销售文件缺失主要集中在退货原因等结构性字段；完整计数见 `AUDIT.json`。
- 库存文件缺失计数见 `AUDIT.json`。
- 两个文件没有官方 train/validation/test 划分，需要按时间自行建立滚动回测。
- 销售文件在 328 天日历窗口中有 326 个有记录日期；无记录日期为
  2025-11-27, 2025-12-25。
- 销售覆盖商品 2326 个、库存覆盖
  2326 个；销售商品中有
  2326 个出现在库存表；两者共同覆盖
  47859 个商品-门店对。

## 实验适用性

- 可开展：普通需求预测、基于商品属性/层级/价格/渠道特征的全特征预测、时间外滚动回测。
- 库存优化：可使用 `Qty on hand` 的日期区间构造库存可用性，但必须先解决区间重叠与日级对齐。
- 冷启动：没有真实上市日期，只能将首次出现作为代理，区分“训练中未出现的 SKU”和
  “人为截断历史的模拟冷启动”；不能称为真实新品上市前盲测。
- 缺失补货周期、MOQ、采购成本、容量仍必须标为模拟参数。
- 未观测或零库存期间的销售可能受缺货限制；不应无条件当真实零需求。
