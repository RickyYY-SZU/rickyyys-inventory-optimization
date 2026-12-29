# Dataset provenance and independent usage

The three data sources are evaluated independently. Their rows, SKU namespaces and time axes are never joined into one training corpus. Raw files are not committed to Git. Place downloaded files in the ignored paths below before reproduction:

```text
benchmarks/m5-raw/calendar.csv
benchmarks/m5-raw/extracted/sales_train_validation.csv
benchmarks/m5-raw/extracted/sell_prices.csv
benchmarks/retail_stocks/raw/Retail Transactions and Stocks Data/retail_sales_ml_apl.csv
benchmarks/retail_stocks/raw/Retail Transactions and Stocks Data/retail_inventory_ml_apl.csv
benchmarks/frn50k/raw/train.parquet
benchmarks/frn50k/raw/eval.parquet
```

## M5 Forecasting Accuracy

- **Role:** long-horizon weekly demand, annual seasonality, price/calendar signals, original 30 department × store series and the V2 global 1,750 SKU × store subset.
- **Official route:** [Kaggle M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data), for example `kaggle competitions download -c m5-forecasting-accuracy`.
- **Archived benchmark provenance:** the local historical raw copy came from the community mirror `martinwaugh-hash/marketing-impact-on-forecast-accuracy` at commit `33090f331d6ea4dd69714bb46a3c438fa4a9883d`; this is recorded in `m5/data/manifest.json` and `docs/archive/v2/M5_REPORT.md`.
- **License/use terms:** Kaggle competition rules and terms apply. No separate SPDX open-data license was identified for M5; do not describe it as CC BY.
- **Local raw integrity:**

  | File | SHA-256 |
  |---|---|
  | `calendar.csv` | `d12b5914ef03e66649adf5dd9e996e6602251c22b7a6af8f1f7e3aa12f8860f5` |
  | `sales_train_validation.csv` | `f368e66ed1dbecb48b2cc8fc589bf68b3deddbbb36bf5c88b4d6d0a09b9b6724` |
  | `sell_prices.csv` | `9da3ad1f8b8ccacdbdc70612191dd375ec24a4ac6625c24b75b3bc60b0bed2ef` |

- **Processed facts:** 30,490 item-store series, 273 complete weeks from 2011-01-29 through 2016-04-16. The original experiment aggregates to 30 department × store series. The V2 global experiment selects 25 ID-hash series from each of 70 store × department strata (1,750 series), using a rule independent of sales outcomes.
- **Splits:** 217 train weeks, 52 calibration weeks and final four test weeks. The V2 global experiment uses train targets 1–217, calibration 218–269 and test 270–273.
- **Scripts:** `m5/build_m5_dataset.py`, `m5/run_forecast_benchmark.py`, `m5_sku_store/run_m5_sku_store.py`.

## Retail Transactions and Stocks Data

- **Role:** product hierarchy attributes, unseen-SKU/cold-start simulation, quantile/CQR evaluation and constrained inventory optimization.
- **Official route:** [Mendeley Data v1](https://data.mendeley.com/datasets/27x8mjm8k4/1), DOI `10.17632/27x8mjm8k4.1`; direct official archive: `https://data.mendeley.com/public-api/zip/27x8mjm8k4/download/1`.
- **License:** CC BY 4.0.
- **Local raw integrity:**

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | official archive | 12,399,150 | `f65cb8ace7d2d7864986dde91ae658311cd334e5d6c742d3a9f9f8bfc9675480` |
  | `retail_sales_ml_apl.csv` | 39,072,489 | `da4763939baed1f46bfca7e893f9512a0294544494b1e794e5b8f2c59efbd2a1` |
  | `retail_inventory_ml_apl.csv` | 99,994,250 | `c765678a26c2d024e8300b8f5b4a67cb2e2bde6e24213f202914557d000ce37d` |

- **Audited facts:** 125,751 sales rows, 2,326 anonymous SKUs, 40 stores, 2025-06-01 through 2026-04-24; 7,491 return rows. Inventory has 284,755 intervals with 13,869 zero and 1,380 negative raw quantities. `Stock Status` is a price-state field, not stockout status.
- **Cleaning:** inventory intervals are expanded to days; raw negatives are retained with flags and derived clean quantities are clipped to zero. Missing/stockout zero-sales records remain unknown unless all seven target-week days have positive inventory.
- **Scripts:** `retail_stocks/audit.py`, `retail_stocks/build_panel.py`, `retail_stocks/run_ordinary_forecast.py`, `retail_stocks/run_cold_start.py`, `retail_stocks/run_quantile_cqr.py`.
- **V2.1 scripts:** `v21/retail_stocks/run_cold_start_v21.py`, `run_demand_models_v21.py`, `run_probability_v21.py`, `run_inventory_closed_loop_v21.py`.
- **Audit:** `retail_stocks/AUDIT.md` and `AUDIT.json`.

## FreshRetailNet-50K

- **Role:** short-horizon observed-sales prediction and robustness diagnostics under stockout censoring.
- **Official route:** [Hugging Face dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), paper `https://arxiv.org/abs/2505.16319`, official code `https://github.com/Dingdong-Inc/frn-50k-baseline`.
- **License:** CC BY 4.0, version 1.0, data commit `01a4be637d72261d180f14a96c3c1aec8c0c1e1e`.
- **Local raw integrity:**

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `train.parquet` | 106,436,287 | `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d` |
  | `eval.parquet` | 8,440,124 | `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e` |

- **Audited facts:** 4,500,000 train rows for 50,000 store-product series over 90 days, followed by 350,000 eval rows over seven days. `sale_amount` is normalized by an undocumented factor; stockout-hour counts are not inventory quantities; no latent-demand label exists.
- **Protocol:** identifier-only SHA-256 sampling selects 4,969 series. Training targets days 1–83, validation days 84–90 and official eval days 91–97. Target-day stockout hours are used only for evaluation stratification, never as a known feature or latent-demand label.
- **Scripts:** `frn50k/audit.py`, `frn50k/run_stockout_forecast.py`.
- **Audit:** `frn50k/AUDIT.md` and `AUDIT.json`.

## Source record files

- `retail_stocks/SOURCE.json`
- `frn50k/SOURCE.json`
- `m5_sku_store/SOURCE.json`
- `m5/data/manifest.json`
