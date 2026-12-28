# M5 Forecasting / Inventory Benchmark Report

## Dataset and protocol

- Dataset: M5 Forecasting Accuracy (Walmart), obtained from the community mirror
  `martinwaugh-hash/marketing-impact-on-forecast-accuracy` at commit
  `33090f331d6ea4dd69714bb46a3c438fa4a9883d`.
- Raw coverage: 3,049 products × 10 stores = 30,490 item-store series and 1,913
  daily observations.
- Compact experiment: 2,900 unique products across top 6 departments × top 5 stores,
  representing 14,500 raw item-store series, aggregated into 30 series.
- Weekly aggregation: 273 complete weeks, 2011-01-29 through 2016-04-16.
- Time split:
  - train: 217 weeks, 2011-01-29 through 2015-03-21
  - validation: 52 weeks, 2015-03-28 through 2016-03-19
  - test: last 4 weeks, 2016-03-26 through 2016-04-16
- Departments: `FOODS_3`, `HOUSEHOLD_1`, `FOODS_2`, `HOBBIES_1`, `FOODS_1`,
  `HOUSEHOLD_2`.
- Stores: `CA_3`, `CA_1`, `TX_2`, `WI_3`, `WI_2`.
- The 6×5 subset is selected from the first 217 training weeks only; planning prices
  use weeks up to the end of validation, not test-period prices.
- Demand and prices come from M5. Inventory, costs, MOQ, lead time and capacity are
  explicit simulated planning assumptions.

## Forecast comparison

The unchanged baseline includes SES, additive Holt and damped Holt. The upgraded path
adds Naive, Mean4, Seasonal Naive, additive Holt-Winters and multiplicative
Holt-Winters; models are compared on quarterly rolling origins covering multiple
annual cycles. Validation residuals are reserved for conformal calibration.

| Metric | Baseline ETS | Probabilistic upgrade | Change |
|---|---:|---:|---:|
| WAPE | 7.9757% | 8.0547% | +0.0790 pp / +0.99% |
| MAE | 446.63 | 451.06 | +0.99% |
| RMSE | 790.19 | 729.77 | -7.65% |
| Forecast bias | -0.6952% | +1.5755% | underforecast becomes overforecast |
| 95% interval coverage | 90.83% | 88.33% | -2.50 pp / -2.75% |
| Mean interval width | 1,860.74 | 2,440.78 | +31.17% |
| Mean interval score (lower is better) | 2,374.91 | 3,113.45 | +31.10% |

Adding seasonal candidates improves RMSE by 7.65% and reduces the interval width and
interval score relative to the earlier non-seasonal upgrade. WAPE remains almost
unchanged versus the old ETS baseline, while realized coverage is below both the
nominal 95% level and the baseline. This is not enough evidence to claim improved
point-accuracy or interval coverage on M5.

The upgrade selected multiplicative Holt-Winters for 9 series, additive Holt-Winters
for 10, Naive for 4, SES for 4, Mean4 for 2, and damped Holt for 1. Its relative
interval width still exceeded the 0.5 risk threshold, so the pipeline routes to the
stochastic optimizer.

### Component ablations

The following two comparisons isolate rolling model selection from interval
calibration. Both use the same 8-model pool and the same 120 test points.

| Component | Metric | Earlier rule | New rule | Change |
|---|---|---:|---:|---:|
| Rolling selection | WAPE | 8.2641% | 8.0547% | -0.2094 pp / -2.53% |
| Rolling selection | MAE | 462.78 | 451.06 | -2.53% |
| Rolling selection | RMSE | 757.86 | 729.77 | -3.71% |
| Interval calibration | 95% interval coverage | 72.50% | 88.33% | +15.83 pp |
| Interval calibration | Mean interval width | 1,309.33 | 2,440.78 | +86.41% |
| Interval calibration | Mean interval score | 3,162.67 | 3,113.45 | -1.56% |

- Rolling selection compared the last 16 training weeks with quarterly origins spanning
  at least 104 weeks. It changed the selected model for 17 of 30 series.
- Interval calibration held the rolling-selected point forecasts fixed. Conformal
  coverage rose from 72.50% to 88.33% and slightly improved the proper interval score,
  at the cost of wider intervals.
- These isolated gains do not mean the whole upgraded pipeline beats the original
  baseline on every metric. The end-to-end comparison is reported separately above.

## Inventory comparison

The old deterministic point-forecast CP-SAT pipeline is compared with the risk-aware
probabilistic CP-SAT/CVaR pipeline using the same M5 test demand, initial inventory,
costs, MOQ, lead time and capacity. Both solvers returned `OPTIMAL`.

### Realized M5 test period

| Metric | Deterministic baseline | Risk-aware | Change |
|---|---:|---:|---:|
| Lost-sales units | 16,869 | 3,455 | -79.52% |
| Fill rate | 97.49% | 99.49% | +2.00 pp |
| Minimum series fill rate | 89.41% | 91.58% | +2.17 pp |
| Weeks with a stockout | 22 | 9 | -59.09% |
| Ordered units | 315,320 | 369,964 | +17.33% |
| Purchase cost | 730,553.37 | 842,891.94 | +15.38% |
| Stockout cost | 76,602.27 | 20,057.41 | -73.82% |
| Holding cost | 2,312.67 | 3,919.25 | +69.47% |
| Total operating cost | 812,468.31 | 870,368.60 | +7.13% |
| Capacity violation units | 0 | 0 | no change |

The risk-aware policy substantially reduces lost sales and stockout exposure, but it
does so by buying more inventory. It is a service-level and risk protection policy,
not a cost-reduction policy.

### Common probabilistic scenarios

| Scenario set | Metric | Deterministic | Risk-aware | Risk-aware change |
|---|---|---:|---:|---:|
| Optimization scenarios | Mean cost | 857,021.47 | 872,708.35 | +1.83% |
| Optimization scenarios | Worst cost / empirical CVaR-90 | 941,199.98 | 895,007.67 | -4.91% |
| Optimization scenarios | Mean lost units | 28,555.38 | 4,707.13 | -83.52% |
| Optimization scenarios | Worst fill rate | 92.57% | 98.33% | +5.76 pp |
| Resampled scenarios | Mean cost | 856,721.79 | 877,607.20 | +2.44% |
| Resampled scenarios | Worst cost / empirical CVaR-90 | 906,506.26 | 900,074.39 | -0.71% |
| Resampled scenarios | Mean lost units | 28,144.00 | 5,369.75 | -80.92% |
| Resampled scenarios | Worst fill rate | 94.30% | 98.57% | +4.27 pp |

Risk-aware service improvement repeats on both optimization and resampled scenarios.
Worst-case cost is slightly lower after resampling, while expected cost remains higher;
the supported conclusion is a modest risk premium for a large service-level gain, not
overall cost reduction.

## Limitations and resume-safe conclusions

- This is an end-to-end pipeline comparison: the two policies use different forecast
  inputs. It is not an optimizer-only ablation.
- The resampled scenarios reuse a finite calibration pool and are not an independent
  future dataset.
- The old resume claim of coverage increasing from 64.17% to 93.33% (`+29.17 pp`) was
  measured on the previous synthetic planning data. It does not reproduce on M5 and
  should not be presented as an M5 result.
- A defensible forecast claim is an RMSE reduction of 7.65% after adding seasonal
  candidates; WAPE is essentially unchanged and interval coverage does not improve.
- A defensible optimization claim is that risk-aware optimization reduced realized
  test lost sales by 79.5% and increased fill rate from 97.49% to 99.49%, at the cost
  of a 7.13% increase in total operating cost.
