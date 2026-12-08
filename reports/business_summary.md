# Forecasting results and business implications

Run profile: `portfolio`; 30,490 item–store series, 58,327,370 daily observations in the selected historical panel. The model uses 180 recent training days, not necessarily the entire history.

## Executive summary

- LGBM Full Tweedie 1.3 was selected on validation RMSE. Test RMSE: 2.154; MAE: 1.053; WAPE: 75.95%; bias: -0.004.
- Relative test RMSE improvement over seasonal naive: 24.08% (a negative value means deterioration).
- Cumulative 1-day and 28-day WAPE: 81.92% and 30.23%. These are errors on summed forecasts, not separate trained horizons.
- Network-level daily WAPE: 3.21%; item–store daily WAPE: 75.95%.

## Data quality and forecast design

| split | rows | missing_price_rows | positive_sales_missing_price | zero_sales_rows | missing_price_pct | zero_sales_pct |
| --- | --- | --- | --- | --- | --- | --- |
| train | 56619930 | 12299413 | 0 | 38806531 | 21.723 | 68.539 |
| validation | 853720 | 0 | 0 | 490103 | 0.000 | 57.408 |
| test | 853720 | 0 | 0 | 480460 | 0.000 | 56.278 |

| split | start | end | days | rows | features |
| --- | --- | --- | --- | --- | --- |
| train | 2015-09-02 | 2016-02-28 | 180 | 5488200 | 40 |
| validation | 2016-02-29 | 2016-03-27 | 28 | 853720 | 40 |
| test | 2016-03-28 | 2016-04-24 | 28 | 853720 | 40 |

Use historical sales as a proxy for realised demand; inventory, stockout and individual customer data are unavailable. Prices and SNAP/calendar schedules for the target dates are assumed known when the forecast is produced. Results are conditional on that assumption. Missing prices are not confirmed stockouts. Sales-based features use only observations at least 28 days before the target date. Validation and test each use a fixed 28-day forecast origin; test uses observed validation-period sales as history, but the fitted model is not retrained on validation labels.

## Model and feature comparisons

| model | validation_rmse | rmse | mae | wape_pct | rmsse | bias | best_iteration | fit_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LGBM Full Tweedie 1.3 | 2.285 | 2.154 | 1.053 | 75.951 | 0.749 | -0.004 | 259 | 211.893 |
| LGBM Full L2 | 2.288 | 2.147 | 1.066 | 76.873 | 0.753 | 0.028 | 178 | 120.819 |
| LGBM + Price L2 | 2.289 | 2.153 | 1.067 | 76.978 | 0.752 | 0.049 | 263 | 141.336 |
| LGBM Base L2 | 2.300 | 2.156 | 1.076 | 77.626 | 0.762 | 0.012 | 67 | 61.637 |
| LGBM Full Poisson | 2.322 | 2.180 | 1.079 | 77.793 | 0.763 | 0.000 | 109 | 136.339 |
| Historical Mean 28 | 2.392 | 2.298 | 1.071 | 77.254 | 0.755 | -0.010 | 0 | 0.000 |
| Seasonal Naive 28 | 2.968 | 2.837 | 1.258 | 90.738 | 1.006 | -0.009 | 0 | 0.000 |

Feature ablation and loss-function comparisons share the same splits; each model can stop at a different iteration. Select using validation only. RMSSE is the unweighted mean of per-series scaled RMSE, with the scale computed from past sales after first positive sale. Undefined scales are excluded; see coverage in model_metrics.csv. It is not the official weighted M5 competition score.

## Pricing and marketing

| price_condition | pairs | prior_units | current_units | unit_change_pct |
| --- | --- | --- | --- | --- |
| Price decrease | 31785 | 284889 | 358706 | 25.911 |
| Price increase | 42602 | 476528 | 548721 | 15.150 |
| Unchanged | 6217914 | 62194918 | 62033868 | -0.259 |

| model | price_condition | rows | actual_units | rmse | wape_pct |
| --- | --- | --- | --- | --- | --- |
| LGBM Base L2 | Price decrease | 2232 | 1,603.000 | 3.440 | 195.348 |
| LGBM Base L2 | Price increase | 2697 | 2,398.000 | 3.592 | 113.181 |
| LGBM Base L2 | Unchanged | 848791 | 1,179,625.000 | 2.146 | 77.393 |
| LGBM + Price L2 | Price decrease | 2232 | 1,603.000 | 2.900 | 184.600 |
| LGBM + Price L2 | Price increase | 2697 | 2,398.000 | 3.413 | 116.501 |
| LGBM + Price L2 | Unchanged | 848791 | 1,179,625.000 | 2.146 | 76.751 |
| LGBM Full Tweedie 1.3 | Price decrease | 2232 | 1,603.000 | 2.147 | 145.049 |
| LGBM Full Tweedie 1.3 | Price increase | 2697 | 2,398.000 | 3.505 | 109.916 |
| LGBM Full Tweedie 1.3 | Unchanged | 848791 | 1,179,625.000 | 2.148 | 75.788 |

### Calendar and SNAP associations

| state | snap_active | days | mean_units | mean_relative_units |
| --- | --- | --- | --- | --- |
| CA | 0 | 1247 | 14,524.921 | 0.974 |
| CA | 1 | 610 | 15,679.330 | 1.052 |
| TX | 0 | 1247 | 9,477.498 | 0.964 |
| TX | 1 | 610 | 10,580.957 | 1.074 |
| WI | 0 | 1247 | 8,740.360 | 0.935 |
| WI | 1 | 610 | 10,633.926 | 1.132 |

| state | event | days | mean_units | mean_relative_units |
| --- | --- | --- | --- | --- |
| CA | False | 1706 | 14,969.142 | 1.004 |
| CA | True | 151 | 14,169.609 | 0.955 |
| TX | False | 1706 | 9,852.652 | 1.002 |
| TX | True | 151 | 9,696.689 | 0.974 |
| WI | False | 1706 | 9,423.338 | 1.005 |
| WI | True | 151 | 8,673.576 | 0.942 |

Relative units divide each state-day total by the corresponding state/month/weekday mean. This descriptive adjustment does not establish causal effects.

Weekly comparisons pair the same item and store across consecutive full weeks. They are observational; seasonal effects, assortment, availability and other factors may confound associations. Compare the base and price-enabled models on the same test slices to assess predictive value, not causal elasticity. WAPE can exceed 100% in low-volume segments.

## Planning and prioritisation

| horizon_days | rmse | wape_pct | bias |
| --- | --- | --- | --- |
| 1 | 1.985 | 81.919 | 0.003 |
| 7 | 9.104 | 41.836 | 0.069 |
| 14 | 16.958 | 35.215 | -0.170 |
| 21 | 23.649 | 32.464 | -0.125 |
| 28 | 28.336 | 30.230 | -0.126 |

| level | series | rmse | wape_pct | bias |
| --- | --- | --- | --- | --- |
| Item–store | 30490 | 2.154 | 75.951 | -0.004 |
| Item | 3049 | 9.204 | 33.304 | -0.045 |
| Category | 3 | 972.514 | 4.355 | -45.627 |
| Store | 10 | 333.885 | 5.737 | -13.688 |
| State | 3 | 871.759 | 4.230 | -45.627 |
| Total | 1 | 1,969.219 | 3.211 | -136.881 |

| demand_type | series | rows | rmse | wape_pct | bias |
| --- | --- | --- | --- | --- | --- |
| Erratic | 856 | 23968 | 4.969 | 65.811 | 0.286 |
| Intermittent | 22201 | 621628 | 1.244 | 92.335 | -0.001 |
| Lumpy | 5548 | 155344 | 2.997 | 86.601 | -0.016 |
| Smooth | 1885 | 52780 | 4.377 | 45.301 | -0.142 |

Recommendations: use aggregate forecasts for network/category planning, but inspect item–store error and intermittent demand before inventory decisions. Track bias and large residuals by store and category. Review items with low price visibility and large errors; do not infer inventory requirements without stock, lead-time and service-level data. Treat these results as a historical backtest, not a validated live deployment. Add rolling-origin validation and future price scenarios before operational use.

## Limits and reproducibility

This is a portfolio reimplementation of the 2026 thesis, not an exact replication. Training scope, missing-price policy, hyperparameters, RMSSE definition and optional experiments differ. No claim of realised savings, causal effects, or customer-level behavioural tracking is made. See docs/thesis_reference.md for the separately labelled original results.
