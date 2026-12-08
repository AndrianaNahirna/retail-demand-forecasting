# Original MSc research (historical reference, not this repository's results)

Source: Andriana Nahirna, *Modelling and forecasting demand based on user behavioural data and marketing factors using machine learning methods*, Lviv Polytechnic National University, 2026. Chapters 2–4, Tables 3, 5–11, conclusions pp. 99–100.

The original research transformed 30,490 × 1,913 daily sales observations into 58,327,370 long-format rows. It excluded 12,299,413 observations with no matched weekly price, all of which had zero sales according to the thesis, retaining 46,027,957 rows. It used 40 features and chronological validation/test windows of 28 days. The selected model was LightGBM Tweedie with variance power 1.3.

| Historical thesis model (Table 6) | Test RMSE | Test MAE | WAPE (%) |
|---|---:|---:|---:|
| Seasonal Naive 28 | 2.8365 | 1.2580 | 90.74 |
| LightGBM L2 | 2.1403 | 1.0559 | 76.16 |
| LightGBM Poisson | 2.1612 | 1.0552 | 76.11 |
| LightGBM Tweedie 1.1 | 2.1423 | 1.0508 | 75.79 |
| LightGBM Tweedie 1.3 | 2.1321 | 1.0385 | 74.90 |
| Two-stage model | 2.1392 | 1.0517 | 75.85 |

The thesis also reported network-level WAPE of 2.76%, 28-day cumulative WAPE of 28.35%, and sales-history share of gain of 83.01%. These numbers describe the original experiments only. They are not promised outcomes of the portfolio code.

## Differences in the portfolio implementation

- Complete daily grid retained, including rows without matched prices. Missing price does not establish availability; preserving time gaps prevents row-shift lags from becoming incorrect calendar lags.
- NumPy memory-mapped arrays and pandas instead of the original distributed Spark pipeline; training scope limited by the chosen profile.
- Price change relative to immediately previous calendar week; four-week price reference requires four observed weeks. Hierarchy features are average sales per series within selected groups. Wday uses Monday=1, and rolling SD uses population variance.
- Same split dates; all model selection uses validation RMSE. The test grid includes missing-price rows; metrics therefore need not match the thesis.
- Default includes baseline, history-only, price-enhanced and full L2/Poisson/Tweedie 1.3 experiments. Extended adds isolated event/hierarchy ablations and Tweedie 1.1. The original two-stage model and independent Top-Down modelling are not reproduced in this streamlined project. Bottom-Up aggregation and demand-type analysis are included.
- RMSSE is computed as an unweighted average across eligible series, with scale based on pre-origin first differences after first positive sale; no official WRMSSE claim.
- New reports and recommendations use only freshly computed results. The EDA weekly matched comparison is descriptive, not a causal promotion effect.
