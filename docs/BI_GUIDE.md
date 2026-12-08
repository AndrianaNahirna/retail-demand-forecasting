# BI handoff: forecast monitoring

After notebook 05, import `reports/bi_forecast_daily.csv` into Power BI. Grain: **one row per date × state × store × product category**. Each row contains aggregate actuals, forecasts, baseline forecasts and additive error components calculated at item–store–day grain. Set date type to Date; units/forecasts/error components to Decimal Number (actual can be Whole Number). No original customer records or cost information are available.

Suggested dashboard pages: Overview (actual vs forecast by date, units, WAPE and bias); Store/category diagnostics (matrix and ranked errors); Demand patterns (import `demand_type_metrics.csv` as a separate summary without an arbitrary relationship). WAPE must be calculated from sums, not averaged from percentages.

## DAX measures

Name the imported table `ForecastDaily`.

```dax
Actual Units = SUM(ForecastDaily[actual])
Forecast Units = SUM(ForecastDaily[forecast])
Baseline Units = SUM(ForecastDaily[baseline])
Item Day WAPE = DIVIDE(SUM(ForecastDaily[abs_error]), [Actual Units])
Baseline Item Day WAPE = DIVIDE(SUM(ForecastDaily[baseline_abs_error]), [Actual Units])
Net Bias Units = SUM(ForecastDaily[signed_error])
Relative Bias = DIVIDE([Net Bias Units], [Actual Units])
Store Category Day WAPE = DIVIDE(
    SUMX(ForecastDaily, ABS(ForecastDaily[forecast] - ForecastDaily[actual])),
    [Actual Units]
)
```

Format WAPE and relative bias as percentages. These are different aggregation levels; the first WAPE uses item-day absolute errors, the second uses store/category/day net errors. To calculate network-day WAPE, sum actual and forecast by date first, then take absolute differences. Positive bias means overforecasting. The CSV is designed for BI, not a finished `.pbix` dashboard.

## SQL handoff

Notebook 05 uses Python's built-in SQLite to run the query in `sql/forecast_review.sql` (same logic) and exports `reports/sql_store_category_review.csv`. A database engine is not required for the notebook. For separate SQL practice load the daily export as `forecast_daily` and execute the queries. The metrics are derived from this project's actual backtest.
