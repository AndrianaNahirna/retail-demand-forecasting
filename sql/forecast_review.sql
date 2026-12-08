-- Table forecast_daily: one row per date, state_id, store_id and cat_id.
-- Import reports/bi_forecast_daily.csv into the database first.
-- Query 1: identify store/category groups with high item-day WAPE.
SELECT store_id, cat_id,
       SUM(actual) AS actual_units,
       SUM(forecast) AS forecast_units,
       100.0 * SUM(abs_error) / NULLIF(SUM(actual), 0) AS item_day_wape_pct,
       100.0 * SUM(ABS(forecast - actual)) / NULLIF(SUM(actual), 0) AS store_category_day_wape_pct,
       SUM(signed_error) AS net_bias_units
FROM forecast_daily
GROUP BY store_id, cat_id
ORDER BY item_day_wape_pct DESC;

-- Query 2: aggregate the network forecast by date before scoring.
WITH network_daily AS (
    SELECT date, SUM(actual) AS actual, SUM(forecast) AS forecast
    FROM forecast_daily
    GROUP BY date
)
SELECT 100.0 * SUM(ABS(forecast - actual)) / NULLIF(SUM(actual), 0) AS network_daily_wape_pct,
       SUM(forecast - actual) AS total_bias_units
FROM network_daily;

-- Query 3: compare the selected model with seasonal naive by state.
SELECT state_id,
       100.0 * SUM(abs_error) / NULLIF(SUM(actual), 0) AS model_wape_pct,
       100.0 * SUM(baseline_abs_error) / NULLIF(SUM(actual), 0) AS baseline_wape_pct
FROM forecast_daily
GROUP BY state_id
ORDER BY state_id;
