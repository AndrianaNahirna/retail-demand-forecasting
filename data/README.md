# M5 data

Download the files from the official Kaggle competition: https://www.kaggle.com/competitions/m5-forecasting-accuracy/data . Accept its rules if required. Extract the CSVs, do not rename the columns.

```text
data/raw/
  sales_train_validation.csv
  calendar.csv
  sell_prices.csv
```

Use `sales_train_validation.csv` (d_1 through d_1913), NOT `sales_train_evaluation.csv` (which includes later dates). The model backtests against actuals in the validation sales file, not the competition's unseen forecast horizon. No data is bundled; do not commit source files or local generated arrays. M5 calendar event fields may be missing; that means no recorded event. Weekly price keys are `(store_id, item_id, wm_yr_wk)`; sales keys are `(item_id, store_id)` and calendar keys are `d` / `date`.
