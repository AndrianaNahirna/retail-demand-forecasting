# Retail Demand Forecasting & Marketing Analytics

An end-to-end retail analytics and forecasting case study based on my MSc thesis at Lviv Polytechnic National University (2026). It uses the historical Walmart M5 dataset to investigate sales patterns, pricing and calendar associations, and the accuracy of 28-day forecasts at different planning levels.

**Python · NumPy · pandas · LightGBM · Matplotlib · Jupyter · SQL (SQLite)**

## Business questions

1. How do retail sales vary across time, stores and product categories?
2. How are weekly price changes and sales associated, and do price features improve predictive accuracy?
3. Can a global LightGBM model outperform simple historical baselines on a held-out 28-day window?
4. How does forecast error change across product/store hierarchies, cumulative horizons and demand types?
5. Which features contribute most to the selected forecast, and where should planners review errors?

## Data and approach

Source: [M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data). The `sales_train_validation.csv` history has 30,490 item–store series, 3,049 items, 10 stores, three states and 1,913 observed dates (29 Jan 2011–24 Apr 2016), equivalent to 58,327,370 item–store–day observations. This implementation keeps the wide daily matrix and aligned weekly prices instead of materialising a huge long table. It validates keys, missing prices, sales and coverage; retains zero sales and calendar continuity; then builds 40 lagged, calendar, price, identifier and hierarchy features in batches.

| Split | Dates | Role |
|---|---|---|
| Train | Through 28 Feb 2016 (recent window configurable) | Fit models |
| Validation | 29 Feb–27 Mar 2016 | Early stopping and model selection |
| Test | 28 Mar–24 Apr 2016 | Final 28-day evaluation |

Historical sales features use a minimum lag of 28 days, including hierarchy and rolling features. Forecast-date prices are treated as a known schedule; if unknown, production use needs price forecasts or scenarios. The two evaluation windows have different forecast origins. No test labels are used to fit or select models.

## Repository map

| Notebook | Content |
|---|---|
| `01_data_preparation.ipynb` | Data loading, quality checks, split coverage |
| `02_exploratory_data_analysis.ipynb` | Sales trends, weekday/category patterns, price associations and ADI/CV² |
| `03_feature_engineering.ipynb` | 40 features, temporal safeguards, memory-mapped arrays |
| `04_forecasting_models.ipynb` | Naive baselines, LightGBM feature/loss comparisons, validation selection |
| `05_evaluation_and_business_insights.ipynb` | Error analysis, aggregation, feature importance, TreeSHAP, BI exports and report |

`sql/` includes reporting queries and [docs/BI_GUIDE.md](docs/BI_GUIDE.md) defines downstream Power BI measures. `src/` contains reusable functions, `tests/` contains synthetic-data checks, and `reports/` contains generated aggregate results. Raw data, work arrays, model files and row-level predictions are intentionally excluded from version control.

## Reproduce locally

1. Download the three CSV files listed in [data/README.md](data/README.md) and place them in `data/raw/`.
2. Use Python 3.11 or 3.12 and install dependencies: `python -m pip install -r requirements.txt`.
3. Run `python -m unittest discover -s tests -v`.
4. Open notebooks in order with the same kernel and working project. Set the profile in notebook 01 and keep it unchanged throughout the run.

Alternatively, execute `python run_all.py --profile portfolio` from the repository root. The CLI generates reports but does not execute or save notebook outputs. Notebook 05 regenerates this README from actual run outputs. For Colab/Linux see [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).

| Profile | Series | Training window | Main purpose |
|---|---|---|---|
| `quick` | Deterministic category-stratified sample of ~100 item IDs across stores | 120 days | Smoke run; not full results |
| `portfolio` (default) | All 30,490 series on complete M5 data | 180 days | Full coverage, moderate training scope |
| `extended` | All series | 365 days | Additional feature ablations and loss comparison; higher RAM/runtime |

All profiles use the same historical validation/test dates; results are not directly comparable across different sample scopes. The full profiles require substantial RAM and disk space. If resource-limited, use `quick` first, clearly label the sample, and never present its metrics as full-panel results. The repository is not an official M5 competition submission.

## Original thesis versus this implementation

The original thesis used PySpark/Databricks and LightGBM, with a final Tweedie 1.3 model. Historical thesis results are documented separately in [docs/thesis_reference.md](docs/thesis_reference.md). This new implementation changes the storage, price-gap policy, training window and metric details. Newly calculated results are reported below only after running the code.

## Limitations

Observed sales are not unrestricted demand, and price decreases are not verified promotions. M5 contains no customer-level records, stock quantities, costs, margin, advertising exposure or confirmed stockout flags. Associations and model importance are not causal effects. Forecasts are evaluated on a single historical holdout; external validity is untested. RMSSE is an unweighted mean across eligible series, not official WRMSSE.
