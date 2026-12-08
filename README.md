
# Retail Demand Forecasting & Marketing Analytics

An end-to-end retail analytics and demand forecasting project based on my MSc thesis at Lviv Polytechnic National University (2026).

This project uses historical Walmart M5 data to investigate retail sales patterns, pricing associations, seasonal demand and forecasting performance. It combines large-scale data processing, exploratory data analysis, machine learning and business intelligence to support retail planning and decision-making.

**Python · pandas · NumPy · LightGBM · SQL (SQLite) · Matplotlib · TreeSHAP · Jupyter**

---

## Key Results

| Metric | Result |
| --- | ---: |
| Historical observations analysed | 58,327,370 |
| Item–store time series | 30,490 |
| Unique products | 3,049 |
| Retail stores | 10 |
| Engineered features | 40 |
| Evaluated model configurations | 7 |
| Forecast horizon | 28 days |
| Test RMSE improvement vs seasonal naive | 24.08% |
| Test RMSE improvement vs historical mean | 6.30% |
| Network-level daily WAPE | 3.21% |
| Total 28-day sales deviation | -0.32% |

**Selected model: LightGBM with Tweedie objective (variance power = 1.3).**

The selected model achieved a test RMSE of **2.1536**, MAE of **1.0530** and R² of **0.6408** at the daily item–store level.

Forecast accuracy improved substantially after temporal and hierarchical aggregation, demonstrating the potential value of the model for aggregate retail planning.

![Actual vs forecast](reports/actual_vs_forecast.png)

---

## Business Problem

Retail businesses need reliable sales forecasts to support inventory planning, purchasing, replenishment and resource allocation.

However, forecasting individual product sales is challenging due to intermittent demand, seasonal fluctuations, price changes and differences between stores and product categories.

This project investigates five key business questions:

1. How do sales patterns vary across time, stores and product categories?
2. How are weekly price changes, calendar events and SNAP activity associated with sales?
3. Can machine learning outperform traditional historical forecasting baselines?
4. At which temporal and hierarchical levels are forecasts most reliable?
5. Which factors contribute most to predictions, and which business segments require additional monitoring?

---

## Key Business Insights

### Sales patterns and seasonality

- Retail sales demonstrate a long-term upward trend and strong weekly seasonality.
- Saturday and Sunday have the highest average daily sales.
- FOODS is the largest product category by unit sales.
- Demand patterns differ substantially across products and stores.

![Historical sales trend](reports/sales_trend.png)

![Sales by product category](reports/category_trends.png)

![Weekly seasonality](reports/weekday_sales.png)

### Demand segmentation

Products were classified using the Syntetos–Boylan demand classification framework based on Average Demand Interval (ADI) and squared Coefficient of Variation (CV²).

| Demand type | Time series | Share |
| --- | ---: | ---: |
| Intermittent | 22,201 | 72.81% |
| Lumpy | 5,548 | 18.20% |
| Smooth | 1,885 | 6.18% |
| Erratic | 856 | 2.81% |

More than 91% of item–store time series exhibit intermittent or lumpy demand, highlighting the challenges of daily product-level forecasting.

![Demand segmentation](reports/demand_segments.png)

### Pricing and marketing analytics

Weekly price changes were analysed by comparing the same item and store across consecutive full weeks.

| Price condition | Weekly pairs | Change in total units |
| --- | ---: | ---: |
| Price decrease | 31,785 | +25.91% |
| Price increase | 42,602 | +15.15% |
| Unchanged price | 6,217,914 | -0.26% |

![Price associations](reports/price_association.png)

Price-enabled LightGBM reduced test RMSE by **15.70%** relative to the base LightGBM model within the price-decrease segment.

The full Tweedie model achieved a **37.59%** lower RMSE than the base model within the same segment. This improvement reflects changes in both the feature set and the learning objective.

These findings suggest that pricing information may provide additional predictive value under changing price conditions, even when its contribution to overall forecast accuracy is relatively small.

Price changes are not verified promotions, and these observational comparisons do not establish causal effects or price elasticity.

### Calendar events and SNAP

Sales were generally higher on SNAP-active days across California, Texas and Wisconsin, including after descriptive normalisation by state, month and weekday.

Wisconsin exhibited the largest relative difference between active and inactive SNAP days.

Calendar-event associations varied and should not be interpreted as causal marketing effects.

![Calendar and SNAP associations](reports/calendar_associations.png)

---

## Dataset

**Source:** [M5 Forecasting – Accuracy (Kaggle)](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

The dataset contains historical sales information from Walmart stores in the United States.

| Attribute | Description |
| --- | --- |
| Observation period | 29 January 2011 – 24 April 2016 |
| Historical days | 1,913 |
| Products | 3,049 |
| Stores | 10 |
| States | California, Texas, Wisconsin |
| Product categories | FOODS, HOUSEHOLD, HOBBIES |
| Item–store combinations | 30,490 |
| Daily panel observations | 58,327,370 |

Three source tables are used:

| File | Content |
| --- | --- |
| `sales_train_validation.csv` | Historical daily unit sales |
| `calendar.csv` | Dates, calendar events and SNAP indicators |
| `sell_prices.csv` | Weekly product prices by store |

### Data quality

The data preparation pipeline validates:

- Primary keys and duplicate records.
- Non-negative sales quantities.
- Valid selling prices.
- Calendar coverage and chronological consistency.
- Missing price information.
- Alignment between sales, calendar and pricing data.

A total of **12,299,413 observations (21.09%)** have no matched weekly price. None of these observations contain positive sales.

Missing prices and zero-sales observations are retained to preserve the complete daily time index. Missing price information is not treated as definitive evidence of a stockout.

To reduce memory consumption, the implementation stores sales as a compact daily matrix with aligned weekly prices rather than materialising the complete long-format panel.

---

## Project Workflow

1. Data ingestion and quality assessment.
2. Exploratory data analysis.
3. Demand segmentation and marketing analytics.
4. Time-series feature engineering.
5. Baseline forecasting.
6. LightGBM training and validation-based model selection.
7. Holdout evaluation and error analysis.
8. Feature importance and TreeSHAP interpretation.
9. SQL reporting and Power BI-ready data export.
10. Business recommendations and reproducible documentation.

---

## Feature Engineering

A total of **40 forecasting features** were engineered across six groups.

| Feature group | Count | Examples |
| --- | ---: | --- |
| Historical sales | 11 | Sales lags, rolling means, standard deviation, zero-sales share |
| Calendar | 9 | Weekday, month, quarter, weekend indicators |
| Pricing | 6 | Selling price, price changes, historical price ratios |
| Events and SNAP | 6 | Calendar events, event types and SNAP activity |
| Identifiers | 5 | Product, department, category, store and state |
| Hierarchical statistics | 3 | Historical category and department sales statistics |
| **Total** | **40** | |

Historical sales features include:

- `lag_28`, `lag_35`, `lag_42`, `lag_56`
- `roll_mean_7_lag_28`
- `roll_mean_28_lag_28`
- `roll_std_28_lag_28`
- `roll_max_28_lag_28`
- `zero_share_28_lag_28`
- `nonzero_count_28_lag_28`
- `days_since_last_sale`

### Data leakage prevention

All sales-based features use information available at least 28 days before the target date. This allows the model to generate a fixed-origin 28-day forecast without using actual sales from within the forecast window.

Temporal availability checks are implemented for both validation and test periods.

Future calendar information and forecast-date prices are assumed to be known at the forecast origin. If future prices are unavailable, operational forecasting would require price scenarios or separate price forecasts.

---

## Experimental Design

### Chronological data split

The reported results use the `portfolio` execution profile with all 30,490 item–store time series.

| Split | Start | End | Days | Observations |
| --- | --- | --- | ---: | ---: |
| Training | 2 Sep 2015 | 28 Feb 2016 | 180 | 5,488,200 |
| Validation | 29 Feb 2016 | 27 Mar 2016 | 28 | 853,720 |
| Test | 28 Mar 2016 | 24 Apr 2016 | 28 | 853,720 |
| **Total** | | | **236** | **7,195,640** |

The validation set is used for early stopping and model selection. The test set is reserved for final evaluation.

Validation and test use separate forecast origins. Observed validation-period sales are available as historical inputs at the test forecast origin, but the fitted model is not retrained on validation labels.

### Models

Two historical baselines and five LightGBM configurations are evaluated.

| Model | Purpose |
| --- | --- |
| Seasonal Naive 28 | Seasonal historical benchmark |
| Historical Mean 28 | Moving-average benchmark |
| LightGBM Base L2 | Historical sales, calendar and identifier features |
| LightGBM + Price L2 | Additional price features |
| LightGBM Full L2 | Complete feature set |
| LightGBM Full Poisson | Alternative objective for non-negative sales |
| LightGBM Full Tweedie 1.3 | Alternative objective for zero-heavy, non-negative sales |

### Evaluation metrics

- **RMSE:** Root Mean Squared Error.
- **MAE:** Mean Absolute Error.
- **WAPE:** Weighted Absolute Percentage Error.
- **R²:** Coefficient of Determination.
- **RMSSE:** Root Mean Squared Scaled Error.
- **Bias:** Mean signed forecast error.

Model selection is based exclusively on validation RMSE.

---

## Forecasting Results

### Model comparison

| Model | Validation RMSE | Test RMSE | Test MAE | Test WAPE | Test RMSSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LightGBM Full Tweedie 1.3** | **2.2849** | 2.1536 | **1.0530** | **75.95%** | **0.7491** |
| LightGBM Full L2 | 2.2883 | **2.1473** | 1.0658 | 76.87% | 0.7535 |
| LightGBM + Price L2 | 2.2894 | 2.1533 | 1.0672 | 76.98% | 0.7523 |
| LightGBM Base L2 | 2.3000 | 2.1561 | 1.0762 | 77.63% | 0.7619 |
| LightGBM Full Poisson | 2.3222 | 2.1803 | 1.0786 | 77.79% | 0.7628 |
| Historical Mean 28 | 2.3919 | 2.2984 | 1.0711 | 77.25% | 0.7552 |
| Seasonal Naive 28 | 2.9675 | 2.8365 | 1.2580 | 90.74% | 1.0059 |

LightGBM Full Tweedie 1.3 was selected because it achieved the lowest validation RMSE. Although Full L2 achieved a slightly lower test RMSE, the selected Tweedie model achieved the best test MAE, WAPE and RMSSE.

The model selection decision was not changed after observing test results.

![Model comparison](reports/model_comparison.png)

### Improvement over historical baselines

| Baseline | Test RMSE improvement |
| --- | ---: |
| Seasonal Naive 28 | 24.08% |
| Historical Mean 28 | 6.30% |

The historical mean baseline provides a relatively strong benchmark, demonstrating the importance of comparing machine learning against multiple simple forecasting methods.

### Feature ablation and objective comparison

| Configuration | Validation RMSE |
| --- | ---: |
| Base L2 | 2.3000 |
| Base + Price L2 | 2.2894 |
| Full L2 | 2.2883 |
| Full Tweedie 1.3 | 2.2849 |

Adding price features improved validation RMSE by approximately 0.46%. Adding calendar-event, SNAP and hierarchy features provided a smaller additional improvement.

The full Tweedie configuration achieved an overall validation RMSE improvement of approximately 0.66% relative to the base LightGBM model.

These improvements are descriptive; statistical significance has not been established.

---

## Temporal and Hierarchical Evaluation

Forecast performance was evaluated at multiple planning levels to investigate how error changes when predictions are aggregated across time, products and stores.

### Temporal aggregation

| Cumulative forecast period | WAPE | R² |
| --- | ---: | ---: |
| First day | 81.92% | 0.542 |
| First 7 days | 41.84% | 0.813 |
| First 14 days | 35.22% | 0.846 |
| First 21 days | 32.46% | 0.866 |
| Full 28 days | 30.23% | 0.887 |

These results represent cumulative sums of the same 28-day forecast, rather than independently trained forecasting horizons.

### Hierarchical aggregation

A bottom-up approach aggregates item–store predictions to higher retail planning levels.

| Daily aggregation level | Time series | WAPE | R² |
| --- | ---: | ---: | ---: |
| Item–store | 30,490 | 75.95% | 0.641 |
| Item | 3,049 | 33.30% | 0.876 |
| Store | 10 | 5.74% | 0.932 |
| Category | 3 | 4.36% | 0.992 |
| State | 3 | 4.23% | 0.950 |
| Total network | 1 | 3.21% | 0.923 |

![Temporal and hierarchical aggregation](reports/aggregation.png)

The model is substantially more accurate at aggregate planning levels, partly because positive and negative item-level errors offset one another.

### Total sales forecast

| Metric | Result |
| --- | ---: |
| Actual units sold | 1,183,626 |
| Forecast units | 1,179,793 |
| Net forecast deviation | -3,833 units |
| Relative net deviation | -0.32% |

The relatively small net deviation should not be interpreted as 99.68% item-level forecast accuracy.

---

## Segment-Level Error Analysis

### Forecast accuracy by demand type

| Demand type | Time series | Test WAPE | Test RMSE |
| --- | ---: | ---: | ---: |
| Smooth | 1,885 | 45.30% | 4.377 |
| Erratic | 856 | 65.81% | 4.969 |
| Lumpy | 5,548 | 86.60% | 2.997 |
| Intermittent | 22,201 | 92.34% | 1.244 |

![Forecast error by demand type](reports/demand_type_error.png)

Smooth demand has the lowest relative error, while intermittent demand remains particularly challenging. Absolute and relative error metrics should be interpreted together because sales volumes differ across demand segments.

### Forecast accuracy by price condition

| Price condition | Base L2 RMSE | + Price L2 RMSE | Full Tweedie RMSE |
| --- | ---: | ---: | ---: |
| Price decrease | 3.440 | 2.900 | **2.147** |
| Price increase | 3.592 | **3.413** | 3.505 |
| Unchanged | 2.146 | 2.146 | 2.148 |

![Price-condition forecast errors](reports/price_condition_error.png)

Price-enabled forecasting models demonstrate additional value during price changes, particularly price decreases.

However, price-change observations account for only approximately 0.58% of test records, limiting the generalisability of these segment-level findings.

### Forecast accuracy by category

| Product category | Actual units | Item–store daily WAPE |
| --- | ---: | ---: |
| FOODS | 790,932 | 69.24% |
| HOUSEHOLD | 281,920 | 83.41% |
| HOBBIES | 110,774 | 104.92% |

Additional store-level and product-level error reports identify high-error segments for further review.

WAPE can exceed 100% when absolute forecast errors exceed the total observed sales volume.

---

## Model Explainability

Two complementary methods are used to investigate which features contribute most to the selected LightGBM model:

- Gain-based feature importance.
- TreeSHAP contributions.

Historical sales features account for approximately 82% of total model gain.

![Feature importance](reports/feature_importance.png)

### Most influential features

| Feature | Mean absolute TreeSHAP contribution |
| --- | ---: |
| `roll_mean_28_lag_28` | 0.587 |
| `item_id_idx` | 0.269 |
| `roll_mean_7_lag_28` | 0.099 |
| `wday` | 0.085 |
| `dept_id_idx` | 0.079 |
| `roll_std_28_lag_28` | 0.074 |
| `dept_store_mean_28_lag_28` | 0.067 |
| `days_since_last_sale` | 0.066 |

![TreeSHAP summary](reports/shap_summary.png)

Both methods identify historical rolling sales averages and product identity as the most influential predictors.

TreeSHAP is calculated on a reproducible sample of 1,000 validation observations. Contributions are expressed on the raw model-score scale for the Tweedie objective.

Feature importance describes model behaviour and does not establish causal relationships.

---

## Business Recommendations

### 1. Use aggregate forecasts for retail planning

Network, state, store and category forecasts demonstrate substantially lower relative errors than individual item–store predictions.

These forecasts may support aggregate purchasing, regional distribution and sales planning.

### 2. Apply additional controls to intermittent demand

Intermittent and lumpy demand represent more than 91% of the item–store time series.

These segments should be monitored separately and may benefit from specialised forecasting methods or more conservative replenishment policies.

### 3. Incorporate planned price changes

Pricing features provide additional predictive information, particularly within price-change segments.

Retail planners should make future pricing schedules available to forecasting systems where possible.

### 4. Prioritise forecast exceptions

Forecast errors should be monitored by store, product category and individual item–store combination.

The project generates a ranked report of the 50 item–store series with the largest absolute cumulative forecast deviations.

### 5. Monitor forecast bias

A small overall forecast bias can conceal substantial underforecasting and overforecasting within individual business segments.

Bias should therefore be monitored at multiple planning levels.

These recommendations are based on a historical forecasting experiment. Operational inventory decisions require additional information about stock availability, lead times, costs and service-level requirements.

---

## SQL Analytics and Power BI Integration

The forecasting pipeline generates structured reporting tables that can be analysed independently of the machine learning model.

SQL reporting is implemented using SQLite and includes:

- Sales and forecast aggregation by store and category.
- Forecast error comparisons.
- Net forecast bias.
- Identification of high-error business segments.
- Comparison of item-level and aggregated forecasting errors.

The Power BI-ready export contains 840 daily store–category observations covering the 28-day test period.

| Field | Description |
| --- | --- |
| `date` | Forecast date |
| `state_id` | State identifier |
| `store_id` | Store identifier |
| `cat_id` | Product category |
| `actual` | Actual units sold |
| `forecast` | Predicted units |
| `baseline` | Seasonal naive forecast |
| `abs_error` | Sum of absolute item-level errors |
| `signed_error` | Net forecast error |
| `baseline_abs_error` | Sum of absolute baseline errors |

Resources:

- [SQL reporting queries](sql/forecast_review.sql)
- [SQL analysis results](reports/sql_store_category_review.csv)
- [Power BI-ready dataset](reports/bi_forecast_daily.csv)
- [Power BI measures and dashboard guide](docs/BI_GUIDE.md)

The project provides prepared data and DAX measure definitions for downstream Power BI reporting, rather than a completed Power BI dashboard.

---

## Repository Structure

| Component | Description |
| --- | --- |
| `data/` | Dataset documentation and local data directory |
| `notebooks/` | Five sequential analytical notebooks |
| `src/` | Reusable Python pipeline modules |
| `reports/` | Generated metrics, figures and business reports |
| `sql/` | SQL reporting queries |
| `docs/` | Execution guide, BI guide and thesis reference |
| `tests/` | Automated synthetic-data pipeline tests |
| `run_all.py` | Command-line execution entry point |
| `requirements.txt` | Python dependencies |

### Jupyter Notebooks

| Notebook | Content |
| --- | --- |
| [01 — Data Preparation](notebooks/01_data_preparation.ipynb) | Data loading, validation, missing values and data quality |
| [02 — Exploratory Data Analysis](notebooks/02_exploratory_data_analysis.ipynb) | Sales trends, seasonality, pricing, SNAP and demand segmentation |
| [03 — Feature Engineering](notebooks/03_feature_engineering.ipynb) | 40 forecasting features, chronological splits and temporal safeguards |
| [04 — Forecasting Models](notebooks/04_forecasting_models.ipynb) | Historical baselines, LightGBM training and validation-based model selection |
| [05 — Evaluation and Business Insights](notebooks/05_evaluation_and_business_insights.ipynb) | Error analysis, aggregation, TreeSHAP, SQL, BI exports and recommendations |

Raw datasets, intermediate work arrays, trained models and row-level prediction files are intentionally excluded from version control.

---

## Reproducibility

### Requirements

- Python 3.11 or 3.12.
- Sufficient RAM and disk space for the selected execution profile.
- Walmart M5 source CSV files.

The reported portfolio results were generated using Python 3.12.4.

### Installation and execution

1. Clone this repository.
2. Download the source CSV files described in [data/README.md](data/README.md).
3. Place the three files inside `data/raw/`.
4. Install dependencies using `python -m pip install -r requirements.txt`.
5. Run automated tests using `python -m unittest discover -s tests -v`.
6. Open and execute the five notebooks in numerical order using the same Python environment.

The execution profile is configured in the first notebook and should remain unchanged throughout the pipeline.

Alternatively, execute the complete analytical pipeline from the repository root:

`python run_all.py --profile portfolio`

The CLI generates reports but does not execute or save notebook outputs.

Notebook 05 regenerates the results-based README automatically. For execution instructions and Colab/Linux guidance, see [docs/RUN_GUIDE.md](docs/RUN_GUIDE.md).

### Execution profiles

| Profile | Dataset coverage | Training window | Purpose |
| --- | --- | --- | --- |
| `quick` | Deterministic sample of approximately 100 products across stores | 120 days | Pipeline verification |
| `portfolio` | All 30,490 item–store series | 180 days | Full-coverage portfolio analysis |
| `extended` | All 30,490 item–store series | 365 days | Additional model and feature experiments |

All profiles use the same historical validation and test dates.

Results from different profiles are not directly comparable when their dataset coverage or training scope differs.

### Testing

Seven automated tests are included to check core pipeline functionality using synthetic data, including temporal feature safeguards and metric calculations.

---

## Project Deliverables

The repository includes the following analytical outputs:

| Deliverable | File |
| --- | --- |
| Detailed business report | [business_summary.md](reports/business_summary.md) |
| Data quality report | [data_quality.csv](reports/data_quality.csv) |
| Feature split summary | [feature_splits.csv](reports/feature_splits.csv) |
| Model comparison | [model_metrics.csv](reports/model_metrics.csv) |
| Temporal evaluation | [temporal_aggregation.csv](reports/temporal_aggregation.csv) |
| Hierarchical evaluation | [hierarchy_metrics.csv](reports/hierarchy_metrics.csv) |
| Demand segment analysis | [demand_type_metrics.csv](reports/demand_type_metrics.csv) |
| Price-condition analysis | [price_condition_metrics.csv](reports/price_condition_metrics.csv) |
| Store-level evaluation | [store_metrics.csv](reports/store_metrics.csv) |
| Category-level evaluation | [category_metrics.csv](reports/category_metrics.csv) |
| Feature importance | [feature_importance.csv](reports/feature_importance.csv) |
| TreeSHAP analysis | [shap_summary.csv](reports/shap_summary.csv) |
| Forecast exceptions | [largest_series_errors.csv](reports/largest_series_errors.csv) |
| Power BI-ready dataset | [bi_forecast_daily.csv](reports/bi_forecast_daily.csv) |
| SQL reporting results | [sql_store_category_review.csv](reports/sql_store_category_review.csv) |

---

## Limitations and Future Improvements

- Observed sales are used as a proxy for realised demand and may not represent unconstrained customer demand.
- The dataset does not contain customer-level behaviour, inventory quantities, costs, profit margins, advertising exposure or confirmed stockout indicators.
- Price changes and calendar associations do not establish causal marketing effects.
- Forecasts assume that future price schedules and calendar information are available.
- Evaluation is based on a single historical test window.
- High item–store errors limit the suitability of the model for fully automated product-level inventory decisions.
- RMSSE is calculated as an unweighted mean across eligible time series, rather than the official M5 competition WRMSSE metric.
- Model performance has not been validated in a live production environment.

Potential extensions include rolling-origin validation, probabilistic forecasting, specialised intermittent-demand models and future price scenario analysis.

---

## Academic Background

This project is a portfolio reimplementation of my MSc thesis at Lviv Polytechnic National University (2026), focused on demand modelling and forecasting using machine learning and marketing-related factors.

The original research used PySpark, Databricks and LightGBM.

This implementation introduces a more compact data processing pipeline, revised missing-price handling, configurable training windows, automated testing, reusable Python modules and business-oriented reporting.

Original thesis results are documented separately in [docs/thesis_reference.md](docs/thesis_reference.md).

This project is not an official M5 competition submission and does not claim exact replication of the original thesis experiments.

---

## Author

**Andriana Nahirna**

MSc — Data Engineering and Analytics  
BSc — Applied Mathematics and Computer Science  
Lviv Polytechnic National University

[GitHub Profile](https://github.com/AndrianaNahirna) · [Other Portfolio Project: Fake News Detection](https://github.com/AndrianaNahirna/fake-news-detection)
