import json
import pandas as pd
from .config import ROOT, REPORTS


def table(df,cols=None):
    df=df if cols is None else df[cols]
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:,.3f}'
        return str(x).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])


def write_report(reports=REPORTS,root=ROOT):
    info=json.loads((reports/'run_scope.json').read_text());selection=json.loads((reports/'selected_model.json').read_text());best=selection['model']
    if selection['run_id']!=info['run_id'] or json.loads((reports/'analysis_run.json').read_text())['run_id']!=info['run_id']:
        raise ValueError('Complete the analysis for the current run first')
    m=pd.read_csv(reports/'model_metrics.csv');test=m[m.split=='test'].copy();valid=m[m.split=='validation'].set_index('model')
    test['validation_rmse']=test.model.map(valid.rmse)
    chosen=test.set_index('model').loc[best];base=test.set_index('model').loc['Seasonal Naive 28']
    reduction=100*(base.rmse-chosen.rmse)/base.rmse if base.rmse else float('nan')
    temporal=pd.read_csv(reports/'temporal_aggregation.csv');hierarchy=pd.read_csv(reports/'hierarchy_metrics.csv');demand=pd.read_csv(reports/'demand_type_metrics.csv');price=pd.read_csv(reports/'price_condition_metrics.csv')
    audit=pd.read_csv(reports/'data_quality.csv');features=pd.read_csv(reports/'feature_splits.csv');assoc=pd.read_csv(reports/'price_week_comparison.csv')
    eda=pd.read_csv(reports/'demand_segments.csv');snap=pd.read_csv(reports/'snap_sales.csv');events=pd.read_csv(reports/'event_sales.csv');gain=pd.read_csv(reports/'feature_importance.csv')
    scope=f"Run profile: `{info['profile']}`; {info['selected_series']:,} item–store series, {info['panel_rows']:,} daily observations in the selected historical panel. The model uses {info['settings']['train_days']} recent training days, not necessarily the entire history."
    if info['selected_series']!=info['source_series']:scope+=' This is an item sample, not the full M5 panel.'
    missing=100*audit.missing_price_rows.sum()/audit.rows.sum()
    outcome='lower' if reduction>=0 else 'higher'
    results=f'''## Results from this run

{scope}

**Selected model:** {best} (lowest validation RMSE). Holdout RMSE **{chosen.rmse:.3f}**, MAE **{chosen.mae:.3f}**, WAPE **{chosen.wape_pct:.2f}%**. RMSE is {abs(reduction):.2f}% {outcome} than the seasonal-naive baseline. Bias = {chosen.bias:.3f} units per row (forecast minus actual).

### Model comparison

{table(test.sort_values('validation_rmse'),['model','validation_rmse','rmse','mae','wape_pct','rmsse','bias'])}

![Model comparison](reports/model_comparison.png)

### Forecast at network level

![Actual vs forecast](reports/actual_vs_forecast.png)

### Aggregation and demand patterns

{table(hierarchy,['level','series','rmse','wape_pct','bias'])}

![Aggregation](reports/aggregation.png)

{table(demand,['demand_type','series','rows','wape_pct','rmse','bias'])}

### Data quality and marketing analysis

{missing:.2f}% of panel rows have no matched weekly price. Missing prices and zero sales are retained to preserve a complete daily index. Positive-sales rows with missing price are reported separately; no stockout conclusion is inferred.

![Sales trend](reports/sales_trend.png)

{table(assoc)}

Price changes are observed weekly price differences, not verified promotions or causal estimates of marketing uplift. Calendar and SNAP associations are shown relative to the state/month/weekday mean.

![Calendar associations](reports/calendar_associations.png)

![Price-condition forecast errors](reports/price_condition_error.png)

### Deliverables

- [Detailed business report](reports/business_summary.md)
- [Data quality](reports/data_quality.csv) · [Feature splits](reports/feature_splits.csv) · [All model metrics](reports/model_metrics.csv)
- [Price-condition errors](reports/price_condition_metrics.csv) · [Demand segment errors](reports/demand_type_metrics.csv)
- [BI-ready daily store/category forecast table](reports/bi_forecast_daily.csv) · [SQL review](reports/sql_store_category_review.csv) · [BI measures guide](docs/BI_GUIDE.md)
'''
    if len(gain):results+='\n![Feature importance](reports/feature_importance.png)\n\n![TreeSHAP summary](reports/shap_summary.png)\n\nGain and TreeSHAP describe model behaviour, not causal effects.\n'
    base_text=(root/'docs'/'README_base.md').read_text(encoding='utf8')
    (root/'README.md').write_text(base_text+'\n\n'+results,encoding='utf8')
    note=f'''# Forecasting results and business implications

{scope}

## Executive summary

- {best} was selected on validation RMSE. Test RMSE: {chosen.rmse:.3f}; MAE: {chosen.mae:.3f}; WAPE: {chosen.wape_pct:.2f}%; bias: {chosen.bias:.3f}.
- Relative test RMSE improvement over seasonal naive: {reduction:.2f}% (a negative value means deterioration).
- Cumulative 1-day and 28-day WAPE: {temporal.iloc[0].wape_pct:.2f}% and {temporal.iloc[-1].wape_pct:.2f}%. These are errors on summed forecasts, not separate trained horizons.
- Network-level daily WAPE: {hierarchy.loc[hierarchy.level=='Total','wape_pct'].iloc[0]:.2f}%; item–store daily WAPE: {hierarchy.loc[hierarchy.level=='Item–store','wape_pct'].iloc[0]:.2f}%.

## Data quality and forecast design

{table(audit)}

{table(features)}

Use historical sales as a proxy for realised demand; inventory, stockout and individual customer data are unavailable. Prices and SNAP/calendar schedules for the target dates are assumed known when the forecast is produced. Results are conditional on that assumption. Missing prices are not confirmed stockouts. Sales-based features use only observations at least 28 days before the target date. Validation and test each use a fixed 28-day forecast origin; test uses observed validation-period sales as history, but the fitted model is not retrained on validation labels.

## Model and feature comparisons

{table(test.sort_values('validation_rmse'),['model','validation_rmse','rmse','mae','wape_pct','rmsse','bias','best_iteration','fit_seconds'])}

Feature ablation and loss-function comparisons share the same splits; each model can stop at a different iteration. Select using validation only. RMSSE is the unweighted mean of per-series scaled RMSE, with the scale computed from past sales after first positive sale. Undefined scales are excluded; see coverage in model_metrics.csv. It is not the official weighted M5 competition score.

## Pricing and marketing

{table(assoc)}

{table(price,['model','price_condition','rows','actual_units','rmse','wape_pct'])}

### Calendar and SNAP associations

{table(snap)}

{table(events)}

Relative units divide each state-day total by the corresponding state/month/weekday mean. This descriptive adjustment does not establish causal effects.

Weekly comparisons pair the same item and store across consecutive full weeks. They are observational; seasonal effects, assortment, availability and other factors may confound associations. Compare the base and price-enabled models on the same test slices to assess predictive value, not causal elasticity. WAPE can exceed 100% in low-volume segments.

## Planning and prioritisation

{table(temporal,['horizon_days','rmse','wape_pct','bias'])}

{table(hierarchy,['level','series','rmse','wape_pct','bias'])}

{table(demand,['demand_type','series','rows','rmse','wape_pct','bias'])}

Recommendations: use aggregate forecasts for network/category planning, but inspect item–store error and intermittent demand before inventory decisions. Track bias and large residuals by store and category. Review items with low price visibility and large errors; do not infer inventory requirements without stock, lead-time and service-level data. Treat these results as a historical backtest, not a validated live deployment. Add rolling-origin validation and future price scenarios before operational use.

## Limits and reproducibility

This is a portfolio reimplementation of the 2026 thesis, not an exact replication. Training scope, missing-price policy, hyperparameters, RMSSE definition and optional experiments differ. No claim of realised savings, causal effects, or customer-level behavioural tracking is made. See docs/thesis_reference.md for the separately labelled original results.
'''
    (reports/'business_summary.md').write_text(note,encoding='utf8')
    return note
