import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .config import WORK, REPORTS, ARTIFACTS, TRAIN_END
from .data import load, split_indices
from .features import FEATURES, load_split
from .metrics import regression_metrics, rmsse_scales, score
from .eda import demand_types
from .plotting import style, save, BLUE, TEAL, ORANGE, GRAY


def breakdown(frame, keys, pred='forecast'):
    """Evaluate after selecting the relevant subset, not by averaging daily percentages."""
    rows=[]
    for key, g in frame.groupby(keys,dropna=False,observed=True):
        key=key if isinstance(key,tuple) else (key,)
        rows.append({**dict(zip(keys,key)),**regression_metrics(g.actual,g[pred])})
    return pd.DataFrame(rows)


def evaluate(work=WORK,reports=REPORTS,artifacts=ARTIFACTS):
    style()
    meta,cal,y,weekly,info=load(work)
    splits=split_indices(cal,info['settings']['train_days']);days=splits['test'];n=len(meta)
    decision=json.loads((reports/'selected_model.json').read_text())
    if decision['run_id']!=info['run_id']:
        raise ValueError('Reports belong to another profile; rerun modelling')
    (reports/'analysis_run.json').unlink(missing_ok=True)
    best=decision['model'];metrics=pd.read_csv(reports/'model_metrics.csv')
    p=pd.read_csv(reports/'predictions_test.csv.gz',parse_dates=['date'])
    expected_ids=np.repeat(meta.series_id.to_numpy(),len(days))
    expected_dates=np.tile(cal.date.iloc[days].to_numpy(),n)
    if not (np.array_equal(p.series_id,expected_ids) and np.array_equal(p.date.to_numpy(),expected_dates) and np.array_equal(p.actual,np.asarray(y[:,days]).reshape(-1))):
        raise ValueError('Test predictions and source records are not aligned')
    if not np.isfinite(p[best]).all() or (p[best]<0).any():
        raise ValueError('Invalid predictions')
    frame=p[['series_id','date','actual',best]].rename(columns={best:'forecast'}).merge(meta,on='series_id',validate='many_to_one')
    frame['baseline']=p['Seasonal Naive 28'].to_numpy()
    actual=frame.actual.to_numpy().reshape(n,-1);pred=frame.forecast.to_numpy().reshape(n,-1)
    # Sum forecasts and actuals separately, then compute errors.
    temporal=[]
    for h in (1,7,14,21,28):
        temporal.append({'horizon_days':h,**regression_metrics(actual[:,:h].sum(axis=1),pred[:,:h].sum(axis=1))})
    temporal=pd.DataFrame(temporal);temporal.to_csv(reports/'temporal_aggregation.csv',index=False)
    levels=[]
    for label,keys in [('Item–store',['series_id']),('Item',['item_id']),('Category',['cat_id']),('Store',['store_id']),('State',['state_id']),('Total',[])]:
        grouped=frame.groupby(keys+['date'],as_index=False)[['actual','forecast','baseline']].sum()
        levels.append({'level':label,'series':grouped[keys].drop_duplicates().shape[0] if keys else 1,**regression_metrics(grouped.actual,grouped.forecast)})
    hierarchy=pd.DataFrame(levels);hierarchy.to_csv(reports/'hierarchy_metrics.csv',index=False)
    history_end=splits['validation'][0]
    segments=pd.concat([meta[['series_id']],demand_types(y,history_end)],axis=1)
    frame=frame.merge(segments[['series_id','demand_type']],on='series_id',validate='many_to_one')
    demand=breakdown(frame,['demand_type']).merge(segments.groupby('demand_type').size().rename('series').reset_index(),on='demand_type')
    demand.to_csv(reports/'demand_type_metrics.csv',index=False)
    Xt,_=load_split('test',work)
    change=Xt[:,FEATURES.index('price_change_pct')];price=Xt[:,FEATURES.index('sell_price')]
    frame['price_condition']=np.select([~np.isfinite(price),~np.isfinite(change),change< -1e-5,change>1e-5],['No price','Unknown prior price','Price decrease','Price increase'],default='Unchanged')
    prices=[]
    for model in ['LGBM Base L2','LGBM + Price L2',best]:
        if model in [x['model'] for x in prices]: continue
        for condition,g in frame.groupby('price_condition'):
            ids=g.index.to_numpy()
            prices.append({'model':model,'price_condition':condition,**regression_metrics(g.actual,p.loc[ids,model])})
    price_eval=pd.DataFrame(prices);price_eval.to_csv(reports/'price_condition_metrics.csv',index=False)
    by_store=breakdown(frame,['state_id','store_id']);by_store.to_csv(reports/'store_metrics.csv',index=False)
    by_category=breakdown(frame,['cat_id']);by_category.to_csv(reports/'category_metrics.csv',index=False)
    # Small Power BI-ready table. One row per date × store × category, no raw item-level data.
    bi=frame.assign(abs_error=(frame.actual-frame.forecast).abs(),signed_error=frame.forecast-frame.actual,
                    baseline_abs_error=(frame.actual-frame.baseline).abs())
    bi=bi.groupby(['date','state_id','store_id','cat_id'],as_index=False)[['actual','forecast','baseline','abs_error','signed_error','baseline_abs_error']].sum()
    bi.to_csv(reports/'bi_forecast_daily.csv',index=False)
    daily=frame.groupby('date',as_index=False)[['actual','forecast','baseline']].sum();daily.to_csv(reports/'daily_forecast.csv',index=False)
    daily['horizon_day']=np.arange(1,len(daily)+1)
    horizon=breakdown(frame,['date']);horizon['horizon_day']=np.arange(1,len(horizon)+1);horizon.to_csv(reports/'daily_horizon_metrics.csv',index=False)
    # Rank realised errors to prioritise post-period review, not a stockout prediction.
    review=frame.groupby(['series_id','item_id','store_id','cat_id','demand_type'],as_index=False).agg(actual=('actual','sum'),forecast=('forecast','sum'))
    review['absolute_net_error']=(review.forecast-review.actual).abs()
    review['signed_net_error']=review.forecast-review.actual
    review.nlargest(50,'absolute_net_error').to_csv(reports/'largest_series_errors.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,4.5));ax.plot(daily.date,daily.actual,color=BLUE,lw=2,label='Actual')
    ax.plot(daily.date,daily.forecast,color=TEAL,lw=2,ls='--',label=best);ax.plot(daily.date,daily.baseline,color=GRAY,lw=1.2,label='Seasonal naive')
    ax.set(title='28-day holdout · total retail sales',ylabel='Units sold');ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.14));fig.autofmt_xdate()
    save(fig,'actual_vs_forecast.png',reports)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    axes[0].plot(temporal.horizon_days,temporal.wape_pct,marker='o',color=BLUE);axes[0].set(title='Cumulative forecast error',xlabel='Days aggregated',ylabel='WAPE (%)',xticks=[1,7,14,21,28])
    axes[1].barh(hierarchy.level,hierarchy.wape_pct,color=TEAL);axes[1].invert_yaxis();axes[1].set(title='Error by hierarchy level',xlabel='WAPE (%)')
    save(fig,'aggregation.png',reports)
    test=metrics[metrics.split=='test'].sort_values('rmse',ascending=True)
    fig,ax=plt.subplots(figsize=(10,5));ax.barh(test.model,test.rmse,color=[TEAL if m==best else GRAY for m in test.model]);ax.invert_yaxis()
    ax.set(title='Holdout model comparison · lower RMSE is better',xlabel='RMSE (units)')
    save(fig,'model_comparison.png',reports)
    fig,ax=plt.subplots(figsize=(8,4));ax.barh(demand.demand_type,demand.wape_pct,color=ORANGE);ax.set(title='Forecast error by historical demand pattern',xlabel='WAPE (%)')
    save(fig,'demand_type_error.png',reports)
    fig,ax=plt.subplots(figsize=(10,4.8))
    price_plot=price_eval.pivot(index='price_condition',columns='model',values='rmse')
    price_plot.plot(kind='barh',ax=ax,color=[GRAY,BLUE,TEAL][:len(price_plot.columns)])
    ax.set(title='Forecast error under different weekly price conditions',xlabel='RMSE (units)',ylabel='')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2)
    save(fig,'price_condition_error.png',reports)
    gain=pd.read_csv(reports/'feature_importance.csv')
    if len(gain):
        groups=gain.groupby('group').gain_pct.sum().sort_values()
        fig,axes=plt.subplots(1,2,figsize=(12,5));axes[0].barh(groups.index,groups,color=TEAL);axes[0].set(title='Feature group importance',xlabel='Share of total gain (%)')
        top=gain.nlargest(12,'gain_pct').sort_values('gain_pct');axes[1].barh(top.feature,top.gain_pct,color=BLUE);axes[1].set(title='Top individual features',xlabel='Share of total gain (%)')
        save(fig,'feature_importance.png',reports)
    else:
        (reports/'feature_importance.png').unlink(missing_ok=True)
        (reports/'shap_summary.csv').unlink(missing_ok=True)
        (reports/'shap_summary.png').unlink(missing_ok=True)
    # Native LightGBM TreeSHAP contributions on a fixed, small validation sample.
    # For log-link objectives contributions are on raw model-score scale, not sales units.
    shap_summary=pd.DataFrame()
    if len(gain):
        import lightgbm as lgb
        path=artifacts/(best.lower().replace(' ','_').replace('+','plus')+'.txt')
        booster=lgb.Booster(model_str=path.read_text(encoding="utf-8"));names=booster.feature_name();ix=[FEATURES.index(f) for f in names]
        Xv,_=load_split('validation',work);rng=np.random.default_rng(42);sample=rng.choice(len(Xv),min(1000,len(Xv)),replace=False)
        matrix=np.ascontiguousarray(Xv[np.ix_(sample,ix)])
        contrib=booster.predict(matrix,pred_contrib=True)
        if not np.allclose(contrib.sum(axis=1),booster.predict(matrix,raw_score=True),rtol=1e-5,atol=1e-5):
            raise ValueError('Feature contributions do not reconcile to raw scores')
        shap_summary=pd.DataFrame({'feature':names,'mean_abs_contribution':np.abs(contrib[:,:-1]).mean(axis=0)}).sort_values('mean_abs_contribution',ascending=False)
        shap_summary.to_csv(reports/'shap_summary.csv',index=False)
        top=shap_summary.head(12).sort_values('mean_abs_contribution')
        fig,ax=plt.subplots(figsize=(9,5));ax.barh(top.feature,top.mean_abs_contribution,color=TEAL);ax.set(title='TreeSHAP · validation sample',xlabel='Mean absolute contribution (raw model score)');save(fig,'shap_summary.png',reports)
    import sqlite3
    with sqlite3.connect(':memory:') as db:
        bi.to_sql('forecast_daily',db,index=False)
        sql = """SELECT store_id, cat_id, SUM(actual) AS actual_units,
                  SUM(forecast) AS forecast_units,
                  100.0 * SUM(abs_error) / NULLIF(SUM(actual),0) AS item_day_wape_pct,
                  100.0 * SUM(ABS(forecast-actual)) / NULLIF(SUM(actual),0) AS store_category_day_wape_pct,
                  SUM(signed_error) AS net_bias_units
                  FROM forecast_daily GROUP BY store_id, cat_id
                  ORDER BY item_day_wape_pct DESC"""
        sql_result=pd.read_sql_query(sql,db)
    sql_result.to_csv(reports/'sql_store_category_review.csv',index=False)
    (reports/'analysis_run.json').write_text(json.dumps({'run_id':info['run_id'],'selected_model':best},indent=2),encoding='utf8')
    return {'metrics':metrics,'temporal':temporal,'hierarchy':hierarchy,'demand':demand,'price':price_eval,'store':by_store,'category':by_category,'shap':shap_summary,'selected_model':best,'sql_review':sql_result}
