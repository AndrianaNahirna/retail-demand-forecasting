import gc
import json
from time import perf_counter
import numpy as np
import pandas as pd
import lightgbm as lgb
from .config import WORK, REPORTS, ARTIFACTS, SEED
from .data import load, split_indices
from .features import FEATURES, BASE, PRICE, EVENT, HIERARCHY, CATEGORICAL, load_split, GROUPS
from .metrics import score
from .metrics import rmsse_scales


def candidates(extended=False):
    specs=[('LGBM Base L2',BASE,'regression'),('LGBM + Price L2',BASE+PRICE,'regression')]
    if extended:
        specs.extend([('LGBM + Events L2',BASE+EVENT,'regression'),('LGBM + Hierarchy L2',BASE+HIERARCHY,'regression')])
    specs.extend([('LGBM Full L2',FEATURES,'regression'),('LGBM Full Poisson',FEATURES,'poisson'),('LGBM Full Tweedie 1.3',FEATURES,'tweedie')])
    if extended:
        specs.append(('LGBM Full Tweedie 1.1',FEATURES,'tweedie'))
    return specs


def fit_models(work=WORK,reports=REPORTS,artifacts=ARTIFACTS,rounds_override=None):
    meta,cal,y,weekly,info=load(work)
    schema_path=work/'feature_schema.json'
    if not schema_path.exists() or json.loads(schema_path.read_text())['run_id']!=info['run_id']:
        raise ValueError('Run notebook 03 after preparing data')
    (reports/'selected_model.json').unlink(missing_ok=True)
    (reports/'analysis_run.json').unlink(missing_ok=True)
    ds=split_indices(cal,info['settings']['train_days']);n=len(meta)
    Xtr,ytr=load_split('train',work);Xv,yv=load_split('validation',work);Xt,yt=load_split('test',work)
    val_scale=rmsse_scales(y[:,:ds['validation'][0]])
    test_scale=rmsse_scales(y[:,:ds['test'][0]])
    artifacts.mkdir(parents=True,exist_ok=True)
    rows=[];preds={};val_preds={};gains={}; best_iters={}
    def collect(name,v,t,seconds=0,iteration=0):
        v=np.maximum(np.asarray(v,dtype=np.float32),0);t=np.maximum(np.asarray(t,dtype=np.float32),0)
        val_preds[name]=v;preds[name]=t
        for split,actual,p,scale in [('validation',yv,v,val_scale),('test',yt,t,test_scale)]:
            rows.append({'model':name,'split':split,'fit_seconds':seconds,'best_iteration':iteration,
                         **score(actual.reshape(n,-1),p.reshape(n,-1),scale)})
    for name,col in [('Seasonal Naive 28','lag_28'),('Historical Mean 28','roll_mean_28_lag_28')]:
        j=FEATURES.index(col);collect(name,Xv[:,j],Xt[:,j])
    # Same model settings for feature ablations. The best candidate is chosen on validation RMSE only.
    for name,cols,objective in candidates(info['settings']['extended']):
        print(f'Training {name}',flush=True)
        ix=[FEATURES.index(c) for c in cols]
        # Column selection copies only the features needed by this model. Release each matrix after fitting.
        cat=[c for c in cols if c in CATEGORICAL]
        params={'objective':objective,'metric':'rmse','learning_rate':.05,'num_leaves':127,
                'max_depth':12,'min_data_in_leaf':100,'feature_fraction':.85,'max_bin':63,
                'seed':SEED,'feature_fraction_seed':SEED,'data_random_seed':SEED,
                'num_threads':min(4,__import__('os').cpu_count() or 1),'verbosity':-1,
                'deterministic':True,'force_col_wise':True}
        if objective=='tweedie': params['tweedie_variance_power']=1.1 if name.endswith('1.1') else 1.3
        start=perf_counter()
        train=lgb.Dataset(np.ascontiguousarray(Xtr[:,ix]),label=ytr,feature_name=cols,categorical_feature=cat)
        valid=lgb.Dataset(np.ascontiguousarray(Xv[:,ix]),label=yv,reference=train,feature_name=cols,categorical_feature=cat)
        rounds=rounds_override or info['settings']['rounds']
        model=lgb.train(params,train,num_boost_round=rounds,valid_sets=[valid],valid_names=['validation'],
                        callbacks=[lgb.early_stopping(min(50,max(3,rounds//4)),verbose=False),lgb.log_evaluation(0)])
        elapsed=perf_counter()-start
        it=model.best_iteration or rounds
        v=model.predict(np.ascontiguousarray(Xv[:,ix]),num_iteration=it)
        t=model.predict(np.ascontiguousarray(Xt[:,ix]),num_iteration=it)
        collect(name,v,t,elapsed,it)
        gains[name]=pd.DataFrame({'feature':cols,'gain':model.feature_importance(importance_type='gain',iteration=it)})
        best_iters[name]=it
        artifacts.mkdir(parents=True, exist_ok=True)
        model_path = artifacts / (name.lower().replace(" ", "_").replace("+", "plus") + ".txt")
        model_path.write_text(model.model_to_string(num_iteration=it), encoding="utf-8")
        del model,train,valid,v,t
        gc.collect()
        print(f'  validation RMSE: {rows[-2]["rmse"]:.4f}; iterations: {it}',flush=True)
    metrics=pd.DataFrame(rows)
    best=metrics.loc[metrics.split.eq('validation')].sort_values(['rmse','model']).iloc[0].model
    metrics['selected_on_validation']=metrics.model.eq(best)
    metrics.to_csv(reports/'model_metrics.csv',index=False)
    for split,ps,actual in [('validation',val_preds,yv),('test',preds,yt)]:
        d=ds[split]; data=pd.DataFrame({'series_id':np.repeat(meta.series_id.to_numpy(),len(d)),
                'date':np.tile(cal.date.iloc[d].to_numpy(),n),'actual':actual})
        for name,p in ps.items():data[name]=p
        data.to_csv(reports/f'predictions_{split}.csv.gz',index=False,compression='gzip')
    gain=gains.get(best,pd.DataFrame(columns=['feature','gain'])).copy()
    gain['group']=gain.feature.map({f:g for g,fs in GROUPS.items() for f in fs})
    gain['gain_pct']=100*gain.gain/gain.gain.sum() if gain.gain.sum()>0 else 0.
    gain.sort_values('gain',ascending=False).to_csv(reports/'feature_importance.csv',index=False)
    (reports/'selected_model.json').write_text(json.dumps({'model':best,'selection':'lowest validation RMSE','profile':info['profile'],'run_id':info['run_id'],'lightgbm_version':lgb.__version__},indent=2),encoding='utf8')
    return metrics
