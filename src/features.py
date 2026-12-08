import json
import numpy as np
import pandas as pd
from .config import WORK, REPORTS, IDS, EVENTS, HORIZON
from .data import load, split_indices, week_index

CALENDAR = ['wday','month','year','day_of_month','day_of_year','quarter','is_weekend','is_month_start','is_month_end']
PRICE = ['sell_price','price_change_flag','price_drop_flag','price_change_pct','price_vs_4w_avg','days_since_price_change']
EVENT = ['is_event','snap_active']+[f'{x}_idx' for x in EVENTS]
HISTORY = [f'lag_{k}' for k in (28,35,42,56)]+['roll_mean_7_lag_28','roll_mean_28_lag_28','roll_std_28_lag_28','roll_max_28_lag_28','zero_share_28_lag_28','nonzero_count_28_lag_28','days_since_last_sale']
HIERARCHY = ['cat_store_mean_28_lag_28','dept_store_mean_28_lag_28','cat_mean_28_lag_28']
IDENTIFIERS = [f'{x}_idx' for x in IDS]
CATEGORICAL = IDENTIFIERS+[f'{x}_idx' for x in EVENTS]
GROUPS = {'calendar':CALENDAR,'sales_history':HISTORY,'identifiers':IDENTIFIERS,'price':PRICE,'events_snap':EVENT,'hierarchy':HIERARCHY}
BASE = CALENDAR+HISTORY+IDENTIFIERS
FEATURES = BASE+PRICE+EVENT+HIERARCHY
assert len(FEATURES)==40 and len(set(FEATURES))==40


def rolling_sum(a, end, length):
    """Inclusive window [end-length+1, end], vectorised across series."""
    cs=np.pad(np.cumsum(a,axis=1,dtype=np.float64),((0,0),(1,0)))
    return cs[:,end+1]-cs[:,end-length+1]


def sales_features(a, days):
    end=days-HORIZON
    if days.min()<56:
        raise ValueError('Insufficient history for lagged features')
    a=np.asarray(a,dtype=np.float32)
    out={f'lag_{k}':a[:,days-k] for k in (28,35,42,56)}
    avg=rolling_sum(a,end,28)/28
    var=np.maximum(rolling_sum(a*a,end,28)/28-avg*avg,0)
    n=rolling_sum(a>0,end,28)
    last=np.maximum.accumulate(np.where(a>0,np.arange(a.shape[1]),-1),axis=1)[:,end]
    out.update({'roll_mean_7_lag_28':rolling_sum(a,end,7)/7,'roll_mean_28_lag_28':avg,
                'roll_std_28_lag_28':np.sqrt(var),'roll_max_28_lag_28':np.maximum.reduce([a[:,end-k] for k in range(28)]),
                'zero_share_28_lag_28':1-n/28,'nonzero_count_28_lag_28':n,
                'days_since_last_sale':np.where(last>=0,end-last,np.nan)})
    return out


def price_features(p, widx, days):
    p=np.asarray(p,dtype=np.float32)
    prev=np.pad(p[:,:-1],((0,0),(1,0)),constant_values=np.nan)
    known=np.isfinite(p)&np.isfinite(prev)
    change=np.where(known,(p-prev)/prev,np.nan)
    flag=np.where(known,np.abs(change)>1e-6,np.nan)
    drop=np.where(known,change< -1e-6,np.nan)
    prior=np.full_like(p,np.nan)
    if p.shape[1]>4:
        prior[:,4:]=(p[:,:-4]+p[:,1:-3]+p[:,2:-2]+p[:,3:-1])/4
    ratio=p/prior
    # A change is defined relative to the immediately preceding calendar week.
    # Missing weeks reset the observed price-change history.
    last=np.maximum.accumulate(np.where(flag==1,np.arange(p.shape[1]),-1),axis=1)
    gap=np.maximum.accumulate(np.where(~known,np.arange(p.shape[1]),-1),axis=1)
    wi=widx[days]
    starts=np.searchsorted(widx,np.arange(p.shape[1]))
    last=last[:,wi]; gap=gap[:,wi]
    since=np.where((last>=0)&(last>gap),days-starts[np.maximum(last,0)],np.nan)
    return {'sell_price':p[:,wi],'price_change_flag':flag[:,wi],'price_drop_flag':drop[:,wi],
            'price_change_pct':100*change[:,wi],'price_vs_4w_avg':ratio[:,wi], 'days_since_price_change':since}


def hierarchy_features(meta,y,days):
    result={}
    for name,keys in zip(HIERARCHY,[['cat_id','store_id'],['dept_id','store_id'],['cat_id']]):
        groups=meta.groupby(keys,sort=True).ngroup().to_numpy()
        values=[]
        for group in range(groups.max()+1):
            mean=y[groups==group].mean(axis=0,dtype=np.float64)[None,:]
            values.append((rolling_sum(mean,days-HORIZON,28)/28)[0])
        result[name]=(groups,np.asarray(values,dtype=np.float32))
    return result


def build(work=WORK,reports=REPORTS):
    meta,cal,y,weekly,info=load(work)
    (work/'feature_schema.json').unlink(missing_ok=True)
    (reports/'selected_model.json').unlink(missing_ok=True)
    (reports/'analysis_run.json').unlink(missing_ok=True)
    splits=split_indices(cal,info['settings']['train_days'])
    days=np.concatenate(list(splits.values()))
    widx=week_index(cal)
    hi=hierarchy_features(meta,y,days)
    d=cal.date.dt
    date_values={'wday':d.dayofweek+1,'month':d.month,'year':d.year,'day_of_month':d.day,
                 'day_of_year':d.dayofyear,'quarter':d.quarter,'is_weekend':d.dayofweek>=5,
                 'is_month_start':d.is_month_start,'is_month_end':d.is_month_end,
                 'is_event':cal[['event_name_1','event_name_2']].notna().any(axis=1)}
    vocab={}
    for name in EVENTS:
        codes,levels=pd.factorize(cal[name].fillna('None'),sort=True)
        date_values[f'{name}_idx']=codes;vocab[f'{name}_idx']=levels.tolist()
    id_values={}
    for name in IDS:
        codes,levels=pd.factorize(meta[name],sort=True)
        id_values[f'{name}_idx']=codes;vocab[f'{name}_idx']=levels.tolist()
    # Only known calendar attributes and metadata are encoded; no target encoding.
    arrays={s:np.lib.format.open_memmap(work/f'X_{s}.npy',mode='w+',dtype='float32',shape=(len(meta)*len(ds),len(FEATURES))) for s,ds in splits.items()}
    for start in range(0,len(meta),128):
        stop=min(start+128,len(meta)); shape=(stop-start,len(days))
        f=sales_features(y[start:stop],days)
        f.update(price_features(weekly[start:stop],widx,days))
        for name,vals in date_values.items():
            f[name]=np.broadcast_to(np.asarray(vals)[days],shape)
        for name,vals in id_values.items():
            f[name]=np.broadcast_to(vals[start:stop,None],shape)
        f['snap_active']=np.stack([cal[f'snap_{s}'].to_numpy()[days] for s in meta.state_id.iloc[start:stop]])
        for name,(group,vals) in hi.items():
            f[name]=vals[group[start:stop]]
        block=np.stack([f[name] for name in FEATURES],axis=-1).astype(np.float32)
        pos=0
        for s,ds in splits.items():
            n=len(ds);arrays[s][start*n:stop*n]=block[:,pos:pos+n,:].reshape(-1,len(FEATURES));pos+=n
    for array in arrays.values():
        array.flush()
    del arrays
    summary=[]
    for s,ds in splits.items():
        np.save(work/f'y_{s}.npy',np.asarray(y[:,ds]).reshape(-1))
        summary.append({'split':s,'start':str(cal.date.iloc[ds[0]].date()),'end':str(cal.date.iloc[ds[-1]].date()),'days':len(ds),'rows':len(meta)*len(ds),'features':len(FEATURES)})
    pd.DataFrame(summary).to_csv(reports/'feature_splits.csv',index=False)
    pd.DataFrame([{'group':g,'feature':f,'categorical':f in CATEGORICAL} for g,fs in GROUPS.items() for f in fs]).to_csv(reports/'feature_dictionary.csv',index=False)
    (work/'feature_schema.json').write_text(json.dumps({'features':FEATURES,'categories':vocab,'profile':info['profile'],'run_id':info['run_id']},indent=2),encoding='utf8')
    return pd.DataFrame(summary)


def load_split(split,work=WORK):
    return np.load(work/f'X_{split}.npy',mmap_mode='r'),np.load(work/f'y_{split}.npy',mmap_mode='r')
