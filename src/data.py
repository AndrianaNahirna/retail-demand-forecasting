import json
import platform
import uuid
import numpy as np
import pandas as pd
from .config import RAW, WORK, REPORTS, IDS, EVENTS, SEED, TEST_END, TRAIN_END, VALID_END, settings


def prepare(profile='portfolio', raw=RAW, work=WORK, reports=REPORTS):
    """Read wide M5 sales and align weekly prices without a 58M-row string-heavy join."""
    raw, work, reports = map(type(RAW), (raw, work, reports))
    work.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (work / 'manifest.json').unlink(missing_ok=True)
    (work / 'feature_schema.json').unlink(missing_ok=True)
    (reports / 'selected_model.json').unlink(missing_ok=True)
    (reports / 'analysis_run.json').unlink(missing_ok=True)
    required = ['sales_train_validation.csv', 'calendar.csv', 'sell_prices.csv']
    missing = [name for name in required if not (raw / name).is_file()]
    if missing:
        raise FileNotFoundError(f'Place these M5 files in {raw}: {missing}')
    cal = pd.read_csv(raw / 'calendar.csv', parse_dates=['date'])
    if cal['d'].duplicated().any() or cal['date'].duplicated().any():
        raise ValueError('Calendar keys must be unique')
    cal = cal.loc[cal.date <= TEST_END].sort_values('date').reset_index(drop=True)
    days = cal.d.tolist()
    if days != [f'd_{i}' for i in range(1, 1914)] or not cal.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError('Expected continuous M5 validation history d_1–d_1913')
    sales = pd.read_csv(raw / 'sales_train_validation.csv', usecols=IDS + days,
                        dtype={d: 'int32' for d in days})
    if sales[IDS].isna().any().any() or sales.duplicated(['item_id','store_id']).any():
        raise ValueError('Missing or duplicate sales keys')
    source_series = len(sales)
    limit = settings(profile)['items']
    if limit is not None:
        items = sales[['item_id','cat_id']].drop_duplicates()
        rng = np.random.default_rng(SEED)
        # Sample the same item IDs across stores, with category coverage.
        selected = []
        for _, group in items.groupby('cat_id', sort=True):
            size = max(1, round(limit * len(group) / len(items)))
            selected.extend(rng.choice(group.item_id, min(size, len(group)), replace=False))
        sales = sales[sales.item_id.isin(selected)].copy()
    sales = sales.sort_values(['store_id','item_id']).reset_index(drop=True)
    meta = sales[IDS].copy()
    meta.insert(0,'series_id', np.arange(len(meta)))
    y = sales[days].to_numpy(dtype=np.int32, copy=True)
    del sales
    if np.any(y < 0):
        raise ValueError('Negative unit sales')
    p = pd.read_csv(raw / 'sell_prices.csv', dtype={'sell_price':'float32','wm_yr_wk':'int32'})
    if p[['store_id','item_id','wm_yr_wk','sell_price']].isna().any().any() or (~np.isfinite(p.sell_price)).any() or (p.sell_price <= 0).any():
        raise ValueError('Missing or non-positive source prices')
    if p.duplicated(['store_id','item_id','wm_yr_wk']).any():
        raise ValueError('Duplicate price keys')
    weeks = pd.Index(cal.wm_yr_wk.drop_duplicates())
    week_idx = weeks.get_indexer(cal.wm_yr_wk)
    weekly = np.full((len(meta),len(weeks)), np.nan, dtype=np.float32)
    for store, group in meta.groupby('store_id',sort=False):
        part = p.loc[p.store_id.eq(store) & p.item_id.isin(group.item_id) & p.wm_yr_wk.isin(weeks)]
        pivot = part.pivot(index='item_id',columns='wm_yr_wk',values='sell_price')
        weekly[group.index] = pivot.reindex(index=group.item_id,columns=weeks).to_numpy(dtype=np.float32)
    price_rows = len(p)
    del p
    audit = []
    for label, end in [('train',TRAIN_END),('validation',VALID_END),('test',TEST_END)]:
        stop = int(cal.date.searchsorted(pd.Timestamp(end), side='right'))
        start = 0 if label == 'train' else prev
        missing_price = positive_missing = zeros = 0
        for i in range(0,len(meta),256):
            actual = y[i:i+256,start:stop]
            available = np.isfinite(weekly[i:i+256,week_idx[start:stop]])
            missing_price += int((~available).sum())
            positive_missing += int(((actual>0)&~available).sum())
            zeros += int((actual==0).sum())
        rows = len(meta)*(stop-start)
        audit.append({'split':label,'rows':rows,'missing_price_rows':missing_price,
                      'positive_sales_missing_price':positive_missing,'zero_sales_rows':zeros,
                      'missing_price_pct':100*missing_price/rows,'zero_sales_pct':100*zeros/rows})
        prev = stop
    audit = pd.DataFrame(audit)
    # Preserve calendar gaps and zeros; missing prices are not proof of stockouts.
    np.save(work/'sales.npy',y)
    np.save(work/'weekly_prices.npy',weekly)
    meta.to_csv(work/'series.csv',index=False)
    cal.to_csv(work/'calendar.csv',index=False)
    audit.to_csv(reports/'data_quality.csv',index=False)
    info = {'run_id':uuid.uuid4().hex,'profile':profile,'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'source_series':source_series,'selected_series':len(meta),
            'items':int(meta.item_id.nunique()),'stores':int(meta.store_id.nunique()),
            'states':int(meta.state_id.nunique()),'days':len(days),
            'source_panel_rows':source_series*len(days),'panel_rows':int(y.size),
            'source_price_rows':price_rows,'settings':settings(profile)}
    (work/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    (reports/'run_scope.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    return pd.DataFrame([info]).drop(columns='settings'), audit


def load(work=WORK):
    if not (work/'manifest.json').exists():
        raise FileNotFoundError('Run notebook 01 first')
    meta = pd.read_csv(work/'series.csv')
    cal = pd.read_csv(work/'calendar.csv',parse_dates=['date'])
    y = np.load(work/'sales.npy',mmap_mode='r')
    price = np.load(work/'weekly_prices.npy',mmap_mode='r')
    info = json.loads((work/'manifest.json').read_text())
    return meta,cal,y,price,info


def split_indices(cal, train_days):
    a = int(cal.date.searchsorted(pd.Timestamp(TRAIN_END),side='right'))
    b = int(cal.date.searchsorted(pd.Timestamp(VALID_END),side='right'))
    c = int(cal.date.searchsorted(pd.Timestamp(TEST_END),side='right'))
    if b-a != 28 or c-b != 28:
        raise ValueError('Validation and test must contain 28 consecutive days each')
    return {'train':np.arange(max(85,a-train_days),a), 'validation':np.arange(a,b), 'test':np.arange(b,c)}


def week_index(cal):
    return pd.Index(cal.wm_yr_wk.drop_duplicates()).get_indexer(cal.wm_yr_wk)
