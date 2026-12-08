import numpy as np


def regression_metrics(y,p):
    y=np.asarray(y,dtype=np.float64); p=np.asarray(p,dtype=np.float64)
    if not len(y):
        return dict(rows=0,mae=np.nan,rmse=np.nan,wape_pct=np.nan,r2=np.nan,bias=np.nan,actual_units=0.,forecast_units=0.)
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Metrics require finite actuals and predictions')
    e=p-y; den=y.sum(); sst=((y-y.mean())**2).sum()
    return dict(rows=len(y),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),
                wape_pct=float(100*np.abs(e).sum()/den) if den>0 else np.nan,
                r2=float(1-(e**2).sum()/sst) if sst>0 else np.nan,bias=float(e.mean()),
                actual_units=float(den),forecast_units=float(p.sum()))


def rmsse_scales(history):
    """Per-series mean squared first difference after first nonzero observation."""
    out=np.full(len(history),np.nan)
    for start in range(0,len(history),256):
        a=np.asarray(history[start:start+256],dtype=np.float64)
        nonzero=a>0; first=nonzero.argmax(axis=1)
        d=np.diff(a,axis=1)**2
        valid=np.arange(d.shape[1])[None,:]>=first[:,None]
        n=valid.sum(axis=1)
        scale=np.divide((d*valid).sum(axis=1),n,out=np.full(len(a),np.nan),where=n>0)
        scale[(~nonzero.any(axis=1))|(scale<=0)]=np.nan
        out[start:start+len(a)]=scale
    return out


def score(y,p,scales=None):
    shape=np.shape(y)
    result=regression_metrics(np.ravel(y),np.ravel(p))
    if scales is not None:
        if len(shape)!=2 or len(scales)!=shape[0]:
            raise ValueError('RMSSE requires aligned series × days arrays')
        mse=np.mean((np.asarray(y,dtype=float)-p)**2,axis=1)
        valid=np.isfinite(scales)&(scales>0)
        result['rmsse']=float(np.sqrt(mse[valid]/scales[valid]).mean()) if valid.any() else np.nan
        result['rmsse_series']=int(valid.sum());result['rmsse_coverage_pct']=100*valid.mean()
    return result
