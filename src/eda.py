import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .config import TRAIN_END, REPORTS, WORK
from .data import load, week_index
from .plotting import style, save, BLUE, TEAL, ORANGE, GRAY


def demand_types(y, end):
    """ADI/CV² after first positive sale, using only history before the cutoff."""
    out = []
    for start in range(0,len(y),256):
        a = np.asarray(y[start:start+256,:end],dtype=np.float64)
        positive = a>0
        n = positive.sum(axis=1)
        first = positive.argmax(axis=1)
        active_days = np.where(n>0,end-first,0)
        adi = np.divide(active_days,n,out=np.full(len(a),np.nan),where=n>0)
        total = a.sum(axis=1)
        cv2 = np.divide((a*a).sum(axis=1)*n,total**2,out=np.full(len(a),np.nan),where=total>0)-1
        cv2 = np.maximum(cv2,0)
        kind = np.select([n==0,(adi<1.32)&(cv2<.49),(adi>=1.32)&(cv2<.49),
                          (adi<1.32)&(cv2>=.49)],['No history','Smooth','Intermittent','Erratic'],default='Lumpy')
        out.append(pd.DataFrame({'adi':adi,'cv2':cv2,'demand_type':kind,'positive_days':n,'history_units':total}))
    return pd.concat(out,ignore_index=True)


def explore(work=WORK,reports=REPORTS):
    style()
    meta,cal,y,weekly,info = load(work)
    end = cal.date.searchsorted(pd.Timestamp(TRAIN_END),side='right')
    dates = cal.date.iloc[:end].reset_index(drop=True)
    widx = week_index(cal)[:end]
    daily = pd.DataFrame({'date':dates,'units':y[:,:end].sum(axis=0,dtype=np.int64)})
    daily['day_of_week'] = daily.date.dt.day_name()
    daily['event'] = cal.iloc[:end][['event_name_1','event_name_2']].notna().any(axis=1).to_numpy()
    daily.to_csv(reports/'daily_sales_history.csv',index=False)
    category = []
    for cat, g in meta.groupby('cat_id'):
        units = y[g.index,:end].sum(axis=0,dtype=np.int64)
        category.append(pd.DataFrame({'date':dates,'category':cat,'units':units}))
    cats = pd.concat(category,ignore_index=True)
    cats.to_csv(reports/'daily_category_history.csv',index=False)
    fig,ax = plt.subplots(figsize=(11,4))
    ax.plot(daily.date,daily.units,color=GRAY,alpha=.45,lw=.65,label='Daily')
    ax.plot(daily.date,daily.units.rolling(28).mean(),color=BLUE,lw=2,label='28-day mean')
    ax.set(title='Historical retail unit sales',ylabel='Units sold');ax.legend(frameon=False)
    save(fig,'sales_trend.png',reports)
    fig,ax=plt.subplots(figsize=(10,4))
    for cat,g in cats.groupby('category'):
        ax.plot(g.date,g.units.rolling(28).mean(),label=cat,lw=1.6)
    ax.set(title='Sales by product category · 28-day moving average',ylabel='Units sold');ax.legend(frameon=False)
    save(fig,'category_trends.png',reports)
    weekday = daily.groupby('day_of_week').units.agg(['mean','count']).reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
    weekday.to_csv(reports/'weekday_sales.csv')
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(weekday.index,weekday['mean'],color=BLUE)
    ax.tick_params(axis='x',rotation=25);ax.set(title='Average daily sales by weekday',ylabel='Units sold')
    save(fig,'weekday_sales.png',reports)
    # Compare calendar conditions on daily state totals; counts prevent hiding sparse events.
    state_days=[]
    event=cal[['event_name_1','event_name_2']].notna().any(axis=1).iloc[:end].to_numpy()
    for state,g in meta.groupby('state_id'):
        units=y[g.index,:end].sum(axis=0,dtype=np.int64)
        state_days.append(pd.DataFrame({'date':dates,'state':state,'units':units,
                                       'snap_active':cal[f'snap_{state}'].iloc[:end].to_numpy(),
                                       'event':event,'weekday':dates.dt.day_name()}))
    state_daily=pd.concat(state_days,ignore_index=True)
    # Standardise each state's daily volume by its own calendar-month weekday mean.
    # This is descriptive adjustment, not causal identification.
    state_daily['month']=state_daily.date.dt.to_period('M').astype(str)
    reference=state_daily.groupby(['state','month','weekday']).units.transform('mean')
    state_daily['relative_units']=state_daily.units/reference.replace(0,np.nan)
    snap=state_daily.groupby(['state','snap_active'],as_index=False).agg(days=('date','count'),mean_units=('units','mean'),mean_relative_units=('relative_units','mean'))
    snap.to_csv(reports/'snap_sales.csv',index=False)
    event_summary=state_daily.groupby(['state','event'],as_index=False).agg(days=('date','count'),mean_units=('units','mean'),mean_relative_units=('relative_units','mean'))
    event_summary.to_csv(reports/'event_sales.csv',index=False)
    if len(snap):
        fig,axes=plt.subplots(1,2,figsize=(11,4.2))
        snap.pivot(index='state',columns='snap_active',values='mean_relative_units').rename(columns={0:'Inactive',1:'Active'}).plot(kind='bar',ax=axes[0],color=[GRAY,TEAL],rot=0)
        axes[0].axhline(1,color=BLUE,lw=.8,ls='--');axes[0].set(title='SNAP calendar association',ylabel='Relative daily unit sales',xlabel='State');axes[0].legend(frameon=False)
        event_summary.pivot(index='state',columns='event',values='mean_relative_units').rename(columns={False:'No event',True:'Event'}).plot(kind='bar',ax=axes[1],color=[GRAY,ORANGE],rot=0)
        axes[1].axhline(1,color=BLUE,lw=.8,ls='--');axes[1].set(title='Calendar-event association',ylabel='Relative daily unit sales',xlabel='State');axes[1].legend(frameon=False)
        save(fig,'calendar_associations.png',reports)
    demand = pd.concat([meta,demand_types(y,end)],axis=1)
    demand.to_csv(work/'demand_segments.csv',index=False)
    segment = demand.groupby('demand_type').agg(series=('series_id','count'),history_units=('history_units','sum')).reset_index()
    segment['series_pct']=100*segment.series/len(meta);segment.to_csv(reports/'demand_segments.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4));ax.barh(segment.demand_type,segment.series_pct,color=TEAL)
    ax.set(title='Demand patterns before validation',xlabel='Share of item–store series (%)')
    save(fig,'demand_segments.png',reports)
    # Compare consecutive complete weeks for the same item/store. Descriptive, not causal.
    groups=[]; revenue=[]
    counts=np.bincount(widx,minlength=weekly.shape[1]); complete=np.flatnonzero(counts==7)
    current=complete[np.isin(complete-1,complete)]
    for start in range(0,len(meta),256):
        stop=min(start+256,len(meta)); a=np.asarray(y[start:stop,:end]); p=np.asarray(weekly[start:stop])
        day_price=p[:,widx]; known=np.isfinite(day_price)
        rev=np.where(known,a*day_price,0).sum(axis=1,dtype=np.float64)
        revenue.append(pd.DataFrame({'series_id':meta.series_id.iloc[start:stop], 'units':a.sum(axis=1), 'priced_sales_value':rev,'units_without_price':np.where(known,0,a).sum(axis=1)}))
        if len(current):
            # M5 weeks are consecutive 7-day blocks; sums use actual calendar positions.
            first=np.searchsorted(widx,current); previous=first-7
            cs=np.pad(np.cumsum(a,axis=1,dtype=np.int64),((0,0),(1,0)))
            curr_units=cs[:,first+7]-cs[:,first]; prev_units=cs[:,previous+7]-cs[:,previous]
            cp=p[:,current]; pp=p[:,current-1]; ok=np.isfinite(cp)&np.isfinite(pp)
            change=np.where(ok,(cp-pp)/pp,np.nan)
            kind=np.where(change< -1e-6,'Price decrease',np.where(change>1e-6,'Price increase','Unchanged'))
            for name in ['Price decrease','Price increase','Unchanged']:
                m=ok&(kind==name)
                groups.append({'price_condition':name,'pairs':int(m.sum()),'prior_units':int(prev_units[m].sum()),'current_units':int(curr_units[m].sum())})
    price_summary=pd.DataFrame(groups,columns=['price_condition','pairs','prior_units','current_units']).groupby('price_condition',as_index=False).sum()
    price_summary['unit_change_pct']=100*(price_summary.current_units-price_summary.prior_units)/price_summary.prior_units.replace(0,np.nan)
    price_summary.to_csv(reports/'price_week_comparison.csv',index=False)
    if len(price_summary):
        fig,ax=plt.subplots(figsize=(8,4));ax.barh(price_summary.price_condition,price_summary.unit_change_pct,color=ORANGE)
        ax.axvline(0,color='black',lw=.7);ax.set(title='Sales change around weekly price changes',xlabel='Change in total units vs prior week (%)')
        save(fig,'price_association.png',reports)
    revenue=pd.concat(revenue,ignore_index=True).merge(meta,on='series_id',validate='one_to_one')
    by_store=revenue.groupby(['state_id','store_id','cat_id'],as_index=False)[['units','priced_sales_value','units_without_price']].sum()
    by_store.to_csv(reports/'historical_store_category.csv',index=False)
    return segment,weekday,price_summary,by_store
