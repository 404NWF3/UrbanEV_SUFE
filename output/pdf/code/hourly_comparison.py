"""Tabulate event overlap and upper bounds for the fixed 66 alerts per day."""
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parents[1]/'evidence'
events=pd.read_csv(base/'fusion/events.csv',parse_dates=['time'])
assert len(events)==993 and not events.duplicated(['time','zone']).any()
hours=events.groupby('time').size().reindex(pd.date_range('2023-01-01',periods=59*24,freq='h'),fill_value=0).to_frame('events')
hours['quota']=np.tile([2,3,3,3],354)
hours['excess']=(hours.events-hours.quota).clip(lower=0)
hours['day_hits']=events.groupby('time').fusion.sum().reindex(hours.index,fill_value=0)
hours['hour_hits']=events.groupby('time').fusion_hourly.sum().reindex(hours.index,fill_value=0)
assert (hours.hour_hits<=hours.quota).all()
rows=[]
for model in ['base','load','onset','high','neural','fusion']:
    d=events[model].astype(bool)
    h=events[model+'_hourly'].astype(bool)
    rows.append([model,d.sum(),h.sum(),(d&h).sum(),(d&~h).sum(),(h&~d).sum(),(h.sum()-d.sum())*100/len(h)])
df=pd.DataFrame(rows,columns=['model','day','hour','both','day_only','hour_only','pp_hour_minus_day'])
print(df.round(2).to_string(index=False))
print(hours.groupby(hours.events>hours.quota).agg({'events':['size','sum'],'excess':'sum','day_hits':'sum','hour_hits':'sum'}))
print(hours.nlargest(3,'events'),hours.events.resample('D').sum().max())
hours.to_csv(base/'sensitivity/hourly.csv',index_label='time')
df.to_csv(base/'sensitivity/overlap.csv',index=False)
