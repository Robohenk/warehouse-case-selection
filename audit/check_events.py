"""Rebuild observation and target keys, then probe calendar and edge sensitivity.

Read source data from --data and the public predictions from --out.
No fitting or scoring module is imported.
"""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
import argparse, hashlib, json, math
from pathlib import Path
import pandas as pd
import numpy as np

def verify(condition, problem):
    if not condition:
        raise ValueError(problem)

base=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data",type=Path,required=True)
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
source=json.loads((base/'source.json').read_text())
raw=args.data/source['file']
report={'bytes':raw.stat().st_size}
verify(report['bytes']==source['bytes'],'Bytes differ')
for algo, key in [('sha256','sha256'),('md5','supplied_md5')]:
    with raw.open('rb') as f:
        report[algo]=hashlib.file_digest(f,algo).hexdigest()
    verify(report[algo]==source[key],algo+' differs')
frame=pd.read_csv(raw,dtype=str,na_filter=False,encoding='utf-8')
r=frame[['case:concept:name','concept:name','time:timestamp']].copy()
r.columns=['order','activity','stamp']
report['events']=len(r)
report['blank_keys']=sum(r[c].str.strip().eq('').sum() for c in r)
report['bad_time_formats']=(~r.stamp.str.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\+00:00')).sum()
verify(report['blank_keys']==report['bad_time_formats']==0,'Missing key or malformed timestamp')
r.stamp=pd.to_datetime(r.stamp,format='%Y-%m-%d %H:%M:%S%z',utc=True,errors='raise')
report['duplicate_full_rows']=frame.duplicated().sum()
report['duplicate_triples']=r.duplicated().sum()
report['duplicate_order_activity']=r.duplicated(['order','activity']).sum()
report['within_order_decreases']=r.groupby('order').stamp.diff().lt(pd.Timedelta(0)).sum()
report['order_blocks_in_file']=r.order.ne(r.order.shift()).sum()
report['time_range']=[str(r.stamp.min()),str(r.stamp.max())]
report['activity_counts']=r.activity.value_counts().to_dict()
g=r.groupby('order').stamp
q=g.agg(start='min',finish='max',times='nunique',events='size')
q['same']=q.start.dt.date.eq(q.finish.dt.date)
q['span']=(q.finish-q.start).dt.total_seconds().astype(int)
report['orders']=len(q)
report['single_time_orders']=q.times.lt(2).sum()
activity_times=r.pivot(index='order',columns='activity',values='stamp')
for code,col in [('S','start'),('A005','start'),('A120','finish')]:
    n=activity_times[code].eq(q[col]).sum()
    report[code+'_at_'+col]=n
    verify(n==len(q),'Per-order endpoint check failed for '+code)
report['identical_activity_timestamp_profiles_beyond_first']=activity_times.duplicated().sum()
# A repeated history need not represent duplicate data. Check all non-ID
# fields only within groups whose activity timestamps coincide exactly.
profiles = activity_times[activity_times.duplicated(keep=False)]
rep = frame[frame['case:concept:name'].isin(profiles.index)]
identical = []
for _, rows in rep.groupby('case:concept:name'):
    identical.append(tuple(rows.iloc[:,1:].sort_values('concept:name').itertuples(index=False,name=None)))
report['identical_non_id_histories_beyond_first'] = len(identical)-len(set(identical))
report['repeated_history_orders_dated_before_august'] = profiles.S.dt.month.lt(8).sum()
# The source workload column is reconstructed for diagnosis only.
in_progress = (q.start.sort_values().searchsorted(r.stamp,side='right')
               -q.finish.sort_values().searchsorted(r.stamp,side='left'))
report['concurrent_cases_equal_closed_interval_count'] = int(
    (in_progress==frame['concurrent_cases'].astype(int).to_numpy()).sum())
report['max_orders_with_same_finish'] = q.finish.value_counts().max()
report['max_orders_with_same_start'] = q.start.value_counts().max()
report['identical_start_finish_beyond_first']=q.duplicated(['start','finish']).sum()
report['orders_sharing_both_endpoints']=q.duplicated(['start','finish'],keep=False).sum()
report['all_same_day']=q.same.sum()
report['all_overnight']=(~q.same).sum()
report['duration_seconds']={'min':q.span.min(),'max':q.span.max(),'under_60':q.span.lt(60).sum(),'over_192h':q.span.gt(192*3600).sum(),'mean_h':q.span.mean()/3600,'median_h':q.span.median()/3600}
report['prefixes_per_order']=(q.times-1).value_counts().sort_index().to_dict()
m=r.groupby(['order','stamp'],sort=True).size().rename('rows').reset_index()
m['terminal']=m.stamp.eq(m.order.map(q.finish))
m['initial']=m.stamp.eq(m.order.map(q.start))
report['timestamps']=len(m)
report['tie_groups']={'all':m.rows.gt(1).sum(),'initial':(m.rows.gt(1)&m.initial).sum(),'middle':(m.rows.gt(1)&~m.initial&~m.terminal).sum(),'terminal':(m.rows.gt(1)&m.terminal).sum(),'triple':m.rows.eq(3).sum()}
tied=r.loc[r.duplicated(['order','stamp'],keep=False)]
report['tie_combinations']=tied.groupby(['order','stamp']).activity.agg(lambda labels: '+'.join(sorted(labels))).value_counts().to_dict()
report['prefixes']=len(m)-len(q)
report['unbatched_nonterminal_rows']=r.stamp.lt(r.order.map(q.finish)).sum()
report['eventwise_all_but_one_final_row']=len(r)-len(q)
report['endpoints_at_midnight']=(q.start.eq(q.start.dt.normalize()).sum()+q.finish.eq(q.finish.dt.normalize()).sum())
report['endpoints_on_hour']=(q.start.eq(q.start.dt.floor('h')).sum()+q.finish.eq(q.finish.dt.floor('h')).sum())
ordered=q.start.sort_values()
v,t=(ordered.iloc[math.ceil(p*len(q))-1].normalize() for p in (0.6,0.7))
dev=q.finish.lt(v)
val=q.start.ge(v)&q.finish.lt(t)
train=q.finish.lt(t)
test=q.start.ge(t)
open_v=q.start.lt(v)&q.finish.ge(v)
open_t=q.start.lt(t)&q.finish.ge(t)
report['split']={'v':str(v),'t':str(t),'development':dev.sum(),'validation':val.sum(),'open_v':open_v.sum(),'open_v_in_train':(open_v&train).sum(),'train':train.sum(),'train_same':(train&q.same).sum(),'open_t':open_t.sum(),'test':test.sum(),'test_same':(test&q.same).sum(),'test_days':q.start[test].dt.date.nunique(),'test_over_192h':(test&q.span.gt(192*3600)).sum()}
meta=pd.read_csv(args.out/'orders.csv.gz',dtype={'order':str},index_col='order')
verify(q.index.equals(meta.index),'Unexpected order list')
for col,expected in [('development',dev),('validation',val),('same_day',q.same),('n_prefixes',q.times-1),('split',np.select([train,test],['train','test'],default='open_at_test'))]:
    np.testing.assert_array_equal(meta[col].to_numpy(),expected)
for col in ['start','finish']:
    verify(pd.to_datetime(meta[col+'_utc_s'],unit='s',utc=True).eq(q[col]).all(),'Bad '+col)
report['manifest_orders_checked']=len(meta)
pred=pd.read_csv(args.out/'predictions.csv.gz',dtype={'order':str},float_precision='round_trip')
keys=m[m.order.isin(q[test].index)&~m.terminal].reset_index(drop=True)
verify(keys.order.equals(pred.order),'Bad prediction order')
verify((keys.groupby('order').cumcount()+1).equals(pred['index']),'Bad prefix rank')
verify(pd.to_datetime(pred.time_utc_s,unit='s',utc=True).eq(keys.stamp).all(),'Timestamp mismatch')
target=(keys.order.map(q.finish)-keys.stamp).dt.total_seconds()/60
np.testing.assert_allclose(pred.target_min,target,rtol=0,atol=1e-10)
report['test_prefixes_checked']=len(keys)
report['test_time_to_finish_at_most_seconds']={
    str(k):int(target.le(k/60).sum()) for k in (1,5,30,60,300)
}
report['test_tied_initial']=(keys.initial&keys.rows.gt(1)).sum()
report['test_tied_middle']=(~keys.initial&keys.rows.gt(1)).sum()
report['test_tied_terminal']=(m.order.isin(q[test].index)&m.terminal&m.rows.gt(1)).sum()
report['test_orders_sharing_both_endpoints']=q[test].duplicated(['start','finish'],keep=False).sum()
report['test_endpoint_pairs']=len(q[test].drop_duplicates(['start','finish']))
report['test_duplicated_endpoint_max_size']=q[test].groupby(['start','finish']).size().max()
loss=pred[['boost_B','boost_S']].sub(target,axis=0).abs().groupby(pred.order).mean()
z=q[test].join(loss,validate='1:1')
def score(a):
    broad=a.boost_B.mean()
    restricted=a.boost_S.mean()
    return dict(n=len(a),same=a.same.sum(),mae_B=broad,mae_S=restricted,T=restricted-broad,
        E=a.loc[a.same,'boost_B'].mean()-broad,T_S=(a.boost_S-a.boost_B)[a.same].mean())
report['sensitivity']={'original':score(z),'exclude_duration_over_192h':score(z[z.span.le(192*3600)]),'equal_endpoint_pair_weight':score(z.groupby(['start','finish'])[['boost_B','boost_S','same']].agg({'boost_B':'mean','boost_S':'mean','same':'first'}))}
end=q.finish.max()
for label,seconds in [('192h',192*3600),('exact_maximum',q.span.max()),('193h',193*3600),('216h',216*3600),('14d',14*24*3600)]:
    cut=end-pd.Timedelta(seconds=int(seconds))
    report['sensitivity'][label]={'strict_before':str(cut),**score(z[z.start.lt(cut)])}
latest=z.start.dt.normalize().max()
last=z[z.start.dt.normalize().eq(latest)]
previous=z[z.start.dt.weekday.eq(latest.weekday())&z.start.lt(latest)]
report['prior_same_weekday_arrivals']=len(previous)
report['prior_same_weekday_same_day']=previous.same.sum()
report['last_day']={'date':str(latest),'arrivals':len(last),'same_day':last.same.sum(),'latest_start':str(last.start.max()),'prior_same_weekday_arrivals':{str(k):len(a) for k,a in previous.groupby(previous.start.dt.date)},'prior_same_weekday_same_day_share':previous.same.mean()}
report['validation_arrivals']={'started_in_window':(q.start.ge(v)&q.start.lt(t)).sum(),'finished_before_cut':val.sum(),'open_at_cut':open_t.sum(),'mean_h_observed':q.span[val].mean()/3600,'mean_h_including_open':q.span[q.start.ge(v)&q.start.lt(t)].mean()/3600,'same_pct_observed':100*q.same[val].mean(),'same_pct_including_open':100*q.same[q.start.ge(v)&q.start.lt(t)].mean()}
# A latency screen is conditional on a future outcome. These are descriptive
# diagnostics for promptness and do not represent a deployable forecast rule.
report['sensitivity_keep_prefixes_with_min_lead_seconds']={}
for seconds in [60,300]:
    keep = target.ge(seconds/60)
    per_order = pred.loc[keep,['boost_B','boost_S']].sub(target[keep],axis=0).abs().groupby(pred.order[keep]).mean()
    view = q[test].join(per_order,validate='1:1',how='inner')
    report['sensitivity_keep_prefixes_with_min_lead_seconds'][str(seconds)] = {
        'prefixes': keep.sum(), **score(view)
    }
(args.out/"raw_audit.json").write_text(json.dumps(report,indent=2,default=int,allow_nan=False)+"\n")
print("Checked the complete order ledger and every forecast key against the raw CSV.")
