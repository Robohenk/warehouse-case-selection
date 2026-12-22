"""Direct reconstruction of all 180 interval rows, including model gaps."""
from pathlib import Path
import argparse, os
if not __debug__:
    raise RuntimeError("Run without -O so verification assertions stay enabled")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out",type=Path,required=True)
D=parser.parse_args().out
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd

def read(file):
    return pd.read_csv(D/file,dtype={'order':str},float_precision='round_trip')
meta=read('orders.csv.gz')
p=read('predictions.csv.gz').merge(meta[meta.split=='test'],on='order',validate='m:1')
assert len(p)==71746 and not p.duplicated(['order','index']).any()
p['day']=p.start_utc_s//86400
p['S']=p.day.eq(p.finish_utc_s//86400)
assert (p.S==p.same_day).all()
np.testing.assert_allclose(p.target_min,(p.finish_utc_s-p.time_utc_s)/60)
for f in 'BS':
    for model in ['boost','median']:
        p[model+f]=(p[model+'_'+f]-p.target_min).abs()
    p['gap'+f]=p['boost'+f]-p['median'+f]
p['w']=1/p.groupby('order').order.transform('size')
intervals=read('intervals.csv')
# Paired date sums from raw prediction rows, direct indexing with replacement.
def idx_draw(d,b,seed,R=2000):
    starts=np.random.default_rng(seed).integers(d,size=(R,(d+b-1)//b))
    return np.concatenate([(starts[:,[i]]+np.arange(b))%d for i in range(starts.shape[1])],axis=1)[:,:d]
def aggregate(series,ix):
    x=series.to_numpy()
    return np.r_[x.sum(),x[ix].sum(axis=1)]
diffs=[]
for view,z,block,seed in [
    ('order',p,1,2028),('first',p[p['index']==1],1,2028),('prefix',p,1,2028),
    ('without_edge',p[p.start_utc_s<meta.finish_utc_s.max()-192*3600],1,2028),
    ('weekly_blocks',p,7,2030)]:
    ix=idx_draw(z.day.nunique(),block,seed)
    w=z.w if view not in ('first','prefix') else pd.Series(1.,index=z.index)
    for model in ['boost','median','gap']:
        L={}
        for g,mask in [('B',True),('S',z.S),('X',~z.S)]:
            weights=w*mask
            den=aggregate(weights.groupby(z.day).sum(),ix)
            assert np.all(den>0)
            for f in 'BS':
                L[f+g]=aggregate((weights*z[model+f]).groupby(z.day).sum(),ix)/den
        L.update(E=L['BS']-L['BB'],T=L['SB']-L['BB'],D=L['SS']-L['BB'],
                 I=(L['SS']-L['BS'])-(L['SB']-L['BB']),T_X=L['SX']-L['BX'],T_S=L['SS']-L['BS'])
        for term,v in L.items():
            r=intervals[(intervals.analysis==view)&(intervals.model==model)&(intervals.term==term)].iloc[0]
            assert (r.days,r.block_days,r.replicates,r.unsupported)==(z.day.nunique(),block,2000,0)
            diffs.append(abs(np.r_[v[0],np.quantile(v[1:],[.025,.975])]-[r.estimate,r.lo,r.hi]))
assert len(diffs)==len(intervals)==180 and np.max(diffs)<1.e-8
print("Verified all 180 interval rows, max discrepancy",float(np.max(diffs)))
