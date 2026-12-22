"""Score immutable predictions. No learning or tuning occurs here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from warehouse import DAY, PLAN, ROOT, iso, require, same_day

CELLS = ("BB", "SB", "BS", "SS", "BX", "SX")
PRIMARY = ("E", "T", "D", "I")
MODELS = ("boost", "median")
COLS = [m+"_"+fit for m in MODELS for fit in ("B","S")]


def date_draws(n, replicates, seed, block=1):
    """Integer date multiplicities, retaining the same date draws for both fits."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0,n,(replicates,(n+block-1)//block))
    idx = ((start[:,:,None]+np.arange(block))%n).reshape(replicates,-1)[:,:n]
    counts = np.zeros((replicates,n),dtype=np.int32)
    np.add.at(counts, (np.arange(replicates)[:,None],idx), 1)
    require((counts.sum(axis=1)==n).all(), "Lost resampled dates")
    return counts


def effects(l):
    e,t,d = l["BS"]-l["BB"],l["SB"]-l["BB"],l["SS"]-l["BB"]
    return dict(E=e,T=t,D=d,I=d-e-t,T_S=l["SS"]-l["BS"],T_X=l["SX"]-l["BX"])


def boundary_profile(start, finish, errors):
    broad=errors.mean()
    w=np.maximum(0.,1.-(finish-start)/DAY)
    pool=float(np.average(errors,weights=w)) if w.sum() else np.nan
    rows=[]
    for h in range(24):
        keep=same_day(start,finish,h)
        mae=float(errors[keep].mean()) if keep.any() else np.nan
        rows.append(dict(hour=h,n=int(keep.sum()),coverage=100*keep.mean(),mae=mae,
                         delta=mae-broad,pooled=pool-broad,placement=mae-pool,
                         continuous_coverage_pct=100*w.mean(),continuous_mae=pool))
    return pd.DataFrame(rows)


def make_orders(obs, meta):
    require(not obs.duplicated(["order","index"]).any(),"Duplicate prediction key")
    require((obs.target_min>0).all() and (obs[COLS]>=0).all().all(),"Row integrity")
    losses=obs[COLS].subtract(obs.target_min,axis=0).abs()
    means=losses.groupby(obs.order,sort=True).mean()
    first=losses.loc[obs["index"]==1].set_index(obs.loc[obs["index"]==1,"order"])
    require(means.index.equals(meta.index),"Unmatched test cases")
    require(obs.groupby("order").size().equals(meta.n_prefixes),"Wrong number of predictions")
    q=meta.join(means,validate="1:1").join(first.add_prefix("first_"),validate="1:1")
    q["day"]=q.start_utc_s//DAY
    require(q.notna().all().all(),"Missing order-level loss")
    return q


def limits(x):
    finite=x[np.isfinite(x)]
    return (*np.quantile(finite,[.025,.975]),len(x)-len(finite)) if len(finite) else (np.nan,np.nan,len(x))


def score(q, name, train_n, block=1):
    """Per-date numerators and denominators permit exact resampling without row expansion."""
    dates,day_index=np.unique(q.day,return_inverse=True)
    if block>1:
        require(np.all(np.diff(dates)==1),"Week blocks require contiguous dates")
    draws=date_draws(len(dates),PLAN["daily_resamples" if block==1 else "additional_week_resamples"],
                     PLAN["daily_seed" if block==1 else "additional_week_seed"],block)
    # First row counts every date exactly once, yielding the point estimate.
    weights=np.vstack([np.ones(len(dates)),draws])
    unit=q.n_prefixes.values if name=="prefix" else np.ones(len(q))
    source="first_" if name=="first" else ""
    same=q.same_day.values==1
    masks={"B":np.ones(len(q),dtype=bool),"S":same,"X":~same}
    l={m:{} for m in (*MODELS,"gap")}
    scores, results=[],[]
    for cell in CELLS:
        tr,te=cell
        mask=masks[te]
        mass=mask*unit
        den=weights @ np.bincount(day_index,weights=mass,minlength=len(dates))
        require(den[0]>0,"No support for "+cell)
        for model in MODELS:
            num=weights @ np.bincount(day_index,weights=mass*q[source+model+"_"+tr].values,
                                      minlength=len(dates))
            l[model][cell]=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
        l["gap"][cell]=l["boost"][cell]-l["median"][cell]
        scores.append(dict(analysis=name,train=tr,test=te,ntrain=train_n[tr],ntest=int(mask.sum()),
                           nforecasts=int(mask.sum() if name=="first" else q.n_prefixes.values[mask].sum()),
                           ndates=int(np.unique(day_index[mask]).size),**{m:l[m][cell][0] for m in l}))
    p=unit[same].sum()/unit.sum()
    for model, cells in l.items():
        for tr in "BS":
            mix=p*cells[tr+"S"][0]+(1-p)*cells[tr+"X"][0]
            np.testing.assert_allclose(mix,cells[tr+"B"][0],atol=1e-8,rtol=0)
        for term,series in {**cells,**effects(cells)}.items():
            lo,hi,invalid=limits(series[1:])
            results.append(dict(analysis=name,model=model,term=term,estimate=series[0],
                                lo=lo,hi=hi,days=len(dates),block_days=block,
                                replicates=len(draws),unsupported=invalid))
    return scores,results


def summarize(output):
    meta=pd.read_csv(output/"orders.csv.gz",dtype={"order":str},index_col="order",float_precision="round_trip")
    obs=pd.read_csv(output/"predictions.csv.gz",dtype={"order":str},float_precision="round_trip")
    train=meta[meta.split=="train"]
    train_n={"B":len(train),"S":int(train.same_day.sum())}
    q=make_orders(obs,meta[meta.split=="test"])
    q.to_csv(output/"order_losses.csv.gz",compression={"method":"gzip","mtime":0})
    cutoff=meta.finish_utc_s.max()-3600*PLAN["right_edge_hours"]
    scores=[]
    all_intervals=[]
    for name in ("order","prefix","first","without_edge","weekly_blocks"):
        observed=q if name!="without_edge" else q[q.start_utc_s<cutoff]
        rows,intervals=score(observed,name,train_n,7 if name=="weekly_blocks" else 1)
        if name!="weekly_blocks":
            scores.extend(rows)
        all_intervals.extend(intervals)
    scores=pd.DataFrame(scores)
    all_intervals=pd.DataFrame(all_intervals)
    scores.to_csv(output/"all_scores.csv",index=False)
    all_intervals.to_csv(output/"intervals.csv",index=False)
    daily=[]
    for day,z in q.groupby("day"):
        for label,group in [("B",z),("S",z[z.same_day==1]),("X",z[z.same_day==0])]:
            daily.append(dict(date=iso(day*DAY)[:10],group=label,n=len(group),
                              prefixes=int(group.n_prefixes.sum()),mean_h=(group.finish_utc_s-group.start_utc_s).mean()/3600,
                              **group[COLS].mean().to_dict()))
    pd.DataFrame(daily).to_csv(output/"daily.csv",index=False)
    prof=boundary_profile(q.start_utc_s.values,q.finish_utc_s.values,q.boost_B.values)
    prof.to_csv(output/"clock_full.csv",index=False)

    cells=scores.loc[scores.analysis=="order",["train","test","ntrain","ntest","boost","median","gap"]]
    contrasts=all_intervals.query("analysis=='order' and model=='boost' and term in @PRIMARY")
    contrasts=contrasts[["term","estimate","lo","hi"]]
    require(tuple(cells.train+cells.test)==CELLS and tuple(contrasts.term)==PRIMARY,"Bad export order")
    require(contrasts.notna().all().all() and cells.notna().all().all(),"Unsupported primary cell")
    np.testing.assert_allclose(prof.loc[0,"delta"],contrasts.iloc[0].estimate,atol=1e-8)
    np.testing.assert_allclose(prof.pooled+prof.placement,prof.delta,atol=1e-8)
    vol=pd.read_csv(output/"volume.csv",float_precision="round_trip")
    require(len(vol)==PLAN["volume_refits"] and (vol.orders==train_n["S"]).all(),"Control sizes")
    diagnostics={"right_edge_cutoff_utc":iso(cutoff),
                 "random_refit_delta_quantiles_min_q25_median_q75_max":
                     vol.delta.quantile([0,.25,.5,.75,1]).tolist(),
                 "random_refit_mean_delta":float(vol.delta.mean()),
                 "seeded_refits_exceeding_restricted_delta":int((vol.delta>contrasts.iloc[1].estimate).sum()),
                 "test_days":q.day.nunique(),
                 "clock_minimum_delta_hour":int(prof.delta.idxmin()),
                 "clock_maximum_delta_hour":int(prof.delta.idxmax()),
                 "share_abs_error_overnight_equal_orders":float(q.loc[q.same_day==0,"boost_B"].sum()/q.boost_B.sum())}
    (output/"diagnostics.json").write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+"\n")
    for filename,frame in (("scores",cells),("contrasts",contrasts),
                           ("clock",prof[["hour","coverage","delta","pooled"]])):
        frame.to_csv(output/f"{filename}.csv",index=False,float_format="%.2f",na_rep="nan")
    print(cells.round(2).to_string(index=False))
    print(contrasts.round(2).to_string(index=False))
    print(json.dumps(diagnostics,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    summarize(p.parse_args().out)
