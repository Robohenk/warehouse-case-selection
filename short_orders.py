"""Remove spans >= 24 h at both stages, then test the extra midnight restriction."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from warehouse import Design, DAY, PLAN, ingest, obtain, partitions, require
from estimate import date_draws


def nested_masks(duration, same):
    short = duration < DAY
    require(not (same & ~short).any(),"A same-day order cannot span 24 hours")
    return {"under_24h":short, "same":same, "overnight_short":short & ~same,
            "all":np.ones(len(same),bool), "overnight":~same, "at_least_24h":~short}


def run(data,out):
    q,x,counts,cum,_=ingest(obtain(data))
    _,_,part=partitions(q)
    m=Design(q,x,counts,cum)
    tr,te=part["final_train"],part["test"]
    masks=nested_masks(q.duration.values,q.same.values)
    h=tr & masks["under_24h"]
    val=pd.read_csv(out/"validation.csv")
    rounds=int(val.loc[val.chosen,"trees"].item())
    pred=m.fit(h,te,rounds,baseline=False)[0]["boost"]
    obs=pd.read_csv(out/"predictions.csv.gz",dtype={"order":str},float_precision="round_trip")
    keys=x.iloc[m.rows(te)]
    np.testing.assert_array_equal(obs.order,keys.order)
    np.testing.assert_array_equal(obs["index"],keys["index"])
    np.testing.assert_allclose(obs.target_min,keys.target,rtol=0,atol=1e-8)
    obs["boost_H"]=pred
    obs[["order","index","boost_H"]].to_csv(out/"predictions_H.csv.gz",index=False,
                                           compression={"method":"gzip","mtime":0})
    loss=obs[["boost_B","boost_H","boost_S"]].sub(obs.target_min,axis=0).abs().groupby(obs.order).mean()
    require(loss.index.equals(q.index[te]),"Unexpected test case set")
    loss["date"]=q.date[te]
    loss["d"]=loss.boost_S-loss.boost_H
    days=np.sort(loss.date.unique())
    draws=date_draws(len(days),PLAN["daily_resamples"],PLAN["daily_seed"])
    rows=[]
    for group,mask in masks.items():
        subset=loss[mask[te]]
        daily=subset.groupby("date").d.agg(["sum","size"]).reindex(days,fill_value=0)
        denom=draws @ daily["size"].values
        require((denom>0).all(),"Undefined subgroup contrast")
        lo,hi=np.quantile((draws @ daily["sum"].values)/denom,[.025,.975])
        b,y,s=subset[["boost_B","boost_H","boost_S"]].mean()
        rows.append(dict(test=group,orders=len(subset),train_B=tr.sum(),train_H=h.sum(),
                         train_S=(tr & q.same.values).sum(),broad=b,short=y,same=s,
                         H_minus_B=y-b,S_minus_H=s-y,lo=lo,hi=hi,S_minus_B=s-b))
    result=pd.DataFrame(rows)
    require(result.loc[0,"orders"]==result.loc[1:2,"orders"].sum(),"Inconsistent under-24h partition")
    result.to_csv(out/"subday_full.csv",index=False)
    result.iloc[:3].to_csv(out/"subday.csv",index=False,float_format="%.2f",
                           columns=["test","orders","short","same","S_minus_H","lo","hi"])
    print(result.round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.out)
