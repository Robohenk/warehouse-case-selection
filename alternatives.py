"""Exploratory median baselines, equal-prefix training and separate tuning checks."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from warehouse import Design, PLAN, ingest, obtain, partitions, require
from refit_checks import compare, losses

# Elapsed minutes at the upper end of each closed-right bin. Last bin is open.
BREAKS = [5,15,30,60,120,240,480,720,1440,2880]


def medians(sorted_train, keys, weighted, minimum):
    """Use the smallest value reaching half the weight for weighted medians."""
    groups = sorted_train.groupby(keys)
    if weighted:
        half = groups.weight.transform("sum")/2
        reached = groups.weight.cumsum() >= half-1e-10
        med = sorted_train[reached].groupby(keys).target.first()
    else:
        med = groups.target.median()
    return med.loc[groups.size()>=minimum]


def baseline_series(training, test, weighted, minimum):
    """At each depth, back off to prior keys if a cell has too few training orders."""
    sorted_train = training.sort_values("target")
    base = medians(sorted_train, ["index"], weighted, minimum)
    require(1 in base, "Insufficient index-one support for this check")
    index = test["index"]
    fallback = base.reindex(range(1,int(index.max())+1)).ffill().reindex(index).to_numpy()
    yield "index",fallback
    for extra in (["hour","weekday"],["elapsed_bin","hour","weekday"]):
        pred = fallback
        for depth in range(1,len(extra)+1):
            keys = ["index",*extra[:depth]]
            lookup = medians(sorted_train,keys,weighted,minimum)
            local = lookup.reindex(pd.MultiIndex.from_frame(test[keys])).to_numpy()
            pred = np.where(np.isnan(local),pred,local)
            yield "_".join(keys),pred


def no_weights(model, train, test, rounds):
    """Use XGBoost's default weighting, distinct from an explicit vector of ones."""
    rows,target=model.rows(train),model.rows(test)
    x_train,x_test,_=model.features(rows,target)
    booster=XGBRegressor(n_estimators=rounds,**PLAN["model"])
    booster.fit(x_train,model.y[rows])
    abs_err=np.abs(model.y[target]-np.maximum(0,booster.predict(x_test).astype(float)))
    return pd.Series(abs_err).groupby(model.oids[target]).mean().values


def run(data,out):
    q,x,counts,cum,_=ingest(obtain(data))
    _,_,parts=partitions(q)
    design=Design(q,x,counts,cum)
    tr,te=parts["final_train"],parts["test"]
    same=q.same.to_numpy()
    x["weight"]=design.weights
    x["elapsed_bin"]=np.searchsorted(BREAKS,x.elapsed)
    test=x.iloc[design.rows(te)]
    saved=pd.read_csv(out/"predictions.csv.gz",dtype={"order":str},float_precision="round_trip")
    np.testing.assert_array_equal(saved.order,test.order)
    np.testing.assert_array_equal(saved["index"],test["index"])
    cells={}
    for tag,mask in [("B",tr),("S",tr & same)]:
        train=x.iloc[design.rows(mask)]
        for weighted in (False,True):
            for keys,pred in baseline_series(train,test,weighted,PLAN["median_min_orders"]):
                if not weighted and keys=="index":
                    np.testing.assert_allclose(pred,saved["median_"+tag],atol=1e-8,rtol=0)
                table = (abs(test.target-pred)).groupby(test.order).mean()
                require(table.index.equals(q.index[te]),"Mismatched median losses")
                cells.setdefault((weighted,keys),{})[tag]=table.values
    rows=[dict(weighted=w,keys=k,**compare(fit["B"],fit["S"],same[te]))
          for (w,k),fit in cells.items()]
    pd.DataFrame(rows).to_csv(out/"baselines.csv",index=False)

    # Refit with weights of one per training row. Evaluation still weights orders equally.
    rows=[]
    for name, train, score, model in [
        ("validation",parts["development"],parts["validation"],design),
        ("equal_prefix_fit",tr,te,Design(q,x,counts,cum)),
        ("implicit_unit_weights",tr,te,design)
    ]:
        if name=="equal_prefix_fit":
            model.weights=np.ones_like(model.weights)
        for k in PLAN["rounds"]:
            calc=no_weights if name=="implicit_unit_weights" else losses
            b=calc(model,train,score,k)
            s=calc(model,train & same,score,k)
            rows.append(dict(check=name, trees=k, **compare(b,s,same[score])))
    pd.DataFrame(rows).to_csv(out/"alternative_fit.csv",index=False)
    print("Validated the historical baseline. Exported median and training checks.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.out)
