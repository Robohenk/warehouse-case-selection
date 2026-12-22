"""Choose on validation, score the two final fits and refit the volume controls."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from warehouse import (PLAN, ROOT, SOURCE, Design, describe, ingest, iso,
                       obtain, partitions, require, sha)


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def fit(folder, output):
    output.mkdir(exist_ok=True, parents=True)
    file=obtain(folder)
    q,x,counts,cum,info=ingest(file)
    require((len(q),info["events"])==(41927,330709), "Check the selected release")
    require(info["offsets"]==["+00:00"],"Confirm time scale")
    v,u,part=partitions(q)
    design=Design(q,x,counts,cum)
    dev,val,final,test=[part[k] for k in ("development","validation","final_train","test")]
    info.update(validation_cutoff=iso(v), test_cutoff=iso(u), source_sha256=sha(file))
    write_json(output/"ingestion.json",info)
    groups=describe(q,part)
    groups.to_csv(output/"cohorts.csv",index=False)
    print(groups.loc[groups.orders>0,["partition","group","orders","prefixes","start_dates"]].to_string(index=False))
    train_masks={"B":final, "S":final & q.same.to_numpy()}
    require(train_masks["S"].sum()>0 and train_masks["S"].sum()<final.sum(),
            "Insufficient support in train")
    val_scores=[]
    for n in PLAN["rounds"]:
        predictions, _, _=design.fit(dev,val,n,baseline=False)
        val_scores.append(dict(trees=n,order_mae=design.loss(val,predictions["boost"])))
    choice=min(val_scores,key=lambda row:(row["order_mae"],row["trees"]))["trees"]
    print("Validation",val_scores,"Chosen trees",choice,flush=True)
    pd.DataFrame(val_scores).assign(chosen=lambda d:d.trees==choice).to_csv(output/"validation.csv",index=False)

    met=pd.DataFrame(index=q.index)
    met["start_utc_s"]=q.start
    met["finish_utc_s"]=q.finish
    met["n_prefixes"]=q.k
    met["same_day"]=q.same.astype(int)
    met["split"]=np.select([final,test],["train","test"],default="open_at_test")
    met["development"]=dev.astype(int)
    met["validation"]=val.astype(int)
    met.to_csv(output/"orders.csv.gz", compression={"method":"gzip","mtime":0})

    obs=x.iloc[design.rows(test)][["order","index","t","target"]].copy()
    obs.columns=["order","index","time_utc_s","target_min"]
    for name, mask in train_masks.items():
        pred, model, names=design.fit(mask,test,choice)
        for predictor, vector in pred.items():
            obs[predictor+"_"+name]=vector
        write_json(output/f"model_{name}.json",
                   {"columns":names, "booster_config":json.loads(model.get_booster().save_config()),
                    "fit_options":{**PLAN["model"],"n_estimators":choice}})
        model.get_booster().save_model(output/f"trees_{name}.ubj")
    obs.to_csv(output/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    broad=design.loss(test,obs.boost_B.to_numpy())
    print(f"Broad test MAE {broad:.6f}",flush=True)

    # Sampling operates on unique orders. Use all their prefixes in a refit.
    pool=np.flatnonzero(final)
    size=train_masks["S"].sum()
    rng=np.random.default_rng(PLAN["volume_seed"])
    controls=[]
    for draw in range(1,PLAN["volume_refits"]+1):
        ids=np.sort(rng.choice(pool,size,replace=False))
        digest=hashlib.sha256(("\n".join(q.index[ids])+"\n").encode()).hexdigest()
        mask=np.zeros(len(q),dtype=bool)
        mask[ids]=True
        pred, _, names=design.fit(mask,test,choice,baseline=False)
        loss=design.loss(test,pred["boost"])
        controls.append(dict(draw=draw, orders=size, prefixes=int(q.k.values[ids].sum()),
                             columns=len(names),order_mae=loss,delta=loss-broad,
                             order_list_sha256=digest))
        if draw%5==0:
            print("Size-matched refits completed",draw,flush=True)
    pd.DataFrame(controls).to_csv(output/"volume.csv",index=False)
    write_json(output/"environment.json",
               {"python":platform.python_version(),"machine":platform.machine(),
                "system":platform.system(),
                "versions":{k:version(k) for k in ["xgboost-cpu","numpy","pandas","scipy","scikit-learn"]},
                "threads":1,"file_id":SOURCE["file_id"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args=p.parse_args()
    fit(args.data,args.out)
