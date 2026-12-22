"""Re-estimate the warehouse comparison from the CSV and plan, with no imported study code.

Use Python, NumPy, pandas and XGBoost versions specified in the study requirements.
Pass the raw later-period file and plan as positional arguments. Use --volume for
the thirty extra random size-matched refits. stdout contains one JSON object per line.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for name in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import xgboost as xgb


def report(stage, **data):
    print(json.dumps({"stage": stage, **data}, default=lambda v: v.item()), flush=True)


def ingest(path):
    events = pd.read_csv(path, usecols=["case:concept:name","concept:name","time:timestamp"],
                         keep_default_na=False, dtype=str).rename(columns={
                             "case:concept:name":"id", "concept:name":"label", "time:timestamp":"t"})
    assert events.id.ne("").all() and events.label.ne("").all()
    events.t = pd.to_datetime(events.t, format="ISO8601", utc=True, errors="coerce")
    corrupt = events.loc[events.t.isna(), "id"].unique()
    clean = events[~events.id.isin(corrupt)]
    cases = clean.groupby("id", sort=True).t.agg(start="min", finish="max")
    cases = cases.loc[cases.finish > cases.start].copy()
    cases["S"] = cases.start.dt.normalize() == cases.finish.dt.normalize()
    # Pivot a count of events rather than indicators. Sort on order ID, then time.
    at_time = clean.groupby(["id", "t", "label"]).size().unstack("label", fill_value=0).sort_index()
    at_time = at_time[at_time.index.get_level_values("id").isin(cases.index)]
    groups = at_time.groupby(level="id")
    current = at_time[groups.cumcount(ascending=False) > 0].copy()
    assert len(current) == len(at_time)-len(cases)
    ids = current.index.get_level_values("id")
    dates = current.index.get_level_values("t")
    rows = cases.loc[ids].reset_index()
    stamp = pd.Series(dates)
    j = current.groupby(level="id").cumcount().to_numpy()+1
    gap = stamp.diff().dt.total_seconds().to_numpy()/60
    gap[j==1] = 0
    elapsed = (stamp-rows.start).dt.total_seconds()/60
    features = np.column_stack((j, elapsed, gap, dates.hour, dates.weekday))
    truth = (rows.finish-stamp).dt.total_seconds().to_numpy()/60
    assert (truth>0).all()
    first = j==1
    duration = (cases.finish-cases.start).dt.total_seconds()/3600
    report("raw",events=len(events), invalid_orders=len(corrupt), duplicates=clean.duplicated().sum(),
           orders=len(cases), all_timestamp_batches=len(at_time), prefixes=len(rows),
           multi_event_prefixes=(current.sum(axis=1)>1).sum(), min_evt=clean.t.min().isoformat(),
           max_evt=clean.t.max().isoformat(), duration_h=duration.agg(["min","median","mean","max"]).to_dict(),
           S_at_start=(at_time.loc[groups.cumcount()==0,"S"]>0).sum(),
           A120_at_end=(at_time.loc[groups.cumcount(ascending=False)==0,"A120"]>0).sum())
    cases["prefixes"] = np.diff(np.r_[np.flatnonzero(first),len(first)])
    return cases, current, features, truth


def partition(cases, plan):
    starts = cases.start.sort_values()
    def cutoff(percent):
        return starts.iloc[math.ceil(percent*len(starts)/100)-1].normalize()
    dev = cutoff(plan["validation_percentile"])
    out = cutoff(plan["test_percentile"])
    masks = {"dev":cases.finish<dev, "valid":(cases.start>=dev)&(cases.finish<out),
             "B":cases.finish<out, "S":(cases.finish<out)&cases.S, "test":cases.start>=out}
    report("partitions", validation=dev.isoformat(), test=out.isoformat(),
           open_dev=((cases.start<dev)&(cases.finish>=dev)).sum(),
           open_test=((cases.start<out)&(cases.finish>=out)).sum(),
           totals={key:[mask.sum(), (mask&cases.S).sum(), cases.loc[mask, "prefixes"].sum()]
                   for key,mask in masks.items()})
    return {k:v.to_numpy() for k,v in masks.items()}


def build_design(current, features, train_rows):
    seen = (current.to_numpy()[train_rows].sum(axis=0)>0)
    active = current.loc[:,seen].copy()
    active["UNKNOWN"] = current.loc[:,~seen].sum(axis=1)
    accumulated = active.groupby(level="id").cumsum()
    # Use the manuscript's listed feature order. Codes are lexical within each count block.
    return np.column_stack((features, active, accumulated)).astype("float32"), active.columns.tolist()


def expand(cases, mask):
    return np.repeat(mask, cases.prefixes.to_numpy())


def tree_forecast(X, y, train, evaluate, weights, rounds, plan):
    m = xgb.XGBRegressor(n_estimators=rounds, **plan["model"])
    m.fit(X[train], y[train], sample_weight=weights[train])
    return np.maximum(m.predict(X[evaluate]).astype("float64"), 0)


def median_forecast(X, y, train, evaluate, threshold):
    lookup = pd.Series(y[train]).groupby(X[train,0]).agg(["median","size"])
    supported = lookup["median"].where(lookup["size"]>=threshold)
    supported.iloc[0] = lookup["median"].iloc[0]
    lookup_table = supported.reindex(range(1, int(X[:,0].max())+1)).ffill()
    return np.maximum(lookup_table.to_numpy()[X[evaluate,0].astype(int)-1],0)


def mean_by_case(errors, k):
    return np.add.reduceat(errors, np.r_[0,np.cumsum(k)[:-1]]) / k


def estimate(path, plan, volume=False):
    cases, current, features, y = ingest(path)
    masks = partition(cases,plan)
    row = {k:expand(cases,v) for k,v in masks.items()}
    w = np.repeat(1/cases.prefixes.to_numpy(), cases.prefixes.to_numpy())
    X, labels = build_design(current, features, row["dev"])
    validation = {}
    for rounds in plan["rounds"]:
        prediction = tree_forecast(X,y,row["dev"],row["valid"],w,rounds,plan)
        err = np.abs(prediction-y[row["valid"]])
        validation[rounds] = mean_by_case(err, cases.prefixes.to_numpy()[masks["valid"]]).mean()
        report("validation",rounds=rounds, order_mae=validation[rounds], labels=labels)
    chosen = min(sorted(validation), key=validation.get)
    test = cases.loc[masks["test"]].copy()
    k = test.prefixes.to_numpy()
    observed = y[row["test"]]
    errors = {"tree":{}, "median":{}}
    for fit in ("B","S"):
        X, labels = build_design(current, features, row[fit])
        tree = tree_forecast(X,y,row[fit],row["test"],w,chosen,plan)
        median = median_forecast(X,y,row[fit],row["test"],plan["median_min_orders"])
        report("fit",train=fit, rounds=chosen, labels=labels)
        for name, pred in [("tree",tree), ("median",median)]:
            errors[name][fit] = np.abs(observed-pred)
    for name,pair in errors.items():
        describe(name,test,pair,plan)
    if volume:
        reference = mean_by_case(errors["tree"]["B"],k).mean()
        rng = np.random.default_rng(plan["volume_seed"])
        differences = []
        for rep in range(plan["volume_refits"]):
            select = rng.choice(np.flatnonzero(masks["B"]), size=masks["S"].sum(),replace=False)
            keep = np.zeros(len(cases),dtype=bool)
            keep[select] = True
            rows = expand(cases,keep)
            X, _ = build_design(current,features,rows)
            pred = tree_forecast(X,y,rows,row["test"],w,chosen,plan)
            value = mean_by_case(np.abs(observed-pred),k).mean()-reference
            differences.append(value)
            report("volume", draw=rep+1, diff=value)
        report("volume_summary", minimum=min(differences), median=np.median(differences),
               maximum=max(differences))


def describe(name,test,pair,plan):
    k = test.prefixes.to_numpy()
    same = test.S.to_numpy()
    groups = {"B":np.ones(len(test),dtype=bool), "S":same, "X":~same}
    first = np.r_[0,np.cumsum(k)[:-1]]
    means = {fit:mean_by_case(err,k) for fit,err in pair.items()}
    inputs = {"order":(means, np.ones(len(test))), "prefix":(means, k),
              "first":({fit:err[first] for fit,err in pair.items()},np.ones(len(test))),
              "edge":(means, (test.start<(test.finish.max()-pd.Timedelta(hours=plan["right_edge_hours"]))).to_numpy())}
    for weighting,(values,weight) in inputs.items():
        scores = {fit+ev:np.average(v[mask],weights=weight[mask])
                  for fit,v in values.items() for ev,mask in groups.items()}
        E = scores["BS"]-scores["BB"]
        T = scores["SB"]-scores["BB"]
        D = scores["SS"]-scores["BB"]
        report("scores", model=name, weighting=weighting, n=int(weight.sum()), scores=scores,
               E=E,T=T,D=D,I=D-E-T, same_refit=scores["SS"]-scores["BS"],
               overnight_refit=scores["SX"]-scores["BX"])
    if name=="tree":
        extras(test, means,plan)


def extras(test, means,plan):
    broad, restricted = means["B"], means["S"]
    same = test.S.to_numpy()
    duration = (test.finish-test.start).dt.total_seconds().to_numpy()/3600
    prob = np.maximum(0,1-duration/24)
    pooled = np.average(broad,weights=prob)
    crossover = (duration<24)&~same
    delta = restricted-broad
    report("continuous", probability=prob.mean(), pooled=pooled, duration_effect=pooled-broad.mean(),
           placement=broad[same].mean()-pooled, long=(duration>=24).sum(),
           under24_score=broad[duration<24].mean(), short_overnight=crossover.sum(),
           short_overnight_refit=delta[crossover].mean(), overnight_error_share=broad[~same].sum()/broad.sum(),
           tipping_share=-delta[same].mean()/(delta[~same].mean()-delta[same].mean()))
    for hour in range(24):
        shift = pd.Timedelta(hours=hour)
        keep = ((test.start-shift).dt.floor("D") == (test.finish-shift).dt.floor("D")).to_numpy()
        report("clock", hour=hour, orders=keep.sum(), share=keep.mean(), mae=broad[keep].mean())
    # Each row of 'draw' indexes days with replacement. All cells share every draw.
    idx = test.start.dt.normalize()
    days = idx.nunique()
    total = pd.DataFrame({"n":1, "s":same.astype(int), "broad":broad,
                          "restricted":restricted,"broad_s":broad*same,"restricted_s":restricted*same},
                         index=idx).groupby(level=0,sort=True).sum().to_numpy()
    for block in (1,7):
        reps, seed = [plan[("daily" if block==1 else "additional_week")+"_"+key]
                      for key in ("resamples","seed")]
        rng = np.random.default_rng(seed)
        i = rng.integers(days,size=(reps,math.ceil(days/block),1))
        draw = ((i+np.arange(block))%days).reshape(reps,-1)[:,:days]
        n, s, b, r, bs, rs = total[draw].sum(axis=1).T
        assert np.all((n>s)&(s>0))
        contrasts = {"E":bs/s-b/n,"T":(r-b)/n,"D":rs/s-b/n,
                     "I":(rs-bs)/s-(r-b)/n, "same":(rs-bs)/s,
                     "overnight":((r-rs)-(b-bs))/(n-s)}
        report("paired_interval", days=days, draws=reps, block=block, seed=seed,
               intervals={k:np.quantile(v,[.025,.975]).tolist() for k,v in contrasts.items()})
if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so validation assertions stay enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("--volume",action="store_true")
    args = p.parse_args()
    report("environment",python=sys.version, pandas=pd.__version__,numpy=np.__version__,xgboost=xgb.__version__,
           csv_sha256=hashlib.sha256(args.log.read_bytes()).hexdigest(),
           plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest())
    estimate(args.log,json.loads(args.plan.read_text()),args.volume)
    report("complete",volume=args.volume)
