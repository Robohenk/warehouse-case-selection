"""Independent check from the downloaded CSV, without importing the analysis modules.

Reconstruct prefixes and medians using Python collections, apply stored boosters
to the independently encoded test data, rescore all reported cells and the clock
profile, and compare the primary intervals using a separate daily calculation.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from xgboost import Booster

ROOT=Path(__file__).resolve().parent
UTC=timezone.utc


def load(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8",newline="") as fp:
        yield from csv.DictReader(fp)


def check(test, why):
    if not test:
        raise RuntimeError(why)


def near(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def calendar(t):
    return datetime.fromtimestamp(t,UTC)


def forecast_times(trace):
    # This independent trigger uses the current batch, not a future timestamp.
    return [t for t in sorted(trace) if "A120" not in trace[t]]


def verify(data,out):
    info=json.loads((ROOT/"source.json").read_text())
    raw=data/info["file"]
    with raw.open("rb") as src:
        check(hashlib.file_digest(src,"sha256").hexdigest()==info["sha256"],"Source checksum")
    times=defaultdict(lambda:defaultdict(list))
    for row in load(raw):
        ts=datetime.fromisoformat(row["time:timestamp"])
        check(ts.utcoffset().total_seconds()==0 and ts.microsecond==0,"Non-UTC or subsecond data")
        times[row["case:concept:name"]][int(ts.timestamp())].append(row["concept:name"])
    starts=sorted(min(trace) for trace in times.values())
    def boundary(num):
        rank=(len(times)*num + 9)//10
        return int(calendar(starts[rank-1]).replace(hour=0,minute=0,second=0).timestamp())
    v,u=boundary(6),boundary(7)
    ledger={r["order"]:r for r in load(out/"orders.csv.gz")}
    check(set(ledger)==set(times),"Lost order IDs")
    train={"B":defaultdict(list),"S":defaultdict(list)}
    test=[]
    training_ids=[]
    for oid in sorted(times):
        trace=sorted(times[oid])
        start,finish=trace[0],trace[-1]
        check(forecast_times(times[oid])==trace[:-1] and times[oid][finish].count("A120")==1,
              "Exact A120 marker does not uniquely identify terminal batch")
        same=calendar(start).date()==calendar(finish).date()
        status="test" if start>=u else "train" if finish<u else "open_at_test"
        line=ledger[oid]
        check(line["split"]==status and int(line["same_day"])==same,"Split or day membership")
        check((int(line["start_utc_s"]),int(line["finish_utc_s"]),int(line["n_prefixes"]))==
              (start,finish,len(trace)-1),"Incorrect case summary")
        check(int(line["development"])==(finish<v) and int(line["validation"])==(start>=v and finish<u),
              "Incorrect development split")
        if status=="train":
            training_ids.append(oid)
            for j,t in enumerate(trace[:-1],1):
                train["B"][j].append((finish-t)/60)
                if same:
                    train["S"][j].append((finish-t)/60)
        if status=="test":
            test.append(oid)

    med={m:{j:statistics.median(vs) for j,vs in tab.items() if len(vs)>=30 or j==1}
         for m,tab in train.items()}
    models={}
    buffers={}
    cols={}
    for m in "BS":
        model=Booster(params={"nthread":1})
        model.load_model(out/f"trees_{m}.ubj")
        model.set_param({"nthread":1})
        models[m]=model
        cols[m]=json.loads((out/f"model_{m}.json").read_text())["columns"]
        buffers[m]=[]
    predictions=iter(load(out/"predictions.csv.gz"))
    stored={m:[] for m in "BS"}
    losses=[]
    first_vectors=set()
    for oid in test:
        trace=times[oid]
        ordered=sorted(trace)
        s,f=ordered[0],ordered[-1]
        history=Counter()
        current_losses=[]
        prev=s
        for j,t in enumerate(forecast_times(trace),1):
            row=next(predictions)
            check((row["order"],int(row["index"]),int(row["time_utc_s"]))==(oid,j,t),"Prediction keys")
            label=(f-t)/60
            near_target=float(row["target_min"])
            check(abs(near_target-label)<1e-10,"Bad target")
            now=Counter(trace[t])
            history.update(now)
            features=dict(index=j,elapsed=(t-s)/60,gap=(t-prev)/60,hour=calendar(t).hour,
                          weekday=calendar(t).weekday())
            if j==1:
                check(now==Counter(["S","A005"]), "Unexpected initial activity counts")
                first_vectors.add((features["hour"],features["weekday"]))
            case_loss=[]
            for m in "BS":
                for prefix,hist in [("now_",now),("cum_",history)]:
                    for code,n in hist.items():
                        key=prefix+code if prefix+code in cols[m] else prefix+"UNKNOWN"
                        features[key]=features.get(key,0)+n
                buffers[m].append([features.get(k,0) for k in cols[m]])
                features={k:w for k,w in features.items() if not k.startswith(("now_", "cum_"))}
                forecast=float(row["boost_"+m])
                stored[m].append(forecast)
                ref=med[m][max(k for k in med[m] if k<=j)]
                check(abs(float(row["median_"+m])-ref)<1e-8,"Median mismatch")
                case_loss.extend([abs(forecast-label),abs(ref-label)])
            current_losses.append(case_loss)
            prev=t
        losses.append((s,f,len(current_losses),np.mean(current_losses,axis=0),current_losses[0]))
    check(next(predictions,None) is None,"Extra test forecasts")
    for m in "BS":
        p=models[m].inplace_predict(np.asarray(buffers[m],dtype=np.float32))
        near(np.maximum(p,0),stored[m],0)
    check(len(first_vectors)==168, "Unexpected first forecast variation")
    print("Exact terminal-code replay and first-vector checks passed.")
    print("All splits, targets, median forecasts and saved tree predictions verified.",flush=True)
    s=np.array([r[0] for r in losses])
    f=np.array([r[1] for r in losses])
    k=np.array([r[2] for r in losses])
    error=np.vstack([r[3] for r in losses])
    first=np.vstack([r[4] for r in losses])
    same=np.array([calendar(a).date()==calendar(b).date() for a,b in zip(s,f)])
    eligible=s < (max(map(max,times.values()))-192*3600)
    for r in load(out/"all_scores.csv"):
        key=r["analysis"]
        mask={"B":np.ones(len(s),dtype=bool),"S":same,"X":~same}[r["test"]].copy()
        if key=="without_edge":
            mask &= eligible
        offset=0 if r["train"]=="B" else 2
        e=first if key=="first" else error
        near(int(r["ntest"]),mask.sum())
        near(int(r["ntrain"]),len(train[r["train"]][1]))
        av=np.average(e[mask,offset:offset+2],axis=0,weights=k[mask] if key=="prefix" else None)
        near(av,[float(r["boost"]),float(r["median"])])
        near(av[0]-av[1],float(r["gap"]))
    # Integrate all 86,400 placements at one-second resolution by a difference
    # array of excluded arcs. Event times are integral so each second represents
    # an interval of the same length in the continuous integral.
    changes=np.zeros((86401,2))
    def add(a,b,value):
        if b>a:
            changes[a]+=value
            changes[b]-=value
    for start,finish,ae in zip(s,f,error[:,0]):
        duration=finish-start
        if duration>=86400:
            continue
        vct=np.array([1.,ae])
        a,b=start%86400,finish%86400
        if a<b:
            add(0,a+1,vct)
            add(b+1,86400,vct)
        elif a>b:
            add(b+1,a+1,vct)
    sweep=changes.cumsum(axis=0)[:-1]
    pool=sweep[:,1].sum()/sweep[:,0].sum()
    base=error[:,0].mean()
    for r in load(out/"clock_full.csv"):
        n,total=sweep[int(r["hour"])*3600]
        near(n,int(r["n"]))
        near(100*n/len(s),float(r["coverage"]))
        near(total/n-base,float(r["delta"]))
        near(pool-base,float(r["pooled"]))
    print("Scores, all 24 hours and the continuous pooled score independently verified.",flush=True)

    # Daily resampling via a direct array of draws rather than a matrix of counts.
    days=s//86400
    daily=[]
    for day in sorted(set(days)):
        a=days==day
        b=a & same
        daily.append([a.sum(),b.sum(),error[a,0].sum(),error[a,2].sum(),error[b,0].sum(),error[b,2].sum()])
    ids=np.random.default_rng(2028).choice(len(daily),size=(2000,len(daily)),replace=True)
    allsets=np.vstack([np.sum(daily,axis=0),np.asarray(daily)[ids].sum(axis=1)])
    n,ns,a,b,c,d=allsets.T
    bb,sb,bs,ss=a/n,b/n,c/ns,d/ns
    expected=[bs-bb,sb-bb,ss-bb,ss-bs-sb+bb]
    report=[r for r in load(out/"intervals.csv") if r["analysis"]=="order" and r["model"]=="boost"]
    for term,z in zip("ETDI",expected):
        r=next(r for r in report if r["term"]==term)
        near([z[0],*np.percentile(z[1:],[2.5,97.5])],[float(r[c]) for c in ("estimate","lo","hi")])
    rng=np.random.default_rng(2029)
    volume=list(load(out/"volume.csv"))
    check(len(volume)==30,"Missing volume fit")
    for r in volume:
        selection=sorted(rng.choice(training_ids,len(train["S"][1]),replace=False))
        digest=hashlib.sha256(("\n".join(selection)+"\n").encode()).hexdigest()
        check(digest==r["order_list_sha256"],"Incorrect random training sample")
        near(float(r["order_mae"])-base,float(r["delta"]))
    print("Primary paired intervals and 30 sample identities verified.")
    print(f"PASS. {len(times)} input orders, {len(s)} test orders, {k.sum()} forecasts per predictor.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    opts=parser.parse_args()
    verify(opts.data,opts.out)
