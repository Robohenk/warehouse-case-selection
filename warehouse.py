"""Input validation, observation times, chronological partitions and predictors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT / "source.json").read_text())
PLAN = json.loads((ROOT / "plan.json").read_text())
DAY = 86400
CORE = ["index", "elapsed", "gap", "hour", "weekday"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def obtain(folder):
    """The versioned file is accepted only if its size and SHA-256 both match."""
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / SOURCE["file"]
    if not file.exists():
        part = file.with_suffix(".part")
        req = urllib.request.Request(SOURCE["download_url"], headers={"User-Agent": "WarehouseCaseStudy/1.0"})
        with urllib.request.urlopen(req, timeout=180) as src, open(part, "wb") as target:
            shutil.copyfileobj(src, target)
        require(sha(part) == SOURCE["sha256"], "Unexpected download. Check source.json.")
        part.replace(file)
    require(file.stat().st_size == SOURCE["bytes"] and sha(file) == SOURCE["sha256"],
            "Input differs from frozen source. The program will not overwrite local data.")
    return file


def iso(seconds):
    return pd.Timestamp(int(seconds), unit="s", tz="UTC").isoformat()


def ingest(file):
    d = pd.read_csv(file, dtype=str, keep_default_na=False, encoding="utf-8")
    info = {"events": len(d), "duplicate_full_rows_beyond_first": int(d.duplicated().sum())}
    return prepare(d[list(SOURCE["fields"])].rename(columns=SOURCE["fields"]), info)


def prepare(events, info=None):
    """Process full order histories for labels. Do not copy future values into features."""
    info = {} if info is None else info.copy()
    d = events.copy()
    info["unassigned_events"] = int((d.order == "").sum())
    d = d.loc[d.order != ""].copy()
    info["assigned_orders"] = d.order.nunique()
    info["missing_activity"] = int((d.activity == "").sum())
    d["activity"] = d.activity.replace("", "__MISSING__")
    info["offsets"] = sorted(d.time.str[-6:].unique().tolist())
    d["time"] = pd.to_datetime(d.time, format="ISO8601", utc=True, errors="coerce")
    bad = d.loc[d.time.isna(), "order"].unique()
    info["bad_time_orders"] = len(bad)
    info["bad_time_order_events"] = int(d.order.isin(bad).sum())
    d = d.loc[~d.order.isin(bad)].copy()
    ns = d.time.astype("int64")
    require((ns % 10**9 == 0).all(), "Source has subsecond times. Preserve precision before proceeding.")
    d["t"] = ns // 10**9
    info["duplicate_event_triples_beyond_first"] = int(d.duplicated(["order", "t", "activity"]).sum())
    d.sort_values(["order", "t", "activity"], inplace=True, ignore_index=True)
    grouped = d.groupby("order", sort=True)
    q = grouped.t.agg(start="min", finish="max", events="size", times="nunique")
    info["one_time_orders"] = int((q.times < 2).sum())
    info["one_time_events"] = int(q.loc[q.times < 2, "events"].sum())
    q = q[q.times >= 2].copy()
    d = d.loc[d.order.isin(q.index)].copy()
    q["k"] = q.times - 1
    q["date"] = q.start // DAY
    q["duration"] = q.finish - q.start
    q["same"] = same_day(q.start, q.finish)
    info.update(eligible_orders=len(q), eligible_events=len(d), prefixes=int(q.k.sum()),
                first_time=iso(d.t.min()), last_time=iso(d.t.max()),
                max_hours=float(q.duration.max()/3600), mean_hours=float(q.duration.mean()/3600),
                median_hours=float(q.duration.median()/3600),
                activity_frequencies={k:int(v) for k,v in d.activity.value_counts().items()})
    for label, edge in (("S","start"), ("A120","finish")):
        edge_rows = d[d.activity == label]
        info[f"{label}_at_{edge}"] = int((edge_rows.t == edge_rows.order.map(q[edge])).sum())

    counts = d.groupby(["order","t","activity"], sort=True).size().unstack(fill_value=0)
    info["timestamp_groups"] = len(counts)
    info["simultaneous_groups"] = int((counts.sum(axis=1)>1).sum())
    info["orders_with_ties"] = int((q.events > q.times).sum())
    x = counts.reset_index()[["order","t"]].copy()
    x["oid"] = q.index.get_indexer(x.order)
    x["index"] = x.groupby("oid").cumcount() + 1
    x["elapsed"] = (x.t - x.order.map(q.start))/60.
    x["gap"] = x.groupby("oid").t.diff().fillna(0)/60.
    x["hour"] = (x.t // 3600) % 24
    x["weekday"] = (x.t // DAY + 3) % 7  # 1970-01-01 was Thursday
    x["target"] = (x.order.map(q.finish) - x.t)/60.
    # Terminal time groups contribute no prediction and no vocabulary.
    keep = (x.target > 0).to_numpy()
    x = x.loc[keep].reset_index(drop=True)
    counts = counts.iloc[keep].reset_index(drop=True)
    counts = counts.loc[:,counts.sum() > 0]
    cumulative = counts.groupby(x.oid, sort=False).cumsum()
    info["prefix_activities"] = list(counts.columns)
    info["prefix_tie_groups"] = int((counts.sum(axis=1)>1).sum())
    require(len(x)==q.k.sum() and np.array_equal(x.groupby("order").size().values, q.k.values),
            "Prefix counts inconsistent")
    require(x.groupby("order").elapsed.first().eq(0).all() and (x.gap>=0).all(),
            "Invalid order chronology")
    return q, x, counts, cumulative, info


def same_day(start, finish, hour=0):
    return (start - hour*3600)//DAY == (finish - hour*3600)//DAY


def partitions(q):
    starts = np.sort(q.start.to_numpy())
    def boundary(p):
        return int(starts[(len(q)*p+99)//100 - 1]//DAY*DAY)
    v, u = boundary(PLAN["validation_percentile"]), boundary(PLAN["test_percentile"])
    require(v < u, "Validation and test boundaries must differ")
    s, f = q.start.values, q.finish.values
    parts = dict(development=f<v, open_validation=(s<v)&(f>=v),
                 validation=(s>=v)&(f<u), final_train=f<u,
                 open_test=(s<u)&(f>=u), test=s>=u)
    require(all(parts[k].any() for k in ("development","validation","final_train","test")),
            "An essential partition is empty")
    require(np.all(parts["final_train"].astype(int)+parts["open_test"]+parts["test"]==1),
            "Invalid final partition")
    return v, u, parts


def describe(q, parts):
    rows = []
    for name, mask in parts.items():
        for label, rule in (("B",mask), ("S",mask & q.same.values), ("X",mask & ~q.same.values)):
            z=q[rule]
            rows.append(dict(partition=name, group=label, orders=len(z), events=z.events.sum(),
                             prefixes=z.k.sum(), start_dates=z.date.nunique(),
                             mean_duration_h=z.duration.mean()/3600,
                             median_duration_h=z.duration.median()/3600,
                             p90_duration_h=z.duration.quantile(.9)/3600,
                             max_duration_h=z.duration.max()/3600,
                             at_least_24h=int((z.duration>=DAY).sum())))
    return pd.DataFrame(rows)


def historical_median(index, y, new_index, minimum):
    """Lookup strictly from training data. Each order has at most one row at each index."""
    by_j = pd.DataFrame(dict(j=index,y=y)).groupby("j").y.agg(["size","median"])
    supported = by_j.loc[by_j["size"]>=minimum,"median"]
    padded = supported.reindex(range(1,int(max(new_index))+1)).ffill().fillna(by_j.loc[1,"median"])
    return padded.loc[new_index].to_numpy()


class Design:
    """Map order masks to prefix rows and construct a fit-specific feature vocabulary."""
    def __init__(self, q, x, counts, cumulative):
        self.x, self.q = x, q
        self.core = x[CORE].to_numpy(np.float32)
        self.counts = counts.to_numpy(np.float32)
        self.cum = cumulative.to_numpy(np.float32)
        self.activities = counts.columns.to_numpy()
        self.oids = x.oid.to_numpy()
        self.y = x.target.to_numpy(np.float64)
        self.weights = 1. / q.k.to_numpy()[self.oids]

    def rows(self, mask):
        return np.flatnonzero(mask[self.oids])

    def features(self, fitrows, predrows):
        # Global group counts are deterministic bookkeeping. Only labels with a
        # positive training count receive their own input column in this fit.
        active = self.counts[fitrows].sum(axis=0)>0
        def encode(rows):
            blocks = [self.core[rows]]
            for base in (self.counts,self.cum):
                local = base[rows]
                blocks.extend([local[:,active], local[:,~active].sum(axis=1,keepdims=True)])
            return np.ascontiguousarray(np.hstack(blocks),dtype=np.float32)
        names = CORE + [stem+a for stem in ("now_","cum_")
                        for a in list(self.activities[active])+["UNKNOWN"]]
        return encode(fitrows), encode(predrows), names

    def fit(self, train, test, rounds, baseline=True):
        require(not (train & test).any(), "Order appears in fitting and scoring")
        tr, te = self.rows(train), self.rows(test)
        xtr, xte, names = self.features(tr,te)
        model = XGBRegressor(n_estimators=rounds, **PLAN["model"])
        model.fit(xtr, self.y[tr], sample_weight=self.weights[tr])
        predictions = {"boost":np.maximum(0,model.predict(xte).astype(np.float64))}
        if baseline:
            index = self.x["index"].to_numpy()
            med = historical_median(index[tr], self.y[tr], index[te], PLAN["median_min_orders"])
            predictions["median"] = np.maximum(0, med)
        require(all(np.isfinite(v).all() for v in predictions.values()),"Bad forecasts")
        return predictions, model, names

    def loss(self, test, pred):
        te=self.rows(test)
        return float(np.average(abs(self.y[te]-pred),weights=self.weights[te]))

