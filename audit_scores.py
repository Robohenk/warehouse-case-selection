"""Additional descriptive checks using frozen predictions and no new fitting."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from estimate import date_draws
from warehouse import DAY, PLAN, require


def before_midnight(start, stamp):
    """Eligibility at event time depends only on the start and current timestamp."""
    require((stamp >= start).all(), "Forecast before start")
    return stamp // DAY == start // DAY


def phase_table(p, draws):
    before = before_midnight(p.start_utc_s, p.time_utc_s)
    first = p["index"] == 1
    same = p.same_day == 1
    require(before[first | same].all(), "Incorrect phase membership")
    dates = np.sort(p.day.unique())
    n = p.order.nunique()
    rows = []
    for label, keep in [("all", p["index"] >= 1), ("first", first), ("arrival_date", before),
                        ("later", ~before), ("same_day", same),
                        ("overnight_early", ~same & before), ("overnight_first", ~same & first),
                        ("same_day_first", same & first)]:
        sub = p.loc[keep]
        paired = sub.groupby(["day", "order"])[["b","s","change"]].mean()
        if label in ("first", "arrival_date", "all"):
            require(len(paired)==n, "Missing first or same-date forecast")
        by_date = paired.change.groupby(level="day").agg(["sum","size"]).reindex(dates,fill_value=0)
        row = dict(sample=label, n=len(paired), forecasts=len(sub), broad=paired.b.mean(),
                   restricted=paired.s.mean(), difference=paired.change.mean(),
                   contribution=(sub.change / sub.n_prefixes).sum() / n)
        for tag, multiplicities in draws.items():
            numerator = multiplicities @ by_date["sum"].values
            denominator = multiplicities @ by_date["size"].values
            require((denominator>0).all(), "Unsupported resampled phase mean")
            row[tag+"_lo"], row[tag+"_hi"] = np.quantile(numerator/denominator,[.025,.975])
        rows.append(row)
    result = pd.DataFrame(rows).set_index("sample")
    np.testing.assert_allclose(result.at["all","difference"],
                               result.loc[["arrival_date","later"],"contribution"].sum(),
                               atol=1e-8,rtol=0)
    return result


def summarize(out):
    def read(name):
        return pd.read_csv(out/name, dtype={"order":str}, float_precision="round_trip")
    meta = read("orders.csv.gz")
    obs = read("predictions.csv.gz")
    p = obs.merge(meta[meta.split=="test"], on="order", how="left", validate="m:1")
    require(p.notna().all().all() and (p.groupby("order")["index"].size().values==
            meta.loc[meta.split=="test","n_prefixes"].to_numpy()).all(), "Unmatched observations")
    p["day"] = p.start_utc_s // DAY
    p["b"] = abs(p.boost_B - p.target_min)
    p["s"] = abs(p.boost_S - p.target_min)
    p["change"] = p.s - p.b
    n = p.day.nunique()
    draws = {"day":date_draws(n,PLAN["daily_resamples"],PLAN["daily_seed"]),
             "week":date_draws(n,PLAN["additional_week_resamples"],PLAN["additional_week_seed"],7)}
    phase = phase_table(p,draws)
    phase.to_csv(out/"phases.csv")
    print(phase.round(2).to_string())
    exp = read("intervals.csv")
    for a,b in [("order","all"),("first","first")]:
        ref = exp.query("analysis==@a and model=='boost' and term=='T'").iloc[0]
        np.testing.assert_allclose(phase.loc[b,["difference","day_lo","day_hi"]].values,
                                   [ref.estimate,ref.lo,ref.hi], rtol=0, atol=1e-8)
    # The paper reports the first and pre-midnight contrasts with re-normalized
    # within-order weights. Their contributions to the full score are separate.
    select = phase.loc[["first","arrival_date","all","later"]]
    select.to_csv(out/"timing.csv",columns=["n","forecasts","broad","restricted","difference",
                                            "day_lo","day_hi"],float_format="%.2f")
    q = read("order_losses.csv.gz")
    q["weight"] = np.maximum(0,1-(q.finish_utc_s-q.start_utc_s)/DAY)
    q["change"] = q.boost_S - q.boost_B
    counts=[]
    for group,z in (("B",q),("S",q[q.same_day==1]),("X",q[q.same_day==0])):
        counts.append(dict(group=group,orders=len(z),worse=(z.change>0).sum(),
                           better=(z.change<0).sum(),median_mae_change=z.change.median(),
                           dates=z.day.nunique(),dates_worse=(z.groupby("day").change.mean()>0).sum()))
    pd.DataFrame(counts).to_csv(out/"signs.csv",index=False)
    stats = []
    for k, w in draws.items():
        def resampled_mean(weights):
            num = w @ (weights*q.boost_B).groupby(q.day).sum().to_numpy()
            den = w @ weights.groupby(q.day).sum().to_numpy()
            require((den>0).all(), "Unsupported resampled mean")
            return num / den
        contrast = resampled_mean(q.same_day) - resampled_mean(q.weight)
        value = np.average(q.boost_B,weights=q.same_day)-np.average(q.boost_B,weights=q.weight)
        lo,hi = np.quantile(contrast,[.025,.975])
        stats.append(dict(method=k, placement=value,lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv(out/"placement.csv",index=False)

    def changes(key, frame, group=None):
        def avg(f):
            return f.change.mean() if group is None else f.groupby(group).change.mean().mean()
        return dict(check=key,orders=len(frame),T=avg(frame),T_S=avg(frame[frame.same_day==1]),
                    T_X=avg(frame[frame.same_day==0]))
    rows = [changes("per_order",q), changes("per_date",q,"day"),
            changes("per_endpoint_pair",q,["start_utc_s","finish_utc_s"])]
    # For equal date weighting the S and X columns give equal weight only to
    # dates on which that group occurs. Its composition differs by group.
    horizon=(meta.finish_utc_s-meta.start_utc_s).max()
    edge=meta.finish_utc_s.max()
    rows.append(changes("full_observed_span",q[q.start_utc_s < edge - horizon]))
    for d in range(q.day.min(),q.day.max()-5):
        day=pd.Timestamp(d,unit="D").date()
        rows.append(changes("omit_week_starting_"+str(day),q[~q.day.between(d,d+6)]))
    pd.DataFrame(rows).to_csv(out/"dependence.csv", index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    summarize(parser.parse_args().out)
