"""Independent check written during the editorial review (version 1.2).

Rebuilds orders, partitions and prediction times from the raw public CSV with
pandas alone (no study module is imported), rescores the stored forecasts,
recomputes the manuscript's descriptive and headline numbers, and compares
them with the frozen result files. With --refit it also refits the broad and
same-day tree models with a separately written float64 feature encoder.

Usage (from the package root):
    .venv/bin/python -I review/independent_check.py --data data --out results [--refit]

Writes review/independent_check.json (or --json PATH) and exits non-zero if any
recomputed value differs from the result files by 1e-6 minutes or more.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

DAY = 86400
FILE = "outbound_2024_06_10_obfuscated.csv"


def load(data):
    ev = pd.read_csv(Path(data) / FILE, dtype=str, keep_default_na=False,
                     usecols=["case:concept:name", "concept:name", "time:timestamp"])
    ev.columns = ["o", "a", "ts"]
    t = pd.to_datetime(ev.ts, utc=True, format="ISO8601")
    if t.isna().any():
        raise SystemExit("Unparseable timestamps")
    ev["t"] = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype(np.int64)
    return ev, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--json", type=Path, default=Path(__file__).resolve().parent / "independent_check.json")
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    out, fails = {}, []

    def same(name, mine, ref, tol=1e-6):
        if not (abs(float(mine) - float(ref)) < tol):
            fails.append(f"{name}: recomputed {mine} vs file {ref}")

    ev, t = load(a.data)
    out["events"] = len(ev)
    out["first_event"], out["last_event"] = str(t.min()), str(t.max())
    out["duplicate_order_time_activity"] = int(ev.duplicated(["o", "t", "a"]).sum())
    g = ev.groupby("o").t
    orders = pd.DataFrame({"s": g.min(), "f": g.max(), "ntimes": g.nunique()})
    out["orders"] = len(orders)
    out["orders_single_timestamp"] = int((orders.ntimes < 2).sum())
    orders["d"] = orders.f - orders.s
    orders["same"] = (orders.s // DAY) == (orders.f // DAY)
    out["duration_h"] = {"median": orders.d.median() / 3600, "mean": orders.d.mean() / 3600,
                         "max": orders.d.max() / 3600}

    last = ev.loc[ev.t == ev.o.map(orders.f)]
    out["orders_ending_with_A120"] = int(last.loc[last.a == "A120", "o"].nunique())
    out["A120_occurrences"] = int((ev.a == "A120").sum())
    out["terminal_groups_shared"] = int((last.groupby("o").size() > 1).sum())
    first = ev.loc[ev.t == ev.o.map(orders.s)]
    out["first_groups_all_S_A005"] = bool(
        (first.groupby("o").a.apply(lambda x: tuple(sorted(x))) == ("A005", "S")).all())

    n = len(orders)
    st = np.sort(orders.s.values)
    cut = lambda p: int(st[math.ceil(p * n / 100) - 1] // DAY * DAY)
    v, u = cut(60), cut(70)
    out["validation_cutoff"] = str(pd.Timestamp(v, unit="s"))
    out["test_cutoff"] = str(pd.Timestamp(u, unit="s"))
    s, f = orders.s.values, orders.f.values
    parts = dict(development=f < v, open_at_validation=(s < v) & (f >= v), validation=(s >= v) & (f < u),
                 validation_arrivals=(s >= v) & (s < u), train=f < u, open_at_test=(s < u) & (f >= u),
                 test=s >= u)
    out["counts"] = {k: int(m.sum()) for k, m in parts.items()}
    out["open_at_test_mean_h"] = orders.d[parts["open_at_test"]].mean() / 3600
    out["same_day_share"] = {"validation_labelled": orders.same[parts["validation"]].mean(),
                             "validation_arrivals": orders.same[parts["validation_arrivals"]].mean()}
    out["train_same_day"] = int((parts["train"] & orders.same).sum())
    te = orders[parts["test"]]
    out["test"] = {"orders": len(te), "same_day": int(te.same.sum()), "mean_duration_h": te.d.mean() / 3600,
                   "median_same_h": te.d[te.same].median() / 3600, "median_overnight_h": te.d[~te.same].median() / 3600,
                   "at_least_24h": int((te.d >= DAY).sum()), "under_24h": int((te.d < DAY).sum()),
                   "under_24h_crossing": int(((te.d < DAY) & ~te.same).sum()), "dates": int(te.s.floordiv(DAY).nunique()),
                   "share_both_endpoints": int(te.duplicated(["s", "f"], keep=False).sum())}
    lastday = te.s // DAY == te.s.max() // DAY
    out["test"]["last_date_orders"], out["test"]["last_date_same_day"] = int(lastday.sum()), int(te.same[lastday].sum())

    grp = ev.groupby(["o", "t"]).size().rename("nev").reset_index().sort_values(["o", "t"])
    grp["f"], grp["s"] = grp.o.map(orders.f), grp.o.map(orders.s)
    pref = grp[grp.t < grp.f].copy()
    pref["j"] = pref.groupby("o").cumcount() + 1
    out["prediction_times"] = len(pref)
    out["prediction_times_after_simultaneous_events"] = int((pref.nev > 1).sum())
    pt = pref[pref.o.isin(te.index)]
    after = pt.t // DAY != pt.s // DAY
    out["test"].update(forecasts=len(pt), forecasts_after_arrival_date=int(after.sum()),
                       orders_with_forecast_after_arrival_date=int(pt.loc[after, "o"].nunique()),
                       forecasts_within_one_minute=int(((pt.f - pt.t) <= 60).sum()))

    pr = pd.read_csv(a.out / "predictions.csv.gz", dtype={"order": str})
    m = pr.merge(pt[["o", "j", "t", "f", "s"]], left_on=["order", "index"], right_on=["o", "j"], validate="1:1")
    if len(m) != len(pr) or len(m) != len(pt):
        raise SystemExit("Forecast keys differ from the reconstruction")
    if not np.allclose(m.target_min, (m.f - m.t) / 60, rtol=0, atol=1e-9):
        raise SystemExit("Targets differ from the reconstruction")
    m["same"] = (m.s // DAY) == (m.f // DAY)
    cols = ["boost_B", "boost_S", "median_B", "median_S"]
    for c in cols:
        m["e_" + c] = (m[c] - m.target_min).abs()
        m["se_" + c] = m[c] - m.target_min
    ol = m.groupby("order").agg(same=("same", "first"), s=("s", "first"), f=("f", "first"), k=("j", "size"),
                                **{c: ("e_" + c, "mean") for c in cols},
                                **{"bias_" + c: ("se_" + c, "mean") for c in cols[:2]})
    masks = {"B": np.ones(len(ol), bool), "S": ol.same.values, "X": ~ol.same.values}
    cells = {f"{mod}_{tr}{ev_}": ol[f"{mod}_{tr}"][mk].mean() for mod in ("boost", "median")
             for tr in "BS" for ev_, mk in masks.items()}
    out["cells"] = cells
    c = cells
    eff = dict(E=c["boost_BS"] - c["boost_BB"], T=c["boost_SB"] - c["boost_BB"], D=c["boost_SS"] - c["boost_BB"],
               T_S=c["boost_SS"] - c["boost_BS"], T_X=c["boost_SX"] - c["boost_BX"])
    eff["I"] = eff["D"] - eff["E"] - eff["T"]
    out["effects_boost"] = eff
    out["median_effects"] = dict(T=c["median_SB"] - c["median_BB"], T_S=c["median_SS"] - c["median_BS"])
    out["overnight_share_of_abs_error"] = ol.boost_B[~ol.same].sum() / ol.boost_B.sum()
    ch = ol.boost_S - ol.boost_B
    out["orders_worse_under_same_day_fit"] = {"all": int((ch > 0).sum()), "overnight": int((ch[~ol.same] > 0).sum())}
    out["T_equal_forecast_weight"] = m.e_boost_S.mean() - m.e_boost_B.mean()
    f1 = m[m["index"] == 1].set_index("order")
    d1 = f1.e_boost_S - f1.e_boost_B
    out["first_forecast"] = {"BB": f1.e_boost_B.mean(), "SB": f1.e_boost_S.mean(), "T": d1.mean(),
                             "T_S": d1[f1.same].mean(), "T_X": d1[~f1.same].mean(),
                             "distinct_hour_weekday": int((((f1.t // 3600) % 24) * 7 + (f1.t // DAY + 3) % 7).nunique())}
    ad = m[m.t // DAY == m.s // DAY]
    oa = ad.groupby("order")[["e_boost_B", "e_boost_S"]].mean()
    k = m.order.map(ol.k)
    contrib = ((ad.e_boost_S - ad.e_boost_B) / k[ad.index]).sum() / len(ol)
    out["arrival_date"] = {"forecasts": len(ad), "orders": len(oa), "BB": oa.e_boost_B.mean(),
                           "SB": oa.e_boost_S.mean(), "T": (oa.e_boost_S - oa.e_boost_B).mean(),
                           "additive_contribution": contrib, "later_contribution": eff["T"] - contrib}
    # Descriptive signed error (forecast minus outcome), cited in the Discussion.
    out["mean_signed_error_per_order"] = {f"{c_}_{g_}": ol[f"bias_{c_}"][mk].mean()
                                          for c_ in ("boost_B", "boost_S") for g_, mk in masks.items()}
    w = np.maximum(0, 1 - (ol.f - ol.s) / DAY)
    out["pooled_clock"] = {"coverage_pct": w.mean() * 100, "mae": np.average(ol.boost_B, weights=w)}
    out["pooled_clock"]["delta"] = out["pooled_clock"]["mae"] - c["boost_BB"]
    out["pooled_clock"]["placement"] = c["boost_BS"] - out["pooled_clock"]["mae"]
    hours = []
    for h in range(24):
        keep = ((ol.s - h * 3600) // DAY) == ((ol.f - h * 3600) // DAY)
        hours.append(dict(hour=h, n=int(keep.sum()), coverage=keep.mean() * 100, mae=ol.boost_B[keep].mean()))
    hours = pd.DataFrame(hours)
    out["clock_extremes"] = {"coverage_min": hours.loc[hours.coverage.idxmin()].to_dict(),
                             "coverage_max": hours.loc[hours.coverage.idxmax()].to_dict(),
                             "mae_min": hours.loc[hours.mae.idxmin()].to_dict(),
                             "mae_max": hours.loc[hours.mae.idxmax()].to_dict()}
    out["break_even_overnight_share"] = -eff["T_S"] / (eff["T_X"] - eff["T_S"])
    # A date bootstrap with a different seed and generator, for orientation only.
    ud, di = np.unique((ol.s // DAY).values, return_inverse=True)
    rng = np.random.default_rng(12345)
    num, den = np.bincount(di, weights=ch.values), np.bincount(di)
    draws = np.stack([np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud)) for _ in range(4000)])
    out["T_date_bootstrap_other_seed"] = np.quantile((draws @ num) / (draws @ den), [.025, .975]).tolist()

    # Comparisons with the frozen result files.
    sc = pd.read_csv(a.out / "all_scores.csv").query("analysis=='order'")
    for _, r in sc.iterrows():
        same(f"boost_{r.train}{r.test}", c[f"boost_{r.train}{r.test}"], r.boost)
        same(f"median_{r.train}{r.test}", c[f"median_{r.train}{r.test}"], r["median"])
    iv = pd.read_csv(a.out / "intervals.csv").query("model=='boost'")
    for term, val in eff.items():
        same("order " + term, val, iv.query("analysis=='order' and term==@term").estimate.item())
    same("prefix T", out["T_equal_forecast_weight"], iv.query("analysis=='prefix' and term=='T'").estimate.item())
    for term in ("T", "T_S", "T_X"):
        same("first " + term, out["first_forecast"][term], iv.query("analysis=='first' and term==@term").estimate.item())
    ph = pd.read_csv(a.out / "phases.csv", index_col=0)
    same("arrival-date difference", out["arrival_date"]["T"], ph.at["arrival_date", "difference"])
    same("arrival-date contribution", contrib, ph.at["arrival_date", "contribution"])
    cf = pd.read_csv(a.out / "clock_full.csv")
    for _, r in cf.iterrows():
        h = hours.iloc[int(r.hour)]
        same(f"clock n {int(r.hour)}", h.n, r.n)
        same(f"clock mae {int(r.hour)}", h.mae, r.mae)
    same("pooled mae", out["pooled_clock"]["mae"], cf.continuous_mae.iloc[0])
    comp = json.loads((a.out / "composition.json").read_text())
    same("break-even", out["break_even_overnight_share"], comp["illustrative_break_even_fraction"])
    sig = pd.read_csv(a.out / "signs.csv").set_index("group")
    same("orders worse", out["orders_worse_under_same_day_fit"]["all"], sig.at["B", "worse"])
    same("overnight worse", out["orders_worse_under_same_day_fit"]["overnight"], sig.at["X", "worse"])

    if a.refit:
        import xgboost as xgb
        acts = sorted(ev.a.unique())
        cnt = ev.groupby(["o", "t", "a"]).size().unstack(fill_value=0).sort_index().reindex(columns=acts, fill_value=0)
        idx = cnt.index.to_frame(index=False)
        idx["f"], idx["s"] = idx.o.map(orders.f), idx.o.map(orders.s)
        keep = (idx.t < idx.f).values
        cum = cnt.groupby(level="o").cumsum()
        cnt, cum, idx = cnt[keep], cum[keep], idx[keep].reset_index(drop=True)
        idx["j"] = idx.groupby("o").cumcount() + 1
        idx["el"] = (idx.t - idx.s) / 60
        idx["gap"] = idx.groupby("o").t.diff().fillna(0) / 60
        idx["hr"] = (idx.t // 3600) % 24
        idx["wd"] = (idx.t // DAY + 3) % 7
        idx["y"] = (idx.f - idx.t) / 60
        idx["k"] = idx.o.map(idx.groupby("o").size())
        trn = idx.o.isin(orders.index[parts["train"]]).values
        tst = idx.o.isin(orders.index[parts["test"]]).values
        sam = idx.o.map(orders.same).values

        def X(fit_rows, rows):
            active = cnt.values[fit_rows].sum(0) > 0
            core = idx.loc[rows, ["j", "el", "gap", "hr", "wd"]].values
            cc, cu = cnt.values[rows], cum.values[rows]
            return np.hstack([core, cc[:, active], cc[:, ~active].sum(1, keepdims=True),
                              cu[:, active], cu[:, ~active].sum(1, keepdims=True)])
        params = dict(objective="reg:absoluteerror", tree_method="hist", max_depth=5, learning_rate=0.05,
                      random_state=2027, n_jobs=1, n_estimators=300)
        res = {}
        for name, fit_rows in (("B", trn), ("S", trn & sam)):
            model = xgb.XGBRegressor(**params)
            model.fit(X(fit_rows, fit_rows), idx.y.values[fit_rows], sample_weight=1 / idx.k.values[fit_rows])
            p = np.maximum(0, model.predict(X(fit_rows, tst)).astype(float))
            res[name] = pd.Series(np.abs(p - idx.y.values[tst])).groupby(idx.o.values[tst]).mean()
        sm = orders.same.loc[res["B"].index].values
        rf = {"BB": res["B"].mean(), "SB": res["S"].mean(), "BS": res["B"][sm].mean(), "SS": res["S"][sm].mean()}
        rf["T"] = rf["SB"] - rf["BB"]
        out["refit_float64"] = rf
        for key in ("BB", "SB", "BS", "SS"):
            same("refit " + key, rf[key], c["boost_" + key], tol=1e-3)

    out["comparisons_failed"] = fails
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    if fails:
        print("\n".join(fails))
        raise SystemExit(f"{len(fails)} independent comparisons failed")
    print(f"Independent check passed: {len(ol)} test orders, {len(m)} forecasts, all recomputed values match.")


if __name__ == "__main__":
    main()
