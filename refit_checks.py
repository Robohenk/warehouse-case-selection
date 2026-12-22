"""Exploratory refits after the original analysis. Keep the primary estimates fixed."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from warehouse import DAY, PLAN, ROOT, Design, ingest, iso, obtain, partitions, require, same_day


def losses(design, train, test, rounds):
    """Fit on entire orders, return absolute errors averaged within each test order."""
    pred = design.fit(train, test, rounds, baseline=False)[0]["boost"]
    ids = design.rows(test)
    group = design.oids[ids]
    total = np.bincount(group, weights=np.abs(pred - design.y[ids]), minlength=len(train))
    n = np.bincount(group, minlength=len(train))
    require(np.array_equal(n > 0, test), "Unexpected test support")
    return total[test] / n[test]


def compare(b, s, same):
    """Both vectors cover exactly the same ordered set of arrivals."""
    require(len(b) == len(s) == len(same) and same.any() and (~same).any(), "Empty or unmatched group")
    ans = dict(n_test=len(b), n_same=same.sum())
    for name, mask in (("B", np.ones(len(b), bool)), ("S", same), ("X", ~same)):
        ans["B"+name] = b[mask].mean()
        ans["S"+name] = s[mask].mean()
    ans.update(T=ans["SB"]-ans["BB"], T_S=ans["SS"]-ans["BS"], T_X=ans["SX"]-ans["BX"])
    np.testing.assert_allclose(ans["T"], same.mean()*ans["T_S"] + (~same).mean()*ans["T_X"],
                               rtol=0, atol=1e-8)
    return ans


def windows(start, finish, cutoff):
    """Sunday origins separated by 14 days. The end limits starts, never finishes."""
    for offset in range(-3, 2):
        a = cutoff + 14 * DAY * offset
        b = a + 14 * DAY
        yield a, b, finish < a, (start >= a) & (start < b)


def run(data, out):
    q, x, counts, cum, _ = ingest(obtain(data))
    v, u, p = partitions(q)
    m = Design(q, x, counts, cum)
    start, finish, same = (q[col].to_numpy() for col in ("start", "finish", "same"))
    tr, te = p["final_train"], p["test"]
    prior = pd.read_csv(out/"order_losses.csv.gz", dtype={"order":str}, index_col="order",
                        float_precision="round_trip")
    require(prior.index.equals(q.index[te]), "Mismatch with primary study")
    broad, restricted = (prior[k].to_numpy() for k in ("boost_B", "boost_S"))
    frozen = pd.read_csv(out/"validation.csv")
    n = int(frozen.loc[frozen.chosen, "trees"].item())
    # Shift the entire validation exercise back by 9 days, leaving 216 hours
    # for labels before the original final cutoff. No change to model choice.
    early = v-9*DAY
    val = (start >= early) & (start < u-9*DAY)
    require(finish[val].max() < u, "Validation has outstanding cases at final fit")
    training = finish < early
    tune = []
    for k in PLAN["rounds"]:
        loss = losses(m, training, val, k)
        tune.append(dict(start=iso(early), stop_exclusive=iso(u-9*DAY), n_train=training.sum(),
                         n_valid=val.sum(), n_same=same[val].sum(), last_label=iso(finish[val].max()),
                         trees=k, mae=loss.mean()))
    pd.DataFrame(tune).to_csv(out/"validation_gap.csv", index=False)
    print("Gap validation", tune, flush=True)

    rolling = []
    for a,b,train,test in windows(start,finish,u):
        for k in PLAN["rounds"]:
            base = losses(m, train, test, k)
            selected = losses(m, train & same, test, k)
            rolling.append(dict(start=iso(a)[:10], stop_exclusive=iso(b)[:10], trees=k,
                                n_train=train.sum(), n_train_same=(train & same).sum(),
                                finish_at_or_after_stop=(finish[test]>=b).sum(),
                                **compare(base, selected, same[test])))
        print("Checked fortnight starting", iso(a)[:10], flush=True)
    pd.DataFrame(rolling).to_csv(out/"rolling.csv", index=False)
    on_main = []
    for k in PLAN["rounds"]:
        base = losses(m, tr, te, k)
        selected = losses(m, tr & same, te, k)
        if k == n:
            np.testing.assert_allclose([base,selected], [broad,restricted], atol=1e-8, rtol=0)
        on_main.append(dict(trees=k, **compare(base, selected, same[te])))
    pd.DataFrame(on_main).to_csv(out/"capacity.csv", index=False)

    clocks = []
    for h in range(24):
        keep = same_day(start, finish, h)
        selected = restricted if h == 0 else losses(m, tr & keep, te, n)
        clocks.append(dict(hour=h, n_train_same=(tr & keep).sum(),
                           **compare(broad, selected, keep[te])))
        if h % 6 == 5:
            print("Checked reporting hours through", h, flush=True)
    clock = pd.DataFrame(clocks)
    original = pd.read_csv(out/"clock_full.csv")
    np.testing.assert_allclose(clock.BS, original.mae, rtol=0, atol=1e-8)
    clock.to_csv(out/"refit_hours.csv", index=False)
    print("Hour checks",clock[["T","T_S","T_X"]].agg(["min","max"]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.out)
