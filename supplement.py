"""A forest plot export and two descriptive follow-ups. No refitting or tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def supplement(folder):
    intervals=pd.read_csv(folder/"intervals.csv",float_precision="round_trip")
    sel=intervals.loc[(intervals.analysis=="order") & (intervals.model=="boost")]
    refit=sel.set_index("term").loc[["T_S","T","T_X"],["estimate","lo","hi"]]
    refit.to_csv(folder/"refit.csv",float_format="%.2f")
    q=pd.read_csv(folder/"order_losses.csv.gz",float_precision="round_trip")
    short=(q.finish_utc_s-q.start_utc_s)<86400
    same=q.same_day==1
    rows=[]
    for group,mask in [("all",q.index>=0),("same_day",same),("cross_midnight",~same),
                       ("under_24h",short),("under_24h_cross_midnight",short & ~same),
                       ("at_least_24h",~short)]:
        sub=q[mask]
        rows.append(dict(group=group,n=len(sub),mae_B=sub.boost_B.mean(),mae_S=sub.boost_S.mean(),
                         refit_change=(sub.boost_S-sub.boost_B).mean(),
                         error_share_B=sub.boost_B.sum()/q.boost_B.sum()))
    rows=pd.DataFrame(rows).set_index("group")
    rows.to_csv(folder/"duration_groups.csv")
    change=rows.refit_change
    np.testing.assert_allclose(change[["same_day","all","cross_midnight"]],refit.estimate)
    proportion=(~same).mean()
    same_change=change["same_day"]
    overnight_change=change["cross_midnight"]
    np.testing.assert_allclose((1-proportion)*same_change+proportion*overnight_change,change["all"])
    # The break-even share holds the conditional changes fixed and varies only
    # their relative weights. It is not a forecast of the next month's case mix.
    stats=dict(overnight_fraction=proportion,
               same_contribution=(1-proportion)*same_change,
               overnight_contribution=proportion*overnight_change,
               illustrative_break_even_fraction=-same_change/(overnight_change-same_change),
               under_24h_vs_all=rows.mae_B["under_24h"]-rows.mae_B["all"],
               same_day_vs_under_24h=rows.mae_B["same_day"]-rows.mae_B["under_24h"])
    (folder/"composition.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    supplement(p.parse_args().out)
