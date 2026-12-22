"""Re-score the timing and under-24-hour tables from forecast rows and UTC dates."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def verify(out):
    def read(name):
        return pd.read_csv(out/name, dtype={"order":str}, float_precision="round_trip")
    cases=read("orders.csv.gz").query("split == 'test'").set_index("order")
    pred=read("predictions.csv.gz").merge(read("predictions_H.csv.gz"),on=["order","index"],
                                          how="outer",validate="1:1")
    pred=pred.join(cases,on="order",validate="m:1")
    if pred.isna().any().any() or len(pred)!=cases.n_prefixes.sum():
        raise ValueError("Missing or duplicate raw predictions")
    def normal(s):
        return pd.to_datetime(s,unit="s",utc=True).dt.normalize()
    days=normal(cases.start_utc_s)
    calendar=sorted(set(days))
    dates=np.random.default_rng(2028).choice(len(calendar),size=(2000,len(calendar)))
    for key in "BSH":
        pred[key]=(pred["boost_"+key]-pred.target_min).abs()
    first=pred.time_utc_s==pred.start_utc_s
    early=normal(pred.time_utc_s)==normal(pred.start_utc_s)
    short=(pred.finish_utc_s-pred.start_utc_s)<86400
    same=normal(pred.start_utc_s)==normal(pred.finish_utc_s)
    all_rows=pred["index"]>0
    for table,baseline,rules in [
        ("timing.csv","B",{"first":first,"arrival_date":early,"all":all_rows,"later":~early}),
        ("subday.csv","H",{"under_24h":short,"same":same,"overnight_short":short & ~same})
    ]:
        display=read(table)
        if display.iloc[:,0].tolist()!=list(rules):
            raise ValueError("Incorrect display order")
        for i,(name,mask) in enumerate(rules.items()):
            unit=pred[mask].groupby("order")[[baseline,"S"]].mean()
            delta=unit.S-unit[baseline]
            g=delta.groupby(days.loc[unit.index]).agg(["sum","size"]).reindex(calendar,fill_value=0)
            sums=g.to_numpy()[dates].sum(axis=1)
            lo,hi=np.percentile(sums[:,0]/sums[:,1],[2.5,97.5])
            fields=[len(unit)]
            if table=="timing.csv":
                fields.append(mask.sum())
            fields.extend([unit[baseline].mean(),unit.S.mean(),delta.mean(),lo,hi])
            np.testing.assert_allclose(display.iloc[i,1:].to_numpy(dtype=float),fields,
                                       rtol=0,atol=.005000001)
    print("Both exploratory tables match independent paired scoring and date resampling.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    verify(parser.parse_args().out)
