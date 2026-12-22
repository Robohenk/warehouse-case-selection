"""Compare saved independent estimates to the supplied summary files after fitting."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

if not __debug__:
    raise RuntimeError("Run without -O so validation assertions stay enabled")
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("estimates", type=Path)
p.add_argument("results", type=Path)
args = p.parse_args()
data = [json.loads(line) for line in args.estimates.read_text().splitlines()]
assert data[-1]["stage"] == "complete"
diffs = defaultdict(list)

def reference(filename):
    with (args.results / filename).open(newline="") as f:
        return list(csv.DictReader(f))

def check(label, actual, expected):
    diffs[label].append(abs(float(actual)-float(expected)))

def one(stage, **criteria):
    (row,) = [row for row in data if row["stage"]==stage and
              all(row[k]==v for k,v in criteria.items())]
    return row

for row in reference("validation.csv"):
    check("validation",one("validation",rounds=int(row["trees"]))["order_mae"],row["order_mae"])
for row in reference("all_scores.csv"):
    for model,column in [("tree","boost"), ("median","median")]:
        weighting = row["analysis"].replace("without_edge","edge")
        value = one("scores",model=model,weighting=weighting)["scores"][row["train"]+row["test"]]
        check(weighting,value,row[column])
for row in reference("intervals.csv"):
    if row["model"]!="boost" or row["analysis"] not in ["order","weekly_blocks"]:
        continue
    term = {"T_S":"same","T_X":"overnight"}.get(row["term"],row["term"])
    draws = one("paired_interval",block=int(row["block_days"]))["intervals"]
    if term in draws:
        for i,k in enumerate(["lo","hi"]):
            check(row["analysis"]+"_interval_endpoints", draws[term][i],row[k])
for row in reference("clock_full.csv"):
    v = one("clock",hour=int(row["hour"]))
    check("clock_counts",v["orders"],row["n"])
    check("clock_MAEs",v["mae"],row["mae"])
    if v["hour"]==0:
        pooled = one("continuous")
        check("pooled_minutes",pooled["pooled"],row["continuous_mae"])
        check("pooled_minutes",pooled["duration_effect"],row["pooled"])
        check("pooled_minutes",pooled["placement"],row["placement"])
        check("pooled_pct",pooled["probability"]*100,row["continuous_coverage_pct"])
expected = {"validation":2, "order":12, "first":12, "prefix":12, "edge":12,
            "order_interval_endpoints":12, "weekly_blocks_interval_endpoints":12,
            "clock_counts":24, "clock_MAEs":24, "pooled_minutes":3, "pooled_pct":1}
if data[-1].get("volume"):
    for row in reference("volume.csv"):
        check("size_controls", one("volume", draw=int(row["draw"]))["diff"],row["delta"])
    expected["size_controls"] = 30
assert {label:len(items) for label,items in diffs.items()} == expected
print("comparison,values,max_abs_difference")
for label,values in diffs.items():
    print(label,len(values),max(values),sep=",")
assert all(difference<1e-9 for values in diffs.values() for difference in values)
