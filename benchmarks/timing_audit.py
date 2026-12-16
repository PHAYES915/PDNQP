"""Recompute the Dec 15 timing comparison and raw residuals from saved points."""
import csv
import json
from math import exp, log
from pathlib import Path
from statistics import mean
from models import load_model, digest
from curvature_audit import absolute_kkt

ROOT = Path("benchmark-results/standard-4941657")
RUN = ROOT / "pilot-4941657-0"
OUT = ROOT.parent / "curvature"


def sgm(values):
    return exp(mean(log(10 + v) for v in values)) - 10


def compare():
    rows = list(csv.DictReader((ROOT / "speed-comparison.csv").open()))
    attempts = [json.loads(line) for line in (RUN / "attempts.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["problem"] for r in rows}) == 107
    for row in rows:
        spent = sum(r["seconds"] for r in attempts if r["problem"] == row["problem"])
        assert abs(float(row["current_total_attempt_s"]) - spent) < 1e-6
    accepted = [r for r in rows if r["current_L40S_verified_s"]]
    early = [r for r in accepted if r["early_A100_verified_s"]]
    fields = ("paper_H100_s", "current_L40S_verified_s", "current_total_attempt_s")
    with (OUT / "timing-audit.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["group","n",*fields,"accepted_wins","all_attempt_wins"])
        for group,panel in [("early common",early),("common",accepted),("all, nominal penalty",rows)]:
            times = [[float(r[k]) if k==fields[0] or r[fields[1]] else 3600 for r in panel] for k in fields]
            wins = [sum(a<b for a,b in zip(col,times[0])) for col in times[1:]]
            w.writerow([group,len(panel),*map(sgm,times),*wins])
    print("Exchange parity sensitivity",sgm(float(r[fields[0] if r["problem"] in
            ("BLOCKQP1","BLOCKQP3","BLOCKQP5") else fields[1]]) for r in accepted))


def residuals():
    with (OUT / "saved-sweep-absolute.csv").open("w",newline="") as f:
        w = None
        for row in csv.DictReader((RUN / "summary.csv").open()):
            if row["verified"] in ("PI","DI"):
                continue
            name = row["problem"]
            model = Path("benchmark-data",name+".qp")
            assert digest(model)==json.loads(model.with_suffix(".meta.json").read_bytes())["sha256"]
            point = json.loads((RUN/name/row["phase"]/"point.json").read_bytes())
            data = dict(model=name,standard=row["verified"],**absolute_kkt(load_model(model),point))
            if w is None:
                w = csv.DictWriter(f,list(data))
                w.writeheader()
            w.writerow(data)


if __name__=="__main__":
    compare()
    residuals()
