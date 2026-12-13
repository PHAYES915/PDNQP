"""Run and independently recheck a bounded comparison of the PDNQP penalty policies."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import median
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from crc.solver_policy import structural_settings
from models import digest, load_model
from outer_convergence import ARMS, CAMPAIGN
from run_cutest import PROFILES, gpu_inventory, kkt
from work_budget import probe

TUNING = ("both-face", "both-face-row-shift-metric")
CONTROL = ("baseline", "row-shift-metric")
# An identical cap applies to both arms, even when one reaches its time limit.
SMALL = (
    ("HS44", "standard", 60000, 6, CONTROL),
    ("BLOCKQP1", "standard", 120000, 10, TUNING),
    ("STNQP1", "standard", 120000, 12, TUNING),
    ("NCVXQP4", "standard", 120000, 12, TUNING),
    ("SOSQP2", "standard", 120000, 15, TUNING),
    ("A5NSDSIL", "standard", 120000, 18, ("projection", "projection-row-shift-metric")),
)
EXTRA = (
    ("QPNBLEND", "standard", 60000, 10, CONTROL),
    ("STNQP1", "high", 120000, 15, TUNING),
    ("NCVXQP5", "high", 120000, 15, TUNING),
    ("BLOCKQP1", "high", 120000, 12, TUNING),
    ("SOSQP2", "high", 120000, 15, TUNING),
)
PANELS = {"smoke": (SMALL[:1], 1), "small": (SMALL, 1), "paired": (SMALL + EXTRA, 2)}


def schedule(panel):
    cases, repeats = PANELS[panel]
    for index, (problem, profile, passes, seconds, arms) in enumerate(cases):
        for repeat in range(1, repeats + 1):
            order = arms if (repeat + index) % 2 else reversed(arms)
            for arm in order:
                yield dict(problem=problem, profile=profile, arm=arm, repeat=repeat,
                           pass_cap=passes, time_limit=seconds)


def model_for(data, name):
    path = data / (name + ".qp")
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    sha = digest(path)
    if sha != meta["sha256"] or meta["problem"] != name:
        raise ValueError(f"Mismatch with the frozen export of {name}")
    return path, sha, load_model(path)


def options(model, trial):
    config, settings = structural_settings(model, trial["profile"])
    settings.extend(f"{k}={v}" for k, v in CAMPAIGN.items())
    return config, settings + ARMS[trial["arm"]]


def point_name(trial):
    return "{problem}-{profile}-{arm}-{repeat}.json.gz".format(**trial)


def run(solver, data, out, backend, panel):
    gpu = gpu_inventory() if backend == "cuda" else []
    if backend == "cuda" and len(gpu) != 1:
        raise RuntimeError(f"Expected one visible GPU, found {gpu}")
    out.mkdir()
    (out / "points").mkdir()
    provenance = dict(job_id=os.environ.get("SLURM_JOB_ID"), gpu=gpu, backend=backend, panel=panel,
                      solver_sha256=digest(solver), warm_context=backend == "cuda",
                      source_manifest=digest(ROOT / "SHA256SUMS") if (ROOT / "SHA256SUMS").exists() else None)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    with tempfile.TemporaryDirectory() as folder, (out / "trials.jsonl").open("x", buffering=1) as log:
        point = Path(folder) / "point.json"
        last = None
        for trial in schedule(panel):
            if last != trial["problem"]:
                last = trial["problem"]
                path, sha, model = model_for(data, last)
            config, settings = options(model, trial)
            result = probe(solver, path, model, point, backend, PROFILES[trial["profile"]][0],
                           trial["pass_cap"], trial["time_limit"], config, settings,
                           warm_context=backend == "cuda")
            result.update(trial, model_sha256=sha, settings=settings, config=digest(config) if config else None)
            if result["outcome"] == "KKT":
                saved = out / "points" / point_name(trial)
                saved.write_bytes(gzip.compress(point.read_bytes(), compresslevel=1, mtime=0))
                result["point_sha256"] = digest(saved)
            print(json.dumps(result, allow_nan=False), file=log)
            print(last, trial["profile"], trial["arm"], trial["repeat"], result["outcome"],
                  result["status"], result.get("completed_outer_updates"), result.get("kkt_passes"),
                  result.get("seconds"), flush=True)
    (out / "finished.json").write_text(json.dumps({"trials": len(list(schedule(panel)))}))


def verify(data, out):
    provenance = json.loads((out / "provenance.json").read_text())
    expected = list(schedule(provenance["panel"]))
    records = list(map(json.loads, (out / "trials.jsonl").read_text().splitlines()))
    if len(records) != len(expected) or json.loads((out / "finished.json").read_text()) != {"trials": len(expected)}:
        raise ValueError("Incomplete benchmark")
    groups = defaultdict(list)
    last = None
    for row, trial in zip(records, expected):
        if any(row[k] != v for k, v in trial.items()):
            raise ValueError(f"Unexpected trial for {trial}")
        if last != trial["problem"]:
            last = trial["problem"]
            _, sha, model = model_for(data, last)
        config, settings = options(model, trial)
        if row["model_sha256"] != sha or row["settings"] != settings or row["config"] != (digest(config) if config else None):
            raise ValueError(f"Changed model or settings for {trial}")
        if row.get("kkt_passes", 0) > row["pass_cap"]:
            raise ValueError("Exceeded pass cap")
        if row["outcome"] != "F":
            saved = out / "points" / point_name(trial)
            if (row["outcome"] != "KKT" or row["status"] != "stationary" or
                    not 0 <= row["seconds"] < row["time_limit"] or digest(saved) != row["point_sha256"]):
                raise ValueError(f"Invalid acceptance for {trial}")
            sol = json.loads(gzip.decompress(saved.read_bytes()))
            valid, _, _ = kkt(model, np.asarray(sol["x"], float), np.asarray(sol["lambda"], float),
                              PROFILES[row["profile"]][0])
            if not valid:
                raise ValueError(f"Independent KKT check failed for {trial}")
        groups[last, row["profile"], row["arm"]].append(row)
    fields = ("seconds", "completed_outer_updates", "kkt_passes")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["problem", "profile", "arm", "accepted", "trials", "statuses",
                     *["median_" + field for field in fields]])
    for key, rows in groups.items():
        passed = [r for r in rows if r["outcome"] == "KKT"]
        writer.writerow([*key, len(passed), len(rows), "/".join(r["status"] for r in rows),
                         *[median(r[f] for r in passed) if passed else "" for f in fields]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", choices=PANELS, default="small")
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.data, args.output)
    elif not args.solver:
        parser.error("run requires --solver")
    else:
        run(args.solver.resolve(), args.data, args.output, args.backend, args.panel)
