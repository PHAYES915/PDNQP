"""Paired high-accuracy acceptance experiment. Launch through equality_polish.sbatch."""

import gzip
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import sys
from time import monotonic
from types import SimpleNamespace

from cuda_convergence import ROOT, build_solver
from models import digest, load_model, manifest
from run_cutest import attempts, gpu_inventory


CASES = {
    "A2ENDNDL": "known stall", "A5ENDNDL": "known success", "A5NSDSDL": "known cutoff",
    "A2ENINDL": "holdout", "A5NNDNIL": "holdout", "A0NSDSSL": "holdout",
    "FERRISDC": "holdout", "NASH": "certificate control", "HS44": "inequality control",
}
TUNED = ("check_interval=24", "sigma_init=180")
ARMS = {"reference": (), "tuned": (), "audit": ("original_equality_audit=1",),
        "polish": ("equality_dual_polish_steps=30",)}
SECONDS = 14.0
REPEATS = 3


def arm_order(eligible, index, repeat):
    arms = list(ARMS) if eligible else ["tuned", "audit", "polish"]
    offset = (index + repeat - 1) % len(arms)
    ordered = arms[offset:] + arms[:offset]
    return ordered if repeat % 2 else ordered[::-1]


def run_group(solver, path, model, eligible, arm, repeat, point, output, log):
    settings = ["short_row_spmv=1"]
    if eligible and arm != "reference":
        settings.extend(TUNED)
    settings.extend(ARMS[arm])
    options = ["--warm-context"]
    for setting in settings:
        options.extend(("--set", setting))
    cfg = ROOT / "benchmarks/configs/fixed-equalities.cfg" if eligible else None
    total = 0.0
    began = monotonic()
    for step in range(8):
        remaining = SECONDS - total
        if remaining <= 0.01:
            break
        point.unlink(missing_ok=True)
        opts = SimpleNamespace(solver=solver, config=cfg, backend="cuda", time_limit=remaining)
        row, = attempts(opts, path, "high", model, point, start_step=step, stop_step=step + 1,
                        wall_timeout=remaining + 8, solver_options=options, diagnostics=True)
        if row["seconds"] is None or row["status"] not in (
                "stationary", "time_limit", "primal_infeasible", "dual_infeasible"):
            raise RuntimeError(f"solver or watchdog failure on {path.stem}/{arm}: {row}")
        total += row["seconds"]
        row.update(arm=arm, repeat=repeat, total_solver_seconds=total, group_wall_seconds=monotonic()-began)
        print(json.dumps(row, allow_nan=False), file=log)
        if row["outcome"] != "F" or row["status"] == "time_limit" or "cutoff_point_passes" in row:
            break
    if repeat == 1 and row["outcome"] != "F":
        with point.open("rb") as src, gzip.open(output / "points" / f"{path.stem}-{arm}.json.gz", "wb") as dest:
            shutil.copyfileobj(src, dest)
    return row


def main():
    data, output, scratch = (Path(a).resolve() for a in sys.argv[1:])
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    solver = build_solver(scratch)
    reference = manifest()
    inputs = {}
    for name in CASES:
        path = data / f"{name}.qp"
        sha = digest(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if sha in inputs.values() or meta["problem"] != name or sha != meta["sha256"]:
            raise RuntimeError(f"input identity check failed for {name}")
        inputs[name] = sha
    (output / "provenance.json").write_text(json.dumps(dict(
        cases=CASES, inputs=inputs, solver_sha256=digest(solver), source_sha256=digest(ROOT / "SHA256SUMS"),
        job_id=os.environ["SLURM_JOB_ID"], gpu=gpu_inventory(), cpus=sorted(os.sched_getaffinity(0)),
        arms=ARMS, mostly_fixed_overrides=TUNED, seconds=SECONDS, repeats=REPEATS, context="warm",
        external_tolerance=1e-6), indent=2))
    (output / "points").mkdir()
    point = scratch / "point.json"
    summary = {}
    with (output / "attempts.jsonl").open("x", buffering=1) as log:
        for index, name in enumerate(CASES):
            path = data / f"{name}.qp"
            model = load_model(path)
            c, b, eq, lo, hi = (model[i] for i in (1, 3, 4, 5, 6))
            fixed = int((lo == hi).sum())
            eligible = len(c) >= 5000 and eq == len(b) and eq > 0 and (len(c)+1)//2 <= fixed < len(c)
            rows = []
            for repeat in range(1, REPEATS + 1):
                for arm in arm_order(eligible, index, repeat):
                    rows.append(run_group(solver, path, model, eligible, arm, repeat, point, output, log))
            summary[name] = {}
            for arm in dict.fromkeys(r["arm"] for r in rows):
                group = [r for r in rows if r["arm"] == arm]
                wins = [r for r in group if r["outcome"] != "F"]
                if any(r["outcome"] != reference[name]["high_status"] for r in wins):
                    raise RuntimeError(f"independently accepted classification differs from Appendix D: {name}")
                summary[name][arm] = dict(accepted=len(wins), trials=len(group),
                    median_total_seconds=median(r["total_solver_seconds"] for r in wins) if wins else None,
                    median_accepted_call_seconds=median(r["seconds"] for r in wins) if wins else None,
                    exits=[r["equality_acceptance"] for r in group])
            print(name, json.dumps(summary[name]), flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "finished.json").write_text(json.dumps(dict(finished=True, groups=sum(
        item["trials"] for problem in summary.values() for item in problem.values()))))


if __name__ == "__main__":
    main()
