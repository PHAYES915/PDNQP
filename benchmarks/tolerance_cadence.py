"""Paired CPU test of equation (18) every 1 or 50 completed outer updates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from crc.solver_policy import structural_settings
from models import digest, load_model
from run_cutest import PROFILES, certificate, kkt


ROOT = Path(__file__).resolve().parents[1]
OUTER_SETTINGS = json.loads((ROOT / "benchmarks/crc/experiment.json").read_text())["solver_settings"]
CASES = ("HS44", "BLOCKQP1", "NASH", "STATIC3", "QPNBOEI1", "A2ENDNDL",
         "NCVXQP4", "STNQP2", "CLEUVEN3", "LEUVEN3", "QPNBAND")


def run_pair(solver, name, profile, intervals, pass_limit, time_limit):
    model_path = ROOT / "benchmark-data" / (name + ".qp")
    model = load_model(model_path)
    tolerance = PROFILES[profile][0]
    config, settings = structural_settings(model, profile)
    settings.extend(f"{key}={value}" for key, value in OUTER_SETTINGS.items())
    settings += [f"abs_tol={tolerance}", f"rel_tol={tolerance}",
                 f"kkt_pass_limit={pass_limit}", f"time_limit={time_limit}"]
    command = [str(solver), str(model_path), "--backend", "cpu"]
    if config:
        command += ["--config", str(config)]
    for setting in settings:
        command += ["--set", setting]

    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for interval in intervals:
            point_file = Path(temp) / f"point-{interval}.json"
            run = subprocess.run(command + ["--set", f"inner_tolerance_update_interval={interval}",
                                            "--solution", str(point_file)],
                                 capture_output=True, text=True, check=True, timeout=time_limit + 60)
            row = json.loads(run.stdout)
            point = json.loads(point_file.read_text())
            status = row["status"]
            if status in ("primal_infeasible", "dual_infeasible"):
                valid = certificate(model, status, np.asarray(point["certificate"], dtype=float), min(1e-7, tolerance))
            else:
                valid, primal, stationarity = kkt(model, np.asarray(point["x"], dtype=float),
                                                  np.asarray(point["lambda"], dtype=float), tolerance)
                row["checked_primal"] = primal if math.isfinite(primal) else None
                row["checked_stationarity"] = stationarity if math.isfinite(stationarity) else None
            # A cutoff can have a good final point. Record that evidence separately
            # from a successful solver return within the joint limits.
            solved = status in ("stationary", "primal_infeasible", "dual_infeasible")
            accepted = valid and solved and row["seconds"] < time_limit
            rows.append(dict(row, problem=name, profile=profile, interval=interval, passes_limit=pass_limit,
                             seconds_limit=time_limit, checked_point=bool(valid), accepted=bool(accepted)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path, help="new JSONL file")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--passes", type=int, default=60000)
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--workers", type=int, default=1, help="use one worker for comparable wall times")
    parser.add_argument("--repeats", type=int, default=1, help="paired trials per problem and accuracy")
    args = parser.parse_args()
    if min(args.passes, args.seconds, args.workers, args.repeats) < 1:
        parser.error("passes, seconds, workers and repeats must be positive")
    solver = args.solver.resolve()
    solver_hash = digest(solver)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
        jobs = {}
        for repeat in range(args.repeats):
            for case_index, name in enumerate(args.cases):
                for profile_index, profile in enumerate(PROFILES):
                    intervals = (50, 1) if (case_index + profile_index + repeat) % 2 else (1, 50)
                    job = pool.submit(run_pair, solver, name, profile, intervals, args.passes, args.seconds)
                    jobs[job] = repeat + 1
        for job in as_completed(jobs):
            for row in job.result():
                row.update(workers=args.workers, solver_sha256=solver_hash)
                if args.repeats > 1:
                    row["trial"] = jobs[job]
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(row["problem"], row["profile"], row["interval"], row["status"],
                      row["kkt_passes"], row["inner_tolerance_updates"], flush=True)


if __name__ == "__main__":
    main()
