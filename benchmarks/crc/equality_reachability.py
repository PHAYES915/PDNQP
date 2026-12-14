"""Diagnose equality residuals at a pre-restoration CPU iterate."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import lsqr

from row_shift_gpu import digest, model_for, probe
from run_cutest import PROFILES


def analyze(model, x, caps=(512, 2048, 8192), bound_tol=1e-8):
    _, _, a, b, eq, lower, upper, _ = model
    if not eq or eq != a.shape[0]:
        raise ValueError("Expected a nonempty equality-only model")
    residual = b - a @ x
    initial = np.linalg.norm(residual)
    if not np.isfinite(initial) or initial == 0:
        raise ValueError("Expected a finite nonzero primal residual")
    rows = []
    for label, mask in (("interior", (x - lower > bound_tol) & (upper - x > bound_tol)),
                        ("nonfixed", upper > lower)):
        matrix = a[:, mask]
        for cap in caps:
            step, status, count, *_ = lsqr(matrix, residual, atol=1e-13, btol=1e-13, iter_lim=cap)
            proposed = x.copy()
            proposed[mask] += step
            projected = np.clip(proposed, lower, upper)
            rows.append(dict(face=label, free=int(mask.sum()), cap=cap, steps=count, stop=status,
                             relative_residual=float(np.linalg.norm(matrix @ step - residual) / initial),
                             clipped_relative_residual=float(np.linalg.norm(a @ projected - b) / initial)))
    return dict(residual=float(initial), peak=float(np.max(np.abs(residual))), measurements=rows, bound_tol=bound_tol)


def replay(data, folder, solver, destination, name):
    if json.loads((folder / "provenance.json").read_text())["backend"] != "cpu":
        raise ValueError("Replay only a CPU trajectory")
    rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["problem"] == name and r["arm"] == "candidate")
    path, sha, model = model_for(data, name)
    if sha != row["model_sha256"] or row["config_sha256"] or row["equality_acceptance"] != "feasibility_polish":
        raise ValueError("Expected the original model and a direct equality restoration")
    if row.get("feasibility_attempts") != 1:
        raise ValueError("Earlier restoration work would change the replay pass clock")
    destination.mkdir(parents=True, exist_ok=False)
    point = destination / "pre-restore.json"
    trace = destination / "pre-restore.csv"
    flags = [s for s in row["settings"] if s.split("=")[0] not in
             ("outer_trace_interval", "feasibility_polish_sweeps", "restoration_refit_sweeps", "equality_growth_hold")]
    flags.extend(["outer_trace_interval=1", f"outer_limit={row['outer_calls']}"])
    result = probe(solver.resolve(), path, model, point, "cpu", PROFILES[row["profile"]][0], row["pass_cap"],
                   row["time_limit"], None, flags, trace=trace)
    if result["status"] != "outer_limit" or result["completed_outer_updates"] != row["completed_outer_updates"]:
        raise ValueError("The CPU trajectory diverged before the selected iterate")
    with trace.open() as stream:
        last = list(csv.DictReader(stream))[-1]
    if int(last["passes"]) + row["polish_passes"] != row["kkt_passes"]:
        raise ValueError("The pass count differs at the start of restoration")
    output = analyze(model, np.array(json.loads(point.read_text())["x"], dtype=float))
    output.update(problem=name, model_sha256=sha, solver_sha256=digest(solver), passes=result["kkt_passes"],
                  updates=result["completed_outer_updates"])
    (destination / "reachability.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "folder", "solver", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--name", default="NCVXQP8")
    args = parser.parse_args()
    print(json.dumps(replay(**vars(args)), indent=2))
