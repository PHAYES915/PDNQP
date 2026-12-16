"""Audit original coordinates of saved points, including a fixed-x obstruction to dual fitting."""
from pathlib import Path
import argparse
import csv
import json
import subprocess
import numpy as np
from models import digest, load_model
from curvature_audit import absolute_kkt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmark-results/stationarity"
TOL = 1e-4


def obstruction(model, x, tol=TOL):
    """Lower bound a signed projected error over all row duals satisfying absolute sign and min-complementarity.

    Restrict the bound to columns supported only on inequalities with slack > tol.
    Each allowed multiplier then has magnitude <= tol. The bound uses no fitted dual.
    """
    q, c, a, b, e, lo, hi, _ = model
    slack = a @ x - b
    loose = slack > tol
    loose[:e] = False
    eligible = a[~loose].getnnz(axis=0) == 0
    cap = tol * abs(a[loose]).sum(axis=0).A1
    g = q @ x + c
    distance = np.maximum(np.minimum(x-lo, g-cap), np.minimum(hi-x, -g-cap))
    distance = np.where(eligible, np.maximum(0, distance), 0.)
    j = int(distance.argmax())
    return dict(blocked_columns=int(sum(distance > tol)), dual_only_floor=distance[j],
                column=j, objective_gradient=g[j], dual_effect_cap=cap[j],
                min_incident_slack=slack[a[:, j].tocoo().row].min(initial=np.inf))


def audit(name, path, result, arm):
    model_path = ROOT / "benchmark-data" / (name + ".qp")
    sha = digest(model_path)
    assert sha == json.loads(model_path.with_suffix(".meta.json").read_bytes())["sha256"]
    model = load_model(model_path)
    point = json.loads(path.read_bytes())
    x = np.asarray(point["x"])
    info = absolute_kkt(model, point, TOL)
    assert np.isclose(info["objective_check"], result["objective"], rtol=1e-10, atol=1e-8)
    assert np.isclose(info["abs_projected"], result["stationarity"], rtol=1e-6, atol=1e-6)
    return dict(model=name, arm=arm, status=result["status"], seconds=result["seconds"],
                passes=result["kkt_passes"], updates=result["completed_outer_updates"],
                method=result["equality_acceptance"], solves=result["sparse_solves"],
                host_correction_s=result["host_correction_seconds"],
                box_width=max(model[6]-model[5]), dual_threshold=TOL*(1+result["dual_scale"]),
                **info, **obstruction(model, x), model_sha=sha, point_sha=digest(path))


def solve(binary, name, variant="", extra=()):
    model = ROOT / "benchmark-data" / (name + ".qp")
    stem = OUT / (name + ("-" + variant if variant else ""))
    cmd = [binary, model, "--backend", "cpu", "--config", ROOT / "benchmarks/configs/automatic-solver.cfg",
           "--solution", stem.with_suffix(".json")]
    limits = ["time_limit=22"]
    if variant:
        cmd.extend(["--trace", stem.with_suffix(".csv")])
        limits = ["time_limit=40", "kkt_pass_limit=20000", "outer_trace_interval=1"]
    for option in ("abs_tol=1e-4", "rel_tol=1e-4", *limits, *extra):
        cmd.extend(["--set", option])
    stem.with_suffix(".result").write_bytes(subprocess.check_output(cmd,timeout=60))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, help="Run cold CPU solves before the audit")
    parser.add_argument("--out", type=Path, help="Use a separate results directory")
    args = parser.parse_args()
    if args.out:
        OUT = args.out
    if args.solver:
        OUT.mkdir(parents=True,exist_ok=True)
        for name in [*(f"NCVXQP{i}" for i in range(1,10)), "LEUVEN4", "LEUVEN3", "A0NSDSIL",
                     "A2NSDSIL", "A0NNSNSL", "BLOCKQP1", "BIGGSC4", "HATFLDH"]:
            solve(args.solver.resolve(),name)
        margin, floor = ["gamma_margin=1e-5"], ["inner_floor_ratio=.5"]
        for tag, extra in [("standard", []), ("margin", margin), ("floor", floor), ("both", margin + floor)]:
            solve(args.solver.resolve(),"LEUVEN4",tag,extra)
    data = []
    for res in sorted(OUT.glob("*.result")):
        name, _, variant = res.stem.partition("-")
        if not variant:
            old = ROOT / "build/curvature" / res.name
            if old.exists():
                data.append(audit(name, old.with_suffix(".json"), json.loads(old.read_bytes()), "prior"))
        data.append(audit(name, res.with_suffix(".json"), json.loads(res.read_bytes()), variant or "candidate"))
    if not data:
        parser.error("No result files. Use --solver with a Release build to generate points.")
    with (OUT / "audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    for r in data:
        if r["arm"]=="candidate":
            print(r["model"], r["status"], "abs", r["absolute_ok"], "errors",
                  *(f"{r[k]:.3g}" for k in ("abs_primal","abs_projected","abs_comp","free_gradient")),
                  r["method"])
