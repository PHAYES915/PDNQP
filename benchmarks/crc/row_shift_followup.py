"""Probe the two high-accuracy cutoffs and check QPNBLEND in original units."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from row_shift_gpu import ROOT, digest, gpu_inventory, kkt, model_for, options, probe


def schedule(panel="followup"):
    if panel == "kernels":
        # Same solver and initial conditions, reversing order on the repeat.
        for problem, profile in (("BLOCKQP1", "high"), ("BLOCKQP1", "standard"),
                                 ("SOSQP2", "standard"), ("NCVXQP4", "standard")):
            for variant in ("both-face-row-shift-metric", "cusparse", "cusparse", "both-face-row-shift-metric"):
                yield problem, profile, variant, 1, 450000 if profile == "high" else 120000, 25 if profile == "high" else 10
        return
    # Hold the external tolerance fixed while calibrating the internal one.
    for divisor in (1, 2, 4, 8):
        for arm in ("baseline", "row-shift-metric"):
            yield "QPNBLEND", "standard", arm, divisor, 450000, 25
    for problem in ("BLOCKQP1", "SOSQP2"):
        for variant in ("both-face", "both-face-row-shift-metric", "both-face-row-shift",
                        "both-face-row-shift-no-aa", "half", "double", "cusparse", "row-shift-metric"):
            yield problem, "high", variant, 1, 450000, 25
    yield "BLOCKQP1", "high", "baseline", 1, 450000, 25


def settings(model, problem, profile, variant):
    changes = {"half": "row_penalty_shift_ratio=0.5", "double": "row_penalty_shift_ratio=2",
               "cusparse": "short_row_spmv=0"}
    arm = "both-face-row-shift-metric" if variant in changes else variant
    config, flags = options(model, dict(problem=problem, profile=profile, arm=arm))
    if variant in changes:
        key, _ = changes[variant].split("=")
        flags = [changes[variant] if f.startswith(key + "=") else f for f in flags]
    return config, flags


def audit(model, data, tol, row):
    x, lam = np.asarray(data["x"], float), np.asarray(data["lambda"], float)
    ok, rp, rd = kkt(model, x, lam, tol)
    if not (math.isfinite(rp) and math.isfinite(rd)):
        return dict(accepted=False, strict=False)
    q, c, a, b, eq, _, _, constant = model
    ax, qx, atl = a @ x, q @ x, a.T @ lam
    primal_scale = max(1, abs(ax).max(initial=0), abs(b).max(initial=0))
    dual_scale = max(1, abs(qx).max(initial=0), abs(c).max(initial=0), abs(atl).max(initial=0))
    rhs, image = b[eq:], ax[eq:]
    slack = (image - rhs) / np.maximum(1, np.maximum(abs(image), abs(rhs)))
    comp = float(np.maximum(0, np.minimum(-lam[eq:], slack)).max(initial=0))
    sign = float(lam[eq:].max(initial=0))
    accepted = bool(ok and row["status"] == "stationary" and row["seconds"] < row["time_limit"])
    return dict(accepted=accepted, strict=accepted and comp <= 2 * tol and sign == 0,
                primal_ratio=float(rp / (tol * (1 + primal_scale))),
                dual_ratio=float(rd / (tol * (1 + dual_scale))),
                comp_ratio=comp / (2 * tol), positive_multiplier=sign,
                external_objective=float(constant + x @ (0.5 * qx + c)))


def execute(data, out, solver, backend, check, panel="followup"):
    from run_cutest import PROFILES
    trials = list(schedule(panel))
    if check:
        if json.loads((out / "provenance.json").read_text()).get("panel", "followup") != panel:
            raise ValueError("Incorrect verification panel")
        rows = list(map(json.loads, (out / "trials.jsonl").read_text().splitlines()))
        if len(rows) != len(trials) or json.loads((out / "finished.json").read_text())["trials"] != len(rows):
            raise RuntimeError("Incomplete panel")
        fields = ("problem", "profile", "variant", "internal_tol", "status", "accepted", "strict",
                  "seconds", "completed_outer_updates", "inner_continuations", "kkt_passes",
                  "primal_ratio", "dual_ratio", "comp_ratio", "external_objective")
        writer = csv.DictWriter(sys.stdout, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
    else:
        gpu = gpu_inventory() if backend == "cuda" else []
        if backend == "cuda" and len(gpu) != 1:
            raise RuntimeError(f"Expected one GPU, got {gpu}")
        out.mkdir()
        meta = dict(job_id=os.environ.get("SLURM_JOB_ID"), gpu=gpu, backend=backend, panel=panel,
                    solver_sha256=digest(solver), source_manifest=digest(ROOT / "SHA256SUMS")
                    if (ROOT / "SHA256SUMS").exists() else None)
        (out / "provenance.json").write_text(json.dumps(meta, indent=2))
    models = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, trial in enumerate(trials):
            name, profile, variant, divisor, passes, seconds = trial
            if name not in models:
                models[name] = model_for(data, name)
            path, sha, model = models[name]
            config, flags = settings(model, name, profile, variant)
            tol = PROFILES[profile][0]
            expected = dict(problem=name, profile=profile, variant=variant, internal_tol=tol/divisor,
                            external_tol=tol, pass_cap=passes, time_limit=seconds, model_sha256=sha,
                            settings=flags, config=digest(config) if config else None)
            saved = out / f"point-{i:02}.json.gz"
            if check:
                row = rows[i]
                if any(row[k] != v for k, v in expected.items()) or row.get("kkt_passes", 0) > passes:
                    raise ValueError(f"Trial mismatch at {i}")
                if row["status"] != "watchdog" and digest(saved) != row["point_sha256"]:
                    raise ValueError(f"Solution checksum mismatch at {i}")
            else:
                point = Path(tmp) / "point.json"
                row = probe(solver, path, model, point, backend, tol/divisor, passes, seconds,
                            config, flags, warm_context=backend == "cuda")
                row.update(expected)
                if row["status"] != "watchdog":
                    saved.write_bytes(gzip.compress(point.read_bytes(), compresslevel=1, mtime=0))
                    row["point_sha256"] = digest(saved)
            if row["status"] == "watchdog":
                metrics = dict(accepted=False, strict=False)
            else:
                metrics = audit(model, json.loads(gzip.decompress(saved.read_bytes())), tol, row)
            if check:
                if any(row[k] != metrics[k] for k in ("accepted", "strict")):
                    raise RuntimeError(f"Acceptance mismatch at {i}")
                writer.writerow({**row, **metrics})
            else:
                row.update(metrics)
                with (out / "trials.jsonl").open("a") as stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
                print(i, name, variant, divisor, row["status"], row.get("kkt_passes"),
                      row.get("completed_outer_updates"), row["strict"], flush=True)
    if not check:
        (out / "finished.json").write_text(json.dumps({"trials": len(trials)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--panel", choices=("followup", "kernels"), default="followup")
    args = parser.parse_args()
    if args.action == "run" and not args.solver:
        parser.error("run requires --solver")
    execute(args.data, args.output, args.solver, args.backend, args.action == "verify", args.panel)
