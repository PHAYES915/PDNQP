"""Paired A100 comparisons of outer-solver policies on frozen CUTEst models."""

import argparse
from collections import defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import signal
from statistics import median
from time import monotonic
from types import SimpleNamespace

from cuda_convergence import ROOT, build_solver
from models import digest, load_model, manifest
from run_cutest import attempts, gpu_inventory
from solver_policy import structural_settings


PANELS = {
    "center": (
        ("A2ENDNDL", "high", 24, "known center stall"),
        ("A5NSDSDL", "high", 28, "known cutoff"),
        ("A5ENINDL", "high", 24, "CPU follow-up"),
        ("A5ENDNDL", "high", 12, "known success"),
        ("A5NNDNIL", "high", 18, "primal feasibility cutoff"),
        ("A5ESINDL", "high", 18, "fresh high-accuracy case"),
        ("A0NNSNSL", "high", 18, "primal feasibility cutoff"),
        ("FERRISDC", "high", 20, "noncompact equality case"),
        ("NASH", "high", 5, "infeasibility certificate"),
        ("QPNBAND", "high", 8, "noncompact control"),
        ("A0NSDSDS", "standard", 22, "known work reduction"),
        ("A0ENDNDL", "standard", 10, "known success"),
        ("A2ENSNDL", "standard", 12, "known success"),
        ("A0ENSNDL", "standard", 12, "fresh standard-accuracy case"),
        ("BLOWEYB", "standard", 14, "scaling control"),
        ("HS44", "standard", 8, "inequality control"),
    ),
    "residual-shift": (
        ("BLOWEYB", "standard", 14, "known calibration retries"),
        ("HS44", "standard", 8, "known calibration retries at interval 24"),
        ("BLOWEYA", "standard", 16, "scaling holdout"),
        ("HS44", "high", 6, "high-accuracy inequality control"),
        ("QPNBAND", "high", 6, "noncompact control"),
        ("FERRISDC", "high", 20, "loose Gershgorin bound"),
        ("A2ENDNDL", "high", 14, "known center stall"),
        ("A5NSDSDL", "high", 26, "presolved high-accuracy cutoff"),
        ("A0NSDSDS", "standard", 16, "presolved standard-accuracy control"),
        ("NASH", "high", 5, "infeasibility certificate"),
        ("NCVXQP3", "high", 14, "curvature holdout"),
    ),
}
ARMS = {
    "center": {"reference": (), "center_floor": ("center_tolerance_floor=1",)},
    "residual-shift": {
        "center_floor": (),
        "original_stop": ("original_coordinate_stop=1",),
        "certified_shift": ("certified_proximal_shift=1",),
        "both": ("original_coordinate_stop=1", "certified_proximal_shift=1"),
    },
}
REPEATS = 2
WATCHDOG_SLACK = 6


def panel_settings(phase, name, model, profile):
    config, settings = structural_settings(model, profile)
    if phase == "residual-shift":
        settings.append("center_tolerance_floor=1")
        if (name, profile) == ("HS44", "standard"):
            # Match the earlier local experiment that exercised calibration.
            settings.append("check_interval=24")
    return config, settings


def run_group(solver, path, model, profile, seconds, settings, config, point, context, log):
    options = ["--warm-context"]
    for setting in settings:
        options.extend(("--set", setting))
    began = monotonic()
    total_seconds, total_passes = 0.0, 0
    row = None
    for step in range(8):
        remaining = seconds - total_seconds
        wall_remaining = began + seconds + WATCHDOG_SLACK - monotonic()
        if min(remaining, wall_remaining) <= 0.01:
            break
        point.unlink(missing_ok=True)
        opts = SimpleNamespace(solver=solver, config=config, backend="cuda", time_limit=remaining)
        row, = attempts(opts, path, profile, model, point, start_step=step, stop_step=step + 1,
                        wall_timeout=min(remaining + WATCHDOG_SLACK, wall_remaining),
                        solver_options=options, diagnostics=True)
        for key in ("primal", "stationarity", "objective"):
            if row[key] is not None and not math.isfinite(row[key]):
                row[key] = None
        if row["status"] == "numerical_error":
            row["outcome"] = "F"
        total_seconds += row["seconds"] or 0
        total_passes += row.get("kkt_passes", 0)
        row.update(context, total_solver_seconds=total_seconds, total_kkt_passes=total_passes,
                   group_wall_seconds=monotonic() - began)
        print(json.dumps(row, allow_nan=False), file=log)
        if row["status"] not in {"stationary", "time_limit", "primal_infeasible", "dual_infeasible",
                                 "numerical_error", "campaign_cutoff"}:
            raise RuntimeError(f"solver failure on {path.stem}: {row['status']}")
        if row["outcome"] != "F" or row["status"] != "stationary" or "cutoff_point_passes" in row:
            break
    if row is None:
        raise RuntimeError(f"trial exhausted its walltime before launching {path.stem}")
    return row


def run_panel(phase, solver, data, output, scratch):
    expected = manifest()
    points = output / "points"
    points.mkdir()
    point = scratch / "point.json"
    groups = defaultdict(list)
    with (output / "attempts.jsonl").open("x", buffering=1) as log:
        for index, (name, profile, seconds, role) in enumerate(PANELS[phase]):
            path = data / f"{name}.qp"
            model = load_model(path)
            config, common = panel_settings(phase, name, model, profile)
            arms = list(ARMS[phase])
            for repeat in range(1, REPEATS + 1):
                offset = index % len(arms)
                order = arms[offset:] + arms[:offset]
                if repeat % 2 == 0:
                    order.reverse()
                for arm in order:
                    key = (name, profile, arm)
                    context = dict(arm=arm, repeat=repeat, role=role, limit=seconds,
                                   paper_outcome=expected[name][profile + "_status"])
                    row = run_group(solver, path, model, profile, seconds, common + list(ARMS[phase][arm]),
                                    config, point, context, log)
                    groups[key].append(row)
                    if row["outcome"] != "F" and sum(r["outcome"] != "F" for r in groups[key]) == 1:
                        with point.open("rb") as source, gzip.open(points / ("-".join(key) + ".json.gz"), "wb") as dest:
                            shutil.copyfileobj(source, dest)
            print(f"DONE {name} {profile} " + " ".join(
                f"{arm}=" + ",".join(r["outcome"] for r in groups[name, profile, arm]) for arm in arms), flush=True)
    summary = []
    for (name, profile, arm), rows in groups.items():
        accepted = [r for r in rows if r["outcome"] != "F"]
        summary.append(dict(problem=name, profile=profile, arm=arm, accepted=len(accepted), trials=len(rows),
            median_total_seconds=median(r["total_solver_seconds"] for r in accepted) if accepted else None,
            median_accepted_seconds=median(r["seconds"] for r in accepted) if accepted else None,
            median_accepted_passes=median(r["total_kkt_passes"] for r in accepted) if accepted else None,
            attempts=[r["attempt"] for r in rows], outcomes=[r["outcome"] for r in rows],
            median_group_wall_seconds=median(r["group_wall_seconds"] for r in rows),
            limits=[r["limit"] for r in rows], gamma=[r.get("gamma") for r in rows]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return sum(len(rows) for rows in groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PANELS)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    gpu = gpu_inventory()
    if len(gpu) != 1 or "A100-SXM4-80GB" not in gpu[0]:
        raise RuntimeError(f"expected one 80 GB NVLink A100, received {gpu}")
    began = monotonic()
    solver = build_solver(args.scratch)
    print(f"BUILD COMPLETE {monotonic() - began:.2f}s", flush=True)
    inputs = {}
    for name, _, _, _ in PANELS[args.phase]:
        if name in inputs:
            continue
        path = args.data / f"{name}.qp"
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        sha = digest(path)
        if meta["problem"] != name or meta["sha256"] != sha or sha in inputs.values():
            raise ValueError(f"unexpected model identity for {name}")
        inputs[name] = sha
    provenance = dict(phase=args.phase, model_sha256=inputs, solver_sha256=digest(solver),
                      source_manifest_sha256=digest(ROOT / "SHA256SUMS"), config_sha256=digest(FIXED_CONFIG),
                      job_id=os.environ["SLURM_JOB_ID"], node=os.environ["SLURMD_NODENAME"], gpu=gpu,
                      cpus=sorted(os.sched_getaffinity(0)), panel=PANELS[args.phase], arms=ARMS[args.phase],
                      repeats=REPEATS, context="warm", solve_start="zero", watchdog_slack=WATCHDOG_SLACK)
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    trials = run_panel(args.phase, solver, args.data, args.output, args.scratch)
    assert trials == len(PANELS[args.phase]) * len(ARMS[args.phase]) * REPEATS
    (args.output / "finished.json").write_text(json.dumps(dict(finished=True, trials=trials)) + "\n")


if __name__ == "__main__":
    main()
