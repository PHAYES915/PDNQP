"""Trace completed PDNQP outer updates in a separate CPU build, at a fixed work budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from crc.solver_policy import structural_settings
from models import digest, load_model
from run_cutest import PROFILES, kkt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
BUILD = ROOT / "build/outer-iteration-diagnosis"
SETTINGS = json.loads((ROOT / "benchmarks/crc/experiment.json").read_text())["solver_settings"]


def build(directory=BUILD):
    directory.mkdir(exist_ok=True, parents=True)
    outer = (SOURCE / "outer_solver.cpp").read_text()
    hooks = {
        '#include "outer_residuals.hpp"': '#include "outer_residuals.hpp"\n#include "outer_iteration_trace.hpp"\n#include <cstdio>',
        '    EqualityStall stall;': '    EqualityStall stall;\n    OuterIterationTrace diagnostic;',
        '        if (new_problem) {':
            '        if (!new_problem) ++diagnostic.continuations;\n        if (new_problem) {\n            ++diagnostic.starts;',
        '        if (norms.v[7] <= complementarity_target) {':
            '''        diagnostic.observe(point, original, scaled.column, scaled.row, scale, sigma, reconstructed,
                      kkt, norms, s, center_abs, center_rel, inner_abs, inner_rel, feasibility_floor,
                      old_residual, have_previous_update, call + 1, budget);
        if (norms.v[7] <= complementarity_target) {''',
        '        const bool track_rows =':
            '''        const bool grow_original_rows = diagnostic.mode == "grow-violated-rows" && reconstructed.primal > original_target;
        if (diagnostic.mode == "original-penalty-gate" || grow_original_rows)
            raise_penalties = have_previous_update && m > 0 && worst > 0 &&
                (!primal_feasible || reconstructed.primal > original_target);
        const bool track_rows =''',
        '''                if (active[i] && magnitude > threshold * absolute(old_residual[i]))
                    sigma[i] = increased_penalty(before, magnitude, worst, growth, cap, uniform);''':
            '''                if (active[i] && magnitude > threshold * absolute(old_residual[i])) {
                    double increase = uniform ? growth : maximum(1, growth * magnitude / worst);
                    if (grow_original_rows) {
                        double distance = (ax[i] - b[i]) / row_scale[i];
                        double violation = i < eq ? absolute(distance) : maximum(0, -distance);
                        if (violation > original_target) increase = growth;
                    }
                    sigma[i] = minimum(cap, before * increase);
                }''',
        '        have_previous_update = true;':
            '        diagnostic.penalty_changes += penalties_changed;\n        have_previous_update = true;',
        '        if (moved_center) {': '        if (moved_center) {\n            ++diagnostic.center_moves;',
        '    result.inner_iterations = budget.accepted;':
            '''    std::fprintf(stderr, "COUNTS %d %d %d %d %d\\n", diagnostic.starts, diagnostic.continuations,
                 diagnostic.completed, diagnostic.center_moves, diagnostic.penalty_changes);
    result.inner_iterations = budget.accepted;''',
    }
    for old, new in hooks.items():
        if outer.count(old) != 1:
            raise ValueError(f"source no longer matches diagnostic hook: {old}")
        outer = outer.replace(old, new)
    copy = directory / "outer_observed.cpp"
    copy.write_text(outer)
    binary = directory / ("outer-probe.exe" if os.name == "nt" else "outer-probe")
    cmd = ["g++", "-std=c++17", "-O3", "-I" + str(SOURCE), "-I" + str(ROOT / "include"),
           "-I" + str(ROOT / "benchmarks"), SOURCE / "problem.cpp", SOURCE / "scaling.cpp",
           SOURCE / "inner_solver.cpp", copy, SOURCE / "equality_polish.cpp", SOURCE / "polish.cpp",
           SOURCE / "main.cpp", "-o", binary]
    subprocess.run(cmd, check=True)
    return binary


def run(binary, output, task, limit):
    name, profile, arm = task.split("/")
    tolerance = PROFILES[profile][0]
    path = ROOT / "benchmark-data" / (name + ".qp")
    model = load_model(path)
    config, options = structural_settings(model, profile)
    options.extend(f"{key}={value}" for key, value in SETTINGS.items())
    options += [f"abs_tol={tolerance}", f"rel_tol={tolerance}", f"kkt_pass_limit={limit}"]
    modes = {"baseline", "original-penalty-gate", "grow-violated-rows"}
    mode = "baseline"
    for switch in arm.split(","):
        if switch in modes:
            if mode != "baseline":
                raise ValueError("choose one diagnostic mode")
            mode = switch
        elif "=" in switch:
            options.append(switch)
        else:
            raise ValueError("use a diagnostic mode or a solver option of the form name=value")
    label = f"{name}-{profile}-{arm}-{limit}"
    archive = output / (label + ".csv.gz")
    metadata = output / (label + ".json")
    if archive.exists() or metadata.exists():
        raise FileExistsError(label)
    args = [str(binary), str(path), "--backend", "cpu"]
    if config:
        args += ["--config", str(config)]
    for setting in options:
        args += ["--set", setting]
    with tempfile.TemporaryDirectory() as temp:
        trace, point = (Path(temp) / filename for filename in ("trace.csv", "point.json"))
        env = dict(os.environ, PDNQP_OUTER_TRACE=str(trace), PDNQP_OUTER_PROBE_MODE=mode)
        trial = subprocess.run(args + ["--solution", str(point)], text=True, capture_output=True,
                               env=env, check=True)
        result = json.loads(trial.stdout)
        counts = [line.split()[1:] for line in trial.stderr.splitlines() if line.startswith("COUNTS ")]
        if len(counts) != 1:
            raise ValueError("probe expects one solve without a full-model retry")
        starts, continued, done, moved, changed = map(int, counts[0])
        if result["outer_calls"] != starts + continued:
            raise ValueError("every outer call must start or resume an inner solve")
        saved = json.loads(point.read_text())
        valid, rp, rd = kkt(model, np.asarray(saved["x"], float), np.asarray(saved["lambda"], float), tolerance)
        with trace.open(newline="") as f:
            rows = sum(1 for _ in csv.DictReader(f))
        if rows != done:
            raise ValueError("incomplete outer point trace")
        with trace.open("rb") as src, gzip.open(archive, "xb") as dest:
            shutil.copyfileobj(src, dest)
    details = dict(problem=name, profile=profile, arm=arm, pass_limit=limit, model_sha256=digest(path),
                   solver_sha256=digest(binary), options=options, structure_config=config.name if config else None,
                   started=starts, continuations=continued, completed=done, center_moves=moved,
                   penalty_changes=changed, external_kkt=bool(valid), external_primal=rp,
                   external_stationarity=rd, result=result)
    with metadata.open("x") as handle:
        json.dump(details, handle, indent=2, allow_nan=False)
    print(name, profile, arm, result["status"], done, moved, changed, result["kkt_passes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="PROBLEM/profile/baseline, diagnostic mode, or setting=value")
    parser.add_argument("--passes", type=int, default=60000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, help="reuse an instrumented executable")
    parser.add_argument("--build-dir", type=Path, default=BUILD)
    args = parser.parse_args()
    if min(args.workers, args.passes) <= 0:
        parser.error("workers and passes must be positive")
    binary = args.binary.resolve() if args.binary else build(args.build_dir.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda task: run(binary, args.output, task, args.passes), args.tasks))
