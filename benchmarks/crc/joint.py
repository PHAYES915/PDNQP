"""PDNQP multiplier and row penalty experiment. No scheduler or network actions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

import numpy as np
import audit_target
import review_panels
from row_shift_gpu import ROOT, digest, gpu_inventory, model_for, options, probe
from row_shift_followup import audit
from models import manifest
from run_cutest import PROFILES, certificate
from solver_policy import AUTO_CONFIG, effective_settings

# Factorial design. Every comparison shares the same structural reference.
ARMS = {
    "reference": [],
    "fit": ["multiplier_fit_sweeps=32"],
    "growth": ["stalled_row_growth=2", "penalty_stall_window=16"],
}
ARMS["joint"] = ARMS["fit"] + ARMS["growth"]
ARMS["clear"] = ["repair_slack_multipliers=1"]
ARMS["growth_clear"] = ARMS["growth"] + ARMS["clear"]
ARMS["legacy"] = ["equality_dual_projection_sweeps=32"]
CLEAR_CASES = ("QPNBOEI2", "QPNBLEND", "LEUVEN7", "QPNSTAIR")
# A balanced Latin square spreads launch order effects across cases.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
CASES = (
    ("QPNBLEND", "standard", 350000, 12), ("SOSQP2", "standard", 120000, 6),
    ("NCVXQP8", "standard", 120000, 7), ("MPC3", "standard", 120000, 7),
    ("CLEUVEN3", "standard", 120000, 7), ("STNQP1", "standard", 60000, 3),
    ("BLOCKQP1", "standard", 60000, 3), ("NCVXQP4", "standard", 60000, 3),
    ("SOSQP1", "standard", 60000, 3), ("GOULDQP1", "standard", 140000, 7),
    ("SOSQP2", "high", 450000, 24), ("BLOCKQP1", "high", 450000, 24),
)
# Keep the local development panel reproducible. The GPU panel includes
# three informative mixed cases selected in the extended CPU experiment.
GPU_CASES = tuple(c for c in CASES if c[0] not in ("NCVXQP4", "GOULDQP1") and
                  c[:2] != ("BLOCKQP1", "high")) + (
    ("QPNBOEI2", "standard", 450000, 16), ("LEUVEN7", "standard", 450000, 16),
    ("QPNSTAIR", "standard", 450000, 16),
)
PANELS = ("joint-smoke", "joint-trace", "joint-time", "joint-standard", "joint-high")
LOCAL = ("cpu-standard", "cpu-high", "cpu-trace", "cpu-transfer", "cpu-extended", "cpu-clear")


def schedule(panel):
    if panel in review_panels.PANELS + review_panels.LOCAL:
        yield from review_panels.schedule(panel)
        return
    if panel == audit_target.PANEL:
        yield from audit_target.schedule()
        return
    if panel not in PANELS + LOCAL:
        raise ValueError(panel)
    factorial = panel in ("joint-trace", "cpu-trace", "cpu-extended")
    if panel.endswith(("standard", "high")):
        profile = panel.split("-")[1]
        cases = [(name, profile, 1500 if panel in LOCAL else 120000, 4) for name in manifest()]
    elif panel == "cpu-clear":
        cases = [c for c in GPU_CASES if c[0] in CLEAR_CASES]
    elif panel == "cpu-extended":
        # Separate exploratory follow-up on mixed models that reached a cutoff.
        cases = [(name, "standard", 450000, 240) for name in
                 ("MPC3", "LEUVEN7", "QPNBOEI1", "QPNBOEI2", "QPNSTAIR")]
        cases.append(("QPNBLEND", "high", 450000, 240))
    elif panel == "cpu-transfer":
        cases = [(name, "standard", 60000, 240) for name in (
            "A5NSDSIL", "A0NSDSDS", "BLOCKQP3", "BLOWEYB", "HATFLDH", "HS44",
            "LEUVEN7", "MPC9", "NCVXQP5", "QPNBOEI1", "QPNBOEI2", "QPNSTAIR", "STNQP2")]
        cases += [(name, "high", 80000, 240) for name in ("SOSQP1", "STNQP2", "NCVXQP5", "QPNBLEND")]
    elif panel == "joint-smoke":
        cases = [CASES[0], ("SOSQP2", "standard", 120000, 30),
                 ("LINCONT", "standard", 10000, 2), ("STATIC3", "standard", 10000, 2)]
    else:
        cases = CASES if panel == "cpu-trace" else GPU_CASES
    for index, (name, profile, passes, seconds) in enumerate(cases):
        if factorial:
            arms = [list(ARMS)[i] for i in ORDERS[index % 4]]
            if panel == "joint-trace" and name in CLEAR_CASES:
                arms.insert(index % 5, "growth_clear")
            if panel == "joint-trace" and name == "SOSQP2":
                arms.insert(index % 5, "legacy")
        elif panel == "cpu-clear":
            arms = ["reference", "joint", "clear", "growth_clear"]
        elif panel == "joint-smoke":
            arms = ["joint", "joint"]
        elif panel in ("joint-standard", "joint-high"):
            arms = ["joint"]
        else:
            arms = ["reference", "joint"] if index % 2 == 0 else ["joint", "reference"]
            if panel == "joint-time":
                if name in CLEAR_CASES:
                    arms.insert(index % 3, "growth_clear")
                arms += arms[::-1]
        for i, arm in enumerate(arms):
            interval = 16 if factorial or panel in ("cpu-transfer", "cpu-clear") or (panel == "joint-smoke" and i == 0) else 0
            if panel in ("joint-standard", "joint-high"):
                interval = 64
            yield dict(problem=name, profile=profile, arm=arm, repeat=arms[:i].count(arm) + 1,
                       pass_cap=passes, time_limit=240 if panel in LOCAL else seconds, interval=interval)


def candidate_expansions(solver, data, table):
    """Resolve once per model/profile outside the timed solves."""
    expansions = {}
    for trial in table:
        if "phase" not in trial or trial["arm"] in ("previous", "infrastructure"):
            continue
        key = (trial["problem"], trial["profile"])
        if key in expansions:
            continue
        path = data / (key[0] + ".qp")
        tol = PROFILES[key[1]][0]
        command = [solver.resolve(), path, "--config", AUTO_CONFIG, "--set", f"abs_tol={tol}",
                   "--set", f"rel_tol={tol}"]
        expansions[key] = effective_settings(command, digest(path), tol)
    return {f"{name}/{profile}": values for (name, profile), values in expansions.items()}


def settings(model, trial, expansions=None):
    # New audit and review runs use the solver as the only policy source.
    # The original Python derivation remains available for old archives.
    if expansions is not None and "phase" in trial and trial["arm"] not in ("previous", "infrastructure"):
        values = dict(expansions["{problem}/{profile}".format(**trial)])
        values.update(outer_trace_interval=trial["interval"], kkt_pass_limit=trial["pass_cap"],
                      time_limit=trial["time_limit"])
        if "study" in trial:
            return None, review_panels.settings(model, trial, None, resolved=values)
        values.update(audit_target.INTERVENTIONS[trial["arm"]])
        return None, [f"{k}={v}" for k, v in values.items()]
    # Fixed-heavy equality models retain the 8192-sweep projection control.
    rows, eq = len(model[3]), model[4]
    reference = "both-face-row-shift-metric" if eq and eq >= 0.95 * rows else "row-shift-metric"
    config, flags = options(model, dict(trial, arm=reference))
    if config:
        config, flags = options(model, dict(trial, arm="projection-row-shift-metric"))
    arm = "joint" if "phase" in trial else trial["arm"]
    flags = flags + ARMS[arm] + ["outer_trace_interval=" + str(trial["interval"])]
    if "study" in trial:
        return config, review_panels.settings(model, trial, flags)
    return config, audit_target.settings(model, trial, flags) if "phase" in trial else flags


def score(model, point, row):
    tol = PROFILES[row["profile"]][0]
    status = row["status"]
    if status in ("primal_infeasible", "dual_infeasible"):
        d = np.asarray(point["certificate"], float)
        shape = model[3 if status == "primal_infeasible" else 1].shape
        passed = bool(d.shape == shape and np.isfinite(d).all() and
                      certificate(model, status, d, min(tol, 1e-7)) and row["seconds"] < row["time_limit"])
        label = "PI" if status == "primal_infeasible" else "DI"
        return dict(accepted=passed, strict=passed, verified=label if passed else "F")
    metrics = audit(model, point, tol, row)
    metrics["verified"] = "KKT" if metrics["strict"] else "F"
    return metrics


def trace_rows(blob, row):
    records = list(csv.DictReader(io.StringIO(blob.decode("ascii"))))
    count, step = row["completed_outer_updates"], row["interval"]
    expected = set(range(step, count + 1, step)) | {1 << k for k in range(count.bit_length())}
    observed = [int(r["update"]) for r in records]
    if observed != sorted(expected):
        raise ValueError(f"Trace cadence mismatch for {row['problem']}")
    prev = {}
    for rec in records:
        for key in ("passes", "seconds", "penalty_updates", "boosted_rows", "fit_attempts", "fit_sweeps"):
            bound = {"passes": "kkt_passes", "fit_attempts": "multiplier_fit_attempts",
                     "fit_sweeps": "multiplier_fit_sweeps"}.get(key, key)
            if not float(prev.get(key, 0)) <= float(rec[key]) <= row[bound]:
                raise ValueError(f"Invalid trace counter {key}")
        if row["status"] != "numerical_error" and not all(math.isfinite(float(x)) and float(x) >= 0 for x in rec.values()):
            raise ValueError("Nonfinite sample")
        if "study" in row:
            for name, total in (("boosted_this_update", "boosted_rows"), ("cleared_this_update", "slack_clears"),
                                ("decreased_this_update", "penalty_decreases")):
                if not 0 <= int(rec[name]) <= row[total]:
                    raise ValueError(f"Invalid event count {name}")
            if rec["anderson_applied"] == "1" and (rec["penalties_changed"] == "1" or int(rec["cleared_this_update"])):
                raise ValueError("Anderson applied after the map changed")
        prev = rec
    return records


def trial_group(task):
    group, args, out, saved, expansions = task
    name = group[0][1]["problem"]
    path, sha, model = model_for(args.data, name)
    records = []
    for i, trial in group:
        config, flags = settings(model, trial, expansions)
        tol = PROFILES[trial["profile"]][0]
        paper = manifest()[name]
        expected = dict(**trial, index=i, model_sha256=sha, config_sha256=digest(config) if config else None,
                        settings=flags, paper_status=paper[trial["profile"] + "_status"],
                        paper_seconds=float(paper[trial["profile"] + "_seconds"]))
        if "study" in trial:
            objective = paper[trial["profile"] + "_objective"]
            expected.update(branch=audit_target.branch(model), paper_objective=float(objective) if objective else None)
        point_file = out / f"point-{i:03}.json.gz"
        samples = out / f"trace-{i:03}.csv.gz"
        if saved is None:
            with tempfile.TemporaryDirectory() as temp:
                p, log = Path(temp)/"point.json", Path(temp)/"trace.csv"
                row = probe(args.solver.resolve(), path, model, p, args.backend, tol, trial["pass_cap"],
                            trial["time_limit"], config, flags, warm_context=args.backend == "cuda",
                            trace=log if trial["interval"] else None)
                if row["status"] == "watchdog":
                    raise RuntimeError(f"Watchdog at trial {i}, no verified point")
                point_file.write_bytes(gzip.compress(p.read_bytes(), compresslevel=1, mtime=0))
                if trial["interval"]:
                    samples.write_bytes(gzip.compress(log.read_bytes(), mtime=0))
                row.update(expected, point_sha256=digest(point_file),
                           trace_sha256=digest(samples) if trial["interval"] else None)
        else:
            row = saved[i]
            if any(row[k] != v for k, v in expected.items()) or row["backend"] != args.backend:
                raise ValueError(f"Different settings or model at {i}")
        if digest(point_file) != row["point_sha256"] or row["trace_sha256"] != (digest(samples) if trial["interval"] else None):
            raise ValueError(f"Output hash mismatch at trial {i}")
        if not (0 <= row["kkt_passes"] <= trial["pass_cap"] and 0 <= row["seconds"] < math.inf):
            raise ValueError("Invalid work or elapsed time")
        if row["completed_outer_updates"] + row["inner_continuations"] > row["outer_calls"] + 1:
            raise ValueError("Invalid outer counters")
        if "study" in trial:
            opts = dict(x.split("=", 1) for x in flags)
            fraction = float(opts.get("polish_pass_fraction", 0))
            if fraction and row["polish_passes"] > math.floor(fraction * trial["pass_cap"]):
                raise ValueError("Shared correction allowance exceeded")
            if row["inner_checks"] > row["inner_batches"] or row["inner_batches"] > row["kkt_passes"]:
                raise ValueError("Invalid inner work counts")
            costs = sum(row[k] for k in ("host_fit_seconds", "host_joint_seconds",
                                         "host_restore_seconds", "host_audit_seconds"))
            if not (0 <= costs <= row["seconds"] + 1e-7 and math.isclose(costs, row["host_correction_seconds"])):
                raise ValueError("Invalid host work partition")
        if trial["interval"]:
            trace_rows(gzip.decompress(samples.read_bytes()), row)
        verified = score(model, json.loads(gzip.decompress(point_file.read_bytes())), row)
        if saved is not None:
            for k, val in verified.items():
                if isinstance(val, float) and math.isclose(row[k], val, abs_tol=1e-9, rel_tol=1e-9):
                    continue
                if row[k] != val:
                    raise ValueError(f"Verification mismatch at {i}, field {k}")
        row.update(verified)
        records.append(row)
    return records

def execute(args):
    out = args.output
    table = list(schedule(args.panel))
    if args.panel in LOCAL + review_panels.LOCAL and args.backend != "cpu":
        raise ValueError("Local cost screens require CPU")
    if args.workers < 1 or (args.backend == "cuda" and args.workers != 1):
        raise ValueError("Use a single GPU worker")
    if args.panel.endswith("-cadence") and args.workers != 1:
        raise ValueError("Cadence timings require one worker")
    plan = ROOT / "panels.json"
    if plan.exists() and json.loads(plan.read_text()) != {args.panel: table}:
        raise ValueError("Requested panel differs from frozen plan")
    log = out / "trials.jsonl"
    info = out / "provenance.json"
    finished = out / "finished.json"
    start = monotonic()
    if args.action == "run":
        gpu = gpu_inventory() if args.backend == "cuda" else []
        if args.backend == "cuda" and len(gpu) != 1:
            raise RuntimeError("Expected one visible GPU")
        out.mkdir()
        meta = dict(panel=args.panel, backend=args.backend, gpu=gpu, solver_sha256=digest(args.solver),
                    job_id=os.environ.get("SLURM_JOB_ID"), workers=args.workers,
                    candidate_settings=candidate_expansions(args.solver, args.data, table),
                    schedule_sha256=plan_digest(table), warm_context=args.backend == "cuda",
                    source_manifest=digest(ROOT/"SHA256SUMS") if (ROOT/"SHA256SUMS").exists() else None)
        info.write_text(json.dumps(meta, indent=2))
        saved = None
    else:
        meta = json.loads(info.read_text())
        done = json.loads(finished.read_text())
        saved = list(map(json.loads, log.read_text().splitlines()))
        if (meta["panel"] != args.panel or meta["backend"] != args.backend or len(saved) != len(table)
                or done["trials"] != len(table) or done["log_sha256"] != digest(log)
                or done["provenance_sha256"] != digest(info) or meta["schedule_sha256"] != plan_digest(table)):
            raise ValueError("Incomplete run or mismatched plan")
        if meta["source_manifest"] and digest(out.parent/"SHA256SUMS") != meta["source_manifest"]:
            raise ValueError("Unexpected source manifest")
        if "candidate_settings" in meta and args.solver is not None:
            if (digest(args.solver) != meta["solver_sha256"] or
                    candidate_expansions(args.solver, args.data, table) != meta["candidate_settings"]):
                raise ValueError("Solver or resolved candidate settings changed")
        if args.panel in review_panels.PANELS + review_panels.LOCAL and (
                meta["warm_context"] != (args.backend == "cuda") or
                ((args.backend == "cuda" or args.panel.endswith("-cadence")) and meta["workers"] != 1)):
            raise ValueError("Invalid benchmark worker or CUDA warmup configuration")
    groups = []
    for i, row in enumerate(table):
        if not groups or row["problem"] != groups[-1][-1][1]["problem"]:
            groups.append([])
        groups[-1].append((i, row))
    fields = ("index", "problem", "profile", "arm", "repeat", "status", "verified", "seconds",
              "completed_outer_updates", "kkt_passes", "penalty_updates", "boosted_rows", "multiplier_fit_attempts",
              "multiplier_fit_sweeps", "equality_acceptance", "primal_ratio", "dual_ratio", "comp_ratio",
              "external_objective", "paper_status", "paper_seconds")
    output = csv.DictWriter(sys.stdout, fields, extrasaction="ignore", lineterminator="\n")
    output.writeheader()
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for batch in pool.map(trial_group, ((g, args, out, saved, meta.get("candidate_settings")) for g in groups)):
            if saved is None:
                with log.open("a") as stream:
                    for row in batch:
                        print(json.dumps(row, allow_nan=False), file=stream)
            results.extend(batch)
            output.writerows(batch)
            sys.stdout.flush()
    if args.panel == "joint-smoke":
        for a, b in zip(results[::2], results[1::2]):
            if "time_limit" in (a["status"], b["status"]):
                raise RuntimeError("Time cutoff prevents trace parity check on " + a["problem"])
            if any(a[k] != b[k] for k in ("verified", "status", "completed_outer_updates", "kkt_passes",
                                           "boosted_rows", "multiplier_fit_sweeps", "point_sha256")):
                raise RuntimeError("Tracing changed the numerical trajectory")
            if a["verified"] == "F":
                raise RuntimeError("Preflight could not verify " + a["problem"])
    if saved is None:
        finished.write_text(json.dumps(dict(trials=len(results), log_sha256=digest(log),
                                            provenance_sha256=digest(info), elapsed=monotonic()-start)))


def plan_digest(table):
    from hashlib import sha256
    return sha256(json.dumps(table, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", choices=PANELS + LOCAL + (audit_target.PANEL,) +
                        review_panels.PANELS + review_panels.LOCAL, required=True)
    parser.add_argument("--solver", type=Path)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "run" and not args.solver:
        parser.error("run requires --solver")
    execute(args)
