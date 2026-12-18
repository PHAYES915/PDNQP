"""Compare CPU or CUDA binaries against the frozen CUTEst schedules. No Slurm access."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import joint
from solver_policy import AUTO_CONFIG, effective_settings


# Only this historical comparison permits missing instrumentation. Every original
# result key and trace column must still match, including on a work cutoff.
NEW_METRICS = set("""joint_polish_attempts polish_attempts penalty_decreases joint_polish_iterations
                     inner_batches growth_holds restoration_fit_sweeps polish_passes anderson_resets
                     restoration_refits slack_clear_checks inner_checks""".split())
NEW_SAMPLES = set("""balance_hold boosted_this_update growth_hold decreased_this_update
                     tightened cleared_this_update""".split())
NEW_DEFAULTS = dict(step_expansion_cap=1, joint_polish_steps=0, restoration_refit_sweeps=0,
                    penalty_decrease_budget=0, warp_mass=0, anderson_residual_limit=0,
                    polish_pass_fraction=0, equality_growth_hold=0)
COLUMNS = """problem profile arm suite backend pass_cap outcome detail status passes updates trace_samples
             fit_attempts boosted_rows anderson_steps feasibility_attempts verified
             baseline_sha256 candidate_sha256 model_sha256 settings_sha256 point_sha256""".split()


def defaults(exe, historical=False):
    flag = "--defaults" if historical else "--expert-defaults"
    lines = subprocess.check_output([exe, flag], text=True, timeout=30).splitlines()
    return {k: float(v) for k, v in (line.split("=", 1) for line in lines)}


def command(exe, path, backend, config, flags):
    args = [exe, path, "--backend", backend]
    if config:
        args += ["--config", config]
    for value in flags:
        args += ["--set", value]
    return args


def run(cmd, trial, backend, historical=False):
    with tempfile.TemporaryDirectory() as folder:
        point, trace = Path(folder) / "point.json", Path(folder) / "trace.csv"
        outputs = ["--solution", point]
        if trial["interval"]:
            outputs += ["--trace", trace]
        data = subprocess.check_output([*cmd, *outputs], timeout=trial["time_limit"] + 30)
        result = json.loads(data)
        if result["status"] == "time_limit":
            raise TimeoutError(f"{cmd[0]} reached the wall-clock limit")
        if result["backend"] != backend or result["kkt_passes"] > trial["pass_cap"]:
            raise ValueError("Incorrect backend or work limit")
        samples = []
        if trial["interval"]:
            fields = {**trial, **result}
            if historical:
                fields.pop("study", None)
            samples = joint.trace_rows(trace.read_bytes(), fields)
            for sample in samples:
                del sample["seconds"]
        metrics = {k: v for k, v in result.items() if k != "seconds" and not k.endswith("_seconds")}
        return metrics, point.read_bytes(), samples, result["seconds"]


def compare(args, trial, model_data, row):
    path, model_hash, model = model_data
    row["model_sha256"] = model_hash
    cfg, flags = joint.settings(model, trial)  # frozen Python reference, independent of C++
    tol = joint.PROFILES[trial["profile"]][0]
    limits = [f"abs_tol={tol}", f"rel_tol={tol}", f"kkt_pass_limit={trial['pass_cap']}",
              f"time_limit={trial['time_limit']}"]
    baseline = command(args.baseline, path, args.backend, cfg, flags + limits)
    manual = [args.candidate, *baseline[1:]]
    candidate = manual
    expanded = effective_settings(manual, model_hash, tol)
    if not args.historical:
        expected = effective_settings(baseline, model_hash, tol, require_header=False)
        # Older binaries lack these switches. Require the original behavior
        # for every missing field, including the disabled CPU face search.
        if "reduced_face" in expanded:
            expected.setdefault("reduced_face", "0")
        if "fused_trial" in expanded:
            expected.setdefault("fused_trial", "1")
        if expanded != expected:
            raise ValueError(f"manual settings mismatch {sorted(set(expected.items()) ^ set(expanded.items()))}")
        if trial["arm"] == "candidate":
            candidate = command(args.candidate, path, args.backend, AUTO_CONFIG,
                                [f"outer_trace_interval={trial['interval']}", *limits])
            actual = effective_settings(candidate, model_hash, tol)
            if actual != expected:
                raise ValueError(f"settings mismatch {sorted(set(expected.items()) ^ set(actual.items()))}")
    row["settings_sha256"] = sha256(json.dumps(expanded, sort_keys=True).encode()).hexdigest()
    old, original, reference, _ = run(baseline, trial, args.backend, args.historical)
    new, point, samples, elapsed = run(candidate, trial, args.backend)
    row.update(status=new["status"], passes=new["kkt_passes"], updates=new["completed_outer_updates"],
               trace_samples=len(samples), point_sha256=sha256(point).hexdigest(),
               fit_attempts=new["multiplier_fit_attempts"], boosted_rows=new["boosted_rows"],
               anderson_steps=new["anderson_steps"], feasibility_attempts=new["feasibility_attempts"])
    if args.historical:
        for key in NEW_METRICS:
            new.pop(key)
        for sample in samples:
            for key in NEW_SAMPLES:
                sample.pop(key)
    if old != new or point != original or samples != reference:
        keys = sorted(k for k in old.keys() | new.keys() if k not in old or k not in new or old[k] != new[k])
        raise ValueError(f"changed metrics {keys}, point changed={point != original}, trace changed={samples != reference}")
    if row["suite"] == "long":
        row["verified"] = joint.score(model, json.loads(point), {**trial, **new, "seconds": elapsed})["verified"]
    row["outcome"] = "match"


def trials(args):
    if args.suite in ("both", "long"):
        for panel in ("cpu-review-core", "cpu-review-extended-high"):
            for trial in joint.schedule(panel):
                if trial["arm"] == "candidate":
                    yield dict(trial, suite="long")
    if args.suite in ("both", "screen"):
        for profile in ("standard", "high"):
            if args.legacy:
                for trial in joint.schedule("cpu-" + profile):
                    yield dict(trial, suite="screen")
            for name in joint.manifest():
                yield dict(problem=name, profile=profile, phase="trace", arm="candidate", interval=16,
                           pass_cap=args.passes, time_limit=240, suite="screen")


def compare_group(args, group, hashes):
    rows = []
    model = None
    for trial in group:
        row = dict(hashes, backend=args.backend, **{k: trial[k] for k in ("problem", "profile", "arm", "suite", "pass_cap")})
        try:
            if model is None:
                model = joint.model_for(args.data, trial["problem"])
            compare(args, trial, model, row)
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            row.update(outcome="timeout", detail=str(exc)[:500])
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError, KeyError) as exc:
            row.update(outcome="failed", detail=str(exc)[:500])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=1500, help="Work cap for the candidate screen")
    parser.add_argument("--legacy", action="store_true", help="Also replay both original CPU screen schedules")
    parser.add_argument("--historical", action="store_true", help="Compare manual flags against commit 6913027")
    parser.add_argument("--suite", choices=("screen", "long", "both"), default="both")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--data", type=Path, default=joint.ROOT / "benchmark-data")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 1 if args.backend == "cuda" else 4
    if args.passes <= 0 or args.workers <= 0 or (args.backend == "cuda" and args.workers != 1):
        parser.error("use positive passes and workers, and one worker for CUDA")
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    expected = defaults(args.baseline, args.historical)
    if args.historical:
        if len(expected) != 82 or expected.keys() & NEW_DEFAULTS.keys():
            parser.error("--historical requires the 6913027 CLI")
        expected.update(NEW_DEFAULTS)
    candidate_defaults = defaults(args.candidate)
    if "reduced_face" in candidate_defaults:
        expected.setdefault("reduced_face", 0)
    if "fused_trial" in candidate_defaults:
        expected.setdefault("fused_trial", 1)
    if expected != candidate_defaults:
        raise ValueError("Numerical defaults changed")
    hashes = dict(baseline_sha256=joint.digest(args.baseline), candidate_sha256=joint.digest(args.candidate))
    groups = defaultdict(list)
    for trial in trials(args):
        groups[trial["problem"]].append(trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with args.output.open("w", newline="") as handle, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        handle.flush()
        jobs = [pool.submit(compare_group, args, group, hashes) for group in groups.values()]
        for job in as_completed(jobs):
            for row in job.result():
                writer.writerow(row)
                counts[row["outcome"]] += 1
            handle.flush()
    print(dict(counts))
    if counts["match"] != sum(counts.values()) or not counts["match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
