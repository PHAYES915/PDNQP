"""Check CPU parity against the frozen CUTEst schedules, without Slurm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import joint


CONFIG = joint.ROOT / "benchmarks/configs/automatic-solver.cfg"


def command(exe, path, config, flags):
    args = [exe, path, "--backend", "cpu"]
    if config:
        args += ["--config", config]
    for value in flags:
        args += ["--set", value]
    return args


def run(args, trial):
    with tempfile.TemporaryDirectory() as folder:
        point, trace = Path(folder) / "point.json", Path(folder) / "trace.csv"
        outputs = ["--solution", point]
        if trial["interval"]:
            outputs += ["--trace", trace]
        data = subprocess.check_output([*args, *outputs], timeout=trial["time_limit"] + 15)
        result = json.loads(data)
        if result["status"] == "time_limit":
            raise RuntimeError(f"Wall-clock cutoff on {trial['problem']} invalidates the comparison")
        samples = joint.trace_rows(trace.read_bytes(), {**trial, **result}) if trial["interval"] else []
        for sample in samples:
            del sample["seconds"]
        metrics = {k: v for k, v in result.items() if k != "seconds" and not k.endswith("_seconds")}
        return metrics, point.read_bytes(), samples


def compare(args, name, trials):
    path, model_hash, model = joint.model_for(args.data, name)
    rows = []
    for trial in trials:
        profile, arm = trial["profile"], trial["arm"]
        label = f"{name} {profile} {arm}"
        cfg, flags = joint.settings(model, trial)
        tol = joint.PROFILES[profile][0]
        limits = [f"abs_tol={tol}", f"rel_tol={tol}", f"kkt_pass_limit={trial['pass_cap']}",
                  f"time_limit={trial['time_limit']}"]
        baseline = command(args.baseline, path, cfg, flags + limits)
        replays = [[args.candidate, *baseline[1:]]]
        if arm == "candidate":
            replays.append(command(args.candidate, path, CONFIG, [f"outer_trace_interval={trial['interval']}", *limits]))
        expanded = subprocess.check_output([*baseline, "--effective-settings"])
        # A legacy config and the compact config must both reproduce the older executable.
        for cmd in replays:
            actual = subprocess.check_output([*cmd, "--effective-settings"])
            if actual != expanded:
                diff = set(expanded.splitlines()) ^ set(actual.splitlines())
                raise ValueError(f"{label} settings mismatch: {sorted(diff)}")
        old, original, reference = run(baseline, trial)
        new, point, samples = run(replays[-1], trial)
        if old != new or point != original or samples != reference:
            keys = [k for k in old.keys() | new.keys() if k not in old or k not in new or old[k] != new[k]]
            raise ValueError(f"{label} changed metrics {keys}, "
                             f"point changed={point != original}, trace changed={samples != reference}")
        rows.append(dict(problem=name, profile=profile, arm=arm, pass_cap=trial["pass_cap"], status=new["status"],
                         passes=new["kkt_passes"], updates=new["completed_outer_updates"],
                         trace_samples=len(samples), model_sha256=model_hash,
                         settings_sha256=sha256(expanded).hexdigest(), point_sha256=sha256(point).hexdigest()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--passes", type=int, default=1500, help="Work cap for the automatic candidate screen")
    parser.add_argument("--legacy", action="store_true", help="Also rerun both original CPU screens unchanged")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data", type=Path, default=joint.ROOT / "benchmark-data")
    args = parser.parse_args()
    if args.passes <= 0 or args.workers <= 0:
        parser.error("passes and workers must be positive")
    args.baseline, args.candidate = args.baseline.resolve(), args.candidate.resolve()
    if subprocess.check_output([args.baseline, "--expert-defaults"]) != subprocess.check_output(
            [args.candidate, "--expert-defaults"]):
        raise ValueError("Numerical defaults changed")
    groups = {name: [] for name in joint.manifest()}
    for profile in ("standard", "high"):
        if args.legacy:
            for trial in joint.schedule("cpu-" + profile):
                groups[trial["problem"]].append(trial)
        for name, group in groups.items():
            group.append(dict(problem=name, profile=profile, phase="trace", arm="candidate", interval=16,
                              pass_cap=args.passes, time_limit=240))
    with ThreadPoolExecutor(args.workers) as pool:
        runs = pool.map(lambda name: compare(args, name, groups[name]), groups)
        rows = [row for group in runs for row in group]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} runs and {sum(row['trace_samples'] for row in rows)} non-timing trace samples")


if __name__ == "__main__":
    main()
