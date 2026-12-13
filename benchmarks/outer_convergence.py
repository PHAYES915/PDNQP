"""Cold CPU comparisons on the frozen CUTEst models, using the CRC settings and full-model checker."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from crc.solver_policy import structural_settings
from models import digest, load_model, manifest
from run_cutest import PROFILES
from work_budget import probe


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = json.loads((ROOT / "benchmarks/crc/experiment.json").read_text())["solver_settings"]
ARMS = {"baseline": [], "uniform": ["uniform_penalty_growth=1"],
        "shift": ["penalty_shift_ratio=1"], "row-shift": ["row_penalty_shift_ratio=1"],
        "stop8": ["stop_check_interval=8"], "forcing": ["feasibility_forcing_fraction=0.05"],
        "curvature": ["curvature_objective_scaling=1"],
        "both": ["uniform_penalty_growth=1", "curvature_objective_scaling=1"],
        "face": ["equality_face_polish_steps=300"],
        "projection": ["uniform_penalty_growth=1", "curvature_objective_scaling=1",
                       "equality_dual_projection_sweeps=8192"],
        "both-face": ["uniform_penalty_growth=1", "curvature_objective_scaling=1", "equality_face_polish_steps=300"]}
for floor in ("shift", "row-shift"):
    ARMS["both-face-" + floor] = ARMS["both-face"] + ARMS[floor]
for policy in ("row-shift", "both-face", "both-face-shift", "both-face-row-shift"):
    ARMS[policy + "-metric"] = ARMS[policy] + ["penalty_metric_anderson=1"]
ARMS["both-face-row-shift-no-aa"] = ARMS["both-face-row-shift"] + ["anderson_memory=0"]
ARMS["projection-row-shift-metric"] = ARMS["projection"] + ARMS["row-shift-metric"]
ARMS["both-face-row-shift-metric-projection"] = ARMS["both-face-row-shift-metric"] + [
    "equality_dual_projection_sweeps=32"]


def run(exe, name, profile, arm, cap, seconds):
    path = ROOT / "benchmark-data" / (name + ".qp")
    model_hash = digest(path)
    if model_hash != json.loads(path.with_suffix(".meta.json").read_text())["sha256"]:
        raise ValueError(f"{name} differs from the frozen model")
    model = load_model(path)
    config, settings = structural_settings(model, profile)
    settings.extend(f"{key}={value}" for key, value in CAMPAIGN.items())
    settings.extend(ARMS[arm])
    with tempfile.TemporaryDirectory() as folder:
        tol = PROFILES[profile][0]
        result = probe(exe, path, model, Path(folder) / "point.json", "cpu", tol, cap, seconds, config, settings)
    for residual, scale in (("primal", "primal_scale"), ("stationarity", "dual_scale")):
        value = result.get("checked_" + residual)
        if value is not None and result.get(scale) is not None:
            result[residual + "_ratio"] = value / (tol * (1 + result[scale]))
    return dict(result, problem=name, model_sha256=model_hash, profile=profile, arm=arm, pass_cap=cap,
                time_limit=seconds, settings=settings, config=config.name if config else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--arms", choices=ARMS, nargs="+", required=True)
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="continue an interrupted panel with the same solver and limits")
    args = parser.parse_args()
    if min(args.passes, args.seconds, args.workers) < 1:
        parser.error("limits and workers must be positive")
    names = list(manifest()) if args.cases == ["all"] else args.cases
    exe = args.solver.resolve()
    solver_hash = digest(exe)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tasks = [(case, profile, arm) for case in names for profile in args.profiles for arm in args.arms]
    complete = set()
    if args.resume and args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            key = row["problem"], row["profile"], row["arm"]
            if (key not in tasks or key in complete or row["solver_sha256"] != solver_hash or
                    row["pass_cap"] != args.passes or row["time_limit"] != args.seconds):
                raise ValueError("existing output belongs to a different run or contains a duplicate")
            complete.add(key)
    with args.output.open("a" if args.resume else "x", encoding="utf-8") as out, ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run, exe, *key, args.passes, args.seconds) for key in tasks if key not in complete]
        for job in as_completed(jobs):
            row = job.result()
            row["solver_sha256"] = solver_hash
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(row["problem"], row["profile"], row["arm"], row["outcome"], row.get("kkt_passes"), flush=True)


if __name__ == "__main__":
    main()
