"""Paired, independently verified tests of progress-based outer row penalties."""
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
CAMPAIGN = json.loads((ROOT / "benchmarks/crc/experiment.json").read_text())["solver_settings"]
# Work limits are per accuracy and arm. Family siblings and unrelated holdouts
# were selected before observing this policy on those inputs.
PANELS = {
    "development": {"SOSQP2": 500000, "BLOWEYA": 450000, "A5NSDSIL": 450000, "BLOCKQP1": 60000},
    "controls": {"HS44": 60000, "A2ENDNDL": 90000, "QPNBAND": 20000, "NCVXQP8": 60000,
                 "NASH": 10000, "STATIC3": 10000},
    "holdout": {"SOSQP1": 120000, "BLOWEYB": 160000, "A0NSDSIL": 90000, "BLOCKQP3": 60000,
                "FERRISDC": 250000, "GOULDQP1": 90000, "HATFLDH": 60000, "LEUVEN7": 70000,
                "LINCONT": 20000, "MPC3": 60000, "QPNSTAIR": 90000, "STNQP1": 60000},
}


def compare(args, solver_hash, name, profile, limit, order):
    path = ROOT / "benchmark-data" / (name + ".qp")
    model = load_model(path)
    config, settings = structural_settings(model, profile)
    tol = PROFILES[profile][0]
    settings += [f"{key}={v}" for key, v in CAMPAIGN.items()]
    settings += [f"abs_tol={tol}", f"rel_tol={tol}", f"kkt_pass_limit={limit}", f"time_limit={args.seconds}"]
    command = [str(args.solver), str(path), "--backend", args.backend]
    if args.backend == "cuda":
        command += ["--warm-context"]
    if config:
        command += ["--config", str(config)]
    for opt in settings:
        command += ["--set", opt]
    rows = []
    model_hash = digest(path)
    with tempfile.TemporaryDirectory() as folder:
        for policy in order:
            point = Path(folder) / (policy + ".json")
            switches = [] if policy == "baseline" else ["adaptive_penalties=1", *args.setting]
            cmd = command + [item for opt in switches for item in ("--set", opt)]
            result = subprocess.run(cmd + ["--solution", str(point)], check=True, capture_output=True,
                                    timeout=args.seconds + 120, text=True)
            native = json.loads(result.stdout)
            solution = json.loads(point.read_text())
            status = native["status"]
            passed = False
            ratios = {}
            if status in ("primal_infeasible", "dual_infeasible"):
                passed = certificate(model, status, np.asarray(solution["certificate"], float), min(1e-7, tol))
            else:
                valid, rp, rd = kkt(model, np.asarray(solution["x"], float), np.asarray(solution["lambda"], float), tol)
                for label, value, scale in (("primal_ratio", rp, native["primal_scale"]),
                                            ("stationarity_ratio", rd, native["dual_scale"])):
                    ratios[label] = value / (tol * (1 + scale)) if scale is not None and math.isfinite(value) else None
                passed = status == "stationary" and valid
            rows.append(dict(problem=name, profile=profile, panel=args.panel, policy=policy, passes_limit=limit,
                             seconds_limit=args.seconds, workers=args.workers, switches=switches, model_sha256=model_hash,
                             solver_sha256=solver_hash, accepted=bool(passed and native["seconds"] < args.seconds),
                             **ratios, **native))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path, help="new JSONL file")
    parser.add_argument("--panel", choices=PANELS, default="development")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--policy", choices=("baseline", "adaptive", "both"), default="both")
    parser.add_argument("--setting", action="append", default=[], help="additional adaptive arm option")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--passes", type=int, help="override panel budget for a pilot")
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.solver = args.solver.resolve()
    solver_hash = digest(args.solver)
    panel = PANELS[args.panel]
    cases = args.cases or list(panel)
    if any(name not in panel for name in cases):
        parser.error("choose cases from the selected panel")
    if args.workers < 1 or args.seconds < 1 or (args.passes is not None and args.passes < 1):
        parser.error("workers, seconds and passes must be positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
        jobs = []
        for i, name in enumerate(cases):
            for j, profile in enumerate(args.profiles):
                order = ["baseline", "adaptive"] if args.policy == "both" else [args.policy]
                if (i + j) % 2:
                    order.reverse()
                jobs.append(pool.submit(compare, args, solver_hash, name, profile, args.passes or panel[name], order))
        for job in as_completed(jobs):
            for row in job.result():
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(row["problem"], row["profile"], row["policy"], row["accepted"], row["kkt_passes"],
                      row.get("adaptive_penalty_updates", 0), flush=True)


if __name__ == "__main__":
    main()
