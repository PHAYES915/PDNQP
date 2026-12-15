"""Compare separate and fused trials at equal work, with a reversed second pair."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
CASES = ("NCVXQP4", "SOSQP2", "BLOCKQP1", "A5NSDSIL", "QPNBLEND")


# QPNBAND exercises all three fused passes. Preserve the original five-case run.
PANELS = {"fused-trial": CASES, "fused-openmp": (*CASES, "QPNBAND")}


def schedule(panel="fused-trial"):
    for index, name in enumerate(PANELS[panel]):
        for repeat in (1, 2):
            for fused in ((0, 1) if (repeat + index) % 2 else (1, 0)):
                yield dict(problem=name, repeat=repeat, fused_trial=fused,
                           tol=1e-6 if name == "BLOCKQP1" else 1e-4, pass_cap=16000)


def run(solver, output, backend="cuda", panel="fused-trial"):
    trials = list(schedule(panel))
    if backend == "cuda" and json.loads((ROOT / "panels.json").read_text())[panel] != trials:
        raise ValueError("Frozen schedule differs from the worker")
    output.mkdir(parents=True, exist_ok=False)
    timings, reference = {}, {}
    with (output / "runs.jsonl").open("x", buffering=1) as log:
        for trial in trials:
            name, fused = trial["problem"], trial["fused_trial"]
            model = ROOT / "benchmark-data" / (name + ".qp")
            point = output / f"{name}-{trial['repeat']}-{fused}.json"
            cmd = [solver, model, "--backend", backend, "--solution", point,
                   "--config", ROOT / "benchmarks/configs/automatic-solver.cfg"]
            if backend == "cuda":
                cmd.append("--warm-context")
            for key, value in dict(short_row_spmv=1, fused_trial=fused,
                                   abs_tol=trial["tol"], rel_tol=trial["tol"],
                                   kkt_pass_limit=trial["pass_cap"]).items():
                cmd += ["--set", f"{key}={value}"]
            result = json.loads(subprocess.check_output(cmd, timeout=15))
            digest = sha256(point.read_bytes()).hexdigest()
            print(json.dumps(dict(trial=trial, result=result, point_sha256=digest)), file=log)
            passes = result["kkt_passes"]
            if (result["backend"] != backend or result["status"] not in ("stationary", "pass_limit")
                    or not 0 < passes <= trial["pass_cap"] or not result["seconds"] > 0):
                raise ValueError(f"Invalid timing run for {name}: {result}")
            metrics = {k: v for k, v in result.items() if not k.endswith("seconds")}
            if reference.setdefault(name, (digest, metrics)) != (digest, metrics):
                raise ValueError(f"Point or non-timing metrics changed for {point.name}")
            timings.setdefault((name, fused), []).append(1e6 * result["seconds"] / passes)

    with (output / "summary.csv").open("x", newline="") as summary:
        writer = csv.writer(summary)
        writer.writerow(["problem", "status", "passes", "separate_us_per_pass", "fused_us_per_pass", "speedup"])
        for name in PANELS[panel]:
            before, after = (median(timings[name, flag]) for flag in (0, 1))
            metrics = reference[name][1]
            writer.writerow([name, metrics["status"], metrics["kkt_passes"], before, after, before / after])
    print((output / "summary.csv").read_text())


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), panel=sys.argv[3] if len(sys.argv) > 3 else "fused-trial")
