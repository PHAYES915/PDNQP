"""Paired A100 convergence and timing diagnostics on frozen CUTEst inputs."""

import argparse
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from models import digest, load_model, manifest
from run_cutest import PROFILES, attempts, gpu_inventory
from work_budget import probe

FIXED_CONFIG = ROOT / "benchmarks/configs/fixed-equalities.cfg"
VARIANTS = {
    "current": (),
    "cadence24": ("check_interval=24",),
    "cadence24_penalty180": ("check_interval=24", "sigma_init=180"),
}
EQUALITIES = ("A0ENDNDL", "A2ENSNDL", "A0NSDSDS", "A0ESSNDL", "A5NSDSDM", "A0NNDNIL")
CONTROLS = ("HS44", "QPNBAND", "MPC16", "NCVXQP9")
CERTIFICATES = ("LINCONT", "NASH", "STATIC3")
REPEAT = ("A0ENDNDL", "A2ENSNDL", "A0NSDSDS", "A0ESSNDL", "A5NSDSDM", "HS44", "QPNBAND")
WORK = (("A0NSDSDS", "high", 120000), ("A0NNDNIL", "standard", 24000),
        ("A0NNDNIL", "high", 24000), ("MPC16", "high", 24000))


def cases():
    for name in (*CERTIFICATES, *EQUALITIES, *CONTROLS):
        profiles = ("standard",) if name in CERTIFICATES else tuple(PROFILES)
        variants = tuple(VARIANTS) if name in EQUALITIES else ("current", "cadence24")
        for profile in profiles:
            seconds = 22
            if name in CERTIFICATES:
                seconds = 10
            if profile == "standard" and name in ("A0NSDSDS", "A5NSDSDM"):
                seconds = 45
            yield name, profile, variants, seconds


def input_files(data):
    inputs = {}
    for name, _, _, _ in cases():
        if name in inputs:
            continue
        path = data / f"{name}.qp"
        sha = digest(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if meta["sha256"] != sha:
            raise RuntimeError(f"CUTEst input digest changed for {name}")
        inputs[name] = sha
    return inputs


def build_solver(scratch):
    build = scratch / "build"
    subprocess.run(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    "-DPDNQP_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=80"],
                   timeout=90, check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", os.environ["SLURM_CPUS_PER_TASK"]],
                   timeout=120, check=True)
    subprocess.run(["ctest", "--test-dir", build, "--timeout", "30", "--output-on-failure"],
                   timeout=70, check=True)
    return build / "pdnqp-solve"


def timed_attempt(solver, path, model, profile, point, variant, context, step, limit):
    config = FIXED_CONFIG if path.stem in EQUALITIES else None
    options = SimpleNamespace(solver=solver, config=config, backend="cuda", time_limit=limit)
    flags = ["--warm-context"] if context == "warm" else []
    for setting in VARIANTS[variant]:
        flags.extend(("--set", setting))
    point.unlink(missing_ok=True)
    attempt, = attempts(options, path, profile, model, point, start_step=step, stop_step=step + 1,
                        wall_timeout=limit + 2, solver_options=flags)
    return attempt


def timing_panel(solver, data, output, point):
    accepted = {}
    samples = {}
    reference = manifest()
    with (output / "timing.jsonl").open("x", buffering=1) as log:
        def record(r, variant, context, repeat):
            problem, profile = r["problem"], r["profile"]
            expected = reference[problem][profile + "_status"]
            r.update(variant=variant, context=context, repeat=repeat, paper_outcome=expected,
                     paper_seconds=float(reference[problem][profile + "_seconds"]),
                     paper_objective=reference[problem][profile + "_objective"])
            print(json.dumps(r, allow_nan=False), file=log)
            if r["outcome"] == expected and expected != "F" and r["seconds"] is not None:
                samples.setdefault((problem, profile, variant, context), []).append(r["seconds"])
                return True
            return False

        # Each cold calibration group has a single budget shared by its attempts.
        for group, (name, profile, variants, seconds) in enumerate(cases()):
            path = data / f"{name}.qp"
            model = load_model(path)
            for variant in variants if group % 2 == 0 else reversed(variants):
                deadline = monotonic() + seconds
                status = "diagnostic_cutoff"
                for step in range(8):
                    limit = deadline - monotonic() - 2
                    if limit < 1:
                        break
                    result = timed_attempt(solver, path, model, profile, point, variant,
                                           "cold", step, limit)
                    status = result["status"]
                    if record(result, variant, "cold", 1):
                        accepted[name, profile, variant] = step
                        status = result["outcome"]
                        break
                    if result["seconds"] is None or status in ("time_limit", "numerical_error"):
                        break
                print(f"SCREEN {name} {profile} {variant} {status}", flush=True)

        # Each repeat uses the tolerance that passed cold calibration. Warming
        # initializes a CUDA context in a new process before the solver clock.
        repeat_deadline = monotonic() + 540
        for name, profile, variants, seconds in cases():
            if name not in REPEAT or (name in EQUALITIES and profile != "standard"):
                continue
            path = data / f"{name}.qp"
            model = load_model(path)
            for repeat in range(1, 4):
                for context in (("warm", "cold") if repeat % 2 else ("cold", "warm")):
                    if context == "cold" and repeat == 1:
                        continue
                    for variant in variants if repeat % 2 else reversed(variants):
                        key = name, profile, variant
                        if key not in accepted:
                            continue
                        limit = min(seconds - 2, repeat_deadline - monotonic() - 2)
                        if limit < 1:
                            break
                        result = timed_attempt(solver, path, model, profile, point, variant,
                                               context, accepted[key], limit)
                        record(result, variant, context, repeat)
            print(f"REPEATS {name} {profile}", flush=True)

    rows = [dict(problem=n, profile=p, variant=v, context=c, accepted_samples=len(values),
                 seconds=values, median_seconds=median(values), paper_seconds=float(reference[n][p + "_seconds"]))
            for (n, p, v, c), values in sorted(samples.items())]
    with (output / "timing-summary.json").open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)


def work_panel(solver, data, output, point):
    with (output / "work.jsonl").open("x", buffering=1) as log:
        for name, profile, passes in WORK:
            path = data / f"{name}.qp"
            model = load_model(path)
            variants = VARIANTS if name in EQUALITIES else ("current", "cadence24")
            for variant in variants:
                result = probe(solver, path, model, point, "cuda", PROFILES[profile][0], passes, 12,
                               FIXED_CONFIG if name in EQUALITIES else None, VARIANTS[variant])
                result.update(problem=name, profile=profile, variant=variant, pass_budget=passes)
                print(json.dumps(result, allow_nan=False), file=log)
                print(f"WORK {name} {profile} {variant} {result['status']}", flush=True)


def traces(solver, data, output):
    for name in ("A0ENDNDL", "QPNBAND"):
        for variant in ("current", "cadence24"):
            report = output / f"{name}-{variant}"
            command = ["nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
                       "--cpuctxsw=none", "--stats=true", "--output", report, solver,
                       data / f"{name}.qp", "--backend", "cuda", "--warm-context",
                       "--set", "kkt_pass_limit=1500", "--set", "time_limit=15"]
            if name in EQUALITIES:
                command.extend(("--config", FIXED_CONFIG))
            for setting in VARIANTS[variant]:
                command.extend(("--set", setting))
            with report.with_suffix(".log").open("x") as log:
                try:
                    run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45)
                    print(f"TRACE {report.name} exit={run.returncode}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"TRACE {report.name} timed out", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    inputs = input_files(data)
    for name in inputs:
        if name not in manifest():
            parser.error(f"{name} is missing from the paper manifest")
    if args.validate:
        print(f"Verified {len(inputs)} input hashes and {len(list(cases()))} case/profile pairs.")
        return
    if args.output is None or args.scratch is None:
        parser.error("the benchmark requires --output and --scratch")
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    output, scratch = args.output.resolve(), args.scratch.resolve()
    solver = build_solver(scratch)
    with (output / "provenance.json").open("x") as f:
        json.dump(dict(gpu=gpu_inventory(), node=os.environ["SLURMD_NODENAME"], solver_sha256=digest(solver),
                       model_hashes=inputs, config_sha256=digest(FIXED_CONFIG), variants=VARIANTS,
                       schedule=list(cases())), f, indent=2)
    if not any("A100" in item for item in gpu_inventory()):
        raise RuntimeError("expected one visible A100")
    point = scratch / "point.json"
    timing_panel(solver, data, output, point)
    work_panel(solver, data, output, point)
    traces(solver, data, output)
    (output / "finished.json").write_text(json.dumps(dict(finished=True)) + "\n")


if __name__ == "__main__":
    main()
