"""Measure the short-row kernel against cuSPARSE in the same CUDA build."""

import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace


def main():
    source, benchmark, data, output, scratch = (Path(arg).resolve() for arg in sys.argv[1:6])
    fusion = sys.argv[6:] == ["fusion"]
    sys.path.insert(0, str(benchmark))
    from models import digest, load_model
    from run_cutest import attempts

    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    build = scratch / "build"
    subprocess.run(["cmake", "-S", source, "-B", build, "-DPDNQP_CUDA=ON",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=80"],
                   check=True, timeout=90)
    subprocess.run(["cmake", "--build", build, "--parallel", os.environ["SLURM_CPUS_PER_TASK"]],
                   check=True, timeout=120)
    subprocess.run(["ctest", "--test-dir", build, "--timeout", "30", "--output-on-failure"],
                   check=True, timeout=75)
    solver = build / "pdnqp-solve"
    point = scratch / "point.json"
    cases = (("QPNBAND", "high"), ("GOULDQP1", "standard"), ("NCVXQP4", "standard"),
             ("BLOWEYB", "standard"), ("SOSQP1", "standard"), ("CLEUVEN6", "standard"))
    if fusion:
        cases = (("QPNBAND", "high"), ("NCVXQP4", "standard"), ("NCVXQP6", "standard"),
                 ("BIGGSC4", "standard"), ("STATIC3", "standard"), ("SOSQP1", "standard"),
                 ("CLEUVEN6", "standard"))
    switch = "fuse_short_row_dual" if fusion else "short_row_spmv"

    def flags_for(enabled):
        flags = ["--warm-context", "--set", f"{switch}={enabled}"]
        if fusion:
            flags += ["--set", "short_row_spmv=1"]
        return flags
    inputs = {}
    for name, _ in cases:
        path = data / f"{name}.qp"
        inputs[name] = digest(path)
        if inputs[name] != json.loads(path.with_suffix(".meta.json").read_text())["sha256"]:
            raise RuntimeError(f"CUTEst input digest changed for {name}")
    if len(set(inputs.values())) != len(inputs):
        raise RuntimeError("duplicate exported CUTEst input")
    (output / "provenance.json").write_text(json.dumps(dict(solver=digest(solver), inputs=inputs), indent=2))

    with (output / "attempts.jsonl").open("x", buffering=1) as log:
        for phase in ("equal_work", "solve"):
            for name, profile in cases:
                path = data / f"{name}.qp"
                model = load_model(path)
                ratios = []
                repeats = 5 if fusion and phase == "equal_work" else 3
                for repeat in range(1, repeats + 1):
                    pair = {}
                    for enabled in ((0, 1) if repeat % 2 else (1, 0)):
                        flags = flags_for(enabled)
                        if phase == "equal_work":
                            flags += ["--set", "kkt_pass_limit=1500"]
                        deadline = monotonic() + (5 if fusion and phase == "equal_work" else 10)
                        for step in range(1 if phase == "equal_work" else 8):
                            limit = deadline - monotonic() - 1
                            if limit < 0.5:
                                break
                            point.unlink(missing_ok=True)
                            opts = SimpleNamespace(solver=solver, config=None, backend="cuda", time_limit=limit)
                            result, = attempts(opts, path, profile, model, point, start_step=step,
                                               stop_step=step + 1, wall_timeout=limit + 1,
                                               solver_options=flags)
                            print(json.dumps(dict(result, phase=phase, repeat=repeat, **{switch: enabled}),
                                             allow_nan=False), file=log)
                            pair[enabled] = result
                            if (result["outcome"] != "F" or result["seconds"] is None
                                    or result["status"] in ("time_limit", "numerical_error")):
                                break
                    if len(pair) != 2:
                        continue
                    before, after = pair[0], pair[1]
                    comparable = (before["kkt_passes"] == after["kkt_passes"] == 1500
                                  if phase == "equal_work" and all("kkt_passes" in r for r in pair.values())
                                  else phase == "solve" and before["outcome"] == after["outcome"] != "F")
                    if comparable:
                        ratios.append(before["seconds"] / after["seconds"])
                print(f"PAIRED {phase} {name} {profile} {len(ratios)}/{repeats} "
                      f"median_speedup={median(ratios) if ratios else None}", flush=True)
    if fusion:
        for name in ("QPNBAND", "SOSQP1"):
            for enabled in (0, 1):
                report = output / f"{name}-fusion{enabled}"
                with report.with_suffix(".log").open("x") as log:
                    result = subprocess.run(
                        ["nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node",
                         "--sample=none", "--cpuctxsw=none", "--stats=true", "--output", report,
                         solver, data / f"{name}.qp", "--backend", "cuda", *flags_for(enabled),
                         "--set", "kkt_pass_limit=1500"], stdout=log, stderr=subprocess.STDOUT,
                        timeout=50, check=False)
                    print(f"TRACE {report.name} {result.returncode}", flush=True)
    (output / "finished.json").write_text('{"finished":true}\n')


if __name__ == "__main__":
    main()
