"""Paired CUDA timings with independent CUTEst checks and separate traces."""

import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
from types import SimpleNamespace


def main():
    baseline, tuned_archive, output, scratch = map(Path, sys.argv[1:])
    sys.path.insert(0, str(baseline / "benchmarks"))
    from models import digest, load_model
    from run_cutest import PROFILES, attempts

    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    tuned = scratch / "tuned"
    tuned.mkdir()
    subprocess.run(["tar", "-xzf", tuned_archive, "-C", tuned], check=True, timeout=30)
    reference = baseline
    reference_archive = tuned_archive.with_name("reference.tgz")
    if reference_archive.is_file():
        reference = scratch / "reference"
        reference.mkdir()
        subprocess.run(["tar", "-xzf", reference_archive, "-C", reference],
                       check=True, timeout=30)

    executables = {}
    for label, source in (("baseline", reference), ("tuned", tuned)):
        build = scratch / label
        subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                        "-DPDNQP_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=80"],
                       check=True, timeout=90)
        subprocess.run(["cmake", "--build", build, "--parallel", os.environ["SLURM_CPUS_PER_TASK"]],
                       check=True, timeout=120)
        subprocess.run(["ctest", "--test-dir", build, "--timeout", "30",
                        "--output-on-failure"], check=True, timeout=90)
        executables[label] = build / "pdnqp-solve"

    cases = (
        ("HS44", "standard", False),
        ("QPNBAND", "high", False),
        ("A0ENDNDL", "standard", True),
        ("A2ENSNDL", "standard", True),
        ("A0NSDSDS", "standard", True),
        ("A0NNDNIL", "standard", True),
    )
    fixed_config = baseline / "benchmarks/configs/fixed-equalities.cfg"
    point = scratch / "point.json"
    with (output / "attempts.jsonl").open("x", buffering=1) as results:
        for name, profile, fixed in cases:
            path = baseline / "benchmark-data" / f"{name}.qp"
            expected = json.loads(path.with_suffix(".meta.json").read_text())["sha256"]
            if digest(path) != expected:
                raise RuntimeError(f"CUTEst input digest changed for {name}")
            model = load_model(path)
            pairs = []
            for repeat in range(3):
                records = {}
                order = tuple(executables)
                for label in order if repeat % 2 == 0 else reversed(order):
                    options = SimpleNamespace(solver=executables[label], backend="cuda",
                                              config=fixed_config if fixed else None,
                                              time_limit=20.0)
                    point.unlink(missing_ok=True)
                    record, = attempts(options, path, profile, model, point,
                                       stop_step=1, wall_timeout=24.0)
                    print(json.dumps(dict(record, variant=label, repeat=repeat + 1),
                                     allow_nan=False), file=results)
                    records[label] = record
                before, after = (records[label] for label in executables)
                work = ("outer_calls", "inner_iterations", "rejected_steps", "kkt_passes")
                if (before["outcome"] == after["outcome"] != "F"
                        and before["seconds"] > 0 and after["seconds"] > 0):
                    pairs.append(before["seconds"] / after["seconds"])
                    if any(before[key] != after[key] for key in work):
                        print(f"WORK DIFFERS {name} repeat {repeat + 1}", flush=True)
            print(f"PAIRED {name} {profile} {len(pairs)}/3 accepted "
                  f"median_speedup={median(pairs) if pairs else None}", flush=True)

    # Trace outside the timed comparisons. Node-level sampling is unnecessary.
    for name, fixed in (("QPNBAND", False), ("A0ENDNDL", True)):
        profile = "standard" if fixed else "high"
        tol = PROFILES[profile][0]
        for label, exe in executables.items():
            report = output / f"{name}-{label}"
            cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   "--stats=true", "--output", report, exe,
                   baseline / "benchmark-data" / f"{name}.qp", "--backend", "cuda",
                   "--set", f"abs_tol={tol}", "--set", f"rel_tol={tol}",
                   "--set", "time_limit=20"]
            if fixed:
                cmd += ["--config", fixed_config]
            with report.with_suffix(".log").open("x") as log:
                try:
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                            timeout=100, check=False)
                    print(f"TRACE {report.name} exit={result.returncode}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"TRACE {report.name} timed out", flush=True)


if __name__ == "__main__":
    main()
