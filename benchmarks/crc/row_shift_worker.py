"""Build, test, and benchmark PDNQP in one Slurm GPU step."""
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from fused_trial import PANELS as FUSION_PANELS
from review_panels import PANELS as REVIEW_PANELS
from time import monotonic


def main():
    panel = sys.argv[1] if len(sys.argv) == 2 else "paired"
    if panel not in ("curvature", "standard-sweep", "exchange", "paired", "followup", "kernels", *FUSION_PANELS, "joint-smoke", "joint-trace",
                     "joint-time", "joint-standard", "joint-high", "audit-target", *REVIEW_PANELS) or len(sys.argv) > 2:
        raise ValueError("Unknown GPU panel")
    # The CRC task launcher can block SIGCHLD. CMake's compiler probes rely on it.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    job = os.environ["SLURM_JOB_ID"]
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 4 or os.environ["SLURM_CPUS_PER_TASK"] != "4":
        raise RuntimeError(f"unexpected CPU affinity {affinity}")
    root = Path.cwd()
    scratch = Path(os.environ.get("SLURM_SCRATCH", f"/scratch/slurm-{job}"))
    temp = Path(tempfile.mkdtemp(prefix="pdnqp-pilot-", dir=scratch))
    os.environ["TMPDIR"] = str(temp)
    build = temp / "build"
    out = root / f"pilot-{job}-{os.environ['SLURM_STEP_ID']}"
    if out.exists():
        raise FileExistsError(out)
    start = monotonic()
    print(job, os.environ["SLURM_STEP_ID"], affinity, scratch, shutil.disk_usage(scratch), out, flush=True)

    def run(*args, timeout=120, **kwargs):
        print(f"{monotonic()-start:.1f}s", *args, flush=True)
        subprocess.run(args, check=True, timeout=timeout, **kwargs)

    run("sha256sum", "--quiet", "-c", "SHA256SUMS")
    run("nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv")
    arch = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True, timeout=15).strip().replace(".", "")
    if arch not in ("80", "89"):
        raise RuntimeError(f"Unexpected CUDA target for A100 or L40S: {arch}")
    run("nvcc", "--version")
    run("cmake", "--version")
    def compile_solver(source, destination, tests):
        run("cmake", "-S", source, "-B", destination, "-DCMAKE_BUILD_TYPE=Release", "-DPDNQP_CUDA=ON",
            "-DPDNQP_OPENMP=" + ("ON" if panel == "fused-openmp" else "OFF"),
            "-DBUILD_TESTING=" + tests, "-DCMAKE_CUDA_ARCHITECTURES=" + arch,
            "-DCMAKE_CUDA_HOST_COMPILER=" + shutil.which("c++"), timeout=60)
        run("cmake", "--build", destination, "--parallel", "4", timeout=150)

    compile_solver(root, build, "ON")
    solver = build / "pdnqp-solve"
    print("solver", hashlib.sha256(solver.read_bytes()).hexdigest(), flush=True)
    if panel in FUSION_PANELS:
        run("ctest", "--test-dir", build, "-R", "^fused-trial-cuda$", "--no-tests=error",
            "--output-on-failure", "--timeout", "60")
    run("ctest", "--test-dir", build, "--output-on-failure", "--timeout", "60",
        *(["-E", "^fused-trial-cuda$"] if panel in FUSION_PANELS else []), timeout=190)
    if panel == "standard-sweep":
        import json
        from time import time
        from standard_sweep import inputs, sweep
        cases = inputs()
        if cases != json.loads((root / "panels.json").read_text())[panel]:
            raise ValueError("Frozen sweep manifest mismatch")
        end = float(os.environ.get("SLURM_JOB_END_TIME", time() + 2040))
        deadline = min(start + 1920, monotonic() + end - time() - 90)
        sweep(solver, out, cases, deadline)
        return
    if panel in ("exchange","curvature"):
        compile_solver(root / "before", temp / "before", "OFF")
        reference = temp / "before/pdnqp-solve"
        print("baseline", hashlib.sha256(reference.read_bytes()).hexdigest())
        run(sys.executable, "-u", root / "benchmarks/crc" / (panel+".py"), reference, solver, out, "cuda",
            timeout=480 if panel=="curvature" else 150)
        print(f"VERIFIED {out.name} {monotonic()-start:.1f}s", flush=True)
        return
    if panel in FUSION_PANELS:
        run(sys.executable, "-u", root / "benchmarks/crc/fused_trial.py", solver, out, panel, timeout=150)
        print(f"VERIFIED {out.name} {monotonic()-start:.1f}s", flush=True)
        return
    runner = root / "benchmarks/crc" / ("row_shift_gpu.py" if panel == "paired" else "row_shift_followup.py")
    if panel.startswith("joint-") or panel == "audit-target" or panel in REVIEW_PANELS:
        runner = root / "benchmarks/crc/joint.py"
    run(sys.executable, "-u", runner, "run", "benchmark-data", out, "--solver", solver,
        "--backend", "cuda", "--panel", panel, timeout=720)
    with (out / "summary.csv").open("x") as summary:
        replay = ["--solver", solver] if runner.name == "joint.py" else []
        run(sys.executable, runner, "verify", "benchmark-data", out, "--panel", panel, *replay, stdout=summary)
    if panel.startswith("joint-"):
        run(sys.executable, root / "benchmarks/crc/joint_report.py", out, out / "analysis")
    if panel == "audit-target":
        run(sys.executable, root / "benchmarks/crc/audit_target.py", out)
    if panel in REVIEW_PANELS:
        run(sys.executable, root / "benchmarks/crc/review_panels.py", out)
    print((out / "summary.csv").read_text(), flush=True)
    print(f"VERIFIED {out.name} {monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
