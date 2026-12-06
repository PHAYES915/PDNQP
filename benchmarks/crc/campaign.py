"""Run or reconstruct the two CUTEst profiles in a single, bounded allocation."""
import argparse
from collections import Counter, deque
import csv
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from control import HERE, ROOT, SPEC, checked, job_info, save, sha, stamp, verify_job
from solver_policy import structural_settings
sys.path.insert(0, str(ROOT/"benchmarks"))
from models import load_model, manifest
from run_cutest import attempts, certificate, kkt, PROFILES

ACCEPT = {"KKT", "PI", "DI"}
NATIVE = {"stationary", "primal_infeasible", "dual_infeasible", "time_limit",
          "pass_limit", "outer_limit", "numerical_error"}


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Cell:
    name: str
    profile: str
    step: int = 0
    state: str = "UNATTEMPTED"
    final: dict | None = None
    calls: int = 0

    def apply(self, attempt):
        if self.final or attempt["attempt"] != self.step+1:
            raise ValueError(f"unexpected attempt for {self.name}/{self.profile}")
        self.calls += 1
        status = attempt["status"]
        if status == "campaign_cutoff":
            self.state = "CENSORED"
            return
        if status not in NATIVE:
            self.state = "ERROR"
        elif attempt["outcome"] in ACCEPT:
            self.state = attempt["outcome"]
        elif (status == "time_limit" or attempt["seconds"] >= SPEC["paper_call_seconds"]
              or self.step == 7):
            self.state = "F"
        else:
            self.step += 1
            self.state = "AWAITING_RETRY"
            return
        self.final = attempt


def cells_for(rows):
    return {(name, profile): Cell(name, profile) for name in rows for profile in PROFILES}


def record(out, event):
    out.write(json.dumps(event, allow_nan=False, separators=(",", ":"))+"\n")
    out.flush()
    os.fsync(out.fileno())


def replay(run, rows):
    cells = cells_for(rows)
    path = run/"attempts.jsonl"
    if path.is_file():
        with path.open("rb") as f:
            for line in f:
                # A scheduler kill can leave only the final write incomplete.
                if not line.endswith(b"\n"):
                    break
                r = json.loads(line)
                if r["stage"] != "pilot":
                    cells[r["problem"], r["profile"]].apply(r)
    return cells


def report(run, rows=None, cells=None, *, write=True):
    rows = manifest() if rows is None else rows
    cells = replay(run, rows) if cells is None else cells
    summary = dict(experiment=SPEC["version"], hardware="CRC A100-SXM4-80GB", paper_hardware="H100 80GB",
                   paper_timeout_seconds=SPEC["paper_call_seconds"], profiles={})
    output = []
    for profile, (tolerance, target_count, target_time) in PROFILES.items():
        group = [cells[name, profile] for name in rows]
        counts = Counter(c.state for c in group)
        scored = sum(counts[o] for o in ACCEPT | {"F"})
        agrees, assigned = 0, []
        for c in group:
            ref, a = rows[c.name], c.final or {}
            seconds = a.get("seconds") if c.state in ACCEPT else 3600 if c.state == "F" else None
            if seconds is not None:
                assigned.append(seconds)
                agrees += c.state == ref[profile+"_status"]
            output.append(dict(profile=profile, problem=c.name, outcome=c.state, calls=c.calls,
                               calibrated_attempt=c.step+1 if c.calls else None, assigned_seconds=seconds,
                               paper_outcome=ref[profile+"_status"], paper_seconds=ref[profile+"_seconds"],
                               objective=a.get("objective"), paper_objective=ref[profile+"_objective"],
                               primal=a.get("primal"), stationarity=a.get("stationarity")))
        complete = scored == len(group)
        sgm = 10*math.expm1(sum(math.log1p(t/10) for t in assigned)/len(group)) if complete else None
        successes = sum(counts[o] for o in ACCEPT)
        summary["profiles"][profile] = dict(tolerance=tolerance, planned=len(group),
            attempted=sum(c.calls>0 for c in group), scored=scored, complete=complete, counts=dict(counts),
            successes=successes, sgm10_seconds=sgm, paper_successes=target_count, paper_sgm10_seconds=target_time,
            meets_paper_success_count=successes >= target_count if complete else None,
            meets_paper_sgm10=sgm <= target_time if complete else None,
            matches_all_classifications=agrees == len(group) if complete else None)
    if not write:
        return summary
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=run, delete=False, encoding="utf8") as f:
        writer = csv.DictWriter(f, list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    os.replace(f.name, run/"cases.csv")
    save(run/"summary.json", summary)
    return summary


def verify_results(run):
    import numpy as np

    rows = manifest()
    cells = replay(run, rows)
    checked_points = Counter()
    for (name, profile), cell in cells.items():
        if cell.state not in ACCEPT:
            continue
        event = cell.final
        relative = f"solutions/{profile}/{name}.json.gz"
        point_path = run / relative
        if event["point_file"] != relative or sha(point_path) != event["point_sha256"]:
            raise ValueError(f"point checksum or path disagrees on {name}/{profile}")
        with gzip.open(point_path, "rt", encoding="utf-8") as f:
            point = json.load(f)
        model, tolerance = cached_model(name), PROFILES[profile][0]
        if cell.state == "KKT":
            valid, _, _ = kkt(model, np.asarray(point["x"], dtype=float), np.asarray(point["lambda"], dtype=float),
                              tolerance)
        else:
            valid = certificate(model, event["status"], np.asarray(point["certificate"], dtype=float),
                                min(1e-7, tolerance))
        if not valid:
            raise ValueError(f"point failed independent acceptance on {name}/{profile}")
        checked_points[profile] += 1
    return dict(report(run, rows, cells, write=False), independently_verified=dict(checked_points))


def device_info():
    # CUDA's visible ordinal zero can differ from the physical nvidia-smi index.
    cuda = ctypes.CDLL("libcuda.so.1")
    def call(name, *args):
        code = getattr(cuda, name)(*args)
        if code:
            raise RuntimeError(f"{name} returned CUDA error {code}")
    count, device = ctypes.c_int(), ctypes.c_int()
    call("cuInit", 0)
    call("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError(f"expected one visible CUDA card, found {count.value}")
    call("cuDeviceGet", ctypes.byref(device), 0)
    pci = ctypes.create_string_buffer(64)
    call("cuDeviceGetPCIBusId", pci, len(pci), device.value)
    gpu = checked(["nvidia-smi", "-i", pci.value.decode(), "--query-gpu=name,memory.total,uuid,driver_version",
                   "--format=csv,noheader,nounits"])
    name, memory, uuid, driver = next(csv.reader([gpu], skipinitialspace=True))
    if "A100" not in name or "SXM" not in name or int(memory) < 78000:
        raise RuntimeError("unexpected benchmark GPU: "+gpu)
    return dict(model=name, memory_mib=int(memory), uuid=uuid, driver=driver, pci=pci.value.decode())


def verify_files(plan, rows):
    if plan["manifest"] != stamp():
        raise ValueError("release checksum manifest changed after submission")
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if sha(ROOT/name) != expected:
            raise ValueError("release checksum mismatch: "+name)
    hashes = {}
    for name, row in rows.items():
        path = ROOT/"benchmark-data"/(name+".qp")
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        with path.open("rb") as f:
            magic, n, m, *_ = f.readline().decode("ascii").split()
        if (magic != "PDNQP1" or meta["problem"] != name or int(n) != int(row["n"]) or
                meta["n"] != int(n) or int(row["m"]) not in (int(m), meta["m"])):
            raise ValueError("incorrect CUTEst dimensions: "+name)
        hashes[name] = sha(path)
        if hashes[name] != meta["sha256"]:
            raise ValueError("model digest mismatch: "+name)
    fingerprint = "\n".join(f"{name} {hashes[name]}" for name in sorted(hashes))
    if len(rows)!=107 or hashlib.sha256(fingerprint.encode("ascii")).hexdigest()!=SPEC["model_set_sha256"]:
        raise ValueError("the frozen 107-model collection is required")


def preflight(plan, run, rows, build, deadline):
    verify_files(plan, rows)
    gpu = device_info()
    import numpy
    import scipy
    versions = numpy.__version__+" "+scipy.__version__
    if versions != plan["numpy_scipy"]:
        raise ValueError("compute and login Python libraries differ")
    tools = plan["tools"]
    commands = [
        [tools["cmake"], "-S", str(ROOT), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
         "-DPDNQP_CUDA=ON", "-DBUILD_TESTING=ON", "-DCMAKE_CUDA_ARCHITECTURES="+str(SPEC["cuda_arch"]),
         "-DCMAKE_CUDA_COMPILER="+tools["nvcc"], "-DCMAKE_CXX_COMPILER="+tools["c++"],
         "-DCMAKE_CUDA_HOST_COMPILER="+tools["c++"]],
        [tools["cmake"], "--build", str(build), "--parallel", str(SPEC["cpus"])],
        [tools["ctest"], "--test-dir", str(build), "-C", "Release", "--timeout", "120", "--output-on-failure"]]
    for cmd in commands:
        print(now(), *cmd, flush=True)
        subprocess.run(cmd, check=True, timeout=max(.1, deadline-time.monotonic()))
    exe = build/"pdnqp-solve"
    save(run/"provenance.json", dict(utc=now(), gpu=gpu, cpu=checked(["lscpu"]), host=platform.node(),
         affinity=sorted(os.sched_getaffinity(0)), software=dict(python=sys.version, numpy_scipy=versions,
         cmake=checked([tools["cmake"], "--version"]), nvcc=checked([tools["nvcc"], "--version"]),
         cxx=checked([tools["c++"], "--version"])), modules=os.environ.get("LOADEDMODULES", ""),
         threads={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
         slurm={k:os.environ.get(k) for k in ("SLURM_JOB_ID","SLURM_JOB_ACCOUNT","SLURM_JOB_PARTITION",
               "SLURM_CPUS_PER_TASK","SLURM_JOB_GPUS","CUDA_VISIBLE_DEVICES")},
         solver_sha256=sha(exe), defaults=checked([str(exe),"--defaults"]), release_sha256=plan["manifest"],
         model_set_sha256=SPEC["model_set_sha256"], solver_settings=SPEC["solver_settings"],
         policy_sha256=sha(HERE/"solver_policy.py"), fixed_config_sha256=sha(ROOT/"benchmarks/configs/fixed-equalities.cfg"),
         warm_cuda_context=True, solve_start="zero"))
    return exe


@lru_cache(maxsize=2)
def cached_model(name):
    return load_model(ROOT/"benchmark-data"/(name+".qp"))


def single(exe, cell, stage, deadline, scratch, log):
    path = ROOT/"benchmark-data"/(cell.name+".qp")
    model = cached_model(cell.name)
    available = deadline-time.monotonic()
    if available <= 0:
        return None
    limit = SPEC["pilot_call_seconds"] if stage=="pilot" else SPEC["paper_call_seconds"]
    if stage == "coverage":
        available = min(available, SPEC["coverage_call_seconds"])
    elif stage == "pilot":
        available = min(available, limit+5)
    config, settings = structural_settings(model, cell.profile)
    settings.extend(f"{name}={value}" for name, value in SPEC["solver_settings"].items())
    options = ["--warm-context"]
    for setting in settings:
        options.extend(("--set", setting))
    args = SimpleNamespace(solver=exe, backend="cuda", time_limit=limit, config=config)
    solution = scratch/"point.json"
    solution.unlink(missing_ok=True)
    start = time.monotonic()
    print(now(), "BEGIN", stage, cell.profile, cell.name, f"attempt={cell.step+1}", flush=True)
    result = next(attempts(args, path, cell.profile, model, solution,
                           start_step=cell.step, stop_step=cell.step+1, wall_timeout=available,
                           solver_options=options, diagnostics=True))
    result.update(stage=stage, utc=now(), elapsed_wall_seconds=time.monotonic()-start,
                  solver_settings=settings, structure_config=config.name if config else None)
    if stage != "pilot" and result["outcome"] in ACCEPT:
        # Keep the original-space point or certificate for independent rechecking.
        run = Path(log.name).parent
        target = run/"solutions"/cell.profile/(cell.name+".json.gz")
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".tmp")
        with solution.open("rb") as source, gzip.open(temp, "xb", compresslevel=1) as dest:
            shutil.copyfileobj(source, dest)
        os.replace(temp, target)
        result["point_file"] = target.relative_to(run).as_posix()
        result["point_sha256"] = sha(target)
    for k, v in result.items():
        if isinstance(v, float) and not math.isfinite(v):
            result[k] = None
    record(log, result)
    print(result["utc"], "END", stage, cell.profile, cell.name, result["outcome"], result["status"], flush=True)
    return result


def campaign(run, rows, exe, scratch, end, pilot_end):
    cells = cells_for(rows)
    with (run/"attempts.jsonl").open("x", encoding="utf8") as log:
        for name in SPEC["pilots"]:
            if time.monotonic() >= pilot_end:
                raise RuntimeError("pilot phase exhausted its allowance")
            r = single(exe, Cell(name, "standard"), "pilot", pilot_end, scratch, log)
            if r is None or r["status"] not in NATIVE | {"campaign_cutoff"}:
                raise RuntimeError("pilot execution error on "+name)
            if name == "HS44" and r["outcome"] != "KKT":
                raise RuntimeError("the end-to-end HS44 smoke test failed")
            print(now(), "pilot", name, r["outcome"], "paper", rows[name]["standard_status"], flush=True)

        errors = 0
        def try_cell(cell, stage, deadline):
            nonlocal errors
            r = single(exe, cell, stage, deadline, scratch, log)
            if r is None:
                return False
            cell.apply(r)
            errors = errors+1 if cell.state == "ERROR" else 0
            if errors >= 3:
                raise RuntimeError("three successive solver or infrastructure errors; see attempts.jsonl")
            return True

        # Every case gets a first attempt at both tolerances before expensive
        # repeats. A watchdog kill is replayed at the same tolerance from zero.
        for cell in cells.values():
            if time.monotonic() >= end or not try_cell(cell, "coverage", end):
                return
        report(run, rows, cells)

        def drain(profile, deadline):
            # Fast published cases first. Retries go to the back of the queue.
            waiting = deque(sorted((c for c in cells.values() if c.profile==profile and not c.final),
                                  key=lambda c: float(rows[c.name][profile+"_seconds"])))
            while waiting and time.monotonic() < deadline:
                cell = waiting.popleft()
                if not try_cell(cell, "full", deadline):
                    break
                if not cell.final:
                    waiting.append(cell)
        start = time.monotonic()
        drain("standard", start+max(0, end-start)/3)
        drain("high", end)
        drain("standard", end)


def run_job(run):
    # Slurm can leave SIGCHLD blocked, which stalls CMake's compiler probes.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    plan = json.loads((run/"allocation.json").read_text())
    if plan["root"] != str(ROOT) or plan["job_id"] != os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("this job has no matching release receipt")
    if int(os.environ.get("SLURM_RESTART_COUNT", 0)) != 0:
        raise RuntimeError("requeue is outside the approved experiment")
    save(run/"started.json", {"utc":now(),"job_id":plan["job_id"]}, exclusive=True)
    start = time.monotonic()
    wall = plan["budget"]["wall_minutes"]*60
    if os.environ.get("SLURM_JOB_END_TIME"):
        wall = min(wall, int(os.environ["SLURM_JOB_END_TIME"])-time.time())
    end = start+wall-60*SPEC["closeout_minutes"]
    rows = manifest()
    ok = False
    try:
        allocation = verify_job(plan, job_info(plan["job_id"]), running=True)
        save(run/"actual-allocation.json", allocation)
        with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_SCRATCH") or os.environ.get("TMPDIR"),
                                         prefix="pdnqp-") as tmp:
            scratch = Path(tmp)
            deadline = min(end, start+60*SPEC["preflight_minutes"])
            exe = preflight(plan, run, rows, scratch/"build", deadline)
            campaign(run, rows, exe, scratch, end, min(end, time.monotonic()+60*SPEC["pilot_minutes"]))
        ok = True
    finally:
        summary = report(run, rows)
        complete = all(p["complete"] for p in summary["profiles"].values())
        save(run/"finished.json", {"utc":now(), "job_body_ok":ok, "all_cells_scored":complete})
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report", "progress", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    path = args.directory.resolve()
    if args.action == "run":
        run_job(path)
    elif args.action == "verify":
        print(json.dumps(verify_results(path), indent=2))
    else:
        print(json.dumps(report(path, write=args.action == "report"), indent=2))
