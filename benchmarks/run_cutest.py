"""Section 4.1 CUTEst calibration and independent unscaled acceptance."""
import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from models import digest, load_model, manifest

PROFILES = {"standard": (1e-4, 107, 4.4), "high": (1e-6, 101, 44.3)}


def gpu_inventory():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=5)
        return result.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def infnorm(x):
    return np.max(np.abs(x), initial=0.0)


def kkt(model, x, lam, tol):
    Q, c, A, b, eq, lo, hi, _ = model
    if x.shape != c.shape or lam.shape != b.shape or not all(np.isfinite(v).all() for v in (x, lam)):
        return False, math.inf, math.inf
    ax, qx, atl = A@x, Q@x, A.T@lam
    if not all(np.isfinite(v).all() for v in (ax, qx, atl)):
        return False, math.inf, math.inf
    rp = max(infnorm(ax[:eq]-b[:eq]), np.max(b[eq:]-ax[eq:], initial=0.0),
             np.max(lo-x, initial=0.0), np.max(x-hi, initial=0.0))
    rd = infnorm(x-np.clip(x-qx-c-atl, lo, hi))
    sp = max(1, infnorm(ax), infnorm(b))
    sd = max(1, infnorm(qx), infnorm(c), infnorm(atl))
    return bool(rp <= tol*(1+sp) and rd <= tol*(1+sd)), float(rp), float(rd)


def certificate(model, status, direction, tol):
    Q, c, A, b, eq, lo, hi, _ = model
    if not np.isfinite(direction).all() or infnorm(direction) == 0:
        return False
    d = direction/infnorm(direction)
    if status == "primal_infeasible":
        if d.shape != b.shape or np.any(d[eq:] > tol):
            return False
        normal = A.T@d
        bound = np.where(normal > 0, lo, hi)
        finite = np.isfinite(bound)
        separation = normal[finite]@bound[finite] - b@d
        return bool(infnorm(normal[~finite]) <= tol and separation > tol)
    if status != "dual_infeasible" or d.shape != c.shape:
        return False
    ad, qd = A@d, Q@d
    in_cone = (infnorm(ad[:eq]) <= tol and np.all(ad[eq:] >= -tol)
               and np.all(d[np.isfinite(lo)] >= -tol) and np.all(d[np.isfinite(hi)] <= tol))
    descent = d@qd < -tol**2*(d@d) or (infnorm(qd) <= tol and c@d < -tol)
    return bool(in_cone and descent)


def attempts(args, path, profile, model, solution, *, start_step=0, stop_step=8,
             wall_timeout=None, solver_options=(), diagnostics=False):
    """The paper times the first accepted solver call, excluding rejected calls."""
    external_tol = PROFILES[profile][0]
    for step in range(start_step, stop_step):
        tol = external_tol/2**step
        cmd = [str(args.solver.resolve()), str(path), "--backend", args.backend]
        if args.config:
            cmd += ["--config", str(args.config)]
        cmd.extend(solver_options)
        cmd += ["--set", f"abs_tol={tol}", "--set", f"rel_tol={tol}", "--set", f"time_limit={args.time_limit}",
                "--solution", str(solution)]
        record = dict(problem=path.stem, profile=profile, attempt=step+1, internal_tol=tol,
                      seconds=None, status="error", outcome="F", primal=None, stationarity=None, objective=None)
        try:
            watchdog = args.time_limit+120
            if wall_timeout is not None:
                watchdog = min(wall_timeout, watchdog)
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=watchdog)
            if run.returncode:
                raise RuntimeError(run.stderr.strip() or f"exit {run.returncode}")
            result = json.loads(run.stdout)
            status, seconds = result["status"], float(result["seconds"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("invalid solver time")
            record.update(seconds=seconds, status=status)
            for field in ("outer_calls", "inner_iterations", "rejected_steps", "kkt_passes", "gamma"):
                record[field] = result[field]
            timed_out = status == "time_limit" or seconds >= args.time_limit
            if diagnostics:
                for field in ("equality_audits", "equality_acceptance", "dual_polish_iterations",
                              "primal_scale", "dual_scale"):
                    record[field] = result[field]
            if timed_out and not diagnostics:
                yield record
                return
            point = json.loads(solution.read_text())
            x, lam = np.asarray(point["x"], dtype=float), np.asarray(point["lambda"], dtype=float)
            direction = np.asarray(point["certificate"], dtype=float)
            if timed_out:
                valid, rp, rd = kkt(model, x, lam, external_tol)
                record.update(cutoff_point_passes=valid, primal=rp, stationarity=rd)
                yield record
                return
            if status in ("primal_infeasible", "dual_infeasible"):
                classification = "PI" if status == "primal_infeasible" else "DI"
                if certificate(model, status, direction, min(1e-7, external_tol)):
                    record["outcome"] = classification
            else:
                valid, rp, rd = kkt(model, x, lam, external_tol)
                record.update(primal=rp, stationarity=rd)
                if valid and status == "stationary":
                    Q, c, _, _, _, _, _, constant = model
                    record.update(outcome="KKT", objective=float(constant+x@(0.5*(Q@x)+c)))
        except subprocess.TimeoutExpired as error:
            # A CRC scheduling cutoff interrupts an otherwise unchanged paper
            # attempt. The controller can replay that same tolerance from zero.
            record["status"] = ("campaign_cutoff" if wall_timeout is not None and
                                wall_timeout < args.time_limit+120 else str(error))
            yield record
            return
        except (RuntimeError, OSError, ValueError, KeyError) as error:
            record["status"] = str(error)
            yield record
            return
        yield record
        if record["outcome"] != "F":
            return


def write_comparisons(output, rows, time_limit):
    """Pair each final outcome with the rounded values in Appendix D."""
    with (output/"attempts.csv").open(newline="") as f:
        final = {(r["profile"], r["problem"]): r for r in csv.DictReader(f)}
    fields = ("profile", "problem", "outcome", "paper_outcome", "seconds", "paper_seconds", "objective",
              "paper_objective", "attempt", "internal_tol")
    with (output/"cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for (profile, name), attempt in final.items():
            ref = rows[name]
            writer.writerow(dict(profile=profile, problem=name, outcome=attempt["outcome"],
                                 paper_outcome=ref[profile+"_status"],
                                 seconds=attempt["seconds"] if attempt["outcome"] != "F" else time_limit,
                                 paper_seconds=ref[profile+"_seconds"], objective=attempt["objective"],
                                 paper_objective=ref[profile+"_objective"], attempt=attempt["attempt"],
                                 internal_tol=attempt["internal_tol"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--cases", nargs="+", help="run a named subset instead of the complete paper profile")
    parser.add_argument("--time-limit", type=float, default=3600)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results"))
    args = parser.parse_args()
    rows = manifest()
    names = args.cases or list(rows)
    if args.time_limit <= 0 or not math.isfinite(args.time_limit):
        parser.error("time limit must be positive and finite")
    if len(set(names)) != len(names) or any(n not in rows for n in names):
        parser.error("cases must be unique Appendix D names")
    if not args.solver.is_file():
        parser.error("solver executable is missing")
    missing = [n for n in names if not (args.data/(n+".qp")).is_file()]
    if missing:
        parser.error("missing input models: "+", ".join(missing))
    args.output.mkdir(parents=True, exist_ok=True)
    summary = dict(backend=args.backend, platform=platform.platform(), processor=platform.processor(),
                   time_limit=args.time_limit, solver_sha256=digest(args.solver),
                   config_sha256=digest(args.config) if args.config else None, profiles={})
    summary["scope"] = "full" if len(names) == len(rows) else "subset"
    if args.backend == "cuda":
        summary["visible_nvidia_devices"] = gpu_inventory()
    model_digests = {}
    with tempfile.TemporaryDirectory() as temp, (args.output/"attempts.csv").open("w", newline="") as output:
        fields = ("problem profile attempt internal_tol seconds status outcome primal stationarity objective "
                  "outer_calls inner_iterations rejected_steps kkt_passes gamma").split()
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for profile in args.profiles:
            times, counts, mismatches = [], Counter(), []
            for name in names:
                path = args.data/(name+".qp")
                model = load_model(path)
                n, m = model[0].shape[0], model[2].shape[0]
                raw_rows = m
                if name not in model_digests:
                    model_digests[name] = digest(path)
                sidecar = path.with_suffix(".meta.json")
                if sidecar.exists():
                    meta = json.loads(sidecar.read_text())
                    if meta["sha256"] != model_digests[name] or meta["problem"] != name or meta["n"] != n:
                        raise ValueError(f"input provenance mismatch for {name}")
                    raw_rows = meta["m"]
                if n != int(rows[name]["n"]) or int(rows[name]["m"]) not in (m, raw_rows):
                    raise ValueError(f"wrong benchmark dimensions for {name}")
                target = rows[name][profile+"_status"]
                for record in attempts(args, path, profile, model, Path(temp)/"point.json"):
                    writer.writerow(record)
                    output.flush()
                outcome = record["outcome"]
                counts[outcome] += 1
                times.append(record["seconds"] if outcome != "F" else args.time_limit)
                if outcome != target:
                    mismatches.append(name)
                print(profile, name, outcome, f"{times[-1]:.4g}s", flush=True)
            sgm = math.expm1(sum(math.log1p(t/10) for t in times)/len(times))*10
            measured = dict(cases=len(times), counts=dict(counts), successes=len(times)-counts["F"],
                            sgm10_seconds=sgm, differing_statuses=mismatches)
            if len(times) == 107 and args.time_limit == 3600:
                _, count, seconds = PROFILES[profile]
                measured.update(paper_successes=count, paper_sgm10_seconds=seconds,
                                meets_success_count=measured["successes"] >= count, meets_sgm10=sgm <= seconds,
                                matches_all_classifications=not mismatches)
            summary["profiles"][profile] = measured
    fingerprint = "\n".join(f"{name} {model_digests[name]}" for name in sorted(names))
    summary["model_set_sha256"] = hashlib.sha256(fingerprint.encode("ascii")).hexdigest()
    report = json.dumps(summary, indent=2)
    (args.output/"summary.json").write_text(report+"\n")
    write_comparisons(args.output, rows, args.time_limit)
    print(report)


if __name__ == "__main__":
    main()
