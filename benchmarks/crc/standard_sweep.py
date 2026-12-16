"""One standard-accuracy coverage pass, then longer cold retries for misses."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic

from joint import ROOT, AUTO_CONFIG, digest, manifest, model_for, score


def inputs():
    names = sorted(manifest())
    hashes = {n: digest(ROOT / "benchmark-data" / (n + ".qp")) for n in names}
    fingerprint = "\n".join(f"{n} {h}" for n, h in hashes.items())
    spec = json.loads((Path(__file__).parent / "experiment.json").read_text())
    if len(names) != 107 or hashlib.sha256(fingerprint.encode()).hexdigest() != spec["model_set_sha256"]:
        raise ValueError("Expected the original 107 exports")
    return [dict(problem=n, sha256=hashes[n], profile="standard", tol=1e-4) for n in names]


def attempt(solver, out, case, phase, seconds, backend):
    name = case["problem"]
    path, sha, model = model_for(ROOT / "benchmark-data", name)
    if sha != case["sha256"]:
        raise ValueError("Model changed")
    folder = out / name / phase
    folder.mkdir(parents=True)
    point, trace = folder / "point.json", folder / "trace.csv"
    cmd = [solver, path, "--backend", backend, "--config", AUTO_CONFIG]
    if backend == "cuda":
        cmd.append("--warm-context")
    for field in ("abs_tol=1e-4", "rel_tol=1e-4", "outer_trace_interval=1", f"time_limit={seconds}"):
        cmd.extend(["--set", field])
    with (folder / "stderr.log").open("wb") as err:
        raw = subprocess.check_output([*cmd, "--solution", point, "--trace", trace],
                                      stderr=err, timeout=seconds + 12)
    (folder / "result.json").write_bytes(raw)
    r = json.loads(raw)
    if r["backend"] != backend:
        raise ValueError("Wrong backend")
    with trace.open() as f:
        reader = csv.DictReader(f)
        if not {"update", "passes", "multiplier_inf", "sigma_max", "dual_ratio"} <= set(reader.fieldnames or []):
            raise ValueError("Missing trace fields")
        count = 0
        for count, sample in enumerate(reader, 1):
            if int(sample["update"]) != count or int(sample["passes"]) > r["kkt_passes"]:
                raise ValueError("Invalid trace sequence")
        if count != r["completed_outer_updates"]:
            raise ValueError("Incomplete trace")
    audit = score(model, json.loads(point.read_bytes()), dict(case, **r, time_limit=seconds))
    return dict(status=r["status"], seconds=r["seconds"], passes=r["kkt_passes"], updates=count,
                objective=r["objective"], point_hash=digest(point), trace_hash=digest(trace), **audit)


def sweep(solver, out, cases, deadline, backend="cuda"):
    out.mkdir(exist_ok=False)
    (out / "defaults.cfg").write_bytes(subprocess.check_output([solver, "--expert-defaults"]))
    (out / "solver.sha256").write_text(digest(solver))
    latest = {}
    pending = cases
    with (out / "attempts.jsonl").open("x", buffering=1) as log:
        for phase in ("coverage", "retry"):
            for i, case in enumerate(pending):
                name = case["problem"]
                remaining = deadline - monotonic()
                share = int(remaining / (len(pending) - i)) - 2
                limit = min(10 if phase == "coverage" else 300, share)
                if limit < (1 if phase == "coverage" else 11):
                    break
                row = dict(case, phase=phase, time_limit=limit)
                print("BEGIN", name, phase, limit, flush=True)
                try:
                    row.update(attempt(solver, out, case, phase, limit, backend))
                except Exception as exc:
                    row.update(status="attempt_error", verified="F", error=str(exc))
                print(json.dumps(row), file=log)
                print("END", name, row["verified"], row["status"], row.get("error", ""), flush=True)
                latest[name] = row
            pending = [c for c in cases if latest.get(c["problem"], {}).get("verified") == "F"]
            if len(latest) != len(cases) or not pending:
                break
    keys = "problem verified status phase time_limit seconds passes updates objective primal_ratio dual_ratio comp_ratio error".split()
    with (out / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(latest.values())
    errors = [n for n, row in latest.items() if "error" in row]
    print("covered", len(latest), "verified", len(latest)-len(pending), "unresolved", len(pending), "errors", errors)
    if len(latest) != len(cases) or errors:
        raise RuntimeError("Incomplete coverage or diagnostic errors. Inspect attempts.jsonl")
