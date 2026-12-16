"""Compare frozen solvers with equal limits and an independent original-space audit."""
import csv
import json
from pathlib import Path
import sys

from standard_sweep import attempt, digest, ROOT
from curvature_audit import absolute_kkt
from models import load_model

TARGETS = ("A0NSDSIL", "A2NSDSIL", "NCVXQP3", "NCVXQP9", "LEUVEN4")
CONTROLS = ("A0NNSNSL", "BLOCKQP1", "NCVXQP8", "LEUVEN3", "BIGGSC4", "HATFLDH")


def schedule():
    for i, name in enumerate(TARGETS + CONTROLS):
        case = dict(problem=name, profile="standard", tol=1e-4,
                    sha256=digest(ROOT / "benchmark-data" / (name + ".qp")))
        for arm in (("before", "after") if i % 2 == 0 else ("after", "before")):
            yield dict(**case, arm=arm, time_limit=25 if name in TARGETS else 12)


def compare(before, after, out, backend):
    trials = list(schedule())
    if backend == "cuda" and json.loads((ROOT / "panels.json").read_text())["curvature"] != trials:
        raise ValueError("Panel differs from the frozen schedule")
    out.mkdir(parents=True, exist_ok=False)
    binaries = dict(before=before, after=after)
    hashes = {a: digest(p) for a, p in binaries.items()}
    results = {}
    with (out / "attempts.jsonl").open("x", buffering=1) as log:
        for case in trials:
            name, arm = case["problem"], case["arm"]
            row = dict(case, solver_sha256=hashes[arm])
            try:
                row.update(attempt(binaries[arm], out, case, arm, case["time_limit"], backend))
                model = load_model(ROOT / "benchmark-data" / (name + ".qp"))
                point = json.loads((out / name / arm / "point.json").read_bytes())
                row.update(absolute_kkt(model, point, case["tol"]))
                stats = json.loads((out / name / arm / "result.json").read_bytes())
                for key in ("equality_acceptance", "host_correction_seconds", "product_attempts",
                            "linear_attempts", "quadratic_refinements", "sparse_solves", "curvature_attempts",
                            "curvature_moves", "curvature_refits"):
                    row[key] = stats.get(key, 0)
            except Exception as exc:
                row.update(error=str(exc), verified="F")
            print(json.dumps(row), file=log)
            results[name,arm] = row
            print(name,arm,row["verified"],row.get("seconds"),row.get("equality_acceptance"),flush=True)
    errors = [k for k,v in results.items() if "error" in v]
    with (out / "summary.csv").open("x", newline="") as f:
        fields = list(dict.fromkeys(k for row in results.values() for k in row))
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(results.values())
    regressions = []
    for name in CONTROLS:
        old, new = (results[name,arm] for arm in ("before","after"))
        if old["verified"] != "KKT" or new["verified"] != "KKT":
            regressions.append((name, "baseline or candidate failed"))
        elif new["external_objective"] - old["external_objective"] > 1e-4 * max(1,abs(old["external_objective"])):
            regressions.append((name, "objective worsened"))
        if old.get("absolute_ok") and not new.get("absolute_ok"):
            regressions.append((name, "absolute audit regressed"))
    standard = [n for n in TARGETS if results[n,"after"]["verified"]=="KKT"]
    summary = dict(errors=errors, controls_to_review=regressions, standard=standard,
                   absolute=[n for n in standard if results[n,"after"]["absolute_ok"]])
    (out/"comparison.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
    if errors or regressions:
        raise RuntimeError("Inspect comparison.json and saved traces")


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:4]), sys.argv[4])
