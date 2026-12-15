"""Compare a frozen reference binary with the exchange-face candidate."""
import json
from pathlib import Path
import subprocess
import sys
from hashlib import sha256

from row_shift_gpu import model_for, ROOT
from row_shift_followup import audit

CASES = [("BLOCKQP1", 1e-6), ("BLOCKQP1", 1e-4), ("NCVXQP4", 1e-4),
         ("SOSQP2", 1e-4), ("QPNBAND", 1e-4)]


def compare(before, after, out, backend):
    out.mkdir(parents=True, exist_ok=False)
    failures = []
    with (out / "runs.jsonl").open("x", buffering=1) as log:
        for name, tol in CASES:
            path, digest, model = model_for(ROOT / "benchmark-data", name)
            control = name != "BLOCKQP1"
            pair = []
            for arm, exe in (("before", before), ("after", after)):
                stem = out / f"{name}-{tol}-{arm}"
                point = Path(str(stem) + ".json")
                cmd = [exe, path, "--backend", backend, "--config", ROOT / "benchmarks/configs/automatic-solver.cfg",
                       "--solution", point, "--trace", str(stem) + ".csv"]
                if backend == "cuda":
                    cmd.append("--warm-context")
                for value in (f"abs_tol={tol}", f"rel_tol={tol}", "kkt_pass_limit=16000", "outer_trace_interval=1"):
                    cmd += ["--set", value]
                r = json.loads(subprocess.check_output(cmd, timeout=30))
                data = point.read_bytes()
                check = audit(model, json.loads(data), tol, dict(r, time_limit=30))
                print(json.dumps(dict(problem=name, tol=tol, arm=arm, model=digest, result=r,
                                      point=sha256(data).hexdigest(), audit=check)), file=log)
                print(name, tol, arm, r["status"], r["kkt_passes"], r["completed_outer_updates"],
                      check["external_objective"], check["strict"], r["seconds"], flush=True)
                pair.append((data, {k:v for k,v in r.items() if not k.endswith("seconds")}))
                if r["backend"] != backend or r["kkt_passes"] > 16000:
                    failures.append((name, "backend or budget"))
                if (control or arm == "after") and not check["strict"]:
                    failures.append((name, tol, arm, "KKT"))
                if not control and arm == "after" and abs(check["external_objective"] + 4994) > 1e-4:
                    failures.append((name, tol, "objective"))
            if control and pair[0] != pair[1]:
                failures.append((name, "point or counters changed"))
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:4]), sys.argv[4])
