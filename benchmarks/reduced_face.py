"""Independently audit the opt-in CPU reduction on the eligible CUTEst exports."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from curvature_audit import absolute_kkt
from models import digest, load_model
from run_cutest import kkt

ROOT = Path(__file__).resolve().parents[1]
CASES = ("LEUVEN3", "LEUVEN4", "LEUVEN5", "CLEUVEN3", "CLEUVEN4", "CLEUVEN5")


def run(solver, path, model, tol, output):
    command = [solver, path, "--backend", "cpu", "--solution", output,
               "--config", ROOT / "benchmarks/configs/automatic-solver.cfg"]
    for setting in ("reduced_face=1", "kkt_pass_limit=20000", "time_limit=90",
                    f"abs_tol={tol}", f"rel_tol={tol}"):
        command.extend(["--set", setting])
    result = json.loads(subprocess.check_output(command, timeout=120))
    point = json.loads(output.read_bytes())
    x, y = np.asarray(point["x"]), np.asarray(point["lambda"])
    audit = absolute_kkt(model, point, tol)
    a, b, eq = model[2:5]
    ax = a @ x
    slack = (ax - b) / np.maximum(1., np.maximum(abs(ax), abs(b)))
    relative = np.minimum(-y[eq:], slack[eq:]).max(initial=0.)
    passed = (result["backend"] == "cpu" and result["status"] == "stationary"
              and result["equality_acceptance"] == "reduced_face"
              and 0 < result["polish_passes"] <= 10000 and result["kkt_passes"] <= 20000
              and result["seconds"] < 90 and kkt(model, x, y, tol)[0]
              and audit["abs_sign"] == 0 and relative <= 2*tol and audit["absolute_ok"]
              and np.isclose(audit["objective_check"], result["objective"], rtol=1e-10, atol=1e-8))
    return dict(name=path.stem, tolerance=tol, passed=bool(passed), status=result["status"],
                method=result["equality_acceptance"], passes=result["kkt_passes"],
                seconds=result["seconds"], relative_comp=relative, **audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    args = parser.parse_args()
    writer = None
    success = True
    with tempfile.TemporaryDirectory() as folder:
        for name in CASES:
            path = ROOT / "benchmark-data" / (name + ".qp")
            if digest(path) != json.loads(path.with_suffix(".meta.json").read_bytes())["sha256"]:
                raise ValueError(f"Model hash mismatch for {name}")
            model = load_model(path)
            for tol in (1e-4, 1e-6):
                output = Path(folder) / f"{name}-{tol}.json"
                row = run(args.solver.resolve(), path, model, tol, output)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, list(row))
                    writer.writeheader()
                writer.writerow(row)
                success &= row["passed"]
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
