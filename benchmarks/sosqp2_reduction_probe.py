"""Isolate equality elimination on SOSQP2. Validate every lifted point on the original problem."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from models import digest, load_model, write_model
from run_cutest import kkt

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "benchmark-data/SOSQP2.qp"


def warm_start_cli(temp):
    # Use the public Start interface without adding an experiment-only CLI switch to the solver.
    source = (ROOT / "src/main.cpp").read_text()
    anchor = "        auto r = pdnqp::solve(p, settings, backend);"
    if source.count(anchor) != 1:
        raise ValueError("warm start entry point changed")
    source = "#include <cstdlib>\n" + source.replace(anchor, '''        pdnqp::Start initial;
        if (auto path = std::getenv("PDNQP_DIAGNOSTIC_PRIMAL_START")) {
            std::ifstream input(path);
            initial.x.resize(p.c.size());
            for (double& value : initial.x)
                if (!(input >> value)) throw std::runtime_error("invalid diagnostic primal start");
        }
        auto r = pdnqp::solve(p, settings, backend, initial);''')
    main = temp / "warm_start_cli.cpp"
    main.write_text(source)
    exe = temp / ("solve.exe" if os.name == "nt" else "solve")
    core = ("problem.cpp", "scaling.cpp", "inner_solver.cpp", "outer_solver.cpp", "equality_polish.cpp", "polish.cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-I" + str(ROOT / "include"), "-I" + str(ROOT / "src"),
                    *(ROOT / "src" / name for name in core), main, "-o", exe], check=True)
    return exe


def reduce(model, path):
    Q, c, A, b, eq, lo, hi, constant = model
    n = len(c) // 2
    j = np.arange(1, n + 1, dtype=float)
    even, odd = np.arange(0, len(c), 2), np.arange(1, len(c), 2)
    if eq != n + 1 or A.shape != (n + 1, 2*n):
        raise ValueError("unexpected equality dimensions")
    local = sparse.csr_matrix((np.ravel(np.column_stack((j, -np.ones(n)))),
                               (np.repeat(np.arange(n), 2), np.arange(2*n))), shape=(n, 2*n))
    if (A[:-1] != local).nnz or not np.array_equal(b[:-1], j):
        raise ValueError("exported pair equations differ from j*x - y = j")
    offset = np.zeros(2*n)
    offset[even] = 1
    T = sparse.csr_matrix((np.ravel(np.column_stack((1/j, np.ones(n)))),
                           (np.arange(2*n), np.repeat(np.arange(n), 2))), shape=(2*n, n))
    reduced_Q = T.T @ Q @ T
    reduced_c = T.T @ (Q @ offset + c)
    rhs = b[-1:] - A[-1:] @ offset
    lower = np.maximum(lo[odd], (lo[even] - offset[even]) * j)
    upper = np.minimum(hi[odd], (hi[even] - offset[even]) * j)
    write_model(path, reduced_Q, reduced_c, A[-1:] @ T, rhs, rhs, lower, upper,
                constant + offset @ (0.5*(Q @ offset) + c), "exact substitution from SOSQP2")
    return j, offset, T


def lift(model, j, offset, T, y, mu):
    Q, c, A, _, _, lo, hi, _ = model
    point = offset + T @ y
    # On a reduced bound either variable can carry the bound multiplier.
    # For each original equality choose the better of cancelling the first or
    # the second gradient. At an exact reduced KKT point one choice is exact.
    gradient = Q @ point + c + A[-1:].T @ mu
    gx, gy = gradient[::2], gradient[1::2]
    cancel_x, cancel_y = -gx/j, gy
    def error(lam):
        dx = point[::2] - np.clip(point[::2] - gx - j*lam, lo[::2], hi[::2])
        dy = point[1::2] - np.clip(point[1::2] - gy + lam, lo[1::2], hi[1::2])
        return np.maximum(np.abs(dx), np.abs(dy))
    lam = np.where(error(cancel_x) <= error(cancel_y), cancel_x, cancel_y)
    return point, np.r_[lam, mu]


def reference(model, reduced, j, offset, T):
    # With positive diagonal curvature and one equality, box projection gives
    # each minimizer as a function of a single monotone equality multiplier.
    H, c, A, b, _, lo, hi, _ = load_model(reduced)
    diagonal = H.diagonal()
    row = A.toarray()[0]
    if (H - sparse.diags(diagonal)).nnz or np.any(diagonal <= 0) or np.any(row <= 0):
        raise ValueError("reference requires a positive diagonal Hessian and positive equality row")
    left = float(np.min(-(diagonal * hi + c) / row))
    right = float(np.max(-(diagonal * lo + c) / row))
    for _ in range(80):
        mu = (left + right) / 2
        y = np.clip(-(c + mu*row) / diagonal, lo, hi)
        if row @ y > b[0]:
            left = mu
        else:
            right = mu
    x, lam = lift(model, j, offset, T, y, np.array([mu]))
    valid, rp, rd = kkt(model, x, lam, 1e-12)
    if not valid:
        raise ValueError("reference failed the original-model KKT check")
    Q, linear, _, _, _, _, _, constant = model
    return dict(variant="diagonal reference", original_model_sha256=digest(MODEL), original_kkt=bool(valid),
                tolerance=1e-12, primal=rp, stationarity=rd,
                original_objective=float(constant + x @ (0.5*(Q @ x) + linear)),
                min_diagonal=float(diagonal.min()), max_diagonal=float(diagonal.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSON file")
    parser.add_argument("--passes", type=int, default=60000)
    parser.add_argument("--reference-only", action="store_true", help="solve the separable reduction by bisection")
    args = parser.parse_args()
    if args.passes < 1 or args.output.exists():
        parser.error("give a positive pass budget and a new output file")
    model = load_model(MODEL)
    rows = []
    tol = 1e-4
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        reduced = temp / "reduced.qp"
        j, offset, T = reduce(model, reduced)
        if args.reference_only:
            info = reference(model, reduced, j, offset, T)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            with args.output.open("x") as stream:
                json.dump(info, stream, indent=2, allow_nan=False)
            return
        exe = warm_start_cli(temp)
        start = temp / "start.txt"
        np.savetxt(start, offset)
        for label in ("full-zero", "full-matched-start", "reduced-matched-start"):
            on_reduced = label == "reduced-matched-start"
            path = reduced if on_reduced else MODEL
            env = os.environ.copy()
            env.pop("PDNQP_DIAGNOSTIC_PRIMAL_START", None)
            if label == "full-matched-start":
                env["PDNQP_DIAGNOSTIC_PRIMAL_START"] = str(start)
            point = temp / "point.json"
            cmd = [exe, path, "--backend", "cpu", "--solution", point, "--set", "short_row_spmv=1",
                   "--set", "original_coordinate_stop=1", "--set", "center_tolerance_floor=1",
                   "--set", f"abs_tol={tol}", "--set", f"rel_tol={tol}", "--set", f"kkt_pass_limit={args.passes}"]
            result = json.loads(subprocess.run(cmd, capture_output=True, text=True, env=env, check=True).stdout)
            saved = json.loads(point.read_text())
            x, lam = np.asarray(saved["x"]), np.asarray(saved["lambda"])
            if on_reduced:
                x, lam = lift(model, j, offset, T, x, lam)
            Q, c, A, b, _, _, _, constant = model
            valid, rp, rd = kkt(model, x, lam, tol)
            primal_scale = max(1, np.max(np.abs(b)), np.max(np.abs(A @ x)))
            dual_scale = max(1, np.max(np.abs(c)), np.max(np.abs(Q @ x)), np.max(np.abs(A.T @ lam)))
            objective = float(constant + x @ (0.5*(Q @ x) + c))
            if not np.isclose(objective, result["objective"], rtol=1e-11, atol=1e-9):
                raise ValueError("objective changed during lifting")
            rows.append(dict(variant=label, original_model_sha256=digest(MODEL), tolerance=tol,
                             pass_limit=args.passes, original_kkt=bool(valid), original_objective=objective,
                             original_primal_ratio=float(rp/(tol*(1+primal_scale))),
                             original_stationarity_ratio=float(rd/(tol*(1+dual_scale))), result=result))
            print(label, result["status"], result["outer_calls"], result["kkt_passes"], valid, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
