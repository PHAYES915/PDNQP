"""Test multiplier feasibility and a joint primal/dual correction at a saved equality iterate."""

import argparse
from inspect import signature
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.sparse.linalg import minres

from models import load_model
from run_cutest import kkt


def inspect(model, x, lam):
    Q, c, A, b, eq, lo, hi, _ = model
    if not eq or eq != A.shape[0]:
        raise ValueError("the probe requires equality-only rows")
    at = A.T.tocsr()
    qx, atl = Q @ x, at @ lam
    gradient = qx + c + atl
    tol = 1e-6
    eps = tol * (1 + max(1, np.max(abs(qx)), np.max(abs(c)), np.max(abs(atl))))
    # Projection at a nearby lower bound absorbs positive gradients. The upper
    # bound does the same for negative gradients. All remaining sides must fit eps.
    upper_gradient, lower_gradient = x - lo > eps, hi - x > eps
    constraints = sparse.vstack([at[upper_gradient], -at[lower_gradient]], format="csr")
    rhs = np.r_[1 - gradient[upper_gradient] / eps, 1 + gradient[lower_gradient] / eps]
    lp = linprog(np.zeros(eq), A_ub=constraints, b_ub=rhs, bounds=(None, None), method="highs",
                 options={"time_limit": 90.0, "primal_feasibility_tolerance": 1e-8})
    dual = dict(status=lp.status, message=lp.message, threshold=eps, inequalities=len(rhs))
    if lp.success:
        dual["candidate"] = kkt(model, x, lam + eps * lp.x, tol)

    # Freeze fixed and nearly active bounds with compatible gradient signs.
    # Solve the symmetric KKT correction on the remaining primal coordinates.
    edge = tol * (1 + abs(x))
    movable = (lo != hi) & ~(((x - lo <= edge) & (gradient > 0)) | ((hi - x <= edge) & (gradient < 0)))
    cols = np.flatnonzero(movable)
    jac = A[:, cols].tocsr()
    rows = jac.getnnz(axis=1) > 0
    B = jac[rows]
    K = sparse.bmat([[Q[cols, :][:, cols], B.T], [B, None]], format="csr")
    scale = np.ones(K.shape[0])
    for _ in range(6):
        row_norms = np.sqrt(np.asarray(K.multiply(K).sum(axis=1)).ravel())
        d = 1 / np.sqrt(np.maximum(row_norms, 1e-12))
        d[row_norms == 0] = 1
        K = K.multiply(d[:, None]).multiply(d[None, :]).tocsr()
        scale *= d
    rhs = -scale * np.r_[gradient[cols], (A @ x - b)[rows]]
    joint = []
    # SciPy 1.11 on CRC calls this parameter tol. Newer releases call it rtol.
    tolerance_key = "rtol" if "rtol" in signature(minres).parameters else "tol"
    for limit in (30, 100, 300):
        z, info = minres(K, rhs, maxiter=limit, **{tolerance_key: 1e-13})
        step = scale * z
        dx, dl = np.zeros_like(x), np.zeros_like(lam)
        dx[cols], dl[rows] = step[:len(cols)], step[len(cols):]
        for fraction in (0.25, 0.5, 1.0):
            trial_x, trial_lambda = x + fraction * dx, lam + fraction * dl
            for project in (False, True):
                point = np.clip(trial_x, lo, hi) if project else trial_x
                joint.append(dict(limit=limit, stop=int(info), fraction=fraction, projected=project,
                                  kkt=kkt(model, point, trial_lambda, tol)))
    return dict(original=kkt(model, x, lam, tol), fixed_primal=dual, joint_trials=joint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("solution", type=Path)
    args = parser.parse_args()
    point = json.loads(args.solution.read_text())
    print(json.dumps(inspect(load_model(args.model), np.asarray(point["x"]), np.asarray(point["lambda"])),
                     indent=2))
