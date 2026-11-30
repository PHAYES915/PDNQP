"""Read and export the sparse, unscaled problem used by the independent checker."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

MANIFEST = Path(__file__).with_name("cutest107.csv")


def manifest():
    with MANIFEST.open() as handle:
        return {row["problem"]: row for row in csv.DictReader(handle)}


def load_model(path):
    with path.open("rb") as f:
        magic, *fields = f.readline().decode("ascii").split()
        if magic != "PDNQP1":
            raise ValueError(f"invalid model header in {path}")
        n, m, eq, nq, na = map(int, fields)
        data = np.fromfile(f, dtype=np.float64, sep=" ")
    if len(data) != 1 + 3*n + m + 3*(nq+na):
        raise ValueError(f"invalid model length in {path}")
    cost, lower, upper, b, q, a = np.split(data[1:], [n, 2*n, 3*n, 3*n+m, 3*n+m+3*nq])

    def matrix(values, shape):
        rows, cols, vals = values.reshape(-1, 3).T
        return sparse.csr_matrix((vals, (rows.astype(int), cols.astype(int))), shape=shape)

    triangle = matrix(q, (n, n))
    Q = triangle + sparse.triu(triangle, 1).T
    return Q.tocsr(), cost, matrix(a, (m, n)), b, eq, lower, upper, data[0]


def as_vector(values):
    return np.asarray(values, dtype=np.float64).reshape(-1)


def bounds(values):
    v = as_vector(values).copy()
    v[v <= -1e20] = -np.inf
    v[v >= 1e20] = np.inf
    return v


def write_model(path, Q, c, A, row_lower, row_upper, lower, upper, constant, source):
    """Split two-sided CUTEst rows into equality, lower, and negated upper rows."""
    c = as_vector(c)
    n = len(c)
    A = sparse.csr_matrix(A, shape=(len(row_lower), n))
    low, high = bounds(row_lower), bounds(row_upper)
    if np.any(low > high):
        raise ValueError("inconsistent row bounds")
    equal = np.isfinite(low) & (low == high)
    lower_rows, upper_rows = ~equal & np.isfinite(low), ~equal & np.isfinite(high)
    rows = sparse.vstack((A[equal], A[lower_rows], -A[upper_rows]), format="coo")
    rhs = np.concatenate((low[equal], low[lower_rows], -high[upper_rows]))
    Q = sparse.csr_matrix(Q, shape=(n, n))
    # Some MATLAB exports contain only one triangle. Reject inconsistent full Hessians.
    strict_lower, strict_upper = sparse.tril(Q, -1), sparse.triu(Q, 1)
    if strict_upper.nnz == 0 and strict_lower.nnz:
        Q = Q.T
    elif strict_lower.nnz and (Q != Q.T).nnz:
        raise ValueError("asymmetric full Hessian")
    triangle = sparse.triu(Q, format="coo")
    rows.sum_duplicates()
    rows.eliminate_zeros()
    triangle.eliminate_zeros()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"PDNQP1 {n} {len(rhs)} {int(equal.sum())} {triangle.nnz} {rows.nnz}\n")
        for vector in ([constant], c, bounds(lower), bounds(upper), rhs):
            np.savetxt(f, np.reshape(vector, (1, -1)), fmt="%.17g")
        for matrix in (triangle, rows):
            np.savetxt(f, np.column_stack((matrix.row, matrix.col, matrix.data)), fmt=("%d", "%d", "%.17g"))
    metadata = dict(problem=path.stem, source=source, n=n, m=A.shape[0], sha256=digest(path))
    path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2)+"\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
