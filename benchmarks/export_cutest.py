"""Export the 107 Appendix D problems from QPALM .mat files, PyCUTEst, or S2MPJ."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import io, sparse
from models import as_vector, bounds, manifest, write_model


def from_mat(folder, name):
    path = folder/(name+".mat")
    data = io.loadmat(path, simplify_cells=True)["Data"]
    n, m = int(data["n"]), int(data["m"])
    A = sparse.csr_matrix(data["A"], shape=(m, n)) if m else sparse.csr_matrix((0, n))
    # QPALM's load_cutest_and_save_mat.m has already shifted cl/cu by c(0).
    return (data["Q"], data["q"], A, as_vector(data.get("cl", [])), as_vector(data.get("cu", [])),
            data["bl"], data["bu"], float(data.get("f0", 0)), str(path))


def from_pycutest(name, parameters):
    import pycutest
    p = pycutest.import_problem(name, sifParams=parameters or None, drop_fixed_variables=False)
    zero = np.zeros(p.n)
    f, g = p.obj(zero, gradient=True)
    h = p.isphess(zero)
    if p.m:
        if not np.all(p.is_linear_cons):
            raise ValueError(f"{name} has nonlinear constraints")
        offset, A = p.scons(zero, gradient=True)
        lo, hi = bounds(p.cl)-offset, bounds(p.cu)-offset
    else:
        A, lo, hi = sparse.csr_matrix((0, p.n)), [], []
    return h, g, A, lo, hi, p.bl, p.bu, f, "PyCUTEst "+str(parameters)


def from_s2mpj(name, parameters):
    cls = getattr(importlib.import_module(name), name)
    p = cls(*parameters)
    zero = np.zeros((p.n, 1))
    f, g, h = p.fgHx(zero)
    if p.m:
        offset, A = p.cJx(zero)
        lo, hi = bounds(p.clower)-as_vector(offset), bounds(p.cupper)-as_vector(offset)
    else:
        A, lo, hi = sparse.csr_matrix((0, p.n)), [], []
    return h, g, A, lo, hi, p.xlower, p.xupper, float(np.asarray(f).item()), "S2MPJ "+str(parameters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mat-dir", type=Path)
    source.add_argument("--pycutest", action="store_true")
    source.add_argument("--s2mpj-dir", type=Path, help="checkout containing s2mpjlib.py")
    parser.add_argument("--cases", nargs="+", help="default: all 107")
    parser.add_argument("--parameters", type=Path, help="JSON of per-case PyCUTEst dictionaries or S2MPJ argument lists")
    args = parser.parse_args()
    rows = manifest()
    params = json.loads(args.parameters.read_text()) if args.parameters else {}
    if args.s2mpj_dir:
        root = args.s2mpj_dir.resolve()
        sys.path[:0] = [str(root), str(root/"python_problems")]
    failed = False
    for name in args.cases or rows:
        try:
            expected = rows[name]
            if args.mat_dir:
                model = from_mat(args.mat_dir, name)
            elif args.pycutest:
                model = from_pycutest(name, params.get(name, {}))
            else:
                model = from_s2mpj(name, params.get(name, []))
            actual = (len(as_vector(model[1])), len(model[3]))
            wanted = (int(expected["n"]), int(expected["m"]))
            low, high = bounds(model[3]), bounds(model[4])
            split_rows = int(np.sum(np.isfinite(low)) + np.sum(np.isfinite(high)) -
                             np.sum(np.isfinite(low) & (low == high)))
            # Appendix D reports frozen metadata. BIGGSC4, for example, has
            # seven SIF rows and thirteen one-sided rows in the paper.
            if actual[0] != wanted[0] or wanted[1] not in (actual[1], split_rows):
                raise ValueError(f"decoded dimensions {actual}, expected {wanted}; supply the study's instance parameters")
            write_model(args.output/(name+".qp"), *model)
            print(name, *actual, flush=True)
        except Exception as error:
            failed = True
            print(f"{name}: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
