"""Prepare independent development checks. Supply the six public QCL files in OUT."""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from models import write_model, load_model, digest

OUT = Path('build/curvature/holdout')
IDS = ('0018','0343','2712','2761','8505','8777')


def convert(path):
    # QCL has only continuous variables, a quadratic objective and linear rows.
    # These exports evaluate one half of the listed polynomial. Our
    # symmetric storage counts each off-diagonal term twice.
    lines = iter(s.split('#')[0].strip() for s in path.read_text().splitlines()
                 if s.split('#')[0].strip())
    assert next(lines) == path.stem and next(lines) == 'QCL' and next(lines) == 'minimize'
    n, m = int(next(lines)), int(next(lines))
    def matrix(rows):
        count = int(next(lines))
        i, j, v = np.array([next(lines).split() for _ in range(count)],float).T
        return sp.csr_matrix((v,(i.astype(int)-1,j.astype(int)-1)),shape=(rows,n))
    def vector(size):
        x = np.full(size,float(next(lines)))
        for _ in range(int(next(lines))):
            i, v = next(lines).split()
            x[int(i)-1] = float(v)
        return x
    q, c, k = matrix(n), vector(n), float(next(lines))
    q = (q + sp.diags(q.diagonal())) * .5
    a = matrix(m)
    assert float(next(lines)) >= 1e20
    left, right, lo, hi = vector(m), vector(m), vector(n), vector(n)
    write_model(path.with_suffix(".qp"),q,c,a,left,right,lo,hi,k,
                "https://qplib.zib.de/qplib/"+path.name+" sha256="+digest(path))
    # These six GAMS .sol files use objvar followed by x2, ..., x(n+1).
    # Recompute the public point's objective before running the solver.
    sol = dict(line.split() for line in path.with_suffix(".sol").read_text().splitlines() if line.strip())
    x = np.array([float(sol.get(f"x{j+2}",0.)) for j in range(n)])
    Q,c,A,b,e,lo,hi,k = load_model(path.with_suffix(".qp"))
    assert np.isclose(x@(.5*(Q@x)+c)+k,float(sol["objvar"]),rtol=1e-10,atol=1e-10)
    assert np.max(abs(A[:e]@x-b[:e]),initial=0.)<1e-6
    assert np.max(b[e:]-A[e:]@x,initial=0.)<1e-6
    assert np.all((x>=lo-1e-6)&(x<=hi+1e-6))


def generated(seed):
    rng = np.random.default_rng(seed)
    n = 12
    identity = np.eye(n)
    zero = np.zeros_like(identity)
    w = np.diag(rng.uniform(.1,2,n))
    # Each product has a planted zero. Random shared columns obscure the
    # choice. No guarantee that the smaller intercept picks the planted face.
    Q = np.block([[zero,w,zero],[w,zero,zero],[zero,zero,zero]])
    z = rng.uniform(-1,1,n)
    mask = rng.integers(2,size=n)
    sol = np.r_[mask*rng.uniform(.2,2,n),(1-mask)*rng.uniform(.2,2,n),z]
    lo,hi = np.r_[np.zeros(2*n),-2*np.ones(n)],4*np.ones(3*n)
    for tag,scale in [('weak',.01),('coupled',1.)]:
        R = scale*rng.normal(size=(2*n,n))/np.sqrt(n)
        A = np.column_stack((np.eye(2*n),R))
        b = A@sol
        save(tag,seed,Q,np.zeros(3*n),A,b,b,lo,hi)
    # Independent indefinite QP, half the rows are inequalities with slack.
    n = 30
    basis,_ = np.linalg.qr(rng.normal(size=(n,n)))
    Q = (basis*np.linspace(-2,3,n))@basis.T
    A = rng.normal(size=(12,n))/np.sqrt(n)
    b = A@rng.uniform(-.5,.5,n)
    save('general',seed,(Q+Q.T)/2,rng.normal(size=n),A,b-np.r_[np.zeros(6),np.ones(6)],
         np.r_[b[:6],np.full(6,np.inf)],-np.ones(n),np.ones(n))


def save(tag,seed,Q,c,A,left,right,lo,hi):
    write_model(OUT/f"{tag}_{seed}.qp",Q,c,A,left,right,lo,hi,0.,f"seed={seed} {tag}")


if __name__=="__main__":
    for id in IDS:
        convert(OUT/f"QPLIB_{id}.qplib")
    qpl = load_model(OUT/"QPLIB_8777.qp")
    for i in (4,5,6):
        qp = load_model(Path(f"benchmark-data/NCVXQP{i}.qp"))
        print(i, "A entries different", (qpl[2]!=qp[2]).nnz, "Q entries different", (qpl[0]!=qp[0]).nnz)
    for seed in range(1000,1020):
        generated(seed)
