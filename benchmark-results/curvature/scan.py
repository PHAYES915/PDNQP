"""Offline structural probes on an unscaled CUTEst export and saved sweep."""
from pathlib import Path
import sys, csv, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(ROOT / "benchmarks"), str(ROOT / "benchmarks/crc")]
from models import load_model, manifest, digest
from row_shift_followup import audit
from scipy.optimize import linprog

RUN = OUT.parent / "standard-4941657/pilot-4941657-0"
rows = {r["problem"]:r for r in csv.DictReader((RUN / "summary.csv").open())}
misses = [k for k,r in rows.items() if r["verified"]=="F"]

def get(n, phase=None):
    path = ROOT / "benchmark-data" / (n + ".qp")
    assert digest(path)==json.loads(path.with_suffix(".meta.json").read_text())["sha256"]
    model = load_model(path)
    d = json.loads((RUN/n/(phase or rows[n]["phase"])/"point.json").read_text())
    return (*model,np.array(d["x"]),np.array(d["lambda"]))

def directions(a, movable, q):
    # Star basis for proportional columns. Also cancel multi-row columns by
    # combining singleton pivots, one per occupied row, with bounded support.
    a = a.tocsc()
    a.eliminate_zeros()
    a.sort_indices()
    groups = {}
    singles = {}
    multi = []
    ii, jj, vv, labels = [], [], [], []
    def add(ids, vals, label):
        ii.extend(ids); jj.extend([len(labels)]*len(ids)); vv.extend(vals); labels.append(label)
    for i in np.flatnonzero(movable):
        start,end = a.indptr[i:i+2]
        r,v = a.indices[start:end],a.data[start:end]
        if not len(r):
            add([i],[1.],"empty")
            continue
        if len(r)==1:
            if r[0] not in singles or abs(v[0])>abs(singles[r[0]][1]):
                singles[r[0]] = i,v[0]
            key = int(r[0])
        else:
            if len(r)<=12: multi.append(i)
            key = (r.tobytes(),np.round(v/v[0],11).tobytes())
        if key in groups:
            j,w = groups[key]
            add([i,j],[1.,-v[0]/w],"equal" if v[0]==w else "weighted")
        else:
            groups[key] = (i,v[0])
    for i in multi:
        start,end = a.indptr[i:i+2]
        r,v = a.indices[start:end],a.data[start:end]
        if all(k in singles for k in r):
            add([i]+[singles[k][0] for k in r],[1.]+[-b/singles[k][1] for k,b in zip(r,v)],"circuit")
    # A diagonal test misses indefinite two-variable blocks in the null
    # columns. For each coupled pair take the lower-curvature sum or difference.
    edge=sp.triu(q,1).tocoo()
    free=movable & (np.diff(a.indptr)==0)
    diag=q.diagonal()
    take=free[edge.row]&free[edge.col]&(diag[edge.row]+diag[edge.col]<2*abs(edge.data))
    for i,j,w in zip(edge.row[take],edge.col[take],edge.data[take]):
        add([i,j],[1.,-np.sign(w)],'coupled')
    z = sp.csc_matrix((vv,(ii,jj)),shape=(a.shape[1],len(labels)))
    z = (z @ sp.diags(1/np.sqrt(np.asarray(z.power(2).sum(axis=0)).ravel()))).tocsc()
    return z,np.asarray(labels,dtype=str)

def probe(model,x,eq_only,trial=None):
    q,c,a,b,e,l,u,_=model
    h=a[:e] if eq_only else a
    z,label=directions(h,l!=u,q)
    stats=dict(empty=0,equal=0,weighted=0,circuit=0,coupled=0,downhill=0,interior=0,best_drop=0.)
    if not z.shape[1]: return stats
    curve=np.asarray(z.multiply(q@z).sum(axis=0)).ravel()
    err=abs(h@z).tocsc()
    mx=np.zeros(z.shape[1])
    np.maximum.at(mx,np.repeat(np.arange(len(mx)),np.diff(err.indptr)),err.data)
    neg=(curve < -1e-10)&(mx<1e-10)
    for kind in ('empty','equal','weighted','circuit','coupled'):
        stats[kind]=int(sum(neg&(label==kind)))
    if not np.any(neg) or x is None:return stats
    curve=curve[neg]; z=z[:,neg]
    # Bound both signs by the box and remaining slack. Existing violations may not grow.
    lo=np.full(len(curve),-np.inf);hi=-lo
    def restrict(mat,lower,upper):
        m=mat.tocoo()
        nz=m.data!=0
        ix=m.col[nz];v=m.data[nz];r=m.row[nz]
        t=lower[r]/v;w=upper[r]/v
        np.maximum.at(lo,ix,np.minimum(t,w))
        np.minimum.at(hi,ix,np.maximum(t,w))
    restrict(z,np.minimum(l-x,0),np.maximum(u-x,0))
    if eq_only and e<len(b):
        for i in range(0,z.shape[1],256):
            mat=(a[e:]@z[:,i:i+256]).tocoo()
            mat=sp.coo_matrix((mat.data,(mat.row,mat.col+i)),shape=(len(b)-e,z.shape[1]))
            restrict(mat,np.minimum(b[e:]-a[e:]@x,0),np.full(len(b)-e,np.inf))
    g=z.T@(q@x+c)
    stats['interior']=int(sum((lo< -1e-7)&(hi>1e-7)))
    # Limit motion on unbounded intervals. Count resolvable objective drops.
    drop=np.zeros_like(g)
    for t in [np.maximum(lo,-1.),np.minimum(hi,1.)]:
        drop=np.maximum(drop,-t*(g+.5*t*curve))
    stats['downhill']=int(sum(drop>1e-8*max(1,abs(.5*x@(q@x)+c@x))))
    stats['best_drop']=float(drop.max(initial=0))
    if trial is not None and stats['downhill']:
        j=drop.argmax()
        d=z[:,[j]].toarray().ravel()
        t=min((max(lo[j],-1.),min(hi[j],1.)),key=lambda s:s*(g[j]+.5*s*curve[j]))
        trial.update(kind=label[neg][j],curvature=curve[j],step=t,
                     row_error=abs(h@d).max(initial=0),candidate=x+t*d)
    return stats

def product_face(model,x):
    # Sufficient condition for global optimality: pure nonnegative products
    # after removing fixed zeros. A single zero per disjoint edge suffices.
    q,c,a,b,e,l,u,k=model
    movable=l!=u
    if e!=len(b) or np.any(c[movable]) or np.any(l[~movable]!=0):return None
    idx=np.flatnonzero(movable);r=q[idx][:,idx]
    if not r.nnz or np.any(r.data<0) or np.any(r.diagonal()) or np.diff(r.indptr).max()>1:return None
    i,j=sp.triu(r,1).nonzero();i,j=idx[i],idx[j]
    if np.any(l[i]!=0) or np.any(l[j]!=0) or len(idx)-len(i)!=e:return None
    return i,j

def inspect(n):
    *model,x,y=get(n)
    q,c,a,b,e,l,u,k=model
    if rows[n]["verified"] in ("PI","DI"):x=None
    record=dict(model=n,prior=rows[n]['verified'],variables=len(c),rows=len(b),equalities=e,
                fixed=int(sum(l==u)))
    full=probe(model,x,False)
    eq=probe(model,x,True) if e<len(b) else full
    for key,stats in (("all",full),("eq",eq)):
        record.update({key+"_"+field:val for field,val in stats.items()})
    pairs=product_face(model,x)
    record['product_pairs']=0 if pairs is None else len(pairs[0])
    record.update(saved_face='',rhs_face='',rhs_violation='',fallback='',product_ratio='')
    if pairs is not None and x is not None:
        i,j=pairs
        for key,choice in (('saved_face',x[i]<x[j]),('rhs_face',rhs_choice(a,b,i,j))):
            try:
                trial=solve_face(model,i,j,choice)
                test=audit(model,{'x':trial,'lambda':np.zeros(len(b))},1e-4,dict(status='stationary',seconds=0,time_limit=1))
                record[key]=int(test['strict'])
                if key=='rhs_face':
                    record['rhs_violation']=float(max(0,max(l-trial),max(trial-u)))
            except RuntimeError:
                record[key]='singular'
        if record['rhs_face']=='singular':
            trial=relaxed_face(model,i,j,rhs_choice(a,b,i,j))
            record['fallback']='no candidate' if trial is None else 'LP'
        else:
            trial=solve_face(model,i,j,rhs_choice(a,b,i,j))
        if trial is not None:
            test=audit(model,{'x':np.clip(trial,l,u),'lambda':np.zeros(len(b))},1e-4,
                       dict(status='stationary',seconds=0,time_limit=1))
            record['product_ratio']=max(test[h+'_ratio'] for h in ('primal','dual','comp'))
    return record

def rhs_choice(a,b,i,j):
    def score(idx):
        col=a[:,idx].tocsc()
        assert np.all(np.diff(col.indptr)==1)
        return abs(b[col.indices]/col.data)
    return score(i)<score(j)

def solve_face(model,i,j,choice):
    q,c,a,b,e,l,u,k=model
    f=l!=u
    f[np.where(choice,i,j)]=False
    trial=l.copy()
    trial[f]=la.splu(a[:,f].tocsc()).solve(b)
    return trial

def relaxed_face(model,i,j,choice):
    # A singular square system can still have many solutions. Use a tighter
    # residual budget than the external screen and keep all bounds exact.
    q,c,a,b,e,l,u,k=model
    f=l!=u
    f[np.where(choice,i,j)]=False
    mat=a[:,f]
    delta=1e-5*max(1,abs(b).max())
    def feasible(method,tol,**kwargs):
        result=linprog(np.zeros(f.sum()),bounds=np.c_[l[f],u[f]],method=method,
                       options={"primal_feasibility_tolerance":tol},**kwargs)
        if result.success:
            trial=l.copy()
            trial[f]=result.x
            trial=np.clip(trial,l,u)
            if abs(a@trial-b).max()>5*delta:return None
            return trial
    trial=feasible('highs',1e-4,A_eq=mat,b_eq=b)
    if trial is None:
        trial=feasible('highs-ipm',1e-6,A_ub=sp.vstack([mat,-mat]),b_ub=np.r_[b,-b]+delta)
    return trial

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    assert set(rows)==set(manifest()) and len(rows)==107
    with ProcessPoolExecutor(4) as pool,(OUT/'screen.csv').open('w',newline='') as f:
        for i,r in enumerate(pool.map(inspect,sorted(rows))):
            if not i:
                writer=csv.DictWriter(f,list(r))
                writer.writeheader()
            writer.writerow(r);f.flush()
            if r['prior']=='F':print(r,flush=True)
