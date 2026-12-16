"""Recompute all numerical screens on offline trial points. No solver statuses are issued."""
import csv
import numpy as np
from scan import OUT, get, rows, misses, product_face, solve_face, rhs_choice, probe, linprog, audit, la

def measure(model,x,y):
    q,c,a,b,e,l,u,k=model
    # audit also gates on runtime and solver exit. Ignore those fields for this experiment.
    r=audit(model,{'x':x,'lambda':y},1e-4,dict(status='offline',seconds=0,time_limit=1))
    p,d,h=(r[s+'_ratio'] for s in ('primal','dual','comp'))
    return dict(objective=r['external_objective'],primal=p,dual=d,comp=h,
                within_tolerance=max(p,d,h)<=1 and r['positive_multiplier']==0,
                max_equality_error=abs(a[:e]@x-b[:e]).max(initial=0),
                dual_threshold=1e-4*(1+max(1,max(abs(c)),max(abs(q@x)),abs(a.T@y).max(initial=0))))

def test(name,phase):
    *m,x,y=get(name,phase)
    q,c,a,b,e,l,u,k=m
    def point(stage,z,w,base=None):
        row=dict(model=name,phase=phase,stage=stage,**measure(m,z,w))
        if base is not None:
            direction=z-base
            row.update(curvature=direction@(q@direction),equality_change=abs(a[:e]@direction).max(initial=0),
                       largest_change=max(abs(direction)),support=int(np.count_nonzero(direction)))
        return row
    yield point('original',x,y)
    pairs=product_face(m,x)
    if pairs is not None:
        i,j=pairs
        choice=rhs_choice(a,b,i,j)
        z=solve_face(m,i,j,choice)
        # Subtract the equality repair to isolate the null direction. Check
        # whether we can get to the opposite endpoint without leaving the box.
        f=l!=u
        f[np.where(choice,i,j)]=False
        v=z-x
        v[f]-=la.splu(a[:,f].tocsc()).solve(a@v)
        t=min(1.,((l-x)[v<0]/v[v<0]).min(initial=np.inf),
                   ((u-x)[v>0]/v[v>0]).min(initial=np.inf))
        yield dict(point('pure_exchange',x+t*v,y*0,x),unclipped_curvature=v@(q@v),
                   unclipped_slope=v@(q@x+c),fraction=t,null_error=max(abs(a@v)))
        yield point('product_face',np.clip(z,l,u),y*0,x)
        return
    trial={}
    probe(m,x,True,trial)
    if trial:
        yield point('unit_'+trial['kind'],trial['candidate'],y,x)
    if name not in misses or e!=len(b):return
    # A feasibility-restoring first step can increase the objective. Follow it
    # with two exact quadratic line searches over feasible segments.
    for step in range(3):
        g=q@x+c
        d=linprog(g,A_eq=a,b_eq=b,bounds=np.c_[l,u],method='highs-ipm')
        if not d.success:raise RuntimeError(d.message)
        v=d.x-x
        h=v@(q@v)
        t=1.
        if step:
            t=np.clip(-(g@v)/h,0.,1.) if h>0 else float(g@v+.5*h<0)
        z=x+t*v
        y=-d.eqlin.marginals
        yield point('linear_oracle_'+str(step+1),z,y,x)
        x=z

if __name__=='__main__':
    panel=[(name,phase) for name in misses for phase in ('coverage','retry')]
    with (OUT/'screen.csv').open() as f:
        panel.extend((r['model'],rows[r['model']]['phase']) for r in csv.DictReader(f)
                     if r['prior']=='KKT' and int(r['eq_downhill']))
    with (OUT/'replay.csv').open('w',newline='') as f:
        writer=None
        for name,phase in panel:
            for r in test(name,phase):
                if writer is None:
                    writer=csv.DictWriter(f,[*r,'curvature','equality_change','largest_change','support',
                                             'unclipped_curvature','unclipped_slope','fraction','null_error'])
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
