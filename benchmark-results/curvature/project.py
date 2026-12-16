"""Follow up cases without a short descent move, using projected subspaces."""
from scan import OUT, get, rows, csv, np, sp, la
from replay import measure

def search(model,x,y,face):
    q,c,a,b,e,l,u,k=model
    free=l!=u
    h=a[:e]
    if face:
        free &= (x-l>1e-7)&(u-x>1e-7)
        h=a[np.r_[np.ones(e,dtype=bool),a[e:]@x-b[e:]<=1e-7]]
    mat=h[:,free].tocsr()
    norm=np.sqrt(mat.power(2).sum(axis=1).A1)
    mat=sp.diags(1/np.maximum(norm,1e-30))@mat
    n=mat.shape[1]
    if not n:return {}
    # An approximate projector is used only to generate candidates. Check
    # every retained direction again on the original, unscaled rows.
    m=mat.shape[0]
    factor=la.splu(sp.bmat([[sp.eye(n),mat.T],[mat,-1e-10*sp.eye(m)]],format='csc'))
    r=q[free][:,free]
    rng=np.random.default_rng(491)
    v=rng.normal(size=(n,min(24,n)))
    v=np.column_stack((v,r@v))
    for _ in range(4):
        v=factor.solve(np.vstack([v,np.zeros((m,v.shape[1]))]))[:n]
    u0,s,_=np.linalg.svd(v,full_matrices=False)
    u0=u0[:,s>1e-8*max(1,s[0])]
    if not u0.shape[1]:return {}
    eig,z=np.linalg.eigh(u0.T@(r@u0))
    best=0.
    result={}
    for j in np.flatnonzero(eig<-1e-10):
        d=np.zeros(len(c))
        d[free]=u0@z[:,j]
        error=abs(h@d).max(initial=0)
        if error>1e-9:continue
        if not result:result=dict(min_found=eig[j],row_error=error,drop=0.)
        for w in [d,-d]:
            step=min(1.,(np.maximum(0,u-x)[w>0]/w[w>0]).min(initial=np.inf),
                     (np.minimum(0,l-x)[w<0]/w[w<0]).min(initial=np.inf))
            if len(b)>e:
                az=a[e:]@w
                mask=az<-1e-10
                step=min(step,(np.minimum(0,b[e:]-a[e:]@x)[mask]/az[mask]).min(initial=np.inf))
            t=x+step*w
            change=-step*(w@(q@x+c)+.5*step*eig[j])
            if change>best:
                best=change
                check=measure(model,t,y)
                result.update(drop=best,step=step,numeric_ok=check['within_tolerance'])
    return result

def run(n):
    *m,x,y=get(n)
    row=dict(model=n)
    for face in [False,True]:
        info=search(m,x,y,face)
        for key in ['min_found','row_error','drop','step','numeric_ok']:
            row[('face_' if face else 'eq_')+key]=info.get(key,'')
    return row

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    names=[r['model'] for r in csv.DictReader((OUT/'screen.csv').open())
           if r['prior']=='KKT' and not int(r['eq_downhill']) and not int(r['product_pairs'])]
    with ProcessPoolExecutor(3) as pool,(OUT/'projected.csv').open('w',newline='') as f:
        for i,row in enumerate(pool.map(run,names)):
            if not i:
                w=csv.DictWriter(f,list(row))
                w.writeheader()
            w.writerow(row)
            f.flush()
