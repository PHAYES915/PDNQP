"""Join the three screens into one case-by-case index."""
from collections import Counter
from scan import OUT, csv, rows

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

screen=read('screen.csv')
proj={r['model']:r for r in read('projected.csv')}
trials=read('replay.csv')
assert len(screen)==len({r['model'] for r in screen})==107
assert len(proj)==43
results=[]
for r in screen:
    n=r['model']
    base=rows[n]
    p=proj.get(n,{})
    replay=[t for t in trials if t['model']==n and t['phase']==base['phase']]
    original=next((t for t in replay if t['stage']=='original'),None)
    status=r['prior']
    obj=float(base['objective']) if status in ['F','KKT'] else None
    limit=1e-8*max(1,abs(obj or 0))
    near=any(int(r['eq_'+k]) for k in ('empty','equal','weighted','circuit','coupled'))
    deep=bool(p.get('face_min_found') or p.get('eq_min_found'))
    drop=ok=method=''
    if status in ('PI','DI'):
        group='Preserve certificate'
    elif int(r['product_pairs']):
        assert float(r['product_ratio'])<=1.
        drop=obj
        method='Product face with '+('LP' if r['fallback'] else 'sparse LU')
        ok=True
        group='Product face'
    elif int(r['eq_downhill']):
        t=replay[-1]
        assert original and abs(float(original['objective'])-obj)<1e-6*max(1,abs(obj))
        ok=t['within_tolerance']=='True'
        drop=float(original['objective'])-float(t['objective'])
        method=t['stage']
        group=('Equality repair and line search' if method.startswith('linear') else
               'Descent within tolerance' if ok else 'Descent outside tolerance')
    elif float(p.get('face_drop') or 0)>limit:
        group='Projected descent'
        method='Active face projection'
        drop=p['face_drop']
        ok=p['face_numeric_ok']
    elif near or deep:
        group='Curvature only'
    else:
        group='No hit in sampled directions'
    results.append(dict(model=n,prior=status,finding=group,trial=method,
                        original_objective=obj,objective_decrease=drop,within_tolerance=ok,
                        short_direction=near,projected_direction=deep if p else ''))
with (OUT/'cases.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,list(results[0]))
    w.writeheader()
    w.writerows(results)
print(Counter(t['finding'] for t in results))
