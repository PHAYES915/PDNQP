"""Frozen CPU diagnostics at a common pass and elapsed limit. No retries."""
from pathlib import Path
import csv
import json
import subprocess
import sys
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from models import load_model,digest
from curvature_audit import absolute_kkt
sys.path.insert(0,str(Path(__file__).parent / "crc"))
from row_shift_followup import audit
from curvature import TARGETS, CONTROLS

WORK = Path("build/curvature/ablation")
OUT = Path("benchmark-results/curvature")
ARMS = ("off","legacy","exchange","linear","endpoint","refit","product")
DISABLE = set("equality_face_polish_steps equality_dual_polish_steps equality_dual_projection_sweeps "
              "feasibility_polish_sweeps multiplier_fit_sweeps multiplier_fit_stall_checks active_set_fit "
              "repair_slack_multipliers joint_polish_steps original_equality_audit restoration_refit_sweeps "
              "certificate_polish_steps certificate_affine_polish_steps stalled_slack_clear".split())


def run(arg):
    path,arm,limit,cap = arg
    model = load_model(path)
    name = path.stem
    exe = WORK / (("legacy" if arm=="off" else arm)+".exe")
    point = WORK / (name+"_"+arm+".json")
    args = [exe,path,"--backend","cpu","--config","benchmarks/configs/automatic-solver.cfg",
            "--set","abs_tol=1e-4","--set","rel_tol=1e-4","--set",f"time_limit={limit}",
            "--set",f"kkt_pass_limit={cap}"]
    if arm=="off":
        lines = subprocess.check_output([*args,"--effective-settings"],text=True).splitlines()
        cfg = point.with_suffix(".cfg")
        cfg.write_text("\n".join(k+"=0" if (k:=line.split("=")[0]) in DISABLE else line for line in lines)+"\n")
        args = [exe,path,"--backend","cpu","--config",cfg]
    start = perf_counter()
    r = json.loads(subprocess.check_output([*args,"--solution",point],timeout=limit+15))
    elapsed = perf_counter()-start
    x = json.loads(point.read_bytes())
    external = audit(model,x,1e-4,dict(r,time_limit=limit))
    return dict(model=name,arm=arm,model_hash=digest(path),binary=digest(exe),
                time_limit=limit,pass_limit=cap,wall=elapsed,standard=external['strict'],
                **{k:r[k] for k in ('status','seconds','kkt_passes','completed_outer_updates',
                                    'equality_acceptance','linear_attempts','sparse_solves','product_attempts',
                                    'curvature_attempts','curvature_moves','curvature_refits')},
                **absolute_kkt(model,x))


if __name__=="__main__":
    holdout = "--holdout" in sys.argv
    arms = ("exchange","product") if holdout else ARMS
    paths = (sorted(Path("build/curvature/holdout").glob("*.qp")) if holdout else
             [Path("benchmark-data",name+".qp") for name in TARGETS+CONTROLS])
    # Rotate run order by model. Process distinct cases concurrently for diagnostics.
    jobs = [(p,arms[(j+i)%len(arms)], 5 if holdout else 10, 35000)
            for j in range(len(arms)) for i,p in enumerate(paths)]
    with ThreadPoolExecutor(3) as pool,(OUT/("holdout.csv" if holdout else "ablation.csv")).open("w",newline="") as f:
        for i,row in enumerate(pool.map(run,jobs)):
            if i==0:
                w=csv.DictWriter(f,list(row))
                w.writeheader()
            w.writerow(row)
            f.flush()
    print("Completed",len(jobs),"trials")
