"""Local MinGW study. Reuse the Release objects, replacing one translation unit at a time.
No conditional code or ablation options enter the solver. Run from the project root.
"""
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from models import digest

ROOT = Path("build/curvature")
OUT = ROOT / "ablation"
OUT.mkdir(exist_ok=True)
CPU = ROOT / "cpu"
FLAGS = ["g++", "-O3", "-DNDEBUG", "-std=gnu++17", "-Isrc", "-Iinclude"]


def variant(name, unit, edits):
    src = Path("src", unit + ".cpp").read_text()
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError("Review the ablation for changed source " + old)
        src = src.replace(old, new)
    path = OUT / (name + ".cpp")
    path.write_text(src)
    subprocess.run([*FLAGS, "-c", str(path), "-o", str(path.with_suffix(".o"))], check=True)


def build():
    no_product = [("if (product_face(full,", "if (false && product_face(full,")]
    no_linear = [("const bool persistent = ", "const bool persistent = false && "),
                 ("refine_saturated_point(full,", "if (false) refine_saturated_point(full,")]
    no_exchange = [("if (try_exchange_face(full,", "if (false && try_exchange_face(full,")]
    no_curvature = [("curvature_refit(p,", "false && curvature_refit(p,")]
    no_lp = [("linear_restoration(p,", "false && linear_restoration(p,")]
    no_refit = [("++stats.curvature_refits;", """
            Residuals raw=evaluate(p,candidate.x,candidate.lambda);
            bool valid=raw.passes(s) && raw.primal<=s.target(initial.primal_scale) &&
                       raw.stationarity<=s.target(initial.dual_scale);
            for(int i=p.equalities;i<p.A.rows;++i)
                valid &= candidate.lambda[i]<=0 &&
                    std::min(-candidate.lambda[i],relative_slack(ax[i],p.b[i]))<=s.abs_tol+s.rel_tol;
            if(valid && !budget.expired()){
                trial=std::move(candidate);
                stats.residuals=raw;
                return true;
            }
            continue;
        """)]
    jobs = [("legacy", "outer_solver", no_product+no_linear+no_exchange),
            ("exchange","outer_solver",no_product+no_linear),
            ("preproduct","outer_solver",no_product),
            ("legacy_fit","polish",no_curvature+no_lp),
            ("linear_fit","polish",no_curvature),
            ("endpoint","curvature",no_refit)]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda job: variant(*job), jobs))
    for name, objects in {"legacy":["legacy","legacy_fit"],"exchange":["exchange","legacy_fit"],
                          "linear":["preproduct","linear_fit"], "endpoint":["preproduct","endpoint"],
                          "refit":["preproduct"],"product":[]}.items():
        exe = OUT / (name+".exe")
        subprocess.run([*FLAGS, CPU / "CMakeFiles/pdnqp-solve.dir/src/main.cpp.obj",
                        *(OUT/(s+".o") for s in objects),CPU/"libpdnqp.a","-o",exe],check=True)
        print(exe,digest(exe))


if __name__=="__main__":
    build()
