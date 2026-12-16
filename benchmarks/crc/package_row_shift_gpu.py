"""Freeze solver, checks, scripts and only the CUTEst exports needed by a panel."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

from row_shift_gpu import ROOT, model_for, schedule
from row_shift_followup import schedule as followup
from joint import PANELS as JOINT_PANELS, schedule as joint_trials
from audit_target import PANEL as AUDIT_PANEL
from review_panels import PANELS as REVIEW_PANELS
from fused_trial import PANELS as FUSION_PANELS, schedule as fusion_trials


def freeze(destination, panel, baseline=None):
    if panel == "curvature":
        from curvature import schedule as curvature_trials
        trials = list(curvature_trials())
    elif panel == "standard-sweep":
        from standard_sweep import inputs
        trials = inputs()
    elif panel == "exchange":
        from exchange import CASES
        trials = [dict(problem=name, tol=tol, arm=arm) for name, tol in CASES for arm in ("before", "after")]
    elif panel in FUSION_PANELS:
        trials = list(fusion_trials(panel))
    elif panel in JOINT_PANELS + (AUDIT_PANEL,) + REVIEW_PANELS:
        trials = list(joint_trials(panel))
        if sum(t["time_limit"] for t in trials) > 600:
            raise ValueError("Insufficient room for preparation and verification")
    else:
        trials = list(schedule("paired")) if panel == "paired" else list(followup(panel))
    models = {t["problem"] if isinstance(t, dict) else t[0] for t in trials}
    files = [ROOT / "CMakeLists.txt", ROOT / "THIRD_PARTY_NOTICES.txt",
             *(ROOT / "src").glob("*.cpp"), *(ROOT / "src").glob("*.cu"),
             *(ROOT / "src").glob("*.hpp"), *(ROOT / "include/pdnqp").glob("*.hpp"),
             *(ROOT / "tests").glob("*.cpp"), *(ROOT / "tests").glob("*.cu")]
    files += [ROOT / "benchmarks" / name for name in (
        "cutest107.csv", "models.py", "run_cutest.py", "work_budget.py", "outer_convergence.py",
        "configs/fixed-equalities.cfg", "configs/automatic-solver.cfg", "crc/solver_policy.py", "crc/experiment.json",
        "crc/row_shift_gpu.py", "crc/row_shift_followup.py", "crc/row_shift_gpu.sbatch",
        "crc/row_shift_worker.py", "crc/fused_trial.py", "crc/package_row_shift_gpu.py", "crc/joint.py",
        "crc/joint_report.py", "crc/joint_report.html", "crc/audit_target.py", "crc/review_panels.py")]
    entries = {p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in files}
    eigen = ROOT / "build/curvature/eigen-3.4.0.tar.gz"
    if eigen.is_file():
        entries[eigen.name] = eigen.read_bytes()
    if panel in ("standard-sweep", "curvature"):
        entries["benchmarks/crc/standard_sweep.py"] = (ROOT / "benchmarks/crc/standard_sweep.py").read_bytes()
    if panel == "curvature":
        if not baseline or eigen.name not in entries:
            raise ValueError("Provide --baseline pointing to frozen source and stage the Eigen archive")
        entries["benchmarks/crc/curvature.py"] = (ROOT / "benchmarks/crc/curvature.py").read_bytes()
        entries["benchmarks/curvature_audit.py"] = (ROOT / "benchmarks/curvature_audit.py").read_bytes()
        for p in [baseline / "CMakeLists.txt", *(baseline / "src").glob("*.*"),
                  *(baseline / "include/pdnqp").glob("*.hpp")]:
            if p.suffix in (".txt", ".cpp", ".cu", ".hpp"):
                entries["before/" + p.relative_to(baseline).as_posix()] = p.read_bytes()
    if panel == "exchange":
        import subprocess
        import zipfile
        data = subprocess.check_output(["git", "-C", str(baseline or ROOT), "archive", "--format=zip",
                                        "52a4e82", "CMakeLists.txt", "include", "src"])
        with zipfile.ZipFile(BytesIO(data)) as archive:
            entries.update(("before/" + n, archive.read(n)) for n in archive.namelist() if not n.endswith("/"))
        entries["benchmarks/crc/exchange.py"] = (ROOT / "benchmarks/crc/exchange.py").read_bytes()
    for name in sorted(models):
        path, _, _ = model_for(ROOT / "benchmark-data", name)
        for p in (path, path.with_suffix(".meta.json")):
            entries[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    entries["panels.json"] = json.dumps({panel: trials}, indent=2).encode()
    manifest = "".join(f"{sha256(b).hexdigest()}  {n}\n" for n, b in sorted(entries.items())).encode()
    entries["SHA256SUMS"] = manifest
    version = f"pdnqp-{panel}-{sha256(manifest).hexdigest()[:12]}"
    destination.mkdir(exist_ok=True, parents=True)
    path = destination / f"{version}.tgz"
    with path.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, blob in sorted(entries.items()):
                item = tarfile.TarInfo(f"{version}/{name}")
                item.size, item.mode = len(blob), 0o644
                archive.addfile(item, BytesIO(blob))
    digest = sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".tgz.sha256").write_bytes(f"{digest}  {path.name}\n".encode())
    print(path.name, len(trials), "trials", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--panel", choices=("curvature", "standard-sweep", "exchange", "paired", "followup", "kernels", *FUSION_PANELS, *JOINT_PANELS, AUDIT_PANEL,
                                            *REVIEW_PANELS), required=True)
    parser.add_argument("--baseline", type=Path, help="Git checkout containing the exchange reference")
    args = parser.parse_args()
    freeze(args.destination, args.panel, args.baseline)
