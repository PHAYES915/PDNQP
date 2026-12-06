"""Freeze one outer-solver comparison with its model and source checksums."""

import argparse
import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile

from outer_ab import ARMS, PANELS, REPEATS, ROOT, WATCHDOG_SLACK


def package(phase, destination):
    version = destination.name.removesuffix(".tgz")
    files = [ROOT / "CMakeLists.txt", *(ROOT / "src").glob("*.*"), *(ROOT / "include/pdnqp").glob("*.hpp"),
             *(ROOT / "tests").glob("*.cpp"), *(ROOT / "tests").glob("*.cu")]
    files += [ROOT / "benchmarks" / name for name in (
        "cutest107.csv", "models.py", "run_cutest.py", "work_budget.py", "configs/fixed-equalities.cfg",
        "crc/cuda_convergence.py", "crc/outer_ab.py", "crc/outer_ab.sbatch", "crc/package_outer_ab.py",
        "crc/solver_policy.py")]
    members = {p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in files}
    names = sorted({name for name, _, _, _ in PANELS[phase]})
    members["MODELS.sha256"] = "".join(
        f"{sha256((ROOT / 'benchmark-data' / (name + suffix)).read_bytes()).hexdigest()}  {name}{suffix}\n"
        for name in names for suffix in (".qp", ".meta.json")).encode()
    members["SHA256SUMS"] = "".join(f"{sha256(blob).hexdigest()}  {name}\n"
                                   for name, blob in sorted(members.items())).encode()
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, blob in sorted(members.items()):
                entry = tarfile.TarInfo(f"{version}/{name}")
                entry.size = len(blob)
                entry.mode = 0o755 if name.endswith(".sbatch") else 0o644
                tar.addfile(entry, BytesIO(blob))
    trials = len(ARMS[phase]) * REPEATS
    panel_budget = trials * sum(seconds + WATCHDOG_SLACK for _, _, seconds, _ in PANELS[phase])
    print(f"{trials * len(PANELS[phase])} trials, up to {panel_budget} seconds of trial walltime")
    print(sha256(destination.read_bytes()).hexdigest(), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PANELS)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.phase, args.destination)
