"""Freeze the A100 experiment sources and the checksums for the existing CRC data."""

import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
import tarfile

from equality_polish import CASES, ROOT


def package(destination):
    version = "equality-polish-v1"
    files = [ROOT / "CMakeLists.txt", *(ROOT / "src").glob("*.*"), *(ROOT / "include/pdnqp").glob("*.hpp"),
             *(ROOT / "tests").glob("*.cpp"), *(ROOT / "tests").glob("*.cu")]
    files += [ROOT / "benchmarks" / name for name in (
        "cutest107.csv", "models.py", "run_cutest.py", "work_budget.py", "configs/fixed-equalities.cfg",
        "crc/cuda_convergence.py", "crc/equality_polish.py", "crc/equality_polish.sbatch",
        "crc/equality_polish.md", "crc/package_equality_polish.py")]
    members = {p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in files}
    model_hashes = []
    for name in CASES:
        for suffix in (".qp", ".meta.json"):
            filename = name + suffix
            raw = (ROOT / "benchmark-data" / filename).read_bytes()
            model_hashes.append(f"{sha256(raw).hexdigest()}  {filename}\n")
    members["MODELS.sha256"] = "".join(model_hashes).encode()
    members["SHA256SUMS"] = "".join(f"{sha256(blob).hexdigest()}  {name}\n"
                                   for name, blob in sorted(members.items())).encode()
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, blob in sorted(members.items()):
                entry = tarfile.TarInfo(f"{version}/{name}")
                entry.size = len(blob)
                entry.mode = 0o755 if name.endswith(".sbatch") else 0o644
                tar.addfile(entry, BytesIO(blob))
    print(sha256(destination.read_bytes()).hexdigest(), destination)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
