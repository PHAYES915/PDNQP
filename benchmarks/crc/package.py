"""Freeze and verify the portable experiment, including all 107 input files."""
import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile

from control import HERE, ROOT, SPEC, sha


def members():
    with (ROOT/"benchmarks/cutest107.csv").open() as f:
        cases = list(csv.DictReader(f))
    if len({r["problem"] for r in cases}) != 107 or len(cases) != 107:
        raise ValueError("expected the 107 unique CUTEst cases")
    paths = [ROOT/name for name in ("CMakeLists.txt","README.md","THIRD_PARTY_NOTICES.txt",".clang-format")]
    for directory, suffixes in {"src":{".cpp",".cu",".hpp"}, "include":{".hpp"}, "tests":{".cpp",".cu"},
                                "examples":{".qp"}, "benchmarks":{".py",".csv",".json",".md",".sbatch",".cfg"}}.items():
        paths.extend(p for p in (ROOT/directory).rglob("*") if p.is_file() and p.suffix in suffixes)
    paths.append(ROOT/"benchmark-data/LICENSE.txt")
    for r in cases:
        stem = ROOT/"benchmark-data"/r["problem"]
        paths.extend([stem.with_suffix(".qp"), stem.with_suffix(".meta.json")])
    for group in ("cpu-cutest","cpu-large","cpu-diagnostic-standard","cpu-diagnostic-high"):
        paths.extend(ROOT/"benchmark-results"/group/f for f in ("attempts.csv","cases.csv","summary.json"))
    return sorted(paths, key=lambda p:p.relative_to(ROOT).as_posix())


def archive_member(name, length):
    t = tarfile.TarInfo(SPEC["version"]+"/"+name)
    t.size = length
    t.mode = 0o755 if name.endswith(".sbatch") else 0o644
    t.mtime = 0
    return t


def verify(archive):
    found = {}
    prefix = SPEC["version"]+"/"
    manifest_name = "benchmarks/crc/SHA256SUMS"
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.startswith(prefix):
                raise ValueError("unexpected member: "+entry.name)
            name = entry.name[len(prefix):]
            if name in found or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unexpected or duplicate path: "+entry.name)
            stream=tar.extractfile(entry)
            if name == manifest_name:
                frozen=stream.read()
                found[name]=hashlib.sha256(frozen).hexdigest()
            else:
                # A streaming tar reader does not implement readinto on every Python version.
                digest=hashlib.sha256()
                for block in iter(lambda:stream.read(1<<20), b""):
                    digest.update(block)
                found[name]=digest.hexdigest()
    if manifest_name not in found:
        raise ValueError("missing release manifest")
    found.pop(manifest_name)
    expected = {name:checksum for checksum,name in (line.split("  ",1) for line in frozen.decode().splitlines())}
    if found != expected:
        raise ValueError("archive member checksums do not match the release manifest")
    models = {name.rsplit("/",1)[1][:-3]:value for name,value in found.items()
              if name.startswith("benchmark-data/") and name.endswith(".qp")}
    series = "\n".join(f"{name} {models[name]}" for name in sorted(models))
    if len(models)!=107 or hashlib.sha256(series.encode()).hexdigest()!=SPEC["model_set_sha256"]:
        raise ValueError("wrong benchmark dataset")
    return len(found)+1


def package(archive):
    paths = members()
    contents = "".join(f"{sha(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in paths).encode()
    sums = HERE/"SHA256SUMS"
    if sums.exists() and sums.read_bytes()!=contents and archive.exists():
        raise ValueError("release already exists with different inputs; use a new experiment version")
    if not archive.exists():
        with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as out:
            temp=Path(out.name)
        try:
            with temp.open("wb") as out, gzip.GzipFile(fileobj=out,filename="",mode="wb",mtime=0,compresslevel=6) as gz:
                with tarfile.open(fileobj=gz, mode="w|") as tar:
                    for p in paths:
                        with p.open("rb") as f:
                            tar.addfile(archive_member(p.relative_to(ROOT).as_posix(),p.stat().st_size),f)
                    tar.addfile(archive_member(sums.relative_to(ROOT).as_posix(),len(contents)),io.BytesIO(contents))
            verify(temp)
            os.replace(temp,archive)
        finally:
            temp.unlink(missing_ok=True)
    else:
        verify(archive)
        with tarfile.open(archive) as tar:
            if tar.extractfile(SPEC["version"]+"/benchmarks/crc/SHA256SUMS").read()!=contents:
                raise ValueError("archive contains a different release")
    sums.write_bytes(contents)
    archive.with_suffix(archive.suffix+".sha256").write_bytes((sha(archive)+"  "+archive.name+"\n").encode())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("archive",nargs="?",type=Path,default=ROOT/("pdnqp-"+SPEC["version"]+".tar.gz"))
    args=parser.parse_args()
    if not args.verify:
        package(args.archive)
    count=verify(args.archive)
    print(f"{args.archive.name}: {count} verified members, 107 CUTEst models, SHA-256 {sha(args.archive)}")
