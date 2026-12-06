"""Verify the retrieved result archive against the local, frozen CUTEst models."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import tarfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import digest, load_model, manifest
from run_cutest import certificate, kkt


def verify(archive, data):
    with tarfile.open(archive) as tar:
        roots = [Path(m.name).parent.as_posix() for m in tar if Path(m.name).name == "finished.json"]
        if len(roots) != 1:
            raise ValueError("expected one finished experiment")
        root, = roots

        def read(name):
            return tar.extractfile(f"{root}/{name}").read()

        prov = json.loads(read("provenance.json"))
        summary = json.loads(read("summary.json"))
        finish = json.loads(read("finished.json"))
        groups = defaultdict(list)
        for line in read("attempts.jsonl").splitlines():
            row = json.loads(line)
            groups[row["problem"], row["arm"], row["repeat"]].append(row)
        if not finish["finished"] or len(groups) != finish["groups"] or set(summary) != set(prov["cases"]):
            raise ValueError("incomplete experiment")
        ref = manifest()
        verified = []
        for name, arms in summary.items():
            path = data / f"{name}.qp"
            if digest(path) != prov["inputs"][name]:
                raise ValueError(f"local model differs on {name}")
            model = load_model(path)
            for arm, info in arms.items():
                finals = []
                for rep in range(1, prov["repeats"] + 1):
                    attempts = groups[name, arm, rep]
                    final = attempts[-1]
                    if abs(sum(r["seconds"] for r in attempts) - final["total_solver_seconds"]) > 1e-8:
                        raise ValueError(f"calibration time mismatch on {name}/{arm}")
                    if final["outcome"] != "F" and (final["outcome"] != ref[name]["high_status"]
                            or "cutoff_point_passes" in final or final["total_solver_seconds"] >= prov["seconds"]):
                        raise ValueError(f"invalid accepted classification or time on {name}/{arm}")
                    finals.append(final)
                wins = [r for r in finals if r["outcome"] != "F"]
                if len(wins) != info["accepted"] or (wins and median(
                        r["total_solver_seconds"] for r in wins) != info["median_total_seconds"]):
                    raise ValueError(f"summary mismatch on {name}/{arm}")
                first = finals[0]
                if first["outcome"] == "F":
                    continue
                point = json.loads(gzip.decompress(read(f"points/{name}-{arm}.json.gz")))
                if first["outcome"] == "KKT":
                    x = np.asarray(point["x"])
                    valid, rp, rd = kkt(model, x, np.asarray(point["lambda"]), prov["external_tolerance"])
                    Q, c, *_, constant = model
                    obj = constant + x @ (0.5 * (Q @ x) + c)
                    if not np.allclose([rp, rd, obj], [first["primal"], first["stationarity"],
                                                      first["objective"]], rtol=1e-8, atol=1e-11):
                        raise ValueError(f"residual or objective mismatch on {name}/{arm}")
                else:
                    valid = certificate(model, first["status"], np.asarray(point["certificate"]), 1e-7)
                if not valid:
                    raise ValueError(f"saved point failed verification on {name}/{arm}")
                verified.append([name, arm, first["outcome"]])
        return dict(groups=len(groups), saved_points=len(verified), checked=verified, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.data), indent=2))
