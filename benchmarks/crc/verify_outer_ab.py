"""Verify CRC accounting, completed trials, and saved CUTEst solutions on the workstation."""

import argparse
from collections import defaultdict
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from outer_ab import PANELS, ARMS, REPEATS
from models import digest, load_model
from run_cutest import PROFILES, certificate, kkt


def verify(source, data):
    with tarfile.open(source, "r:gz") as tar:
        def read(path):
            with tar.extractfile(path) as entry:
                return entry.read()

        job, = [re.fullmatch(r"results-(\d+)/provenance\.json", name)[1] for name in tar.getnames()
                if re.fullmatch(r"results-\d+/provenance\.json", name)]
        root = f"results-{job}"
        provenance = json.loads(read(f"{root}/provenance.json"))
        phase = provenance["phase"]
        if provenance["job_id"] != job or read("submission.txt").decode().strip() != f"{job};gpu":
            raise ValueError("Slurm receipt and provenance disagree")
        if provenance["repeats"] != REPEATS or provenance["panel"] != [list(c) for c in PANELS[phase]]:
            raise ValueError("unexpected trial schedule")
        if provenance["arms"] != {arm: list(settings) for arm, settings in ARMS[phase].items()}:
            raise ValueError("unexpected solver settings")

        final = defaultdict(dict)
        for line in read(f"{root}/attempts.jsonl").splitlines():
            row = json.loads(line)
            key = (row["problem"], row["profile"], row["arm"])
            repeat = row["repeat"]
            previous = final[key].get(repeat)
            if row["attempt"] != (previous["attempt"] + 1 if previous else 1):
                raise ValueError(f"missing calibration record on {key}/{repeat}")
            final[key][repeat] = row
        expected = {(name, profile, arm) for name, profile, _, _ in PANELS[phase] for arm in ARMS[phase]}
        summary = {(r["problem"], r["profile"], r["arm"]): r for r in json.loads(read(f"{root}/summary.json"))}
        finished = json.loads(read(f"{root}/finished.json"))
        if (set(final) != expected or set(summary) != expected or
                finished != {"finished": True, "trials": len(expected) * REPEATS}):
            raise ValueError("incomplete results")

        points = 0
        models = {}
        for key, rows in final.items():
            name, profile, _ = key
            if set(rows) != set(range(1, REPEATS + 1)):
                raise ValueError(f"incomplete repeats on {key}")
            accepted = [row for _, row in sorted(rows.items()) if row["outcome"] != "F"]
            if len(accepted) != summary[key]["accepted"] or summary[key]["trials"] != REPEATS:
                raise ValueError(f"summary disagrees with attempts on {key}")
            if not accepted:
                continue
            if name not in models:
                qp = data / f"{name}.qp"
                if digest(qp) != provenance["model_sha256"][name]:
                    raise ValueError(f"model checksum disagrees on {name}")
                models[name] = load_model(qp)
            row = accepted[0]
            point = json.loads(gzip.decompress(read(f"{root}/points/{'-'.join(key)}.json.gz")))
            tol = PROFILES[profile][0]
            if row["outcome"] in ("PI", "DI"):
                valid = certificate(models[name], row["status"], np.asarray(point["certificate"]), min(1e-7, tol))
            else:
                valid, _, _ = kkt(models[name], np.asarray(point["x"]), np.asarray(point["lambda"]), tol)
            if not valid:
                raise ValueError(f"independent acceptance failed on {key}")
            points += 1

        job_id, state, elapsed, exit_code, resources = read(f"accounting-{job}.psv").decode().strip().split("|")
        if (job_id, state, exit_code) != (job, "COMPLETED", "0:0"):
            raise ValueError("Slurm did not record a successful terminal state")
        bill_rate = Decimal(dict(pair.split("=") for pair in resources.split(","))["billing"])
        charged = bill_rate * Decimal(elapsed) / 3600
        return dict(job=job, phase=phase, trials=finished["trials"], independently_checked=points,
                    seconds=int(elapsed), estimated_charge_su=float(charged), sha256=digest(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.data), indent=2))
