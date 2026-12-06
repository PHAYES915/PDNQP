"""Run one frozen stage of the fusion and high-accuracy experiment designs."""

import json
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

from cuda_convergence import ROOT, build_solver
from models import digest, load_model
from run_cutest import attempts

SCREEN = ("A0ENDNDL", "A2ENSNDL", "A0NSDSDS", "A0NNDNIL")
HOLDOUTS = ("A2ENDNDL", "A5ENDNDL", "A5NSDSDL")
CONTROLS = ("HS44", "MPC16", "NCVXQP9", "NASH")
ARMS = {"control": (), "cadence": ("check_interval=24",), "penalty": ("sigma_init=180",),
        "combined": ("check_interval=24", "sigma_init=180")}


def confirm(solver, data, output, point, config, winner):
    seen = {digest(data / f"{name}.qp") for name in SCREEN}
    with (output / "attempts.jsonl").open("x", buffering=1) as log:
        for name in (*HOLDOUTS, *CONTROLS):
            path = data / f"{name}.qp"
            sha = digest(path)
            if sha in seen or sha != json.loads(path.with_suffix(".meta.json").read_text())["sha256"]:
                raise RuntimeError(f"unexpected model checksum for {name}")
            seen.add(sha)
            model = load_model(path)
            c, b, eq, lo, hi = (model[i] for i in (1, 3, 4, 5, 6))
            eligible = (len(c) >= 5000 and eq == len(b) and eq > 0
                        and len(c) > int((lo == hi).sum()) >= (len(c) + 1) // 2)
            if eligible != (name in HOLDOUTS):
                raise RuntimeError(f"unexpected tuning eligibility for {name}")
            for repeat in range(1, 4):
                for variant in ("control", winner) if repeat % 2 else (winner, "control"):
                    flags = ["--warm-context", "--set", "short_row_spmv=1"]
                    if eligible:
                        for setting in ARMS[variant]:
                            flags.extend(("--set", setting))
                    deadline = monotonic() + 45
                    for step in range(8):
                        limit = deadline - monotonic() - 2
                        if limit < 1:
                            break
                        point.unlink(missing_ok=True)
                        opts = SimpleNamespace(solver=solver, config=config if eligible else None,
                                               backend="cuda", time_limit=limit)
                        row, = attempts(opts, path, "high", model, point, start_step=step,
                                        stop_step=step + 1, wall_timeout=limit + 2, solver_options=flags)
                        print(json.dumps(dict(row, variant=variant, repeat=repeat, model_sha256=sha),
                                         allow_nan=False), file=log)
                        if (row["outcome"] != "F" or row["seconds"] is None
                                or row["status"] in ("time_limit", "numerical_error")):
                            break
            print(f"CONFIRM {name}", flush=True)


def main():
    stage, data, output, scratch, *extra = sys.argv[1:]
    data, output, scratch = (Path(p).resolve() for p in (data, output, scratch))
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
    if stage == "fusion":
        subprocess.run([sys.executable, ROOT / "benchmarks/crc/short_row_ab.py", ROOT,
                        ROOT / "benchmarks", data, output, scratch, "fusion"], check=True)
        return
    if stage not in ("screen", "confirm"):
        raise ValueError(f"unknown stage {stage}")
    solver = build_solver(scratch)
    config = output / "fixed-short-row.cfg"
    config.write_text((ROOT / "benchmarks/configs/fixed-equalities.cfg").read_text() + "\nshort_row_spmv=1\n")
    (output / "provenance.json").write_text(json.dumps(dict(stage=stage, solver=digest(solver),
                                                           selection=extra, arms=ARMS), indent=2))
    if stage == "screen":
        command = [sys.executable, ROOT / "benchmarks/work_budget.py", solver, data,
                   "--config", config, "--cases", *SCREEN, "--profiles", "high",
                   "--passes", "24000", "120000", "240000", "--seconds", "25",
                   "--output", output / "screen.jsonl"]
        for label, overrides in ARMS.items():
            if overrides:
                command.extend(("--variant", label, *overrides))
        subprocess.run(command, check=True)
    else:
        winner, = extra
        if winner not in ARMS or winner == "control":
            raise ValueError("confirmation requires a non-control arm frozen from screening")
        confirm(solver, data, output, scratch / "point.json", config, winner)
    (output / "finished.json").write_text('{"finished":true}\n')


if __name__ == "__main__":
    main()
