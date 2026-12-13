"""Screen PDNQP settings at equal sparse-work budgets on frozen CUTEst inputs."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from models import digest, load_model, manifest
from run_cutest import PROFILES, certificate, kkt


def probe(solver, path, model, point, backend, tol, passes, seconds, config, overrides, *,
          warm_context=False, trace=None):
    cmd = [str(solver), str(path), "--backend", backend]
    if warm_context:
        cmd.append("--warm-context")
    if trace is not None:
        cmd += ["--trace", str(trace)]
    if config:
        cmd += ["--config", str(config)]
    for value in (*overrides, f"abs_tol={tol}", f"rel_tol={tol}",
                  f"kkt_pass_limit={passes}", f"time_limit={seconds}"):
        cmd += ["--set", value]
    point.unlink(missing_ok=True)
    try:
        run = subprocess.run(cmd + ["--solution", str(point)], capture_output=True, text=True,
                             check=True, timeout=seconds + 15)
    except subprocess.TimeoutExpired:
        return {"status": "watchdog", "outcome": "F"}
    result = json.loads(run.stdout)
    if not point.is_file():
        raise RuntimeError(f"{path.name} returned no solution file")
    data = json.loads(point.read_text())
    status = result["status"]
    if status in ("primal_infeasible", "dual_infeasible"):
        direction = np.asarray(data["certificate"], dtype=float)
        valid = certificate(model, status, direction, min(1e-7, tol))
        outcome = {"primal_infeasible": "PI", "dual_infeasible": "DI"}[status] if valid else "F"
    else:
        x = np.asarray(data["x"], dtype=float)
        valid, primal, stationarity = kkt(model, x, np.asarray(data["lambda"], dtype=float), tol)
        outcome = "KKT" if valid and status == "stationary" else "F"
        result["checked_point"] = bool(valid)
        result["checked_primal"] = float(primal) if math.isfinite(primal) else None
        result["checked_stationarity"] = float(stationarity) if math.isfinite(stationarity) else None
        if outcome == "KKT":
            Q, c = model[:2]
            result["checked_objective"] = float(model[-1] + x @ (0.5 * (Q @ x) + c))
        # Use the independent residuals and the solver's original-coordinate
        # scales for diagnostics. Only kkt() decides acceptance.
        scales = result["primal_scale"], result["dual_scale"]
        score = None
        if all(v is not None and math.isfinite(v) and v >= 1 for v in scales):
            error = max(primal / (1 + scales[0]), stationarity / (1 + scales[1]))
            if math.isfinite(error / tol):
                score = error / tol
        result["tolerance_multiple"] = score
    result["outcome"] = outcome if result["seconds"] < seconds else "F"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--cases", nargs="+", required=True, choices=manifest())
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["standard"])
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--passes", type=int, nargs="+", required=True)
    parser.add_argument("--seconds", type=float, required=True, help="safety timeout per solve")
    parser.add_argument("--repeats", type=int, default=1, help="paired repeats in alternating variant order")
    parser.add_argument("--variant", action="append", nargs="+", default=[],
                        metavar="NAME_OR_SETTING", help="name followed by one or more key=value overrides")
    parser.add_argument("--output", type=Path, required=True, help="new JSON Lines result file")
    args = parser.parse_args()
    if min(args.passes) <= 0 or not (args.seconds > 0 and math.isfinite(args.seconds)):
        parser.error("passes and seconds must be positive and finite")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if not args.solver.is_file() or (args.config and not args.config.is_file()):
        parser.error("solver or config file is missing")
    variants = {"baseline": []}
    for label, *settings in args.variant:
        if label in variants or not settings or any("=" not in value for value in settings):
            parser.error("variants need a unique name and key=value overrides")
        variants[label] = settings

    ref = manifest()
    solver = args.solver.resolve()
    solver_sha256 = digest(solver)
    config_sha256 = digest(args.config) if args.config else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", buffering=1) as output, tempfile.TemporaryDirectory() as tmp:
        point = Path(tmp) / "point.json"
        for name in args.cases:
            path = args.data / f"{name}.qp"
            model_sha256 = digest(path)
            meta = json.loads(path.with_suffix(".meta.json").read_text())
            if model_sha256 != meta["sha256"]:
                raise RuntimeError(f"CUTEst input digest changed for {name}")
            model = load_model(path)
            for profile in args.profiles:
                tol = PROFILES[profile][0]
                for passes in args.passes:
                    for repeat in range(1, args.repeats + 1):
                        order = variants if repeat % 2 else reversed(variants)
                        for label in order:
                            settings = variants[label]
                            result = probe(solver, path, model, point, args.backend, tol, passes,
                                           args.seconds, args.config, settings)
                            result.update(problem=name, profile=profile, variant=label, overrides=settings,
                                          repeat=repeat, pass_budget=passes,
                                          paper_outcome=ref[name][profile + "_status"],
                                          paper_seconds=float(ref[name][profile + "_seconds"]),
                                          solver_sha256=solver_sha256, config_sha256=config_sha256,
                                          model_sha256=model_sha256)
                            print(json.dumps(result, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
