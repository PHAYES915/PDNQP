"""Frozen standard-accuracy comparisons for the Dec 13 solver audit."""
import csv
import json
from pathlib import Path
from statistics import median

PANEL = "audit-target"
# Model, passes, seconds, extra diagnostic. The same caps apply to every arm.
CASES = (
    ("STNQP1", 60000, 3, None),
    ("NCVXQP8", 150000, 8, "no_restore"),
    ("QPNBLEND", 150000, 8, None),
    ("MPC3", 500000, 32, "short_fit"),
    ("SOSQP2", 120000, 6, None),
    ("CLEUVEN3", 140000, 12, "early_tightening"),
    ("QPNBOEI2", 150000, 9, None),
    ("LEUVEN7", 150000, 9, "aggressive"),
)
TARGETS = ("NCVXQP8", "MPC3", "CLEUVEN3")


def schedule():
    for i, (problem, passes, seconds, extra) in enumerate(CASES):
        pair = ["previous", "candidate"]
        if i % 2:
            pair.reverse()
        trace = list(reversed(pair))
        if extra:
            trace.insert(1, extra)
        for phase, arms in (("trace", trace), ("time", pair + pair[::-1])):
            for j, arm in enumerate(arms):
                yield dict(problem=problem, profile="standard", arm=arm, phase=phase,
                           repeat=1 + arms[:j].count(arm), pass_cap=passes,
                           time_limit=seconds, interval=8 if phase == "trace" else 0)


def branch(model):
    a, eq = model[2], model[4]
    if not a.shape[0]:
        return "bounds"
    if eq == a.shape[0]:
        return "equality"
    if not eq:
        return "inequality"
    return "dense_mixed" if a.nnz > 32 * a.shape[0] else "sparse_mixed"


def settings(model, trial, previous):
    """Frozen December 13 reference for old logs and independent comparisons."""
    if trial["arm"] == "previous":
        return previous
    # Structural choices only. The named diagnostic arms explicitly remove
    # one treatment or test the dense policy on an inequality-only control.
    flags = dict(x.split("=", 1) for x in previous)
    policy = branch(model)
    flags.update(stall_eligibility=1, original_feasibility_guard=1, stop_check_interval=8)
    if policy == "equality":
        if trial["arm"] != "no_restore":
            flags.update(feasibility_polish_sweeps=8192)
    elif policy != "bounds":
        flags.update(original_complementarity=1, repair_slack_multipliers=1, active_set_fit=1)
        if trial["arm"] == "aggressive" or policy == "dense_mixed":
            flags.update(multiplier_fit_stall_checks=2, stalled_slack_clear=1,
                         uniform_penalty_growth=1, penalty_growth=2, step_recovery=0.05)
            if trial["arm"] != "early_tightening":
                flags.update(inner_tolerance_update_interval=3)
        elif policy == "sparse_mixed":
            flags.update(penalty_stall_window=32, consistent_dual_start=1, step_recovery=0.01,
                         feasibility_forcing_fraction=0.05, tighten_on_center_move=1)
            if trial["arm"] != "short_fit":
                flags.update(multiplier_fit_sweeps=256)
    return [f"{key}={value}" for key, value in flags.items()]


# Diagnostic interventions on the C++ candidate. The reference above stays
# independent so a change in the resolver cannot change both comparison arms.
INTERVENTIONS = {
    "candidate": {},
    "no_restore": dict(feasibility_polish_sweeps=0),
    "early_tightening": dict(inner_tolerance_update_interval=1),
    "short_fit": dict(multiplier_fit_sweeps=32),
    "aggressive": dict(multiplier_fit_stall_checks=2, stalled_slack_clear=1, uniform_penalty_growth=1,
                       penalty_growth=2, step_recovery=0.05, inner_tolerance_update_interval=3),
}


def report(folder):
    from models import manifest
    reference = manifest()
    rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
    if len(rows) != len(list(schedule())):
        raise ValueError("Incomplete audit")
    table = []
    for name, *_ in CASES:
        record = dict(problem=name, role="target" if name in TARGETS else "control",
                      published_objective=float(reference[name]["standard_objective"]))
        for arm in ("previous", "candidate"):
            group = [r for r in rows if r["problem"] == name and r["arm"] == arm]
            timed = [r for r in group if r["phase"] == "time"]
            if len(timed) != 2 or len(group) != 3:
                raise ValueError("Incomplete pair")
            record[arm + "_passes_checks"] = all(r["strict"] and r["verified"] == "KKT" for r in timed)
            record[arm + "_trace_verified"] = group[0]["verified"]
            record[arm + "_identical_points"] = len({r["point_sha256"] for r in group}) == 1
            for k in ("seconds", "kkt_passes", "completed_outer_updates", "penalty_updates",
                      "equilibrations", "multiplier_fit_sweeps", "feasibility_sweeps", "slack_clears",
                      "slack_reactivations", "primal_ratio", "dual_ratio", "comp_ratio", "external_objective"):
                record[arm + "_" + k] = median(r[k] for r in timed) if all(k in r for r in timed) else None
            record[arm + "_passes_per_update"] = median(r["kkt_passes"] / max(r["completed_outer_updates"], 1)
                                                        for r in timed)
        a, b = record["previous_passes_checks"], record["candidate_passes_checks"]
        record["comparison"] = "both" if a and b else "lost" if a else "gained" if b else "neither"
        if a and b:
            record["time_ratio"] = record["candidate_seconds"] / max(1e-12, record["previous_seconds"])
            record["objective_delta"] = record["candidate_external_objective"] - record["previous_external_objective"]
        table.append(record)
    with (folder / "comparisons.csv").open("x", newline="") as f:
        csvout = csv.DictWriter(f, list(dict.fromkeys(k for row in table for k in row)))
        csvout.writeheader()
        csvout.writerows(table)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    report(Path(sys.argv[1]))
