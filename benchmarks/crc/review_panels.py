"""Paired follow-up screens. No access to the scheduler or the original job."""
import csv
import json
import math
from pathlib import Path

import audit_target

PANELS = tuple("review-" + x for x in ("core", "siblings", "high", "cadence", "penalties", "inner", "polish",
                                       "restore"))
LOCAL = tuple("cpu-" + x for x in PANELS) + ("cpu-review-extended-high",)
TARGETS = audit_target.TARGETS
CONTROLS = tuple(n for n, *_ in audit_target.CASES if n not in TARGETS)
SIBLINGS = (tuple(f"MPC{i}" for i in range(1, 17) if i != 3) +
            tuple(f"LEUVEN{i}" for i in range(2, 7)) +
            tuple(f"CLEUVEN{i}" for i in range(4, 7)) + ("NCVXQP7", "NCVXQP9"))
BASE = {n: (p, s) for n, p, s, _ in audit_target.CASES}
# These are changes from the frozen audit candidate. A cadence-only
# comparison instead starts from the old joint policy.
OVERRIDES = {
    "balance": dict(balance_penalty_growth=1),
    "give_back": dict(penalty_decrease_budget=3),
    "batch": dict(stalled_row_batch=1),
    "pass_window": dict(penalty_stall_passes=4096),
    "both_windows": dict(stalled_row_batch=1, penalty_stall_passes=4096),
    "fit_gate": dict(multiplier_fit_ratio=4),
    "fit_stop": dict(multiplier_fit_stall_checks=3),
    "column_mass": dict(scaled_primal_mass=1),
    "warp_mass": dict(warp_mass=1),
    "keep_weight": dict(persist_primal_weight=1),
    "min_epoch": dict(min_weight_epoch=16),
    "expand": dict(step_expansion_cap=4),
    "anderson": dict(anderson_residual_limit=1),
    "shared": dict(polish_pass_fraction=0.1),
    "joint_face": dict(polish_pass_fraction=0.1, joint_polish_steps=128),
    "joint_quarter": dict(polish_pass_fraction=0.25, joint_polish_steps=128),
    "hold": dict(equality_growth_hold=1),
    "no_polish": dict(repair_slack_multipliers=0, multiplier_fit_sweeps=0, feasibility_polish_sweeps=0,
                      equality_dual_projection_sweeps=0, equality_dual_polish_steps=0, original_equality_audit=0,
                      equality_face_polish_steps=0, stalled_slack_clear=0),
}


def settings(model, trial, previous, resolved=None):
    arm = trial["arm"]
    if arm == "previous":
        return previous
    if arm == "infrastructure":
        flags = dict(k.split("=", 1) for k in previous)
        flags["stop_check_interval"] = 8
    else:
        if resolved is None:
            frozen = audit_target.settings(model, dict(trial, arm="candidate"), previous)
            flags = dict(k.split("=", 1) for k in frozen)
        else:
            flags = dict(resolved)
        if arm.startswith("cadence_"):
            flags["stop_check_interval"] = int(arm.split("_")[1])
        elif arm == "dual_start":
            flags["consistent_dual_start"] = 1 - int(flags.get("consistent_dual_start", 0))
        elif arm == "forcing":
            enabled = not int(flags.get("tighten_on_center_move", 0))
            flags.update(tighten_on_center_move=int(enabled), feasibility_forcing_fraction=.05 if enabled else 0)
        elif arm == "refit":
            flags["restoration_refit_sweeps"] = 32
        elif arm != "candidate":
            flags.update(OVERRIDES[arm])
    return [f"{k}={v}" for k, v in flags.items()]


def arms_for(kind, name):
    if kind == "core":
        return ["previous", "infrastructure", "candidate", "no_polish"]
    if kind == "siblings":
        return ["previous", "candidate"]
    if kind == "high":
        return ["previous", "infrastructure", "candidate"]
    if kind == "cadence":
        return ["candidate", "cadence_16", "cadence_24", "cadence_32"]
    if kind == "inner":
        return ["candidate", "keep_weight", "min_epoch", "expand", "dual_start", "forcing"] + (
            ["column_mass", "warp_mass"] if name == "CLEUVEN3" else [])
    if kind == "polish":
        return ["candidate", "shared", "joint_face", "anderson"] + (
            ["refit"] if name in ("NCVXQP8", "STNQP1", "SOSQP2") else [])
    if kind == "restore":
        return ["candidate", "hold", "joint_face", "joint_quarter", "refit"]
    if kind == "penalties":
        return ["candidate"] + {
            "MPC3": ["balance", "give_back", "fit_gate", "fit_stop"],
            "CLEUVEN3": ["pass_window", "batch", "both_windows"],
            "QPNBLEND": ["batch", "fit_stop"],
            "QPNBOEI2": ["batch", "fit_stop"],
        }[name]
    raise ValueError(kind)


def schedule(panel):
    if panel not in PANELS + LOCAL:
        raise ValueError(panel)
    local = panel in LOCAL
    kind = panel.split("-")[-1]
    cases = {"siblings": SIBLINGS, "high": CONTROLS + ("SOSQP1", "FERRISDC"),
             "restore": ("NCVXQP7", "NCVXQP8", "NCVXQP9", "STNQP1", "SOSQP2"),
             "cadence": TARGETS + ("STNQP1", "QPNBLEND", "QPNBOEI2"),
             "penalties": ("MPC3", "CLEUVEN3", "QPNBLEND", "QPNBOEI2")}.get(kind, tuple(BASE))
    for index, name in enumerate(cases):
        passes, seconds = BASE.get(name, (120000, 10))
        if kind == "high":
            passes, seconds = 300000, 24
        if local:
            # Use work ceilings and relaxed watchdogs for CPU diagnostics.
            # This panel supplies no GPU timing evidence.
            seconds = 240
            if kind == "siblings":
                passes = 300000 if name.startswith("MPC") else 60000
            elif kind == "high":
                passes = 450000 if panel == "cpu-review-extended-high" else 80000
            elif kind == "core":
                passes = {"MPC3": 300000, "CLEUVEN3": 24000, "NCVXQP8": 30000}.get(name, passes)
            else:
                passes = {"MPC3": 300000, "CLEUVEN3": 20000, "NCVXQP8": 30000,
                          "NCVXQP7": 60000, "NCVXQP9": 60000}.get(name, passes)
        arms = arms_for(kind, name)
        if index % 2:
            arms.reverse()
        timing = kind == "cadence"
        if timing:
            arms += arms[::-1]
        for i, arm in enumerate(arms):
            yield dict(study=kind, problem=name, arm=arm, profile="high" if kind == "high" else "standard",
                       phase="time" if timing else "trace", repeat=1 + arms[:i].count(arm),
                       interval=0 if timing else 16, pass_cap=passes, time_limit=seconds)


def report(out):
    rows = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    panel = json.loads((out / "provenance.json").read_text())["panel"]
    plan = list(schedule(panel))
    if len(rows) != len(plan) or any(any(row[k] != v for k, v in trial.items())
                                    for row, trial in zip(rows, plan)):
        raise ValueError("Mismatched study")
    for row in rows:
        ref = row.get("paper_objective")
        obj = row.get("external_objective")
        row["objective_delta"] = obj - ref if row["strict"] and ref is not None and obj is not None else None
        row["passes_per_update"] = row["kkt_passes"] / max(1, row["completed_outer_updates"])
        # One full H/B/B' traversal per Ruiz sweep, one for materialization
        # and one for both mass sums combined. A count of visits, not a timer.
        options = dict(s.split("=", 1) for s in row["settings"])
        sweeps = int(options.get("ruiz_sweeps", 8))
        row["scaling_traversals"] = row["equilibrations"] * (sweeps + 2)
        row["passes_plus_scaling_traversals"] = row["kkt_passes"] + row["scaling_traversals"]
        seconds = row["host_correction_seconds"]
        if not 0 <= seconds <= row["seconds"] + 1e-7 or not math.isfinite(seconds):
            raise ValueError("Invalid host timing")
        row["host_share"] = seconds / row["seconds"] if row["seconds"] else 0
        if row["slack_multipliers_repaired"]:
            row["acceptance"] = "slack_clear" if row["slack_clear_checks"] else "slack_repair"
        elif row["equality_acceptance"] != "none":
            row["acceptance"] = row["equality_acceptance"]
        else:
            row["acceptance"] = row["verified"]
    fields = ("problem profile branch arm repeat status strict acceptance seconds host_share host_correction_seconds "
              "host_audit_seconds host_fit_seconds host_restore_seconds host_joint_seconds kkt_passes passes_per_update "
              "completed_outer_updates equilibrations scaling_traversals passes_plus_scaling_traversals "
              "penalty_updates boosted_rows penalty_decreases balanced_skips growth_holds "
              "inner_batches inner_checks rejected_steps anderson_resets multiplier_fit_sweeps restoration_fit_sweeps "
              "feasibility_sweeps joint_polish_iterations polish_passes primal_ratio dual_ratio comp_ratio "
              "external_objective paper_objective objective_delta").split()
    with (out / "diagnostics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
