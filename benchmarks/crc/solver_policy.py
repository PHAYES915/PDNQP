"""Structure-based CUTEst settings shared by the A100 comparisons and the full run."""

from pathlib import Path
import subprocess


FIXED_CONFIG = Path(__file__).resolve().parents[1] / "configs/fixed-equalities.cfg"
AUTO_CONFIG = FIXED_CONFIG.with_name("automatic-solver.cfg")


def effective_settings(command, model_hash, tol, *, require_header=True):
    """Read a manual expansion and check the pin independently of the CLI."""
    output = subprocess.check_output([*command, "--effective-settings"], text=True, timeout=120)
    lines = output.splitlines()
    if lines and lines[0].startswith("# pdnqp-resolved-v1 "):
        pin = dict(item.split("=", 1) for item in lines.pop(0).split()[2:])
        if pin["sha256"] != model_hash or float(pin["abs_tol"]) != tol or float(pin["rel_tol"]) != tol:
            raise ValueError("Wrong model or accuracy in settings export")
    elif require_header:
        raise ValueError("Expected a model-bound settings export")
    values = dict(line.split("=", 1) for line in lines)
    if (len(values) != len(lines) or float(values["abs_tol"]) != tol or float(values["rel_tol"]) != tol
            or any(key.endswith("_policy") for key in values)):
        raise ValueError("Invalid manual expansion")
    return values


def structural_settings(model, profile):
    c, b, eq, lower, upper = (model[i] for i in (1, 3, 4, 5, 6))
    fixed = int((lower == upper).sum())
    eligible = len(c) >= 5000 and eq == len(b) and eq > 0 and (len(c) + 1) // 2 <= fixed < len(c)
    settings = ["short_row_spmv=1"]
    if eligible:
        settings.append("check_interval=24")
        if profile == "high":
            settings.append("sigma_init=180")
    if profile == "high":
        settings.append("equality_dual_polish_steps=30")
    return FIXED_CONFIG if eligible else None, settings
