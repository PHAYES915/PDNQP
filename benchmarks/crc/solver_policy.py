"""Structure-based CUTEst settings shared by the A100 comparisons and the full run."""

from pathlib import Path


FIXED_CONFIG = Path(__file__).resolve().parents[1] / "configs/fixed-equalities.cfg"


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
