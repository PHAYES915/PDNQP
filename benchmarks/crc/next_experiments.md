# Next A100 solver experiments

These experiments test two separate hypotheses. Fusing a short-row sparse product
with its consumer should reduce time per trial. Changing the convergence policy
should reduce how many trials the difficult cases need. Freeze the source,
configuration matrix, exported model hashes, and promotion criteria before
running either comparison.

## 1. Fuse the short-row constraint product and dual update

Build both arms in one executable. Enable `short_row_spmv=1` in both arms and
toggle only the proposed fusion. Leave selective convergence tuning disabled.
The fused CUDA thread computes its row of `B*w_trial` using the same CSR
accumulation as the standalone short-row kernel. It stores the result in
`next.Bw` for acceptance and averaging, and uses the register value to update
`next.y`. Apply fusion only when the existing short-row dispatch selects it
for `B`. Keep the current sequence for wide rows and outside the trial graph.

| Role | CUTEst case | Accuracy | Longest inner B row |
|---|---|---|---:|
| Development | QPNBAND | High | 4 |
| Development | NCVXQP4 | Standard | 4 |
| Held-out medium QP | NCVXQP6 | Standard | 4 |
| Held-out tiny QP | BIGGSC4 | Standard | 6 |
| Held-out certificate | STATIC3 | Standard | 7 |
| Mixed-dispatch control | SOSQP1 | Standard | 5,001 |
| Wide-row control | CLEUVEN6 | Standard | 380 |

1. Extend the CUDA regression to compare both `Bw` and `y` against the
   unfused path. Cover an empty row, the eight-entry limit, a row just above
   the limit, and graph replay after matrix values change.
2. Run five alternating pairs at a 1,500-pass ceiling with the CUDA context
   initialized before timing and a five-second safety limit per solve.
   For a case that terminates earlier, use its
   accepted-solve measurement and label the equal-work cell unavailable.
   Trace QPNBAND and SOSQP1 separately with graph nodes visible and verify
   that fusion removes one launch per eligible trial.
3. Run three alternating pairs to the first independently accepted solution
   or certificate. Apply the usual tolerance-halving rule within a shared
   10-second diagnostic budget per arm and repeat. Record pass counts,
   rejected trials, residuals, objectives, and cutoffs.

Advance fusion if the eligible cases preserve accepted outcomes and the
observed equal-work speedup is at least 5% on QPNBAND and one medium
holdout. Check that any slowdown on the fallback controls stays within
paired timing variability. Investigate objective or trajectory changes
before treating them as a kernel speedup.

## 2. Reduce work at high accuracy

Keep one GPU implementation fixed throughout this experiment. Use the current
short-row path in every arm and leave fusion disabled. On mostly-fixed,
equality-only cases, hold fixed-variable elimination, row-scaled initialization,
the starting point, and all other numerical settings constant. Screen a
two-by-two grid so the cadence and penalty effects can be estimated independently.

| Arm | `check_interval` | `sigma_init` |
|---|---:|---:|
| Control | 96 | 60 |
| Cadence only | 24 | 60 |
| Penalty only | 96 | 180 |
| Combined | 24 | 180 |

Use A0ENDNDL, A2ENSNDL, A0NSDSDS, and A0NNDNIL for development.
Reserve A2ENDNDL, A5ENDNDL, and A5NSDSDL for confirmation. Hash-deduplicate
across splits. A5NSDSDM and A0NSDSDS have byte-identical exports and count as
one input. Include HS44, MPC16, NCVXQP9, and NASH as controls for the
structural gate. Run those controls with the baseline numerical settings and
check that the candidate policy selects those same settings.

1. At `1e-6`, measure the current outer point after 24,000, 120,000, and
   240,000 sparse passes, using separate zero-start solves. Use the existing
   work-budget runner. Record original-coordinate feasibility and projected
   stationarity separately, normalized by their respective acceptance
   thresholds. Retain points accepted before the checkpoint with their actual
   work counts. Use a 25-second safety limit per solve and retain truncated
   runs as censored observations.
2. Pick at most one policy from the development data. Prefer more independently
   accepted points, then less work to acceptance. If acceptance remains
   sparse, use residual progress across checkpoints to pick a candidate for
   confirmation only. Freeze its structural gate and settings before opening
   the holdouts.
3. Compare the candidate and control on held-out high-accuracy cases and the
   four controls. Run up to three paired solves per case with a shared
   45-second budget per arm and repeat, including tolerance calibration.
   Record accepted work and time, original objective, and certificate status.

Advance the convergence policy if it preserves baseline accepted outcomes
on the holdouts and controls, and either accepts a previously censored
holdout or reduces work to acceptance by at least 20% on two distinct
holdouts. A lower residual at equal work is a lead for a follow-up. Adoption
depends on accepted solutions. The standard-accuracy selective policy can
continue to be evaluated independently.

## CRC caps and outputs

Use one 80 GB A100 per job. At the previously verified rate of eight service
units per GPU-hour, the proposed hard limits are:

| Job | Wall limit | Maximum service units |
|---|---:|---:|
| Fusion preflight, timings, and traces | 20 min | 2.67 |
| High-accuracy screen | 40 min | 5.33 |
| High-accuracy confirmation, conditional on screening | 50 min | 6.67 |
| Total | 110 min | 14.67 |

Recheck the live billing rate before submission. Reuse the paired timing
pattern in [short_row_ab.py](short_row_ab.py) and the fixed-pass runner in
[work_budget.py](../work_budget.py). Keep raw attempts, independently verified
outcomes, timing context, GPU and source provenance, input checksums, Slurm
accounting, and any traces. Report paired A100 comparisons first. The
published H100 times are a cross-hardware reference.
