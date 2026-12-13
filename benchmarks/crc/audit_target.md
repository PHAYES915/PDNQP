# PDNQP audit and targeted comparison

December 13, 2026 · [Treatment definitions](audit_target.py) · [Independent checker](joint.py) · [Earlier experiment](joint_plan.md)

## Engineering decisions

The reference uses the Dec 13 combined multiplier and growth settings on the current executable. All algorithm changes below require explicit options except caching the full transpose, moving certificate polishing to the completed-update clock and recording counters. The same binary applies these shared changes to both arms. The comparison therefore measures the effect of settings. It cannot isolate speedups from caching or reproduce a historical binary bit for bit.

Both reviews raised useful hypotheses. The implementation was checked against [PDNQP, Sections 3.2–3.3 and 4.1](https://arxiv.org/pdf/2609.19557#page=14), the C++ code and saved trajectories.

| Finding | Decision and reason |
| --- | --- |
| A stalled row can lose its observation window | Delay consumption until an eligible update with adequate dual progress. With the projected AL update, a genuinely inactive row has zero multiplier. Stale negative multipliers on positive slack can still be present when the split is at its bound. Track these explicitly. Preserve the pre-existing cap on growth, including the credited floor. |
| Penalties and multiplier convergence can diverge | Added separate controls for a dual-balance hold during improving feasibility, original-coordinate feasibility, batched stall boosts, a pass-based fallback after at least four updates and clearing persistent slack. A multiplier clear resets Anderson history and never forces rescaling by itself. Batching only postpones supplemental boosts. Ordinary row growth can still invalidate the scaling. |
| Excessive work on infeasible inner problems | Reuse the existing feasibility forcing and center floor. Allow the tightening clock to advance only on accepted centers. Compare a three-update cadence with a one-update cadence for dense mixed constraints. |
| Costly or stalled multiplier correction | Use the existing cheap slack repair first on eligible mixed problems. For cyclic fitting, exclude sign-blocked directions from the denominator. Add an optional ratio gate and an optional early exit on insufficient progress. Record actual sweep attempts separately from successful zero-sweep repairs. A short cutoff can discard useful MPC3 fits. |
| Stalled equality feasibility despite adequate stationarity | Try up to four stages of sparse LSQR on the unscaled constraint residual, with box projection and reduced weights near bounds on later stages. Keep multipliers unchanged. Charge each step and verification against the shared limits. Reject an unsuccessful trial and delay the next attempt. Require full original KKT and the initial dual tolerance. |
| Scaling, rejected steps and warm starts | Keep the penalty-weighted primal mass in Eq. (28) as the default. Provide a column-sum alternative. Retain the componentwise absolute terms in Eq. (31) to avoid cancellation. Optional recovery increases only the following trial, which must still pass Eq. (31). Added a residual-consistent dual start, a minimum restart epoch for weight adjustment, and weight retention when scaling is unchanged. |
| Cost accounting and correctness | Cache the immutable original transpose within a solve. Recompute original products for final acceptance, including removed columns. Use completed updates for certificate cadence. A failed CUDA batch can still execute queued sparse products. Charge every launched pass and avoid inserting per-trial host synchronizations. |
| Complementarity and instrumentation | Optional original-coordinate complementarity removes a scaled veto and retains full original verification. Log effective tolerances, Eq. (18) ratio, accepted and rejected inner steps, restarts, exit weight and step factor, center motion, Anderson use, penalty changes, multiplier fit ratio, slack clears and reactivation. Count equilibrations and cached full-model transpose builds separately. |

## Frozen comparison

All eight cases use absolute and relative tolerance 1e-4, zero starts and one solver build. The three development targets and five previously passing controls were screened on CPU. These controls measure regression on known cases. They do not constitute a held-out sample. The candidate selects by equality mix and mean row density. These thresholds are experimental and stay out of library defaults.

| Model | Role | Pass limit | Seconds per trial | Additional traced comparison |
| --- | --- | ---: | ---: | --- |
| NCVXQP8 | Equality target | 150,000 | 8 | Disable feasibility restoration |
| MPC3 | Sparse mixed target | 500,000 | 32 | Reduce fitting from 256 to 32 sweeps |
| CLEUVEN3 | Dense mixed target | 140,000 | 12 | Tighten every update instead of every third |
| STNQP1 | Equality control | 60,000 | 3 | |
| SOSQP2 | Equality control | 120,000 | 6 | |
| QPNBLEND | Mixed control | 150,000 | 8 | |
| QPNBOEI2 | Mixed control | 150,000 | 9 | |
| LEUVEN7 | Inequality-only control | 150,000 | 9 | Apply the aggressive dense mixed policy |

The primary result is strict external acceptance on both untraced repeats. Report any lost control, each original objective, relative work and the median of two untraced times. Compute a time ratio only when both methods pass twice. Report pass-limited and time-limited outcomes separately. Compare the published rounded objectives descriptively. A stationary solution to a nonconvex problem may still have substantially worse objective quality. These tests cannot establish suite-wide performance or a speed advantage over Julia.

The 20 diagnostic trials record powers of two and every eighth completed update. They sample the AL step before terminal corrections, center movement, growth and Anderson. Counter fields describe the incoming state, while event flags describe the decision at that update. The final solution and totals include the correction, which can explain a successful solution immediately after a failing trace sample. The 32 timing trials alternate ABBA and BAAB order. The per-call limits total 583 seconds. Use one serial GPU worker, with compilation, CTest, solution hashing and independent replay in the same allocation.

## Verification

Run these from the project root in an environment containing NumPy and SciPy. Use a fresh output directory and change the backend to cpu for a workstation rehearsal. When a run has a source manifest, keep its SHA256SUMS in the parent directory of the result.

```sh
python benchmarks/crc/package_row_shift_gpu.py build/audit-package --panel audit-target
python benchmarks/crc/joint.py verify benchmark-data "$RESULT" --backend cuda --panel audit-target
```

Each result folder contains provenance, logged trials, compressed solution points, sampled trajectories and a completion record. The worker writes summary.csv and comparisons.csv after independent validation.
