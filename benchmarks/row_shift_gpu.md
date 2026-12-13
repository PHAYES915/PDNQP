# PDNQP on Pitt CRC GPUs

**The row penalty floor and weighted Anderson acceleration reduced completed outer updates by 39.3% on the seven A100 cases that passed all checks under both settings.** Summing the per-case medians, time fell 43.2% and KKT passes fell 40.8%. The candidate also recovered standard BLOCKQP1. These are selected problem and tolerance pairs. The pilot used 1.62 SU for 85 GPU trials across three jobs on December 12, 2026. [Paired measurements](../benchmark-results/row-shift-a100-4931193/paired.csv) · [Original-coordinate checks](../benchmark-results/row-shift-a100-4931193/original-coordinate-check.csv)

| [A100 results by case](../benchmark-results/row-shift-a100-4931193/strict-pairs.csv) | Reference | Row floor + weighted Anderson |
| --- | ---: | ---: |
| Pairs passing feasibility, stationarity, sign and complementarity on both repeats | 7/11 | 8/11 |
| Completed outer updates on seven shared successes | 1,307 | 793 |
| KKT passes on seven shared successes | 357,981 | 212,061 |
| Sum of median solver times on seven shared successes | 30.51 s | 17.33 s |

Use the [experimental equality configuration](configs/row-shift-equalities.cfg) for further comparisons. Keep the short-row CUDA kernel enabled for these cases and check objectives alongside KKT residuals. On high-accuracy SOSQP2, more penalty growth alone did little. A short multiplier projection near the target recovered that solve in a subsequent CPU test. The GPU measurements below predate this retry and a correction to inequality stopping.

## A100 pilot

Job 4931193 ran on one 80 GB A100-SXM4. Both configurations used the same executable, CUDA kernels, zero starts, pre-initialized CUDA context, time limits and pass limits. Each pair ran twice in reversed order. The trial timer measures the solver call, including any CPU polishing it uses. Compilation, loading the input, writing points and the independent checker fall outside that timer. Both repeats agreed on status, completed updates and passes for every configuration.

The candidate adds exactly `row_penalty_shift_ratio=1` and `penalty_metric_anderson=1` to the reference in each row. This isolates the combined numerical change. Both arms include the recent CUDA execution changes, so the comparison cannot isolate the cost of graph replay or kernel fusion. [Row rule and metric derivation](row_shift.md) · [Trial schedule](crc/row_shift_gpu.py)

| Model | Tolerance | Reference | Outer updates, ref → new | Median seconds, ref → new | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| HS44 | 1e-4 | CRC | 44 → 44 | 0.234 → 0.224 | 1.05× |
| BLOCKQP1 | 1e-4 | Uniform + curvature | cutoff → 20 | cutoff → 0.127 | — |
| STNQP1 | 1e-4 | Uniform + curvature | 112 → 46 | 2.554 → 0.653 | 3.91× |
| NCVXQP4 | 1e-4 | Uniform + curvature | 125 → 65 | 1.297 → 0.671 | 1.93× |
| SOSQP2 | 1e-4 | Uniform + curvature | 578 → 383 | 2.962 → 2.405 | 1.23× |
| A5NSDSIL | 1e-4 | Projection | 162 → 97 | 17.467 → 10.506 | 1.66× |
| QPNBLEND | 1e-4 | CRC | 159 → 152 | 0.934 → 0.881 | both fail complementarity |
| STNQP1 | 1e-6 | Uniform + curvature | 124 → 58 | 3.548 → 1.131 | 3.14× |
| NCVXQP5 | 1e-6 | Uniform + curvature | 162 → 100 | 2.446 → 1.740 | 1.41× |
| BLOCKQP1 | 1e-6 | Uniform + curvature | both capped | both capped | — |
| SOSQP2 | 1e-6 | Uniform + curvature | both capped | both capped | — |

The CRC reference uses the campaign's structural settings, proximal-center tolerance floor and original-coordinate stopping. Uniform + curvature adds uniform penalty growth, curvature objective scaling and up to 300 equality face polishing steps. Projection replaces the face fit with up to 8,192 multiplier projection sweeps. The limits were 60,000 passes for HS44 and QPNBLEND and 120,000 elsewhere. Every failure hit its pass limit. All 44 trials

### Verification and interpretation

The original CUTEst checker counts 8/11 reference and 9/11 candidate pairs as verified on both repeats. The candidate solved all seven standard pairs and two of four high-accuracy pairs. Standard BLOCKQP1 took 1,435 passes, while the reference exhausted 120,000. High-accuracy BLOCKQP1 is a significant CPU/GPU discrepancy. The same candidate passed in 3,021 CPU passes but remained about 83,333 times over its primal target on the A100 at the cap. High-accuracy SOSQP2 met feasibility but still missed stationarity by about 189 times.

The independent second check recomputes feasibility, projected stationarity, the objective, multiplier signs and inequality complementarity from the unscaled model for all 34 accepted trials. Only QPNBLEND failed the additional criterion, in both arms and repeats. With the original checker, including QPNBLEND, the eight common pairs went from 1,466 to 945 completed updates and 31.44 to 18.21 seconds. The geometric mean speedup was 1.72× with the original checker and 1.84× with the stricter check. Every common solve used the same or fewer updates. The two profiles on one model are separate tests. This pilot does not estimate full-suite success rates or establish global optimality. Objectives moved in both directions, from 4.0550 to 1.5736 on A5NSDSIL and from −311,703.92 to −311,684.47 on standard STNQP1.

In the candidate's first QPNBLEND repeat, zero-based row 50 had a multiplier of −5.649 and slack of 0.0003578. The row scaling factor of 0.321 reduced that slack to 0.0001148, which passed the 0.0002 limit in solver units. The benchmarked solver only rechecked original complementarity after an outer update when curvature objective scaling was enabled. Both CRC controls left it off. The [campaign checker](run_cutest.py) also omits complementarity. The [additional audit](crc/row_shift_followup.py) requires nonpositive inequality multipliers and, for each row, the smaller of the multiplier magnitude and positive relative slack to be at most twice the requested tolerance.

### Execution record

The A100 allocation used 345 seconds at 8 SU/hour, or **0.7667 SU**. The first Slurm step stalled in CMake because it inherited a blocked child-process signal. A new step inside the same reservation restored the signal mask. It built the solver with CUDA 12.8, passed the CPU, CUDA and sparse graph regression tests, ran all 44 trials and verified the results. Step 4931193.3 completed with exit code zero in 193 seconds. After the archive passed verification the parent job was cancelled with approval to stop the stalled step. This explains the parent cancellation in Slurm. The [current batch launcher](crc/row_shift_gpu.sbatch) uses the [corrected worker](crc/row_shift_worker.py) from the start. Worker log · Verified original archive

## L40S diagnostics

[Job 4932168](../benchmark-results/row-shift-l40s-4932168/independent-check.csv) ran one trial per variant with a 450,000-pass cap and a 25-second solver limit. Each high-accuracy run used a tolerance of 1e-6. The next table varies the penalty floor multiplier and Anderson metric while retaining uniform growth, curvature scaling and face polishing. A stationarity ratio at or below one meets the target.

| Settings | BLOCKQP1 passes | BLOCKQP1 outer updates | SOSQP2 stationarity ratio at the cap |
| --- | ---: | ---: | ---: |
| Earlier tuning | cutoff | 32 | 134.97 |
| Row ratio 0.5, weighted | cutoff | 108 | 1.48 |
| Row ratio 1, weighted | 412,047 | 110 | 1.29 |
| Row ratio 2, weighted | 353,560 | 127 | 1.30 |
| Row ratio 1, Euclidean | 412,047 | 110 | 15.96 |
| Row ratio 1, Anderson off | 412,694 | 114 | 2.99 |

**Keep the starting ratio at 1 for the next panel.** Doubling it saved 14.2% of the passes on high-accuracy BLOCKQP1 but took 17 extra outer updates. Halving it exhausted the pass budget. The old CRC baseline on its own returned a numerical error after 43,785 passes. These results favor a separate test of increasing the floor on persistently infeasible rows only. Once the primal residual passes, diagnose stationarity before increasing penalties further.

**High-accuracy SOSQP2 remained difficult.** All eight variants hit the pass cap. With the row floor and weighted metric, the solver completed 3,499 outer updates versus 1,558 for the earlier tuning. Its maximum primal violation was only 4.10e-9. Just 102 of 5,000 projected gradient components exceeded the 2.00e-6 target. The maximum was 2.583e-6. This is a case where the new settings took more outer updates and ended much closer to a solution. Changing the floor by a factor of two in either direction did little to close the last gap.

**QPNBLEND exposed a cost of tightening every tolerance.** The external threshold stayed at 1e-4. Both configurations failed original complementarity at internal tolerances of 1e-4 and 5e-5. Both passed at 2.5e-5. The candidate then used 349,912 passes in 8.25 s versus 30,322 in 0.77 s for the premature acceptance. The CPU correction below checks the offending condition directly.

### Short-row CUDA products

[Job 4932180](../benchmark-results/row-shift-l40s-4932180/independent-check.csv) repeated the kernel comparison twice in reverse order on the same L40S node. The candidate settings were identical except for `short_row_spmv`. The [kernel selection](../src/cuda_kernels.cu) applies independently to H, B and Bᵀ when every row of that matrix has at most eight entries. All 16 trials passed the stricter test. Both repetitions agreed on status, work and objective per setting.

| Problem | Tolerance | Median seconds, short / cuSPARSE | Passes, short / cuSPARSE | Objective, short / cuSPARSE |
| --- | --- | ---: | ---: | ---: |
| BLOCKQP1 | 1e-6 | 14.171 / 0.345 | 412,047 / 2,905 | −4,994.000005 / +4.999800 |
| BLOCKQP1 | 1e-4 | 0.097 / 0.209 | 1,435 / 4,068 | +4.999832 / +4.999805 |
| SOSQP2 | 1e-4 | 2.224 / 3.098 | 66,009 / 66,669 | −1,248.694896 / −1,248.695003 |
| NCVXQP4 | 1e-4 | 0.596 / 0.831 | 18,129 / 18,129 | −9,385,787,137.46 / −9,385,787,137.46 |

On standard NCVXQP4 the custom path was about 28% faster at identical work. The difference on high-accuracy BLOCKQP1 needs a different interpretation. Only the shifted Hessian qualifies for short rows on this problem. The two settings reached distinct stationary points, with 10,000 of 10,010 coordinates differing by more than 0.1 in the first comparison. The faster result has a much higher minimization objective. This rules out interpreting the timing ratio as a speedup for the same solution. The runs do not identify which floating-point operation first changed the trajectory.

## Local changes after the GPU pilot

1. **Recheck original complementarity.** [Outer residuals](../src/outer_residuals.hpp) now include the original slack and multiplier magnitude whenever original-coordinate stopping or slack repair is active. [Final acceptance](../src/outer_solver.cpp) recomputes complementarity on the full model even with curvature scaling off. A [one-row regression](../tests/solver_tests.cpp) failed on the pilot binary. It checks rejection and optional repair when scaling hides a slack violation.
2. **Retry multiplier projection when stationarity improves.** At the saved SOSQP2 point, an offline linear program and the native C++ projection both met the original tolerance with the same primal vector and objective. The native routine needed 16 sweeps and 22 additional passes, reducing stationarity to 1.992e-6. The GPU run remains a cutoff. These extra passes were outside its budget.
3. **Keep projection opt-in.** With `equality_dual_projection_sweeps` positive, the [new schedule](../src/equality_polish.hpp) can try up to four short projections between the existing periodic checks. It first waits for primal feasibility and stationarity within three times the target. Further attempts require the remaining gap to halve. Each uses at most 32 sweeps or the configured limit if smaller. They share the pass and time budgets, preserve the periodic schedule and commit only after full verification against the original model and the pre-fit target.

### CPU validation

| SOSQP2 at 1e-6 | Completed outer updates | KKT passes | Stationarity / target | Outcome |
| --- | ---: | ---: | ---: | --- |
| Row floor + weighted metric | 3,484 | 450,000 | 1.338 | cutoff |
| Add 32 projection sweeps, previous schedule | 3,481 | 450,000 | 1.342 | cutoff |
| Same 32 sweeps with progress checks | 3,358 | 438,009 | 0.997 | verified |

Previous CPU schedule · [Updated CPU checks](../benchmark-results/row-shift-post-pilot/cpu-checks.csv) · Code changes since the GPU runs · Build and hashes

The earlier schedule tried eight projections. The updated solve made eleven attempts and used 336 sweeps in total. Standard SOSQP2 still took 402 updates and used 351 extra passes with projections enabled. A5NSDSIL retained its previous 97 updates and 39,208 passes with the 8,192-sweep configuration. The standard STNQP1, NCVXQP4 and BLOCKQP1 projection controls all passed.

With original complementarity enforced at 1e-4, standard QPNBLEND needed 1,172 updates and 325,453 passes for the CRC reference. The row rule and weighted metric used 1,074 updates and 297,993 passes. Clearing slack multipliers on trial added 939 passes to the latter without improving the result. Both would still fail the pilot's 60,000-pass budget.

The updated CPU build passed the native regressions and all 11 benchmark harness tests. The CPU comparisons use simultaneous workers, so compare their work counts. The changes after the pilot still need GPU validation. To reproduce the high-accuracy CPU comparison from the project root, use a fresh output path and the updated executable.

```powershell
python benchmarks/outer_convergence.py build/row-review/post-pilot/pdnqp-solve.exe sosqp2-check.jsonl --cases SOSQP2 --profiles high --arms both-face-row-shift-metric both-face-row-shift-metric-projection --passes 450000 --seconds 180
```

## CRC accounting and verification

| Job | GPU | Trials | Allocation seconds | SU |
| --- | --- | ---: | ---: | ---: |
| 4931193 | A100 | 44 | 345 | 0.7667 |
| 4932168 | L40S | 25 | 310 | 0.6889 |
| 4932180 | L40S | 16 | 72 | 0.1600 |
| **Total** | | **85** | **727** | **1.6156** |

The calculation counts each parent allocation once, including build and test time. All three jobs passed the CPU, CUDA and CUDA SpMV regression tests. All 21 source, build and test file hashes matched across the three submitted packages. I checked each retrieved archive, verified the frozen model and settings for every trial, and recomputed residuals for the saved points locally.

The following commands repeat the checks on the downloaded records without using CRC.

```powershell
python benchmarks/crc/row_shift_gpu.py verify benchmark-data benchmark-results/row-shift-a100-4931193/pilot-4931193-3 --panel paired
python benchmarks/crc/row_shift_followup.py verify benchmark-data benchmark-results/row-shift-l40s-4932168/pilot-4932168-0 --panel followup
python benchmarks/crc/row_shift_followup.py verify benchmark-data benchmark-results/row-shift-l40s-4932180/pilot-4932180-0 --panel kernels
```
