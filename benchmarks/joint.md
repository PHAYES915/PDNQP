# Multiplier convergence and row penalty growth

**December 13, 2026 · Local CPU tests, frozen CRC experiment**

For a constraint that is still violated, compare the row's progress with how much its penalty has already increased. Once the primal point is feasible, try to certify it by changing only the multipliers. On mixed problems, clearing the multipliers of clearly slack rows can be enough. Both changes are opt-in. [CRC experiment](crc/joint_plan.md) · [Settings overlay](configs/joint-updates.cfg)

[Explore the 12-case comparison](../benchmark-results/joint-dec13/reports/cpu-trace/report.html) · [Mixed problems at 450,000 passes](../benchmark-results/joint-dec13/reports/cpu-extended/report.html) · [Simpler repair control](../benchmark-results/joint-dec13/reports/cpu-clear/report.html)

## Where the work changed

The reference uses the previous row-normalized shift floor and penalty-weighted Anderson acceleration. All rows in this table compare the same input, work budget and stopping tolerances. A pass measures sparse work. A completed update is a finished outer subproblem. The selected panels overlap and use different caps, so their successes cannot be added together.

| Problem | Tolerance | Completed updates, reference → combined | Passes, reference → combined | Interpretation |
| --- | --- | ---: | ---: | --- |
| QPNBLEND | 1e-4 | 1,074 → 184 | 297,993 → 48,976 | Penalty growth reduced the complementarity delay. The objective rose from −0.00829 to −0.00411. |
| SOSQP2 | 1e-4 | 402 → 367 | 68,553 → 64,641 | The multiplier fit passed at a fixed primal point. |
| SOSQP2 | 1e-6 | cutoff → 3,358 | 450,000 cutoff → 437,987 | The previous optional 32-sweep equality projection took 438,009 passes at the same update. |
| LEUVEN7 | 1e-4 | 1,991 → 164 | 286,041 → 63,743 | At the earlier 60,000 cutoff both variants failed. The new objective fell from 694.5406 to 694.5398. |
| QPNSTAIR | 1e-4 | 917 → 231 | 227,083 → 140,381 | Growth alone took 245 updates. Fitting saved a further 14. The objective rose by 10.71 on a scale of 5.15 million. |
| QPNBOEI2 | 1e-4 | cutoff → 231 | 450,000 cutoff → 70,004 | Growth brought the point into feasibility. Clearing slack multipliers then passed the full check before any projection sweep. |

### How much transfers

- On the [12 development pairs](../benchmark-results/joint-dec13/reports/cpu-trace/comparisons.csv) verified counts were 8 for the reference, 8 for growth only, 9 for fitting only and 9 for both. Across the eight shared successes, completed updates fell from 2,120 to 1,189 (43.9%) and passes from 522,969 to 269,978 (48.4%). **Excluding QPNBLEND**, the seven other shared successes used 3.9% fewer updates and 1.8% fewer passes. The gain in success count was high-accuracy SOSQP2 against the reference without the optional projection.
- On [17 additional pairs](../benchmark-results/joint-dec13/reports/cpu-transfer/comparisons.csv), both configurations verified 10, with no switches in the solved set. Common updates fell from 623 to 618, and work from 223,412 to 221,938 passes. The fit helped HATFLDH and HS44. Failed attempts cost extra work on BLOCKQP3 and A5NSDSIL. Several of these cases share families with development, so the comparison measures transfer within those families.
- The [six extended mixed cases](../benchmark-results/joint-dec13/reports/cpu-extended/comparisons.csv) were chosen after earlier cutoffs. At 450,000 passes, the reference and both individual treatments solved two each. The combined treatment solved three. The result is exploratory.
- In a separate [repair comparison](../benchmark-results/joint-dec13/reports/cpu-clear/comparisons.csv), growth plus `repair_slack_multipliers=1` verified all four selected standard cases. It used 1 to 221 fewer passes than growth plus the new fit. On QPNBOEI2 the saved points agree. This is strong evidence for comparing the cheaper repair on mixed models. QPNBOEI2's objective was about 1.581 million, above the paper's rounded 1.4 million. First-order checks establish stationarity within tolerance. Objective quality needs a separate comparison.
- A short paired screen on all 107 names verified the same 11 at [standard accuracy](../benchmark-results/joint-dec13/reports/cpu-standard/comparisons.csv) and the same 6 at [high accuracy](../benchmark-results/joint-dec13/reports/cpu-high/comparisons.csv) with both configurations. Each count includes two primal-infeasible and one dual-infeasible certificate. The 1,500-pass cap measures early exits. It cannot estimate final suite coverage or GPU speed.

### Remaining failures

| Case | Evidence at the cap | Next investigation |
| --- | --- | --- |
| NCVXQP8, standard | At 120,000 passes primal error was 80.9 times its target. Between updates 48 and 80 the largest penalty grew from about 43 to 908. The multiplier norm grew about twentyfold. | Inspect constraint dependencies and the inner-solve accuracy before allowing more growth. The new rule made no extra increases. |
| CLEUVEN3, standard | Only 21 outer updates finished in 120,000 passes. Complementarity was 5,000 times target. | Check the long inner solves and active inequality transitions. A 16-update window rarely fires this early. |
| MPC3, standard | At 450,000 passes growth improved primal error from 69.8 to 5.23 times target. Dual error rose from 36.6 to 72.8 times target. | Reduce growth when further feasibility progress worsens stationarity. |
| QPNBOEI1, standard | Growth passed feasibility and projected stationarity but missed complementarity by a factor of 5,000. | Inspect multipliers on slack rows and whether the current active rows can support the gradient. |
| QPNBLEND, high | At 450,000 passes dual error fell from 2,153 to 11.3 times target, but complementarity was still 10.7 times target. | Separate active-set changes from slow multiplier fitting using the saved samples. |

## How the settings work

**Row growth.** The [row history](../src/adaptive_penalty.hpp) observes the original violation divided by the primal stopping target. On a slack inequality it observes the smaller of the magnitude of the negative multiplier and the relative slack, divided by the complementarity threshold. A feasible row, a transition between violation and slack, or at least 25% progress starts a new window. The default 16-update window counts only completed subproblems. A stalled active row still has to pass the previous split-residual test. Growth is blocked while normalized stationarity exceeds ten times the row error.

With `stalled_row_growth=2`, the proposed penalty is the larger of the ordinary update and twice the penalty at the **start** of the window, subject to the existing cap. For example, a row that started at 10 and reached 17 can rise to 20. If it is already at 23 it receives no extra increase. In an earlier test, doubling the current value instead added 9,044 increases on high-accuracy SOSQP2 and lost that solve. Crediting the growth already supplied by equation (17) avoided those increases. The [outer solver](../src/outer_solver.cpp) retains the normal update, rescaling and Anderson reset rules. The new policy and the older `adaptive_penalties` recovery policy are mutually exclusive.

**Multiplier fitting.** With `multiplier_fit_sweeps=32`, a feasible point within 16 times the original stationarity target becomes eligible. The [scheduler](../src/equality_polish.hpp) retries after the excess above tolerance halves or an increasing number of completed updates elapses. The [fit](../src/equality_polish.cpp) holds the primal point fixed, zeros clearly slack inequality multipliers and constrains remaining inequality multipliers to be nonpositive. Each sweep projects the multipliers toward signed gradient conditions on movable columns in alternating forward and reverse order. It uses a relaxation factor of 1.5 and aims just inside the target. The routine checks the full original model, signs, complementarity and the pre-fit stationarity allowance before committing. A failed trial leaves the ongoing iterate unchanged. Audits and sweeps consume the same pass and wall-clock budgets.

**Sampling.** The [CLI](../src/main.cpp) accepts `--trace path.csv`. Sampling occurs after the ordinary multiplier update, before fitting, growth for the next subproblem and Anderson acceleration. The first update, powers of two and multiples of the requested interval are recorded once. The multiplier step is the infinity norm of the original-unit change from the input multiplier of that AL step. Penalties are in the solver's scaled coordinates. Cumulative counts at the sample describe decisions already taken. The independent final record includes any subsequent successful fit. The CUDA path reduces scalar statistics on the device. The trace file is written outside the solve timer. The reductions still cost time, which is why timing trials disable tracing.

## Reproduction

From the project root, on the local CPU build, run a single standard mixed case with the same reference flags used in the study.

```powershell
$solver = "build/joint-dec13/pdnqp-solve.exe"
& $solver benchmark-data/QPNBOEI2.qp --backend cpu --set center_tolerance_floor=1 --set original_coordinate_stop=1 --set short_row_spmv=1 --set row_penalty_shift_ratio=1 --set penalty_metric_anderson=1 --config benchmarks/configs/joint-updates.cfg --set kkt_pass_limit=450000 --set outer_trace_interval=16 --trace row-history.csv --solution point.json
```

For the paired panels use Python 3.11 or later, NumPy and SciPy. Choose a fresh directory for each run. The [runner](crc/joint.py) supports `cpu-standard`, `cpu-high`, `cpu-trace`, `cpu-transfer`, `cpu-extended` and `cpu-clear`. Its flags include the structural CRC configuration. Equalities comprising at least 95% of the rows receive uniform growth, curvature scaling and the face fit. Fixed-heavy equality models retain the separate projection control. The solver defaults remain unchanged.

```powershell
python benchmarks/crc/joint.py run benchmark-data results-local --panel cpu-trace --backend cpu --solver $solver --workers 4
python benchmarks/crc/joint.py verify benchmark-data results-local --panel cpu-trace --backend cpu
python benchmarks/crc/joint_report.py results-local results-local/analysis
```

The local runs used GCC 16.1, C++17, `-O3 -DNDEBUG`, zero starts and concurrent workers. Use their work counts for comparison. The checker recomputed all point and certificate outcomes in the completed panels from saved files. A local trace parity preflight originally hit the six-second CPU limit on SOSQP2. It was excluded and repeated with 30 seconds, with matching points and work on all four controls. The final CPU build eliminates a redundant row reduction once all row errors pass. [Sixty-one replays](../benchmark-results/joint-dec13/replay.csv) matched the earlier build on saved points, all non-time trace values, status and work. CUDA compilation and GPU timing of this revision remain open.
