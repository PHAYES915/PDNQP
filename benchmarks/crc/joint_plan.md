# CRC experiment for multiplier fitting and row penalties

**Prepared December 13, 2026. No allocation requested or consumed.** The immediate question is whether the two interventions reduce work and elapsed time without trading away verified solves or objective quality. The first milestone is 107 of 107 at 1e-4. The second is 107 of 107 at 1e-6. These counts include validated infeasibility certificates.

[CPU evidence and algorithms](../joint.md) · [Frozen package inventory](../../benchmark-results/joint-dec13/crc-packages.csv) · [Schedule and checker](joint.py) · [Report generator](joint_report.py)

## Comparisons to freeze before any GPU run

Use one binary per job, the same 80 GB A100-SXM4 GPU class throughout, double precision, identical model hashes and zero starts. Warm the CUDA context before each solver timer. Count CPU fitting, all sweeps and verification work performed by the solver, restarts and rejected steps. Save both solver seconds and panel elapsed time. Input conversion, solution writing and the independent audit are outside the call timer. The measured quantity for performance is untraced time to a verified return. Sampled timings include the cost of diagnostic reductions.

| Treatment | Additional settings over the structural reference | What it tests |
| --- | --- | --- |
| Reference | None | Previous row floor and penalty-weighted Anderson settings with corrected original-coordinate stopping |
| Fit | `multiplier_fit_sweeps=32` | Can a feasible primal point finish sooner through a signed multiplier fit? |
| Growth | `stalled_row_growth=2`, `penalty_stall_window=16` | Can a row that remains violated benefit from more weight after crediting ordinary growth? |
| Combined | Both interventions | Does reaching feasibility sooner make a successful multiplier fit possible? |
| Growth + repair | Growth plus `repair_slack_multipliers=1` | How much does the full fit add over the simpler existing correction on mixed models? |
| Prior projection | `equality_dual_projection_sweeps=32` | Does the fit add anything over the December 12 SOSQP2 correction? |

The [reference selector](joint.py) applies one structural rule across names. The development panel includes QPNBLEND, standard and high SOSQP2, NCVXQP8, MPC3, CLEUVEN3, STNQP1, BLOCKQP1, SOSQP1, QPNBOEI2, LEUVEN7 and QPNSTAIR. The last three were selected after CPU testing. This panel is for diagnosis. The full 107-name screens measure transfer beyond it. Keep repeated exports in the published score, and group identical hashes and related families for uncertainty and sensitivity analysis.

## GPU stages and budget

Each stage uses its own [existing batch launcher](row_shift_gpu.sbatch) on CRC's GPU cluster with one GPU, four CPU cores, 16 GiB memory and an 18-minute wall limit. Its [worker](row_shift_worker.py) checks affinity, builds, runs all three CTest targets, executes the frozen panel, independently verifies the results and writes the interactive report. The actual job must match the intended GPU type and live billing checks before release.

| Stage and frozen version | Purpose | Trials | Sum of call limits | Planning time / estimated SU | Wall limit / maximum SU |
| --- | --- | ---: | ---: | ---: | ---: |
| 1. `joint-smoke-f0c434d66622` | Check trace parity on QPNBLEND, SOSQP2, LINCONT and STATIC3 | 8 | 92 s | 75 s / 0.17 | 18 min / 2.40 |
| 2. `joint-trace-406138ecad39` | Four interventions on 12 pairs, four repair controls and two earlier projection controls | 54 | 570 s | 390 s / 0.87 | 18 min / 2.40 |
| 3. `joint-time-2d640c51ce20` | Reference and combined, adding growth + repair on the four mixed controls, repeated in reverse order with tracing off | 56 | 600 s | 420 s / 0.93 | 18 min / 2.40 |
| 4. `joint-standard-3337d11c9fc4` | Screen the combined settings on 107 names at 1e-4 | 107 | 428 s | 390 s / 0.87 | 18 min / 2.40 |
| 5. `joint-high-9988f6f2bfa2` | Screen the combined settings on 107 names at 1e-6 | 107 | 428 s | 390 s / 0.87 | 18 min / 2.40 |

**Limit the first experiment to stages 1–3.** Estimated 1.97 SU in total, with a 7.20 SU walltime maximum at the previous rate. Reserving two extra minutes per job for termination gives 8.00 SU. With the earlier 1.62 SU pilot, that would leave the combined preliminary work under 10 SU if the rate and grace hold. Stages 4 and 5 are separate proposals, up to 4.80 SU combined before grace. The five packages are independent. No downstream job launches automatically.

The estimates use the [prior pilot's](../row_shift_gpu.md) setup and per-case measurements. They allow roughly 50 seconds for setup, verification and output on small panels, about 60% of the call limits on the two deeper panels, and 90 seconds of overhead plus about 300 seconds of solving on each broad screen. Actual charges include time outside the solver. At the historical 8 SU per GPU-hour, the charged walltime is multiplied by 8/3,600. [CRC billing method](https://crc-pages.pitt.edu/user-manual/slurm/service-units/) · [Hardware inventory](https://crc.pitt.edu/overview-crc-services/computing-hardware)

Before any submission, check current personal use across clusters, outstanding allocations, the group balance, partition billing weights, grace, account, QoS, modules and hardware availability. Include all outstanding commitments and the full proposed cost in the approved SU ceiling. The earlier 450 SU controller and receipt belong to a different experiment. No live preflight or scheduler validation was performed for this design.

## What to record

- On every traced trial, record the first update, powers of two and every 16 completed updates on the diagnostic panel, or every 64 on the broad screens. Save pass count and wall time, original primal, projected dual and complementarity ratios, multiplier infinity norm, multiplier step infinity norm, minimum, mean and maximum penalty, cumulative growth events, extra row increases, fit attempts and sweeps. Counts represent decisions before the sampled update's fit and penalty changes. A row can receive more than one increase.
- Inspect the time from first sampled feasibility to certified termination. First sampled feasibility is an upper bound on first attainment. Check for later feasibility loss. A small multiplier step alone cannot certify stationarity. Plot against passes and completed updates to catch expensive inner solves.
- Recheck all original coordinates, bound violations, multiplier signs and complementarity. Score strict success only for a verified stationary status or a verified PI/DI direction before timeout and within the allotted work. Record the paper-style feasibility and stationarity result separately. Save the objective, signed difference and difference divided by `max(1, abs(reference objective))`. Review every increase above 0.001 on this scale, classification change and large departure from the rounded paper objective. This is a proposed review threshold. It does not certify optimality.
- Keep input, binary, configuration, schedule and output hashes. Each panel retains per-attempt JSONL, compressed original-coordinate points, sampled CSVs, summary CSV, a completion record and an offline HTML report. The comparison table counts a pair only when all repeats pass consistently in classification. It also reports point and pass reproducibility. Inspect any disagreement before comparing timing.

## Decisions after each stage

1. Require CTest success and identical traced/untraced work, status and saved points on the smoke panel. If a time limit interrupts a pair, repeat the preflight with an appropriate bound before making a parity claim.
2. Compare success sets first. Show gained and lost cases and the results separately for each accuracy. For cases all four variants solve, compute the pass interaction as `combined − growth − fit + reference`. A negative value indicates extra savings beyond the sum of individual effects. A combination-only success is a coverage result. Never turn a cutoff into a speedup. Compare failed cases at the same work limit using residuals and the saved traces.
3. Use median untraced seconds on common, verified repeats. Report time ratios, work totals, objective changes, and sensitivity to removing any single large gain. Require no unexplained lost successes. Keep the simpler growth + repair option if it matches coverage and quality with less work on mixed cases. Keep the earlier projection as the equality control. A change to the chosen policy requires a new frozen screen.
4. Run the 107-name standard screen before high accuracy. The limits are four seconds or 120,000 passes per case. These are diagnostic screens. Separate time cutoffs, pass cutoffs, numerical errors and invalid points. Keep every unresolved case in a follow-up list with its dominant residual. A short-screen failure cannot stand in for a paper-protocol failure.
5. Start the full acceptance benchmark only after selecting and freezing one policy and budgeting it separately. The full benchmark is outside this preliminary allocation. For a direct implementation comparison, pin the authors' Julia PDNQP revision and environment, use the same matrices, starts, precision, GPU and external checker, warm both runtimes, reverse order across repeats and measure compilation separately. The project contains published comparison data and the PDQP.jl inner-method reference. An equivalent end-to-end Julia run has not been established.

The [paper, §4.1 and Table 2](https://arxiv.org/pdf/2609.19557#page=17) gives 107/107 and 4.4 s at standard accuracy, 101/107 and 44.3 s at high accuracy on an 80 GB H100. Use all 107 original names, a fixed external tolerance, a 3,600-second attempt limit and internal tolerance halvings down to 1/128. Score the first externally accepted call and assign 3,600 seconds to failures, retaining total retry cost separately. Compute `exp(mean(log(10 + seconds))) − 10`. Require 107 verified returns at each accuracy and a lower shifted geometric mean at both before claiming both coverage and speed wins. Publish worst regressions and the number of faster paired solves. Cross-hardware comparisons remain descriptive.

## Reproducing the preparation

From the project root with Python 3.11 or later, NumPy and SciPy, choose a fresh destination. The packaged scripts use relative paths. Each tarball contains a single versioned folder and a checksum manifest.

```powershell
python benchmarks/crc/package_row_shift_gpu.py build/joint-fresh --panel joint-trace
```

On CRC, validate the archive checksum before extracting to a fresh path. In its root, verify `sha256sum --quiet -c SHA256SUMS`. The non-submitting Slurm check for this example is `sbatch --test-only benchmarks/crc/row_shift_gpu.sbatch joint-trace`. For any later authorized submission, use the matching panel argument, a held job, an effective allocation check before release and a receipt with the version, job ID, account, cost and log path. The worker rejects a mismatch between the frozen plan and requested treatment schedule.

After retrieval, from the extracted version root with the job output folder beside its `SHA256SUMS`, rerun the audit and generate an independent report in a fresh destination.

```sh
python3 benchmarks/crc/joint.py verify benchmark-data "$RESULT" --panel joint-trace --backend cuda
python3 benchmarks/crc/joint_report.py "$RESULT" rechecked-report
```
