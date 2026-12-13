# Reducing outer updates in PDNQP

**Use the row floor together with weighted Anderson acceleration for the difficult equality cases.** On 12 selected CUTEst models at two tolerances, this combination retained all 14 verified solves of the earlier tuning and recovered both BLOCKQP1 profiles. Across those 14 common solves, total completed outer updates fell from 2,254 to 1,427 (36.7%) and KKT passes from 677,645 to 442,854 (34.6%). Twelve used fewer updates, one used more, and one started at an accepted point. [Full paired results](../benchmark-results/row-shift-dec12/paired-results.csv)

The reference is the December 6 combination of uniform growth, curvature scaling and 300-step equality face polishing, on top of the CRC settings. The new arm adds only `row_penalty_shift_ratio=1` and `penalty_metric_anderson=1`. Both new options default to zero. [Example configuration](configs/row-shift-equalities.cfg) · Earlier experiments

## What changed

**Balance the initial penalty against each row's curvature.** Let `a_i` be a row of the outer Ruiz-scaled matrix restricted to columns with unequal bounds. The penalty term for an active row contributes a rank-one quadratic with curvature `sigma_i ||a_i||²` in that direction. A single shift-based floor can give a dense row much more influence than a short one. For example, the squared row lengths on SOSQP2 range from about 1 to 2,508.

With `h = 1/gamma` and `r = row_penalty_shift_ratio`, the new floor is `r h / max(1, ||a_i||²)`. The solver takes the larger of this floor and its existing shared start, capped at the smaller of 10,000 and `penalty_cap`. Fixed-only and empty rows keep the shared start. A common `penalty_shift_ratio` at least as large as `r` overrides the benefit of row normalization. The operation reads the existing CSR once at startup and skips the scan if no increase is possible. [Row calculation](../src/adaptive_penalty.hpp) · [Initialization and updates](../src/outer_solver.cpp)

**Keep the acceleration consistent with the penalties.** An equality multiplier update is `sigma_i` times its residual. Its contribution to a Euclidean least-squares fit therefore grows quadratically in `sigma_i` for a fixed violation. The new Anderson option fits residual differences and bounds the correction using the squared norm

```text
h ||delta_z||² + sum_i (delta_lambda_i)² / sigma_i
```

The implementation weights the residuals before computing the small Gram matrix. It combines the original state differences, retains the sign projection and clears history when penalties change. The fit activates only after scaled feasibility, an accepted center move and stable penalties. [Anderson implementation](../src/anderson.hpp)

## Why both changes matter

On standard SOSQP2 the two row-floor traces agree through update 71. Both first satisfy primal feasibility at update 70, after 68 penalty changes. At update 402 the ordinary Anderson fit still has projected stationarity error 4.90 times its target. The weighted fit passes at 0.933. The only change in these two runs is the metric applied to acceleration. Ordinary trace · Weighted trace

| Standard SOSQP2, same underlying tuning | Completed updates | KKT passes | Independent result |
| --- | ---: | ---: | --- |
| Earlier configuration | 645 | 80,976 | Verified |
| Weighted Anderson alone | 605 | 76,557 | Verified |
| Shared shift floor | 828 | 120,000 | Cutoff |
| Shared floor and weighted Anderson | 536 | 88,937 | Verified |
| Row floor | 980 | 120,000 | Cutoff |
| Row floor with Anderson disabled | 561 | 72,621 | Verified |
| Row floor and weighted Anderson | 402 | 68,553 | Verified |

The row floor alone lost this solve. Increasing the shared floor and weighting Anderson reduced the update count but raised the total passes relative to the earlier configuration. Both counters matter when selecting settings. Seven matched runs

## Where the policy helps

| Problem | Accuracy | Earlier updates | New updates | Earlier passes | New passes |
| --- | --- | ---: | ---: | ---: | ---: |
| STNQP1 | Standard | 112 | 46 | 41,904 | 10,031 |
| STNQP1 | High | 124 | 58 | 59,117 | 18,165 |
| STNQP2 | Standard | 121 | 50 | 41,996 | 15,600 |
| STNQP2 | High | 129 | 66 | 59,005 | 32,247 |
| NCVXQP4 | Standard | 125 | 65 | 33,419 | 18,129 |
| NCVXQP4 | High | 155 | 96 | 60,527 | 40,205 |
| NCVXQP5 | Standard | 137 | 80 | 37,826 | 24,478 |
| NCVXQP5 | High | 162 | 100 | 69,874 | 49,939 |
| NCVXQP6 | Standard | 132 | 82 | 46,755 | 37,948 |
| BLOCKQP1 | Standard | 32 at cutoff | 19 | 120,000 cap | 4,068 |
| BLOCKQP1 | High | 32 at cutoff | 155 | 120,000 cap | 3,021 |

The reference and new arms verified 9 and 10 standard solves, and 5 and 6 high-accuracy solves. The eight remaining cutoffs were QPNBLEND and NCVXQP8 at both tolerances, plus high-accuracy BLOWEYA, GOULDQP1, NCVXQP6 and SOSQP2. At high accuracy SOSQP2 was feasible but stationarity remained 279 times its target. On standard NCVXQP8 feasibility still missed by a factor of 81. These failures call for different follow-ups. Reference records · New records

In a separate matched standard A5NSDSIL test, the existing 8,192-sweep multiplier projection together with uniform growth and curvature scaling took 162 updates and 65,989 passes. Adding the two options reduced that to 97 updates and 39,208 passes, including 20,480 projection sweeps. Both runs passed through the projection. Neither simpler arm using the CRC settings with or without the two new options passed in 60,000. Projection comparison · Mostly fixed controls

## Where to keep other settings

- On standard SOSQP1, the new combination used 18 updates and 3,740 passes versus 8 and 1,043. The objective changed from 0.156 to 0.238. Standard GOULDQP1 took 117,434 passes versus 115,903 despite fewer updates. On standard A2ENDNDL the two options increased the CRC baseline from 8,418 passes to 9,163.
- For mixed models, start with the two new options alone. The original checker counted 19 of 20 successes for each of three variants on the separate 60,000-pass control panel, including six PI/DI outcomes. The [subsequent GPU audit](row_shift_gpu.md) found that the early standard QPNBLEND returns missed original complementarity. With that check corrected, the CPU solve took 297,993 passes with both options and 325,453 with the CRC baseline. Standard BLOCKQP1 needed only 1,058 passes with the row floor alone, versus 2,069 for the CRC baseline and 4,068 with both options. Earlier control records
- A shared shift floor can still be faster on some models. In a preliminary comparison with ordinary Anderson, standard STNQP1 took 3,408 passes with the shared floor and 10,031 with the row floor. The shared floor exhausted 120,000 passes on both BLOCKQP1 profiles. These runs used the earlier CPU build before adding weighted Anderson. Shared floor · Row floor

## CUDA audit

The inner trial and restart graphs use fixed vector and CSR addresses. Their SpMV kernels read the current values. The new solver captures repeated inner Ruiz sweeps when the first penalty change requires rescaling, then replays them against the current penalty buffer. It retains the first uncaptured initialization. The initial residual reduction now also copies the average and restart references, and the baseline kernel sets the initial trial control. This removes four separate launches per new subproblem when there are constraints. The host already knows the accepted and rejected counts at the end of a batch and at a fresh start, saving a synchronized control download on entry to each inner call. [Inner solver](../src/inner_solver.cpp) · [CUDA execution](../src/execution.hpp) · [Graph implementation](../src/cuda_kernels.cu)

The changes to the execution path apply with the numerical options disabled. The native CPU regression suite and all 11 benchmark harness tests passed. The [CUDA regression](../tests/cuda_spmv_tests.cu) compares replayed masses with fresh sweeps after two changes to the live penalty vector, including a long row. The [Pitt CRC GPU pilot](row_shift_gpu.md) subsequently passed all three CTest targets on A100 and L40S and measured end-to-end solver time. Both arms used the same graph implementation, so its separate overhead remains unmeasured. High-accuracy BLOCKQP1 reached different stationary points when switching the short-row product to cuSPARSE.

## Reproduction

The CPU comparisons use GCC 16.1 with C++17, `-O3 -DNDEBUG`, cold starts, one run per cell, a 900-second safety timeout and the frozen model hashes. The primary pair used the same executable, 120,000 passes per solve, standard tolerance 1e-4 and high tolerance 1e-6. The runner adds the CRC structural settings and 30-step equality dual polishing at high accuracy. Acceptance requires a native success and independent checks on the full original model. A pass cutoff is a failure. Counts include paid polishing work and distinguish completed updates from inner continuations. Concurrent CPU runs provide work comparisons only. This panel informed development, so full-suite performance needs separate measurement. Different stationary points can have different objectives.

Run from the project root with NumPy and SciPy and a fresh output path. The commands use PowerShell.

```powershell
$solver = ".\build\row-review\release\pdnqp-solve.exe"
$cases = "BLOCKQP1","BLOWEYA","GOULDQP1","NCVXQP4","NCVXQP5","NCVXQP6","NCVXQP8","QPNBLEND","SOSQP1","SOSQP2","STNQP1","STNQP2"
python benchmarks/outer_convergence.py $solver pairs.jsonl --cases $cases --arms both-face both-face-row-shift-metric --passes 120000
python benchmarks/outer_convergence.py $solver sos.jsonl --cases SOSQP2 --profiles standard --arms both-face both-face-metric both-face-shift both-face-shift-metric both-face-row-shift both-face-row-shift-no-aa both-face-row-shift-metric --passes 120000
python benchmarks/outer_convergence.py $solver projection.jsonl --cases A5NSDSIL --profiles standard --arms projection projection-row-shift-metric --passes 120000
python benchmarks/outer_convergence.py $solver controls.jsonl --cases HS44 QPNBLEND BLOCKQP1 SOSQP1 NASH LINCONT STATIC3 FERRISDC BLOWEYC QPNBAND --arms baseline row-shift row-shift-metric --passes 60000
```
