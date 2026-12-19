# PDNQP in C++ and CUDA

This library seeks a first-order stationary point of a sparse, box-constrained quadratic program with linear equalities and inequalities. The Hessian may be indefinite. It implements the residual-form proximal augmented-Lagrangian method of Chen and Lu and ports the performance-critical rAPDHG updates from PDQP.jl. All solver arithmetic uses double precision. [PDNQP paper, §§2–4 and Appendix A](https://arxiv.org/pdf/2609.19557) · [Pinned PDQP.jl source](https://github.com/jinwen-yang/PDQP.jl/tree/135035a55348736b6748dd6511f974db7e615160)

## Build and run

The [second solver review](benchmarks/crc/review_6913027.md) describes the optional correction pipeline,
row-window fixes, CUDA mass reductions, and the CPU comparisons against the earlier settings.

The CPU build requires a C++17 compiler, CMake 3.22 or later and Eigen 3.4 headers. CMake uses an installed Eigen package when available. Otherwise it obtains a SHA-256-pinned Eigen 3.4.0 archive from the source root or GitLab. For an offline build put `eigen-3.4.0.tar.gz` beside `CMakeLists.txt`. Run these commands from the project root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
./build/pdnqp-solve examples/HS44.qp --backend cpu --solution hs44.json
```

The serial CPU build is the diagnostic reference. For large CPU runs, configure a separate build with `-DPDNQP_OPENMP=ON` and set `OMP_NUM_THREADS` before starting the solver. Start with four threads for a single solve. When running many cases concurrently, budget the threads across all workers. [CPU timing and parity checks](benchmarks/fused_trial.md#cpu-diagnostics) describe the tradeoffs.

The H100 build requires NVIDIA CUDA Toolkit 12 or later, cuSPARSE, and a supported host compiler.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DPDNQP_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build build-cuda --config Release --parallel
ctest --test-dir build-cuda -C Release --output-on-failure
./build-cuda/pdnqp-solve examples/HS44.qp --backend cuda
```

Choose the compute capability of the target device when building for another GPU. On Windows the executables have an `.exe` suffix. Visual Studio's multi-configuration generator puts them under `Release/`. The CLI selects CUDA by default in a CUDA build. The library accepts an explicit `pdnqp::Backend`.

## Reading the solver

Start with [the public interface](include/pdnqp/solver.hpp) and [the dependency graph](docs/solver-dependencies.md). The graph includes a file index and lists which translation units depend on each header.

| If you are changing… | Start here | Invariant |
| --- | --- | --- |
| Options and automatic policies | [Field registry](src/policies.hpp) and [Settings::resolved](src/problem.cpp) | Resolve once on the original model. The CLI rejects explicit assignments to fields owned by an active policy, even at their defaults. |
| Fixed variables or scaling | [eliminate_fixed](src/outer_solver.cpp) and [scale_problem](src/scaling.cpp) | Keep free columns in CSR order. Reconstruct the full point before accepting a correction. |
| Penalty growth or slack clearing | [update_penalties](src/outer_solver.cpp) and [RowProgress](src/adaptive_penalty.hpp) | Each completed update advances the row history once. Ordinary growth counts toward the window floor. |
| Inner steps or restarts | [InnerSolver](src/inner_solver.cpp) | A continuation preserves the epoch, averages and check clocks. Only accepted steps advance the clocks. |
| CUDA execution | [Execution primitives](src/execution.hpp) and [sparse kernels](src/cuda_kernels.cu) | Graph replay requires stable addresses. Primal mass updates must finish before dual rows read them. |
| Terminal corrections | [Polishing](src/polish.cpp), [equality fitting](src/equality_polish.cpp) and [work budget](src/budget.hpp) | Work on a private point. Reserve enough work to verify it before committing. |
| Experimental structural corrections | [Face repair](src/face_repair.cpp) and [curvature search](src/curvature.cpp) | Try product faces, bounded linearizations, sparse endpoint moves and active multiplier fits. |
| Counters or traces | [Work metrics](src/metrics.hpp) and [CLI output](src/main.cpp) | Only cumulative work carries across a presolve retry. The final point belongs to the last attempt. |

### Scope of the experimental corrections

These heuristics were developed on CUTEst, including its BLOCKQP, A-series, NCVXQP and LEUVEN families. Their coverage on that collection is development evidence. See the [research note](docs/curvature-study.tex) for the ablation and transfer tests. The default manual profile leaves these stages off. Automatic polishing enables them through the existing restoration and fitting allowances.

The new product and linear restoration stages use sparse host factorizations on both backends. The hybrid algorithm therefore differs from a factorization-free PDNQP run. Report `sparse_solves`, `host_correction_seconds` and elapsed time alongside `kkt_passes`. A solve step consumes one unit of the pass budget even though a factorization can cost far more than a matrix product.

- On cold equality problems, a disjoint nonnegative product objective permits a trial with one zero per pair. The solver can pin violated bounds and retry. A rejected face leaves the original solve available.
- For persistent equality infeasibility in a finite box, the solver first tries its existing restoration. On failure it can solve successive linearizations with a primal-dual Newton method, minimizing the quadratic on feasible segments.
- After failed multiplier fitting, a sparse curvature search checks both finite endpoints and refits multipliers on the new active set. A failed check discards the private point.

The standard acceptance test scales with the data. Use [the absolute audit](benchmarks/curvature_audit.py) to record raw projected stationarity and primal, sign and complementarity errors separately. A scaled pass can have substantial absolute error.

The [stationarity follow-up](benchmark-results/stationarity/README.md) adds an absolute check to linear restoration when the absolute tolerance is positive. If the tentative solution misses that check, the solver recomputes the quadratic gradient, identifies active bounds with primal–dual barrier steps, and solves the reduced quadratic equations with preconditioned GMRES. A finite-box equality problem can also trigger this correction after a nominal pass if the dual tolerance covers the entire box width. An unsuccessful optional refinement leaves the prior point intact. The CLI reports `linear_restoration` if the linear phase sufficed and `quadratic_refinement` if the quadratic phase supplied the accepted point. No new solver settings are needed.

### Optional CPU search on a reduced face

For mixed problems with disjoint pairs of private slacks, try the [reduced active-set search](src/reduced_face.cpp) from a cold start. It is off by default, including under automatic polishing.

```sh
./build/pdnqp-solve benchmark-data/LEUVEN4.qp --backend cpu --config benchmarks/configs/automatic-solver.cfg --set reduced_face=1 --set kkt_pass_limit=20000
python3 benchmarks/reduced_face.py ./build/pdnqp-solve
```

The first equality must force its nonpositive variables to zero. The remaining equalities must use only those variables. A private slack has lower bound zero, occurs with positive coefficients in exactly two inequalities and has a separable nondecreasing quadratic cost. Its smallest feasible value is the maximum of zero and two affine functions. The search works on at most 512 remaining variables with a dense QR basis. A step exceeding a private upper bound abandons the trial.

The search compares directional changes with the length of each row or difference of tied rows. It rebuilds the basis once near the current point if needed. The first stage allows 3,200 iterations and the restart allows 8,000. Each reduced iteration, setup, rebuild and full verification consumes a pass. An optional projection of tight rows with large multiplier products consumes another pass. At least 6,404 passes must remain to start, and the attempt uses at most half the remaining finite pass budget. The solver also checks the elapsed time. A reduced pass has different work from an inner PDNQP pass.

The solver accepts a trial only after checking the original problem against the configured scaled tests and `abs_tol` for feasibility, projected stationarity and minimum complementarity. Inequality multipliers must be nonpositive. A successful trial reports `equality_acceptance=reduced_face`. The existing `polish_attempts`, `polish_passes` and `host_joint_seconds` include this work. An unsuccessful trial leaves the prior point intact. Explicit starts, fixed-variable reductions, a shared polishing schedule, zero absolute tolerance and CUDA skip this option.

The [CPU replay](benchmarks/reduced_face.py) requires Python 3.11 or later, NumPy and SciPy. It verifies model hashes and independently checks six CUTEst files at both accuracies. LEUVEN5 duplicates LEUVEN3, and CLEUVEN5 duplicates CLEUVEN3. These cases test stationarity on four distinct inputs. They do not establish global optimality.

### Following one outer update

1. [Algorithm 3](src/outer_solver.cpp) starts or resumes a subproblem. Changed penalties require fresh equilibration. The Ruiz sweeps measure the same scaled entries that the final pass writes into the existing CSR storage.
2. [Algorithm 4](src/inner_solver.cpp) computes one product each with `H`, `B` and `Bᵀ` per trial. The acceptance test and averaged KKT checks reuse those products. Equation (31) requires no extra sparse product.
3. Once the inner solve converges, the outer loop updates the multipliers, checks [residuals](src/outer_residuals.hpp) and considers corrections and [infeasibility certificates](src/certificates.hpp). Samples capture the multiplier step before acceleration and the next penalty update.
4. If the solve continues, the row policy compares current and previous residuals, updates the penalties and records any cleared multipliers. Clearing invalidates the cached dual product. [Anderson acceleration](src/anderson.hpp) can reuse history only while the map and feasibility regime remain compatible.

The CPU and CUDA backends share both algorithms. Applying `H` and `B` separately keeps the penalty-weighted normal matrix implicit. CUDA graphs replay the trial and acceptance decision, the stopping check on the current and averaged points, and a restart from either point. The device evaluates (26) and (27). The host reads small control records at batch and check boundaries.

The [fused trial](benchmarks/fused_trial.md) defers an accepted update to the next point read. It combines eligible row products and the decision into three launches per trial when all products use short rows. Use `--set fused_trial=0` to reproduce the separate launch sequence, including when replaying a pre-fusion config that lacks this field.

## Configuration and reproduction choices

### Everyday settings

`--defaults` lists 20 settings. The five policies default to `manual`, so a run without flags keeps the numerical defaults from Appendix A, Table 3. `--expert-defaults` exports all 92 numeric fields. Existing configuration files and named C++ field access still work. Rebuild C++ clients because the layout of `Settings` changed.

| Purpose | Settings |
| --- | --- |
| Accuracy and certificates | `abs_tol`, `rel_tol`, `certificate_tol`, `convergence_policy` |
| Work and diagnostics | `time_limit`, `kkt_pass_limit`, `outer_limit`, `inner_limit`, `outer_trace_interval` |
| Row penalties and inner steps | `penalty_policy`, `sigma_init`, `penalty_cap`, `inner_policy` |
| Scaling and curvature | `scaling_policy`, `ruiz_sweeps`, `certified_proximal_shift` |
| Final corrections | `polish_policy` |
| Acceleration and CUDA | `anderson_memory`, `penalty_metric_anderson`, `short_row_spmv` |

**Automatic policies are experimental.** Their thresholds came from a small set of CUTEst cases. Manual mode remains the library default. Use [automatic-solver.cfg](benchmarks/configs/automatic-solver.cfg) to reproduce the [audited candidate](benchmarks/crc/audit_target.py). It enables the five policies, the penalty-weighted Anderson metric and short-row CUDA products. The last two switches remain independent. The original [automatic-controls.cfg](benchmarks/configs/automatic-controls.cfg) still enables only the penalty and inner policies.

```sh
./build/pdnqp-solve benchmark-data/MPC3.qp --backend cpu --config benchmarks/configs/automatic-solver.cfg
./build/pdnqp-solve benchmark-data/MPC3.qp --config benchmarks/configs/automatic-solver.cfg --set abs_tol=1e-6 --set rel_tol=1e-6 --effective-settings > resolved.cfg
./build/pdnqp-solve benchmark-data/MPC3.qp --backend cpu --config resolved.cfg
```

Policies inspect the original matrix before elimination or scaling. The high-accuracy schedule applies only when both requested tolerances are at most `1e-6`. **Every other combination uses the standard schedule**, including two `1e-5` tolerances or mixed `1e-6` and `1e-4` tolerances. This choice leaves the requested stopping tolerances intact. Only the matched `1e-4` and `1e-6` pairs were used to tune the schedules.

An automatic policy owns a [fixed list of fields](src/policies.hpp) on every model. The CLI rejects any explicit assignment to an owned field in a file or on the command line, even when its value is the default. It checks the final selector values after processing all options. For example, `penalty_policy=auto` conflicts with `uniform_penalty_growth=0`, and `scaling_policy=auto` conflicts with `sigma_init=20` and `check_interval=96`. To customize an owned field, export `--effective-settings` and edit the manual expansion. Direct C++ assignments to plain numeric members retain no assignment history. C++ callers should call `resolved(problem)` first and then set their overrides on the returned copy.

| Policy set to `auto` | Automatic behavior |
| --- | --- |
| `scaling_policy` | Include Hessian curvature in objective scaling when at least 95% of rows are equalities. Eliminate fixed variables on equality-only models with at least 5,000 variables when at least half, but fewer than all, are fixed. |
| `convergence_policy` | Floor the center threshold at the requested tolerance, require original-coordinate KKT checks and check original complementarity when inequalities exist. |
| `polish_policy` | Fit multipliers for up to 32 sweeps, or 256 on sparse mixed models. Use active-set fitting and slack repair for inequalities. Dense mixed models use two stall checks. Equality-only problems get up to 8,192 feasibility sweeps. At 95% or more equalities, use 300 face steps or 8,192 projection sweeps for the mostly fixed case. High accuracy adds 30 dual polish steps. |

Automatic scaling owns the entire fixed-variable schedule even when both the penalty and inner policies are manual. Eligible models get row-scaled initial penalties, `sigma_init=60` at standard accuracy or `180` at high accuracy, and `check_interval=24`. A manual `stop_check_interval` must be at most 24 when scaling is automatic. The legacy `selective_tuning` switch retains its standard-accuracy rule in manual mode.

A mixed problem is dense for this schedule when `nnz(A) > 32 * rows`. Exactly 32 entries per row on average selects the sparse branch. A single large linking row can move a model into the dense branch. This is a known limitation of the benchmark heuristic. The 95% equality test is inclusive.

### Detailed tuning and experiments

The solver checks the starting primal point and projected multipliers before the first inner QP. A candidate must pass the original-model feasibility, stationarity and inequality complementarity checks within the work budget. A verified zero start can therefore return with zero outer updates. The JSON counters `completed_outer_updates` and `inner_continuations` distinguish completed subproblems from calls that resumed an unfinished inner solve.

Each original-coordinate stopping audit and each CGLS iteration for a primal infeasibility certificate consumes one KKT pass. On a tight budget, the solver can return `pass_limit` before it verifies a candidate. The final residuals and objective describe the returned point even when the work limit prevents acceptance.

The following opt-in settings address distinct causes of slow outer convergence.

- `uniform_penalty_growth=1` gives every active row passing the existing progress test the full `penalty_growth` increase. With the default proportional rule and growth of 1.1, an eligible row below 90.9% of the normalizing residual can receive no increase. Both rules honor the feasibility guard and penalty cap.
- `curvature_objective_scaling=1` includes the infinity norm of the column-scaled Hessian in the objective-scale denominator. This accounts for curvature when the starting gradient is small. The solver verifies stationary candidates in original coordinates, including inequality complementarity.
- On mixed models, `equality_face_polish_steps=N` also permits a cold-start correction when two nonempty constraint columns are identical and the Hessian has negative curvature along their difference. Moving the pair in opposite directions preserves every row. The solver tries an upper bound on one member of each disjoint pair and solves for the remaining variables and multipliers with host MINRES on both backends. This is a heuristic choice of face. The candidate must pass the original KKT and complementarity checks. The attempt consumes at most N passes and half the remaining budget, including verification. Failure leaves the starting point unchanged. Explicit starts, fixed-variable reductions and the shared polishing schedule skip this shortcut. The [paired experiment](benchmarks/crc/exchange.py) compares the candidate with commit `52a4e82`.
- On equality-only problems, `equality_face_polish_steps=N` enables a CPU correction. From the default zero start, a single nonzero equality right-hand side yields a candidate of minimum infinity norm for that row. During an otherwise primal-feasible solve, the solver can move box coordinates absent from every equality along objective-decreasing directions. It fits equality multipliers on interior coordinates and violated bound conditions using at most N LSQR steps per attempt. A successful candidate must pass the full original checks. Failed trials consume budget and the next outer step resumes from its previous state. The JSON field `equality_acceptance` identifies `face_start` and `face_polish`; `equality_face_attempts` counts the late attempts.
- `equality_dual_projection_sweeps=N` enables a CPU multiplier fit on feasible equality-constrained points. It keeps the primal point fixed and cyclically projects the multipliers onto the signed gradient conditions for the variable bounds. Periodic attempts use up to N sweeps. Once stationarity is within three times the target, up to four additional attempts can use at most `min(N,32)` sweeps each. The remaining gap must halve before the next extra attempt. All attempts share the pass and time budgets. `dual_projection_sweeps` counts completed sweeps across attempts, and `equality_acceptance=dual_projection` identifies a successful fit.

For example, this CPU command uses the combined policy tested on high-accuracy NCVXQP5.

```sh
pdnqp-solve benchmark-data/NCVXQP5.qp --backend cpu --set abs_tol=1e-6 --set rel_tol=1e-6 --set center_tolerance_floor=1 --set uniform_penalty_growth=1 --set curvature_objective_scaling=1 --set equality_face_polish_steps=300 --set equality_dual_polish_steps=30
```

On STNQP1, uniform growth alone improved both accuracy profiles. On BLOWEYA at standard accuracy, equality polishing alone accepted a startup candidate. Combined growth and scaling regressed on BLOCKQP1. The paired driver applies the same structural settings and original-model checker as the CUTEst campaign. [CPU comparison driver](benchmarks/outer_convergence.py)

On equality-only problems, `--set original_equality_audit=1` checks the original KKT conditions when a feasible outer iterate stalls near the requested tolerance. `--set equality_dual_polish_steps=30` also tries a bounded CPU least-squares correction for the multipliers using normalized columns of the original constraint matrix. Both options default to zero. Each attempt counts against the solver's walltime and sparse-work limits. A correction keeps the primal point fixed and must pass the full original-coordinate test, including any presolved variables and bounds.

The outer-solver comparisons use three opt-in settings.

- `--set center_tolerance_floor=1` floors each proximal-center feasibility tolerance at its corresponding outer tolerance. This extends the tightening rule in Section 3.2.5.
- `--set original_coordinate_stop=1` uses Section 4.1 residuals to select stopping candidates and verifies them on the full original model, including eliminated variables and original inequality complementarity regardless of objective scaling.
- `--set certified_proximal_shift=1` uses a Gershgorin lower bound in the shift calculation in Section 3.1.2. Loose bounds can produce a larger shift and increase solve time.

Two more opt-in settings target slow outer convergence.

- `--set repair_slack_multipliers=1` tries clearing multipliers on clearly slack inequality rows when complementarity blocks a candidate. The repair counts as one KKT pass and is accepted only if the full original model passes the Section 4.1 check with the corrected multipliers. The JSON result records attempts and successful repair.
- `--set feasibility_forcing_fraction=0.05` floors the next inner tolerances at a fraction of the current relative primal violation, capped at 0.1 and at the respective starting tolerances. With original-coordinate stopping enabled, it uses the larger unmet violation from the scaled and original coordinates. The schedule from Section 3.2.4 resumes on feasibility. Use `--set scale_initial_penalty_by_rows=1` alongside it to try a stronger initial penalty.

`--set inner_tolerance_update_interval=50` holds the scheduled inner absolute and relative tolerances for 50 completed outer updates, then applies equation (18) once using the latest iterate. The default interval is 1. An unfinished inner solve continues at the same tolerance. The optional feasibility floor and the proximal-center rule still track each outer update. The separate `check_interval` controls inner residual and restart checks. The JSON field `inner_tolerance_updates` counts equation (18) evaluations and stops increasing once both scheduled tolerances reach their floors. [Paired CPU experiment](benchmarks/tolerance_cadence.py)

`--set adaptive_penalties=1` enables two tests in the outer solver. At startup, if one row accounts for at least half the squared scaled violation and the violation is large enough to dilute the initial penalty, the solver uses the mean squared violation to set a stronger shared penalty. During the solve, it can raise the penalty on a persistently infeasible active row that equation (17) leaves underweighted. Both the row and the global primal residual must stall in original units for 16 completed outer updates. A 25% improvement resets the corresponding window. Extra growth is allowed only when the projected stationarity error is at most ten times the feasibility error, each expressed as a multiple of its own stopping target. The growth factor and cap come from `penalty_growth` and `penalty_cap`.

`penalty_start_concentration`, `penalty_stall_window`, `penalty_stall_fraction` and `penalty_balance_limit` configure these tests. Set `penalty_start_concentration=0` to disable the startup correction while retaining row recovery. The JSON fields `adaptive_penalty_start_used`, `adaptive_penalty_updates` and `adaptive_row_increases` report the startup decision, the number of outer updates with extra growth, and the total number of extra row increases. The default `adaptive_penalties=0` reproduces the existing policy. [Paired experiment](benchmarks/adaptive_penalties.py) · [Results](benchmarks/adaptive_penalties.md)

`--set penalty_shift_ratio=1` uses the scaled proximal shift as a floor for the shared initial row penalty, subject to the startup penalty bounds. The setting accepts finite nonnegative ratios and defaults to `0` (disabled).

Two additional options target excessive outer updates. Both default to zero.

- `--set row_penalty_shift_ratio=1` floors each initial penalty at the proximal shift divided by the larger of one and the squared norm of that outer-scaled row on movable columns. The ratio multiplies this floor. Empty and fixed-only rows keep the shared start. The solver takes the larger of the shared and row floors, subject to the startup cap. Leave `penalty_shift_ratio=0` when comparing the row rule on its own.
- `--set penalty_metric_anderson=1` weights squared center differences by `1/gamma` and squared multiplier differences by `1/sigma_i` in both the Anderson fit and its gain check. The corrections use ordinary state coordinates. History still resets on a penalty change.

The [experimental equality configuration](benchmarks/configs/row-shift-equalities.cfg) adds these options to uniform growth, curvature scaling and equality face polishing. In a selected 24-pair CPU comparison it retained the earlier configuration's 14 verified solves and recovered both BLOCKQP1 profiles. The full combination missed standard QPNBLEND and took more work on standard SOSQP1. [Paired results, limitations and reproduction](benchmarks/row_shift.md)

The [Pitt CRC pilot](benchmarks/row_shift_gpu.md) measured 39.3% fewer completed outer updates and 43.2% less solver time across seven common A100 successes after checking original complementarity. A follow-up CPU test recovered high-accuracy SOSQP2 with the additional multiplier projection option. These settings remain experimental.

The [December 13 CPU study](benchmarks/joint.md) adds a [settings overlay](benchmarks/configs/joint-updates.cfg) for stalled rows and multiplier fitting. With `stalled_row_growth=2`, a stalled row can reach twice its penalty at the start of the observation window. Ordinary increases during the window count toward that target. This policy handles slack inequalities with persistent multipliers and is separate from `adaptive_penalties`. Set `multiplier_fit_sweeps=32` for a bounded original-coordinate fit at feasible points. Both options default to zero. For diagnostics use `--trace samples.csv --set outer_trace_interval=16`. The [CRC plan](benchmarks/crc/joint_plan.md) separates sampled runs from untraced timing.

```sh
pdnqp-solve benchmark-data/SOSQP2.qp --backend cpu --config benchmarks/configs/row-shift-equalities.cfg
pdnqp-solve benchmark-data/SOSQP2.qp --backend cpu --config benchmarks/configs/row-shift-equalities.cfg --set abs_tol=1e-6 --set rel_tol=1e-6 --set equality_dual_polish_steps=30 --set equality_dual_projection_sweeps=32 --set kkt_pass_limit=450000
```

### Penalty and inner solver policies

Use [automatic-controls.cfg](benchmarks/configs/automatic-controls.cfg) to select both policies, or choose each independently.

```sh
./build/pdnqp-solve benchmark-data/MPC3.qp --config benchmarks/configs/automatic-controls.cfg --backend cpu
./build/pdnqp-solve benchmark-data/MPC3.qp --set inner_policy=auto --effective-settings > resolved.cfg
```

In C++, set `s.penalty_policy = pdnqp::Policy::automatic` and/or `s.inner_policy = pdnqp::Policy::automatic`. Call `s.resolved(problem)` for a replayable copy. Resolution uses the original matrix before elimination or scaling. It does not modify the request or choose settings by model name.

| Structure | Automatic row penalties | Automatic inner solver |
| --- | --- | --- |
| Equalities only | Uniform eligible growth, 16-update stall window | Standard steps and tightening |
| Mixed, more than 32 nonzeros per row on average | Uniform growth by 2, 16-update window, clear stale slack | 5% step recovery, tighten every third update |
| Other mixed | 32-update window, proportional growth unless at least 95% of rows are equalities | Consistent dual start, 1% recovery, 5% feasibility forcing, tighten on center moves |
| Inequalities only | Proportional growth, 16-update window | Standard steps and tightening |

Automatic penalties use a row-specific shift floor, an original-coordinate feasibility guard and a credited factor of two for eligible stalled rows. Bound-only models skip row recovery. Automatic inner checks occur every eight accepted steps or at the existing restart interval if shorter. Neither selector enables polishing, objective scaling or a CUDA kernel variant. Keep those separate when reproducing earlier benchmark configurations.

### Checking reproducibility

Use `--expert-defaults` to save the 92 numeric defaults for portable manual runs. The short `--defaults` listing is for discovery. Use `--effective-settings` to capture a specific run after all options are applied. This reads the model without solving or initializing CUDA. The first comment records a SHA-256 digest of the model file bytes and both tolerances. Loading a pinned file checks the model and final tolerances, even after later overrides. Regenerate the export when the model, file encoding or requested tolerances change. Older files without that header remain portable and cannot detect a stale model.

```sh
./build/pdnqp-solve --expert-defaults > baseline.cfg
./build/pdnqp-solve examples/HS44.qp --config baseline.cfg --set abs_tol=1e-6 --set rel_tol=1e-6
```

The [comparison guide and results](benchmarks/parity/README.md) cover the published `9f630b6` baseline and a separate historical check against `6913027`. The [driver](benchmarks/crc/check_consolidation.py) runs 15 longer cases and a 1,500-pass screen at both accuracies by default. Each row records binary hashes. A timeout leaves the comparison inconclusive, preserves completed rows and causes a nonzero exit after the remaining trials. Matching work limits show reproducibility within that budget.

New audit and review experiments read the candidate settings from the C++ solver before timing, then apply the requested diagnostic overrides. They record each expansion in `provenance.json`. Verification with `--solver` recomputes those expansions and checks the binary hash. The Python policy remains an independent reference for historical logs and parity tests.

Configuration entries are `name=value`, with optional `#` comments. Later assignments to the same key override earlier ones, subject to policy ownership and replay checks. The library accepts primal and multiplier starts in original coordinates through `pdnqp::Start`. The benchmark CLI starts both at zero. The JSON result reports solver-call seconds, status, original objective and residuals, gamma in outer-scaled coordinates, outer calls, accepted iterations, rejected trials and inner KKT passes.

Windows PowerShell can write the configuration in the CLI's text encoding with `.\build\pdnqp-solve.exe --expert-defaults | Set-Content -Encoding ascii baseline.cfg`.

Experimental tuning is opt-in. Set `selective_tuning=1` to enable fixed-variable elimination,
row-scaled initial penalties and a 24-step check cadence for equality-only problems with at least
5,000 variables, at least half exactly fixed, and absolute and relative tolerances of at least
`1e-4`. Nondefault `check_interval` and `sigma_init` values take precedence. Set
`short_row_spmv=1` to trial the CUDA path on each repeated inner product with at most eight entries
in its longest CSR row.

Section 3 leaves several numerical decisions open. The following choices are configurable and affect comparisons.

- Outer objective scaling and initial penalty magnitude follow QPALM. The row growth multiplier is **1.1**, capped at **1e9**. The QPALM feasibility guard prevents penalty increases after primal feasibility is reached. If an inactive row would block growth across all active rows, the solver normalizes the split residuals by the largest active residual. [QPALM paper, §5](https://arxiv.org/pdf/2010.02653) · [QPALM outer implementation](https://github.com/Benny44/QPALM/blob/master/src/qpalm.c)
- The inequality warm start is projected onto the multiplier sign cone. The outer stopping rule also checks projected complementarity on every inequality. For a strictly satisfied row this compares the magnitude of the negative multiplier and the relative slack. The smaller must satisfy the outer tolerance.
- Gamma uses (11) on the scaled Hessian, with a deterministic Lanczos start and a default budget of 96 matrix products. Lack of Ritz stabilization triggers a Gershgorin lower bound. A positive shift extends (11) to convex inputs. A stabilized Ritz estimate is an estimate of the left edge of the spectrum.
- The inner weight starts at 1. Restarts use the smoothing value 0.25 from (27). The three PDQP.jl restart thresholds are 0.2, 0.8, and 0.36. Candidate quality uses the larger scaled feasibility or stationarity residual from (23)–(24). Rejected trials halve both steps. The rejection cap is 24. One pass counts the three inner products at initialization or on an attempted trial. [PDQP.jl restart parameters](https://github.com/jinwen-yang/PDQP.jl/blob/135035a55348736b6748dd6511f974db7e615160/scripts/solve.jl)
- The update (18) uses a finite-precision floor of 32 machine epsilons and, by default, one thousandth of the corresponding requested tolerance. Set `inner_floor_ratio=0` for the machine floor alone. The inner cap limits accepted iterations per outer call. An unfinished call continues with the same center, multipliers, steps and averaging history.
- Anderson activates after the center is accepted, primal feasibility meets the final target, and penalties are stable. It regularizes the small Gram system, bounds the correction relative to the unaccelerated update, and projects inequality multipliers onto their sign cone. Set `anderson_memory=0` to disable it.
- Certificates use the original box and an infinity-normalized direction. When a multiplier difference separates the finite bounds but misses stationarity on free columns, the port can refine it with matrix-free least squares. The default allows 32 refinement steps. For an equality system whose variables are all fixed or free, the first eligible projection has a larger budget of `certificate_affine_polish_steps=4096` to handle ill-conditioned free columns. Every refined direction must satisfy the original certificate tests. Set `certificate_polish_steps=0` to use raw iterate differences exclusively.

## CUTEst benchmark

An experimental configuration substitutes fixed variables before scaling and multiplies the initial QPALM penalty by the constraint count. This reduces the regularization needed for the free variables and strengthens early feasibility steps on the large equality-constrained cases. The reported solution still uses the original coordinates and the checker still reads the original matrices. Use `--config benchmarks/configs/fixed-equalities.cfg` with the solver or the CUTEst runner to try it on selected cases. The default settings continue to use the paper’s initialization. [Experimental settings](benchmarks/configs/fixed-equalities.cfg)

The benchmark manifest records the per-instance dimensions, statuses, solver times and rounded objectives from Appendix D. The published standard target is **104 accepted KKT points, 2 primal-infeasible and 1 dual-infeasible case**, with a 10-second shifted geometric mean of **4.4 s**. At high accuracy the targets are **98 KKT, 2 PI, 1 DI, 6 failures**, and **44.3 s**. The authors used an 80 GB H100 and a Xeon Platinum 8481C. [Per-case targets](benchmarks/cutest107.csv) · [Paper, §4.1, Table 2 and Appendix D](https://arxiv.org/pdf/2609.19557)

The supplied `benchmark-data/` directory has all 107 input models. They were decoded with CUTEst 2.7.0 and SIFDecode 3.1.1 using the default parameters of the pinned public SIF files, retaining fixed variables. Every model matches the published dimensions and has a provenance file with its SHA-256 digest. The paper lists dimensions and results without publishing hashes of its frozen matrices. [Pinned CUTEst SIF collection](https://github.com/ralna/SIF/tree/52453b216581d7801cabb6f892b5fce8ecff488a)

The independent checker requires Python 3.11+, NumPy and SciPy. Run both published profiles on an H100 from the project root.

```sh
python benchmarks/run_cutest.py ./build-cuda/pdnqp-solve benchmark-data --backend cuda --output benchmark-results/h100
```

To regenerate inputs, use the study's QPALM `.mat` files or an installed PyCUTEst library. Specify optional SIF parameter overrides in a JSON dictionary keyed by case name. The exporter checks dimensions and writes a new digest. It shifts the right-hand sides by the value of each constraint at zero and converts ranged rows into two one-sided inequalities. The QPALM extraction omits additive objective constants when the source MAT file has no `f0` field. [QPALM extraction script](https://github.com/Benny44/QPALM/blob/master/simulations/cutest_set/load_cutest_and_save_mat.m) · [PyCUTEst](https://jfowkes.github.io/pycutest/_build/html/interface.html)

```sh
python benchmarks/export_cutest.py regenerated-data --pycutest
python benchmarks/export_cutest.py regenerated-mat-data --mat-dir /path/to/nonconvexQPs
```

An alternative for machines without Fortran is the S2MPJ collection. The provided positional parameters select paper-sized instances for the supported families. The availability of a model and the dimensions of the resulting export are checked for every requested name. [S2MPJ model collection](https://github.com/GrattonToint/S2MPJ/tree/fea6a70048eaad28b13a08703ddbfdbf65cd9c30)

```sh
python benchmarks/export_cutest.py benchmark-data --s2mpj-dir /path/to/S2MPJ --parameters benchmarks/s2mpj_parameters.json --cases HS44 NASH NCVXQP1
python benchmarks/run_cutest.py ./build/pdnqp-solve benchmark-data --backend cpu --cases HS44 NASH NCVXQP1
```

The runner independently recomputes (14)–(16) on the unscaled matrices and includes bound violations. It verifies PI/DI directions against the matrices, then compares the outcome with the published classification. For each profile it keeps external tolerances fixed, halves the internal tolerances down to 1/128, and records the first accepted call's time. Each failure receives 3600 s under the published protocol. `attempts.csv` preserves all retries and solver counters. `cases.csv` pairs accepted objectives, statuses and times with Appendix D. `summary.json` includes status counts, SGM10, the input-set digest and differences from the paper. A missing input stops a full-suite run. A named subset produces subset statistics.

## Validation on this machine

The CPU regression tests passed on an AMD Ryzen 7 5700X3D. The [CRC pilot](benchmarks/row_shift_gpu.md) passed the CPU, CUDA and sparse product tests on A100 and L40S. The subsequent original-complementarity and projection schedule changes have CPU validation only. The following local CPU measurements are from the original solver release.

| CPU run | Limit per attempt | Accepted at 1e-4 | Accepted at 1e-6 |
| --- | ---: | ---: | ---: |
| 13 selected cases | 3600 s | 13 of 13 | 13 of 13 |
| All 107 cases | 5 s | 14 of 107 | 12 of 107 |

The selected cases included 50,000-variable QPNBAND. At both tolerances the independent checker accepted ten stationary points, primal-infeasibility certificates for LINCONT and NASH, and a dual-infeasibility certificate for STATIC3. At high accuracy HS44 returned an objective of −14.99999645. The paper reports −13 at its stationary point. [Selected cases and objectives](benchmark-results/cpu-cutest/cases.csv)

The five-second CPU profiles ran concurrently and measure coverage under a short deadline. In a separate standard-accuracy run with a 120-second cap, SOSQP1 and QPNBAND passed. A0ENDNDL and A2ENSNDL timed out. The full published comparison requires running the 3600-second profiles on the H100. [Standard diagnostic](benchmark-results/cpu-diagnostic-standard/cases.csv) · [High-accuracy diagnostic](benchmark-results/cpu-diagnostic-high/cases.csv) · [120-second run](benchmark-results/cpu-large/cases.csv)

## Budgeted Pitt CRC experiment

The version 2 Pitt CRC bundle uses the updated solver and the original set of 107 inputs. It runs both profiles on one 80 GB A100. The build, preflight, six pilots and all calibration attempts share the same 500-SU ceiling as version 1. The run guide includes the live cost check, submission command and incomplete-run scoring rules. [Pitt CRC experiment](benchmarks/crc/README.md)

## Sparse input format

The command-line input is whitespace-delimited ASCII. The header is `PDNQP1 n m n_equalities nnz_Q_upper nnz_A`. Next come the objective constant, the `n` linear costs, `n` lower and upper variable bounds, and the `m` right-hand sides, in that order. The remaining records are zero-based `row column value` triples, first for the upper triangle of the symmetric Hessian, then for the constraint matrix. Use `-inf` and `inf` for unbounded variables. The first rows are equalities and all remaining rows use `A x >= b`. The objective is `constant + cᵀx + 0.5 xᵀQx`. [Runnable HS44 example](examples/HS44.qp) · [Official HS44 definition](https://github.com/ralna/SIF/blob/master/HS44.SIF)
