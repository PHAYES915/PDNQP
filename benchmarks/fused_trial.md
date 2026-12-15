# Fused inner trials

The expert switch `fused_trial=1` selects the fused schedule on both backends. Use `fused_trial=0` for the previous schedule. The earlier `fuse_short_row_dual` switch only affects that previous schedule and still requires `short_row_spmv=1`. A config saved before fusion needs an explicit `fused_trial=0` to reproduce the old launch sequence.

## Reading the kernels

When all three sparse products can use serial CSR row dots, [an inner trial](../src/inner_solver.cpp) takes three CUDA launches.

1. Commit the last accepted candidate to the current and averaged points before overwriting the same component with the new primal step.
2. Compute rows of `Hw` and `Bw`. Each dual step reads its own freshly computed row of `Bw`.
3. Compute rows of `Bᵀy` and reduce the movement and interaction terms. The last block applies the acceptance test in equation (31).

On CUDA, row dots apply to empty matrices and matrices with at most eight entries per row when short rows are enabled. Each matrix is selected independently. A cuSPARSE plan retains its own multiply. The three-launch count excludes checks, restarts and outer work.

The [reduction](../src/execution.hpp) uses the same grid-stride traversal and warp tree as the separate kernels. A device-scoped acquire/release counter publishes the partials. The last block sums them in the original block-index order, independent of arrival order. The scratch storage and counter belong to a single ordered stream. Do not share them across concurrent streams.

**Point lifetime matters.** A check commits the pending candidate before measuring residuals and clears the acceptance flag, including for stop-only checks. A continuation may carry a pending candidate across calls. The outer loop extracts only after convergence. A new subproblem initializes the flag to zero.

## CPU diagnostics

The default CPU build keeps the fused CSR path so the row calculations can be tested without a GPU. Setting `fused_trial=0` exercises the separate schedule. CPU and CUDA use different reduction trees, so compare both schedules on the same backend.

An optional OpenMP build distributes passes of at least 16,384 components across threads. Workers evaluate independent terms, then the calling thread merges them in ascending index order. A reusable buffer holds at most 65,536 terms per result type per calling thread. This preserves the serial addition order even across tile boundaries. CPU kernels must restrict writes to their own indices.

```sh
cmake -S . -B build-omp -DCMAKE_BUILD_TYPE=Release -DPDNQP_OPENMP=ON
cmake --build build-omp --config Release --parallel
ctest --test-dir build-omp -C Release --output-on-failure
OMP_NUM_THREADS=4 ./build-omp/pdnqp-solve benchmark-data/QPNBAND.qp --backend cpu \
    --config benchmarks/configs/automatic-solver.cfg --set kkt_pass_limit=1500
```

On Windows, set `$env:OMP_NUM_THREADS = "4"` in PowerShell before running the executable. The OpenMP CPU test compares one and four threads on a 65,537-component inner problem with both trial schedules.

### Ryzen 7 5700X3D timing

Median microseconds per KKT pass from four runs per configuration on Windows with GCC 16.1, Release, standard accuracy and the automatic config. Runs reversed order on alternate repeats. All reached the 1,500-pass ceiling. The saved points and non-timing metrics agreed within each model.

| Model | Serial build | OpenMP 1 | OpenMP 4 | OpenMP 8 |
| --- | ---: | ---: | ---: | ---: |
| QPNBAND | 1,191.3 | 1,215.4 | 842.8 | 744.5 |
| SOSQP1 | 100.7 | 103.5 | 103.2 | 104.0 |
| A0ENDNDL | 478.3 | 495.9 | 398.2 | 402.0 |

The initial 4,096-component cutoff cost SOSQP1 about 215 µs/pass with eight threads. The higher cutoff keeps its small loops serial. A separate serial experiment with CSR products outside the trial loops improved QPNBAND and A0ENDNDL by about 5% each but slowed SOSQP1 by 11%. The default retains direct coverage of row fusion.

To verify the diagnostic against serial execution, run the [comparison driver](crc/check_consolidation.py) with the serial binary first and the OpenMP binary second. Set `OMP_NUM_THREADS=2`. The December 15 CPU run matched 229 pairs and 2,144 non-timing trace samples. These included both accuracy screens for 107 models and 15 longer runs. Both builds exhausted the high-accuracy work limits on QPNBLEND and QPNBOEI2.

## Validation and timing

Run CTest with `--output-on-failure`. The [paired tests](../tests/fused_trial_tests.cpp) compare both schedules on each backend. They cover scalar, unconstrained-row, equality, inequality, mixed and long-row problems under four configurations. [CUDA primitive tests](../tests/cuda_spmv_tests.cu) also replay the reduction at block boundaries and beyond the grid cap.

The CPU comparison against `b6677e4` matched all 657 pairs, including solution bytes and 2,144 non-timing trace samples. The 642 short comparisons stop at 1,500 KKT passes or earlier. Of 15 longer runs, 13 passed independent verification. High-accuracy QPNBLEND and QPNBOEI2 hit the same work limit in both versions.

The [CRC panel](crc/fused_trial.py) runs NCVXQP4, SOSQP2, A5NSDSIL and QPNBLEND at `1e-4` and BLOCKQP1 at `1e-6`. It uses the automatic configuration, short rows, a warmed CUDA context and a 16,000-pass ceiling. It runs each pair twice in opposite orders. The worker requires CUDA parity and all other CTests before timing. All four runs per case must agree on the solution digest and every non-timing JSON field.

The output directory holds the points, raw `runs.jsonl` and a `summary.csv` with median solve microseconds per KKT pass. Speedup is the separate median divided by the fused median. This includes setup, checks and outer work. Two samples per arm are a screening measurement. Profiling is still needed to attribute any change specifically to launch latency.

The `fused-openmp` panel builds CUDA and OpenMP together and adds QPNBAND to the five cases above. Its maximum inner row widths are 3, 4 and 1 for `H`, `B` and `Bᵀ`. All three products can therefore run inside the trial kernels. The timed solves use CUDA. OpenMP is exercised by the CPU tests.
