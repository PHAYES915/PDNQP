# Structural correction diagnostics

The original study used commit `e5a3416`. Use that revision to reproduce the historical ablation. The [stationarity follow-up](../stationarity/README.md) covers the subsequent changes.

The [research note](../../docs/curvature-study.pdf) reports the frozen local tests. The earlier [screening study](findings.md) used offline Python trial points. Use the following files for the subsequent C++ implementation.

| Data | Scope |
|---|---|
| [ablation.csv](ablation.csv) | Seven cumulative CPU builds on five prior failures and six controls. |
| [holdout.csv](holdout.csv) | Exchange baseline and final CPU candidate on 66 additional cases. |
| [product-cpu.csv](product-cpu.csv) | Separate C++ cold solves of all 45 matching CUTEst product models at 128 passes and three seconds. |
| [residual-audit.csv](residual-audit.csv) | Raw residuals from the earlier GPU sweep and selected local candidate runs, including the 45 product solves. |
| [saved-sweep-absolute.csv](saved-sweep-absolute.csv) | Original-coordinate audit of the 104 noncertificate outcomes in the earlier GPU sweep. |
| [timing-audit.csv](timing-audit.csv) | Shift-10 means in seconds. The last row assigns a hypothetical 3600 seconds to the five C++ failures. |

The ablation arms start with optional terminal polishing disabled, then restore the legacy routines. Exchange adds the BLOCKQP cold face guess. Linear adds the finite-box restoration trigger and oracle. Endpoint uses existing multipliers after the move. Refit adjusts them. Product adds the one-zero-per-pair heuristic last. The variants share the same core and numerical settings except for the explicitly disabled stages. All experiments use unscaled input data and a separate original-coordinate audit. For an absolute success require both standard and absolute_ok. Charged passes include sparse solves. They are accounting units and do not imply equal cost.

## Reproduction on Windows with MinGW

From the project root, build Release with CMake and MinGW Makefiles in `build/curvature/cpu`. Use Python with NumPy and SciPy, one BLAS thread per process. Run `python benchmarks/build_ablation.py` then `python benchmarks/ablate.py`. The builder edits separate temporary translation units under the build directory. It fails if the expected ablation locations have changed. Rebuild the Release objects before rebuilding variants.

For the holdout, use [the public QPLIB listing](https://qplib.zib.de/instances.html). The six files in `benchmarks/curvature_holdout.py` are QCL minimization problems with indefinite objectives. Put their matching qplib and sol files under `build/curvature/holdout`. Download both formats from QPLIB. Run `python benchmarks/curvature_holdout.py` and `python benchmarks/ablate.py --holdout`. Each exported model has a digest and provenance entry. No starting point from the reference solution enters the solver. Two cases resemble CUTEst families. The synthetic results are sensitive to the chosen distribution.

Run `python benchmarks/timing_audit.py` with the saved job 4941657 files available. Recomputing historical point residuals and structural screens also requires the original solution vectors, which are omitted from Git. The ablation and holdout are short concurrent CPU diagnostics. The original sweep used an L40S and different limits from the paper. No H100 comparison is implied.
