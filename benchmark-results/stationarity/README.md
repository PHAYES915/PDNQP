# Absolute stationarity follow-up

[Research note, section 8](../../docs/curvature-study.pdf) · [Original-coordinate audit](audit.csv) · [Paired transfer results](holdout.csv)

The initial development study is preserved at commit `e5a3416`. The new runs used the automatic profile on a local CPU with both tolerances at 1e-4, no warm starts and no new settings. These are solver results from development cases. The 22-second panel ran up to three processes concurrently. Single timings are diagnostic. We have no new GPU results.

All nine NCVXQP cases met the independent absolute audit. The maximum projected residual was 4.74e-5. A solver status of stationary still refers to the configured stopping rule. Use the absolute_ok field separately and require successful termination. The raw check includes primal violations, projected stationarity, multiplier signs and minimum complementarity. The audit also reports the maximum slack–multiplier product and the free-variable gradient norm.

## LEUVEN4

The candidate timed out. Column 388 has no incident equality. The smallest incident inequality slack is over 0.017, so at absolute tolerance 1e-4 each corresponding multiplier has magnitude at most 1e-4. Their combined contribution can change the gradient by at most 0.00893. The observed objective gradient is about -8117, and the upper bound is far enough away that projection cannot absorb this error. The point itself must change.

Four additional 20,000-pass runs isolate the proximal margin and inner tolerance floor. The standard run and the floor-only run reached identical points. Lowering the proximal margin changed the trajectory and reduced the projected residual, but sacrificed objective quality and still failed. The traces record the completed outer updates. The different margins were diagnostics only.

## Reproduce

Run `python benchmarks/stationarity.py --solver PATH_TO_PDNQP_SOLVE --out build/recheck` from the project root with NumPy and SciPy. This runs sequentially for easier diagnosis. Timestamps, time-limited points and the number of completed updates may vary. Prior rows are included if historical local point files are available. The audit and summary tables are tracked. Large point files are local.

For the paired transfer comparison use the six QPLIB and 60 synthetic inputs from the [earlier study](../curvature/README.md). Cap each run at ten seconds and 35,000 passes. Both binaries reached 57 standard successes. The absolute count rose from 24 to 25, with QPLIB 8777 improving from 9.89 to 3.09e-8 projected error. These inputs were previously inspected and are now regression cases.
