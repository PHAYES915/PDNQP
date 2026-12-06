# High-accuracy equality multiplier experiment

The primary comparison uses the same A100, starting point, timing convention, external tolerance of `1e-6` and 14 solver seconds per problem, arm and repeat. There are three repeats in rotating order. All arms start from zero. Only the CUDA context is initialized before timing. Calibration may halve the internal tolerance, with all calls charged to the same 14-second budget. A timed-out call counts as a failure even when its final recorded point passes. Each successful first repeat saves its point for a separate verification.

| Arm | Settings |
| --- | --- |
| reference | Fixed-variable reduction, row-scaled initial penalty 60, interval 96 on eligible cases |
| tuned | Same reduction, initial penalty 180, interval 24 on eligible cases |
| audit | Tuned plus an original-coordinate KKT test after a near-feasible stationarity stall |
| polish | Audit plus up to 30 LSQR iterations and three damping candidates |

All arms enable short-row products. The tuning gate requires at least 5,000 variables, at least half fixed, at least one nonfixed variable, and positive equality-only row count. Other cases use the common settings and omit the duplicate reference arm. The acceptance feature itself only requires equality rows, feasibility and a stationarity stall near tolerance. The original KKT audit includes every row and variable. Only unbounded variables with nonzero constraint columns enter the least-squares operator.

A2ENDNDL is the development failure. A5ENDNDL and A5NSDSDL are previous success and cutoff controls. The prospective holdouts for this feature are A2ENINDL, A5NNDNIL, A0NSDSSL and FERRISDC. NASH and HS44 check certificate and inequality paths. All nine models must have distinct hashes. Compare acceptance first, then median total solver seconds over successful repeats. A gain confined to the development problem warrants a targeted option. Broader adoption requires a repeatable holdout gain and preservation of the reference arm's accepted cases. These diagnostic deadlines are shorter than the paper's one-hour limit.

To reproduce, run `python benchmarks/crc/package_equality_polish.py equality-polish-v1.tgz` from a checkout with the frozen benchmark data and SciPy available. Extract the archive into a fresh project directory beside `cutest107-crc-fixed-equalities-v1`, which supplies the data. Run `sbatch --test-only benchmarks/crc/equality_polish.sbatch` inside the extracted directory and use `sbatch --parsable benchmarks/crc/equality_polish.sbatch` to submit. The single job includes the CUDA build, regression tests, and all paired solves in its 32-minute limit.
