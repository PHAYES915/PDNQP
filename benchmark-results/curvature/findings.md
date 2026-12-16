# Constraint-preserving curvature across 107 CUTEst models

Offline replay of standard sweep 4941657 at absolute and relative tolerance 1e-4. The baseline has 99 KKT outcomes, three infeasibility certificates and five timeouts. The CSV files describe candidate points from local numerical experiments. No new C++ or CUDA timings or solver exit statuses were measured.

## The five timeouts

| Model | Saved retry issue | Offline intervention | Result |
|---|---|---|---|
| A0NSDSIL | Dual ratio 37.96 | Select a bound in each product and solve the remaining equalities | Objective 2.026735 to zero, max equality error 1.66e-12 |
| A2NSDSIL | Dual ratio 277.27 | Same choice rule and solve, then clip roundoff at bounds | Objective 2.971836 to zero, max equality error 2.48e-8 |
| NCVXQP3 | Primal ratio 4.60 | Restore feasibility with one linear optimization, then take two feasible line searches | Objective fell by 1.78 million, max equality error 6.93e-14 |
| NCVXQP9 | Primal ratio 1.86 | Same three linear optimizations | Objective fell by 5.79 million, max equality error 4.00e-14 |
| LEUVEN4 | Dual ratio 14.63, complementarity 32.21 | Exchange between variables 379 and 388 (zero-based) | Objective fell by 24,145, dual and complementarity still fail |

A ratio of one is the cutoff. Both coverage and retry points gave the same four numerical successes. Both A-series trials select the same face independently of the saved point. The two NCVXQP successes used SciPy HiGHS and its equality multipliers. A standalone short curvature step left each of their primal ratios unchanged. The first LP step restored feasibility at a cost in objective on both retries. Subsequent steps minimized the quadratic on the segment to a new LP vertex. Their retry directions had positive curvature, so these improvements cannot be credited to negative curvature.

The NCVXQP projected dual residual is bounded by the box width of 9.9. Its allowed absolute thresholds were already 169.83 and 68.62 before repair. The normalized dual check is weak here. Track a linear minimization gap or an unscaled free-variable gradient before claiming strong stationarity.

## Why the product rule works

On 45 models, removing fixed zeros leaves a sum of nonnegative weighted products of disjoint pairs with zero constant. Zero is a lower bound on the feasible objective. For each pair, both variables occur in a single equality each. Pick the variable with the smaller absolute right-hand side divided by its absolute coefficient and fix it to zero. Ties select the second variable. At least one right-hand side is zero in every pair in this sample. This is a heuristic for identifying a promising set of active bounds. The algebraic lower bound is general, the choice heuristic needs further testing on other datasets.

With one zero per pair, setting the equality multipliers to zero satisfies projected stationarity whenever all bounds hold. Every nonzero gradient is nonnegative at a lower bound or on a fixed variable. The experiment checked the original model after clipping. All 45 hit objective zero within the standard feasibility tolerance, with 24 direct sparse factorizations and 21 linear feasibility solves for singular systems. Some use a narrow equality residual band. This does not certify exact feasibility. Selecting the smaller saved partner instead succeeded directly on only 20 of the 24 nonsingular systems.

The largest opportunities beyond the timeouts are A0NNDNIL, A2NNDNIL, A5NNDNIL and A5NSDSIL. Their prior objectives were 3.43, 36.41, 30.24 and 1.62. Most other product cases were already near zero.

A0NSDSIL demonstrates why endpoint tests matter. Removing the equality repair from the retry displacement gives a direction with maximum row change 1.08e-13, initial slope +7763.44 and curvature -15530.93. The full move lowers the objective by 2.026735 despite the initial ascent. On A2NSDSIL the corresponding pure direction is immediately blocked by a bound. A simultaneous equality correction makes the alternative face accessible.

## Other models

- The short scan found negative curvature preserving every row on 16 models, and preserving equalities on 29 including those 16. Sixteen had a material short step after accounting for bounds and inequality slack. Of those, 13 were passing controls.
- Eleven controls improved and stayed within tolerance with unchanged multipliers. These were HS44, HS44NEW, LEUVEN3, LEUVEN5, LEUVEN6 and NCVXQP1, 2, 4, 5, 6 and 8. BIGGSC4 and HATFLDH instead reached a dual ratio near 1.865. Reject such moves on an already accepted solution.
- A wider projected search on 43 remaining KKT cases added QPNBOEI2, with a 1.71 drop from 1.62 million. Fifteen cases including BLOCKQP1, 3 and 5 had curvature but no material improvement from the sampled moves at their saved points. There were 27 without a hit and three certificates left alone.

## Implementation order

1. Detect the product structure after fixed-variable elimination. Try a sparse face solve first, with residual verification and fallback on singularity or failure. Benchmark the LP alternative separately before adding any dependency.
2. Trigger a separate equality repair on persistent primal stalls. Compare the linear optimization reference against a cheaper bounded projection and measure objective recovery, unscaled residuals and elapsed time.
3. Test paired moves on the active face using equality preservation, slack-limited line intervals and both endpoints. Update active rows and refit multipliers on LEUVEN4. Keep the incumbent until original-coordinate checks pass.

## Reproduction

Run scan.py, project.py, replay.py and summarize.py in that order with Python, NumPy and SciPy in this directory and the local benchmark exports and saved sweep in place. The scan checks the exports against their recorded SHA-256 values. Use one BLAS thread per worker.

- cases.csv joins the findings and original outcomes for all 107 names.
- screen.csv counts unit-normalized negative directions from empty columns, proportional pairs, singleton cancellations of up to 12 rows and coupled pairs with empty constraint columns. Curvature must be below -1e-10 and row error below 1e-10. Trials are capped at unit length, may not worsen existing violations, and must lower the objective by more than 1e-8 times the larger of one and the absolute variable objective. Product fields distinguish direct solve outcomes and the singular fallback.
- projected.csv records a seeded random subspace and Hessian images projected onto equality constraints or the active face. Directions with row error above 1e-9 were discarded. This finite search cannot rule out other directions.
- replay.csv records each stage on the misses and the 13 short-step controls. The numerical flag checks primal, projected dual, multiplier sign and complementarity using the external audit formulas. It excludes runtime and termination status. A curvature column refers to the actual displacement and can include feasibility repair. The pure exchange rows also report the unclipped direction separately.
