# Adaptive outer penalties on CUTEst

Two mechanisms caused long runs in the earlier outer-iteration traces. On BLOWEYA a single initial residual set a weak shared penalty for 2,002 constraints. On SOSQP2 the original model remained infeasible while equation (17) repeatedly increased penalties on other rows. The experimental setting `adaptive_penalties=1` responds to both mechanisms. All problems use the same policy. [Earlier diagnosis](../benchmark-results/outer-audit/outer-iteration-diagnosis/report.md) · [Implementation](../src/outer_solver.cpp)

## The decision at each solve

1. At startup, measure how much of the squared, scaled row violation comes from the largest row. A share of at least 50% triggers the mean-squared form of the initial penalty formula when it would raise the starting penalty. This correction applies when the usual denominator exceeds one and the structural settings have not already selected row-count scaling. Both formulas obey the configured cap.
2. At each completed outer update, track the global primal violation and each active row in original units. A return to feasibility or a 25% reduction resets that observation window. A row also restarts its history when it becomes inactive, passes the usual split-residual progress test, or receives a normal penalty increase. After both global and row progress have stalled for 16 updates, allow the usual 1.1 growth on that row, even if the scaled feasibility guard has frozen updates. Suppress this extra increase when projected stationarity exceeds ten times feasibility, each measured relative to its own stopping tolerance. [Progress test](../src/adaptive_penalty.hpp) · [Settings](../include/pdnqp/solver.hpp)

## Matched CPU results

The four development models informed the rule. Six controls exercised established successes and a difficult case. The remaining 12 models were held out from the choice of rule and thresholds. Each model ran at both accuracies on the same CPU executable with equal budgets per pair. An accepted stationary return had to pass the independent full-model tests for feasibility and projected stationarity. Infeasibility returns required a verified certificate. [Panel and original budgets](../benchmark-results/adaptive-penalties/protocol.md) · [Scoring code](run_cutest.py)

| Panel | Standard baseline | Standard adaptive | High baseline | High adaptive |
| --- | ---: | ---: | ---: | ---: |
| Development | 1/4 | 3/4 | 1/4 | 1/4 |
| Controls | 5/6 | 5/6 | 5/6 | 5/6 |
| Holdout | 5/12 | 5/12 | 4/12 | 2/12 |
| Total | **11/22** | **13/22** | **10/22** | **8/22** |

- **SOSQP2, standard.** The adaptive solver reached a verified point in 918 outer calls and 144,241 KKT passes. The baseline used 2,288 calls and exhausted 500,000 passes. The startup correction did not fire. Extra row growth occurred on 227 outer updates.
- **BLOWEYA, standard.** The startup correction raised the initial penalty from 0.000126 to 0.252. The solver then reached a verified point in 1,099 calls and 218,231 passes, with zero extra row increases. The baseline exhausted 450,000 passes. [Development results](../benchmark-results/adaptive-penalties/development.jsonl) · [Startup traces](../benchmark-results/adaptive-penalties/start-traces/)
- **BLOCKQP1 and A5NSDSIL.** BLOCKQP1 took exactly 2,069 passes at standard accuracy and 3,245 at high accuracy with either policy. Both A5NSDSIL profiles exhausted 450,000 passes. The existing structural settings already selected row-count initialization there, and the adaptive rule made zero extra row increases. The ten accepted controls also used exactly the same passes in both arms. [Controls](../benchmark-results/adaptive-penalties/controls.jsonl)
- **SOSQP1, holdout.** At standard accuracy the stronger start reduced work from 22,724 to 2,095 passes even though outer calls increased from 29 to 46. Both points passed the requested residual tests. Their objectives were −0.22457 and 0.00434, respectively. At high accuracy the baseline passed in 49,215 and the adaptive arm exhausted 120,000 passes. FERRISDC accounted for the second high-accuracy loss. The baseline passed in 225,495, and adaptive stationarity was still 1.015 times its target at 250,000. [Holdout results](../benchmark-results/adaptive-penalties/holdout.jsonl)

## Follow-up checks

At a matched 1.5-million-pass high-accuracy limit on the two standard development gains, SOSQP2 passed in **694,323** adaptive passes and the baseline exhausted the budget. BLOWEYA exhausted the budget in both arms. The adaptive point was primal feasible, with stationarity still 75.7 times its target. [Extended development results](../benchmark-results/adaptive-penalties/high-extended.jsonl)

On SOSQP1, disabling only the initial correction restored both baseline pass counts exactly. The full adaptive policy still exhausted a larger 500,000-pass high-accuracy budget. The common startup penalty had increased from 0.0001 to 0.016. These comparisons identify the starting penalty as the cause of both the standard gain and the high-accuracy regression on this problem. [Startup ablation](../benchmark-results/adaptive-penalties/sosqp1-start-ablation.jsonl) · [Extended SOSQP1 test](../benchmark-results/adaptive-penalties/sosqp1-high-extended.jsonl)

After scoring the holdout, we doubled the original cap for every pair in which either arm reached the cap within ten times both residual targets. Exactly two pairs qualified. On **GOULDQP1, standard**, row recovery produced a verified solution in **100,822** passes. The baseline exhausted 180,000. On **FERRISDC, high**, the adaptive solver passed in **256,918**, using 13.9% more work than the baseline's 225,495. These follow-ups explain the effect of the cutoff and are scored separately from the primary table. [GOULDQP1 follow-up](../benchmark-results/adaptive-penalties/gouldqp1-standard-close.jsonl) · [FERRISDC follow-up](../benchmark-results/adaptive-penalties/ferrisdc-high-close.jsonl)

Both policies accepted 21 of 44 primary problem/accuracy pairs. The standard gains on the development cases, the transfer of row recovery to GOULDQP1 and the high-accuracy losses support keeping the policy available as an opt-in. The same concentration test detects a weak starting penalty on BLOWEYA and selects a start that makes tight stationarity harder to reach on SOSQP1. [Audited counts and model hashes](../benchmark-results/adaptive-penalties/summary.json)

## Reproduction

Build the solver in release mode and use the benchmark Python environment with NumPy and SciPy. Each invocation writes a new JSONL file. The driver defaults to one worker and records the executable hash, model hash, status, residual ratios and KKT-pass count for each solve. The comparison used GCC 16.1.0 with `-O3` and concurrent workers. The native regression suite and all ten CRC harness tests passed locally. GPU wall time and the full 107-case acceptance rate remain open measurements.

```sh
python benchmarks/adaptive_penalties.py ./build/pdnqp-solve development.jsonl --panel development
python benchmarks/adaptive_penalties.py ./build/pdnqp-solve controls.jsonl --panel controls
python benchmarks/adaptive_penalties.py ./build/pdnqp-solve holdout.jsonl --panel holdout
python benchmarks/adaptive_penalties.py ./build/pdnqp-solve high-extended.jsonl --cases SOSQP2 BLOWEYA --profiles high --passes 1500000
```
