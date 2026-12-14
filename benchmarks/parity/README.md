# Reproducing the solver settings comparison

December 14, 2026 · Candidate source `18df80a` · CPU · Windows · GCC 16.1.0 · C++17 · `-O3 -DNDEBUG`

## What each baseline tests

All 657 pairs matched against `9f630b6` and all 229 manual pairs matched against `6913027`. The archived CSVs are sorted by suite, profile, problem and arm. Each comparison included 2,144 non-timing trace samples. A separate no-solve check covered all 32 selector combinations at both accuracy levels on all 107 models.

- [comparison.csv](comparison.csv) uses [9f630b6](https://github.com/PHAYES915/PDNQP/commit/9f630b6355ac32529039cd3a6a02ba7c90eabd72), the first published version with both expansion flags. The previous binary receives the original literal options. The new binary expands those options and the [automatic configuration](../configs/automatic-solver.cfg) separately. All 90 fields must agree. The candidate solve then uses the automatic configuration. The reference and joint schedules run unchanged on both binaries.
- [historical.csv](historical.csv) uses [6913027](https://github.com/PHAYES915/PDNQP/commit/69130271370e6ffc9dfe452232432c0d674db22e). Both binaries receive the same literal candidate options with all policies manual. The old CLI exposes 82 defaults and has no expansion flag. The driver checks those defaults numerically and checks that the eight newer controls are neutral. It compares solution bytes, all original non-timing JSON fields and all original non-timing trace columns. Only the [explicitly listed newer counters](../crc/check_consolidation.py) are removed from the revised output. The settings hash in this file describes the revised binary's manual expansion.

The screen uses a 1,500-pass cap for each of 107 models at standard and high accuracy. A match means identical work, status and numerical results under that cap. It does not establish that the model converged. The two original schedules add 428 untraced pairs to the first comparison. The candidate adds 214 traced pairs to each comparison.

Both comparisons also use the original work limits from the eight standard core cases and seven extended high-accuracy cases. The 15 longer runs produced 682 trace samples, 4,642 row boosts, 53 multiplier fitting attempts, 1,706 Anderson steps and two feasibility restoration attempts per comparison. All eight standard cases and five high-accuracy cases passed independent verification. High-accuracy QPNBLEND and QPNBOEI2 exhausted 450,000 passes in both builds. The CSV separates numerical equality (`outcome`) from the independent long-run acceptance test (`verified`).

## Refactor check against `938094f`

The cleanup used the previous candidate binary as the baseline. The solver sources at `938094f` and `18df80a` are identical. All 657 CPU pairs matched, including solution bytes, non-timing metrics and 2,144 trace samples. The 15 longer runs reached the same 13 verified outcomes and the same two high-accuracy work limits. Both default exports were byte-identical. All 6,848 model, accuracy and policy combinations passed the separate no-solve check.

To reproduce the check, include `938094f` in the build loop below and use it as the baseline in the command with `--legacy`. After sorting by suite, profile, problem and arm, every column matches [comparison.csv](comparison.csv) except the two executable hashes. The measured binaries had these SHA-256 digests.

| Binary | SHA-256 |
| --- | --- |
| Before | `3d8ff87160fc061529eeec0f0270d019f3d9fd12e5bfb21fa58a1436bf075695` |
| After | `bd0731eb2b30f61ca9c142ef6e47d254b2e96fa1ef7204c760127a3cea5f2746` |

## Run locally

Use the same compiler and optimization settings for all three builds. From the project root with the Git history, the CUTEst exports, NumPy and SciPy available, these commands build the two published snapshots in separate directories. The example uses a POSIX shell and a single-configuration CMake generator.

```sh
for rev in 9f630b6 6913027
do
    mkdir -p "build/source-$rev"
    git archive "$rev" CMakeLists.txt include src tests | tar -x -C "build/source-$rev"
    cmake -S "build/source-$rev" -B "build/$rev" -DCMAKE_BUILD_TYPE=Release
    cmake --build "build/$rev" --parallel
done
cmake -S . -B build/current -DCMAKE_BUILD_TYPE=Release
cmake --build build/current --parallel
ctest --test-dir build/current --output-on-failure
./build/current/pdnqp-tests policies benchmark-data/*.qp
export PDNQP_TEST_SOLVER="$PWD/build/current/pdnqp-solve"
python -m unittest discover -s benchmarks/crc -p 'test*.py'
python benchmarks/crc/check_consolidation.py build/9f630b6/pdnqp-solve "$PDNQP_TEST_SOLVER" comparison.csv --legacy
python benchmarks/crc/check_consolidation.py build/6913027/pdnqp-solve "$PDNQP_TEST_SOLVER" historical.csv --historical
```

The CSV includes hashes for both binaries, the input, the resolved configuration and the point. Rebuilds can change binary hashes. Compare rows by suite, problem, profile and arm because workers finish in different orders. Timeouts and errors remain visible in the file. The driver exits unsuccessfully after the remaining groups finish if any comparison failed or timed out.

## CUDA coverage

The saved results are CPU-only. For a same-device comparison, configure each build with `-DPDNQP_CUDA=ON` and the same `-DCMAKE_CUDA_ARCHITECTURES` value. Run CTest on the GPU and append `--backend cuda --workers 1` to each comparison command. Use `--suite long` to restrict the comparison to the 15 longer cases. GPU time and allocation costs depend on the device and work limits. These commands do not request an allocation.

The native solver test compares automatic and resolved manual runs on the selected backend, including short rows and parallel mass reduction on a long row. The CUDA primitive tests separately compare mass calculations against the CPU implementation. No GPU measurements were made for this revision.
