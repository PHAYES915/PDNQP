# Reproduce the 107 CUTEst cases on Pitt CRC

Run both PDNQP accuracy profiles on the same GPU, with a single service-unit budget for compilation, tests, pilots, and measurements. The release includes 107 dimension-checked models and their SHA-256 digests. The paper used an 80 GB H100. This experiment uses one 80 GB A100-SXM4 on Pitt’s GPU cluster, partition `a100_nvlink`. The numerical targets are directly testable. The time comparison is specific to the A100. [PDNQP paper, §4.1, Table 2 and Appendix D](https://arxiv.org/pdf/2609.19557) · [Pitt GPU specifications](https://crc.pitt.edu/overview-crc-services/computing-hardware)

Version 2 builds the updated solver from source. The 107 input files, acceptance checker and scoring protocol carry over from version 1. The packaged `benchmark-results/cpu-*` directories record the original CPU runs.

## What the budget buys

The one serial Slurm allocation requests one GPU, four CPUs and 16 GiB of node memory. The published A100 rate is 8 SU per GPU-hour. CRC charges allocated walltime, including time spent loading models, checking results, and repeating calibration attempts. The job exits as soon as the work finishes. [CRC service-unit accounting](https://crc-pages.pitt.edu/user-manual/slurm/service-units/) · [CRC walltime tiers](https://crc-pages.pitt.edu/user-manual/slurm/job-limits/)

| Phase | GPU allocation | Planning allowance at 8 SU/hour |
| --- | --- | ---: |
| Local tests, login-node discovery, Slurm test-only validation | None | 0 SU |
| Build, verify the inputs, run CPU and CUDA regression tests | First 30 minutes at most | 4 SU maximum |
| Six standard-accuracy pilots | Next 15 minutes at most | 2 SU maximum |
| Both 107-case profiles and reporting | All remaining time in the same allocation | Shared remainder |
| Entire job at its requested 60-hour limit | One allocation | **480 SU** |
| Entire reservation, including two additional hours of accounting headroom | Same allocation | **496 SU** |

**Estimated use is about 185 SU.** The two published tables sum to 11.30 assigned hours, including six one-hour high-accuracy failures. The estimate allows twice that sum for this implementation, slower hardware, retries and checking, plus 30 minutes for setup and pilots. This is a planning assumption. A complete reproduction could require more time than the allocation.

**The experiment ceiling is 500 SU.** The login-node check reads the partition weights, billing flags, time limit and kill grace. It shortens the requested walltime when the live rate or grace needs more headroom. The controller submits a single held, non-requeueable job, checks its effective billing TRES, account, QoS usage factor, and time limit, and then releases it. An unknown rate or an effective charge above the quote keeps the job held. The paid job rechecks its actual allocation before building. Versions 1 and 2 share a per-user submission receipt that prevents a second paid allocation across both bundles. The calculation assumes CRC applies the verified billing configuration for that allocation.

## Run on CRC

Upload the tarball and its adjacent `.sha256` file to your chosen persistent CRC project directory. The Open OnDemand file manager works for this step. In a **CRC login-node terminal**, from that directory, run:

```bash
sha256sum -c pdnqp-cutest107-crc-v2.tar.gz.sha256
tar --keep-old-files -xzf pdnqp-cutest107-crc-v2.tar.gz
cd cutest107-crc-v2
python3 benchmarks/crc/control.py plan
```

Select a software environment providing **CUDA Toolkit 12 or newer, a compatible C++17 host compiler, CMake and CTest 3.22 or newer, and Python 3.11 or newer with NumPy and SciPy**. Use `module spider cuda`, `module spider cmake` and `module spider python` to see the installed versions, then use `module load` for the versions you select. An existing Python virtual environment works. The controller records the resolved modules, interpreter and tools and reuses them on the compute node. [CRC application environment](https://crc-pages.pitt.edu/user-manual/applications/application-environment/)

Use the name of the GPU allocation you intend to charge. If needed, list your associations with `sacctmgr -nP show assoc where user="$USER" cluster=gpu format=Cluster,Account,User` and check the group balance with `crc-usage`. Set `SLURM_ACCOUNT` to the chosen account in **your CRC shell**. The account name is the billing allocation.

```bash
python3 benchmarks/crc/control.py check --account "$SLURM_ACCOUNT"
```

`check` verifies the association, GPU features, software and current SU budget, and calls Slurm’s test-only validation. It prints the proposed command and cost. To start that one paid experiment, run:

```bash
python3 benchmarks/crc/control.py submit --account "$SLURM_ACCOUNT"
```

Use the controller for submission. It supplies the verified time limit and allocation receipt required by the batch script. The shared per-user receipt is stored at `~/.local/state/pdnqp/cutest107-crc-v1.json`. If submission loses its response, the intent remains reserved. Use the unique comment token from the receipt and `squeue -M gpu -u "$USER" -o "%i %j %T %r %k"` to find the exact held job. From the bundle that originally submitted the job, run `python3 benchmarks/crc/control.py release --job-id JOB_ID` to revalidate and release it. This recovery action creates no additional allocation.

## How a case is scored

1. Preflight verifies the release checksums, the published dimensions, and the frozen dataset digest. It compiles a Linux Release executable for `sm_80`, runs CTest on the CPU and GPU, and records the actual GPU identity, driver, toolchain, CPU affinity, software versions, solver hash and default settings.
2. The six pilots cover HS44, NASH, LINCONT, STATIC3, QPNBAND and A0ENDNDL. HS44 exercises the full solver-to-independent-checker path. The two primal certificates, one dual certificate and two larger problems probe numerical behavior. Pilot timings and outcomes are recorded separately.
3. Production interleaves standard (`1e-4`) and high (`1e-6`) accuracy. Every case gets its first attempt at both profiles before long retries. The solver always receives the paper’s 3600-second limit and starts from zero. During this first pass a separate 60-second wall-clock watchdog can interrupt a slow call. A normally completed call counts. An interrupted call is marked `CENSORED` and queued at the same tolerance for a fresh full-length attempt.
4. Each completed attempt uses the existing independent checker on the original matrices, including variable bounds and certificate verification. After an external rejection the internal tolerance halves, down to 1/128 of the profile tolerance. A native one-hour timeout, or eight completed unsuccessful calibration attempts, produces a scored failure. A scheduling cutoff or execution error stays visible as incomplete.
5. After the coverage pass, standard accuracy gets first use of one third of the remaining time. High accuracy then gets the available balance. Unused high-accuracy time returns to standard. Within a profile, pending cases start in ascending order of published solve time and calibration retries move to the back of the queue. The worker reserves the final ten minutes for closeout. This ordering favors measuring more cases when the allocation is tight.

A profile earns a full score once all **107** outcomes are resolved. Scoring assigns 3600 seconds to a genuine failure, takes the first accepted solver-call time for a success, and computes the shifted geometric mean with shift 10. The report compares the measured success count, per-case classification and timing against Appendix D. The paper targets **107 successes and 4.4 s** at standard accuracy, and **101 successes and 44.3 s** at high accuracy. Interrupted cases keep their own status and the full-profile score stays empty. [Frozen paper targets](../cutest107.csv)

## Results and accounting

From the release root on CRC, run:

```bash
python3 benchmarks/crc/control.py status
python3 benchmarks/crc/campaign.py report crc-results-cutest107-crc-v2
```

`status` reads the one allocation’s Slurm record, including elapsed seconds, exit code, allocated billing TRES and the corresponding SU estimate. CRC’s `crc-seff` or `crc-job-stats` can provide the site accounting view. The job log is `crc-JOB_ID.out`. The results directory contains:

- `summary.json` and `cases.csv` with complete or partial counts, paper comparisons and per-case objectives.
- `attempts.jsonl` with pilot, coverage and full attempts, tolerance, residuals, counters and elapsed walltime.
- `solutions/standard/` and `solutions/high/` with the accepted original-space points and infeasibility certificates. Each archive's digest is recorded in its attempt.
- `allocation.json`, `actual-allocation.json` and `provenance.json` with the reservation, actual GPU and software.
- `finished.json` with separate flags for a successful job body and complete numerical coverage.

Each attempt is flushed to persistent storage. The `report` command rebuilds the tables after an interruption using the durable events. Retrieve this results directory and the job log together to compare solver revisions. [CRC accounting commands](https://crc-pages.pitt.edu/user-manual/slurm/service-units/)

## Run the budget and scoring tests locally

```bash
python3 benchmarks/crc/test_crc.py
```

These tests use a mock scheduler. They exercise the credit ceiling, duplicate submission protection, a lost Slurm response, a changed effective charge, interrupted attempts, calibration and complete versus partial scoring. Set `PDNQP_TEST_SOLVER` to a local CPU solver executable to add eight actual solver/checker calls covering HS44, LINCONT, NASH and STATIC3 at both tolerances. On a machine with Python 3.11+, NumPy and SciPy, the tests consume zero CRC SUs.
