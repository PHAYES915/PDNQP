# PDNQP file dependencies

27 solver files · 3 test files · 63 direct project includes

The first two graphs follow each file's quoted `#include` directives. Arrows point from a file to a header it includes. They omit system headers. The [CMake graph](#build-targets) shows where the compiled implementations enter the build.

## Solver files

Blue nodes are C++ source files. Green nodes are internal headers. The public interface is `include/pdnqp/solver.hpp`. Gold denotes CUDA-only files or libraries. All other solver files live in `src/`.

```mermaid
flowchart LR
    n0["adaptive_penalty.hpp"]:::header
    n1["execution.hpp"]:::header
    n2["anderson.hpp"]:::header
    n3["budget.hpp"]:::header
    n4["solver.hpp"]:::api
    n5["certificates.hpp"]:::header
    n6["cuda_kernels.cu"]:::gpu
    n7["equality_face.hpp"]:::header
    n8["equality_polish.hpp"]:::header
    n9["residuals.hpp"]:::header
    n10["equality_polish.cpp"]:::unit
    n11["inner_solver.cpp"]:::unit
    n12["inner_solver.hpp"]:::header
    n13["scaling.hpp"]:::header
    n14["main.cpp"]:::unit
    n15["model_digest.hpp"]:::header
    n16["metrics.hpp"]:::header
    n17["policies.hpp"]:::header
    n18["outer_residuals.hpp"]:::header
    n19["outer_solver.cpp"]:::unit
    n20["polish.hpp"]:::header
    n21["polish.cpp"]:::unit
    n22["problem.cpp"]:::unit
    n23["scaling.cpp"]:::unit
    n24["face_repair.cpp"]:::unit
    n25["curvature.cpp"]:::unit
    n26["reduced_face.cpp"]:::unit
    n26 --> n20
    n26 --> n9
    n24 --> n20
    n24 --> n9
    n25 --> n20
    n25 --> n8
    n25 --> n9
    n0 --> n1
    n2 --> n1
    n3 --> n4
    n5 --> n1
    n6 --> n1
    n7 --> n8
    n7 --> n3
    n7 --> n9
    n10 --> n8
    n10 --> n3
    n10 --> n9
    n8 --> n4
    n1 --> n4
    n11 --> n12
    n12 --> n1
    n12 --> n13
    n12 --> n3
    n14 --> n4
    n14 --> n15
    n14 --> n16
    n14 --> n17
    n16 --> n4
    n18 --> n1
    n19 --> n12
    n19 --> n0
    n19 --> n2
    n19 --> n5
    n19 --> n8
    n19 --> n7
    n19 --> n18
    n19 --> n20
    n19 --> n16
    n19 --> n9
    n17 --> n4
    n21 --> n20
    n21 --> n8
    n21 --> n9
    n20 --> n3
    n22 --> n4
    n22 --> n17
    n22 --> n9
    n9 --> n4
    n23 --> n13
    n13 --> n4
    classDef unit fill:#e5efff,stroke:#5880b9,color:#13345e
    classDef header fill:#e7f6f0,stroke:#579c84,color:#133f32
    classDef api fill:#283b55,stroke:#283b55,color:#ffffff
    classDef gpu fill:#fff2d9,stroke:#b88d47,color:#654009
```

## Test files

These 12 additional includes come from `tests/`. The test sources use the same headers as the solver.

```mermaid
flowchart LR
    n0["cuda_spmv_tests.cu"]:::gpu
    n1["inner_solver.hpp"]:::header
    n2["solver_tests.cpp"]:::unit
    n3["solver.hpp"]:::api
    n4["adaptive_penalty.hpp"]:::header
    n5["anderson.hpp"]:::header
    n6["equality_polish.hpp"]:::header
    n7["equality_face.hpp"]:::header
    n8["polish.hpp"]:::header
    n9["policies.hpp"]:::header
    n10["outer_residuals.hpp"]:::header
    n11["scaling.hpp"]:::header
    n12["fused_trial_tests.cpp"]:::unit
    n12 --> n3
    n0 --> n1
    n2 --> n3
    n2 --> n4
    n2 --> n5
    n2 --> n6
    n2 --> n7
    n2 --> n1
    n2 --> n8
    n2 --> n9
    n2 --> n10
    n2 --> n11
    classDef unit fill:#e5efff,stroke:#5880b9,color:#13345e
    classDef header fill:#e7f6f0,stroke:#579c84,color:#133f32
    classDef api fill:#283b55,stroke:#283b55,color:#ffffff
    classDef gpu fill:#fff2d9,stroke:#b88d47,color:#654009
```

## Build targets

[The build definition](../CMakeLists.txt) compiles nine C++ translation units into `pdnqp` by default. With `PDNQP_CUDA=ON`, the build also compiles `cuda_kernels.cu` and uses the CUDA compiler for `inner_solver.cpp` and `outer_solver.cpp`. All three test executables require `BUILD_TESTING`. The CUDA sparse-product test additionally requires CUDA.

```mermaid
flowchart LR
    n0["pdnqp-solve"]:::unit
    n1["main.cpp"]:::unit
    n2["pdnqp"]:::api
    n3["CUDA::cudart"]:::gpu
    n4["pdnqp-tests"]:::unit
    n5["solver_tests.cpp"]:::unit
    n6["pdnqp-cuda-spmv-tests"]:::gpu
    n7["cuda_spmv_tests.cu"]:::gpu
    n8["problem.cpp"]:::unit
    n9["scaling.cpp"]:::unit
    n10["inner_solver.cpp"]:::unit
    n11["outer_solver.cpp"]:::unit
    n12["equality_polish.cpp"]:::unit
    n13["polish.cpp"]:::unit
    n14["cuda_kernels.cu"]:::gpu
    n15["CUDA::cusparse"]:::gpu
    n16["pdnqp-fused-trial-tests"]:::unit
    n17["fused_trial_tests.cpp"]:::unit
    n18["face_repair.cpp"]:::unit
    n19["curvature.cpp"]:::unit
    n20["Eigen sparse headers"]:::header
    n21["reduced_face.cpp"]:::unit
    n2 -->|compiles| n21
    n2 -->|compiles| n18
    n2 -->|compiles| n19
    n18 --> n20
    n16 -->|compiles| n17
    n16 -->|links| n2
    n0 -->|compiles| n1
    n0 -->|links| n2
    n0 -->|links| n3
    n4 -->|compiles| n5
    n4 -->|links| n2
    n6 -->|compiles| n7
    n6 -->|links| n2
    n6 -->|links| n3
    n2 -->|compiles| n8
    n2 -->|compiles| n9
    n2 -->|compiles| n10
    n2 -->|compiles| n11
    n2 -->|compiles| n12
    n2 -->|compiles| n13
    n2 -->|compiles| n14
    n2 -->|links| n3
    n2 -->|links| n15
    classDef unit fill:#e5efff,stroke:#5880b9,color:#13345e
    classDef header fill:#e7f6f0,stroke:#579c84,color:#133f32
    classDef api fill:#283b55,stroke:#283b55,color:#ffffff
    classDef gpu fill:#fff2d9,stroke:#b88d47,color:#654009
```

## File index

The last column lists the source files that include each header directly or through other headers. This includes optional CUDA and test builds. Changing a source file normally recompiles only that source before relinking its targets.

| File | Responsibility | Translation units that include it |
| --- | --- | --- |
| [`src/adaptive_penalty.hpp`](../src/adaptive_penalty.hpp) | Measures original row violations and tracks recovery windows and reversals. | `outer_solver.cpp`, `solver_tests.cpp` |
| [`src/anderson.hpp`](../src/anderson.hpp) | Applies safeguarded Anderson acceleration using reusable host and device storage. | `outer_solver.cpp`, `solver_tests.cpp` |
| [`src/budget.hpp`](../src/budget.hpp) | Tracks elapsed time, sparse work, verification reserves and the cached audit transpose. | `equality_polish.cpp`, `inner_solver.cpp`, `outer_solver.cpp`, `polish.cpp`, `reduced_face.cpp`, `cuda_spmv_tests.cu`, `solver_tests.cpp` |
| [`src/certificates.hpp`](../src/certificates.hpp) | Checks candidate infeasibility certificates. | `outer_solver.cpp` |
| [`src/cuda_kernels.cu`](../src/cuda_kernels.cu) | Implements CUDA operations and sparse products with cuSPARSE. | — |
| [`src/equality_face.hpp`](../src/equality_face.hpp) | Refines candidates on equality faces. | `outer_solver.cpp`, `solver_tests.cpp` |
| [`src/curvature.cpp`](../src/curvature.cpp) | Searches feasible endpoints and refits active multipliers. | — |
| [`src/face_repair.cpp`](../src/face_repair.cpp) | Solves product faces and bounded linearizations using sparse host factorizations. | — |
| [`src/equality_polish.cpp`](../src/equality_polish.cpp) | Fits multipliers and restores equality feasibility. | — |
| [`src/equality_polish.hpp`](../src/equality_polish.hpp) | Declares multiplier fitting, projection and equality restoration. | `equality_polish.cpp`, `outer_solver.cpp`, `curvature.cpp`, `polish.cpp`, `solver_tests.cpp` |
| [`src/execution.hpp`](../src/execution.hpp) | Provides CPU and CUDA operations, row reductions and stable arena storage. | `cuda_kernels.cu`, `inner_solver.cpp`, `outer_solver.cpp`, `cuda_spmv_tests.cu`, `solver_tests.cpp` |
| [`src/inner_solver.cpp`](../src/inner_solver.cpp) | Solves the inner subproblems and manages step sizes and restarts. | — |
| [`src/inner_solver.hpp`](../src/inner_solver.hpp) | Defines the inner iterates, trial and restart state, and graph handles. | `inner_solver.cpp`, `outer_solver.cpp`, `cuda_spmv_tests.cu`, `solver_tests.cpp` |
| [`src/main.cpp`](../src/main.cpp) | Parses options, checks replay settings and runs the CLI. | — |
| [`src/metrics.hpp`](../src/metrics.hpp) | Lists additive work counters for both CLI reports and presolve retries. | `main.cpp`, `outer_solver.cpp` |
| [`src/model_digest.hpp`](../src/model_digest.hpp) | Hashes model bytes for replay checks. | `main.cpp` |
| [`src/outer_residuals.hpp`](../src/outer_residuals.hpp) | Computes outer stopping metrics and complementarity. | `outer_solver.cpp`, `solver_tests.cpp` |
| [`src/outer_solver.cpp`](../src/outer_solver.cpp) | Handles presolve, multiplier updates, penalty decisions and convergence. | — |
| [`src/policies.hpp`](../src/policies.hpp) | Defines numeric fields, switch domains and automatic policy ownership. | `main.cpp`, `problem.cpp`, `solver_tests.cpp` |
| [`src/polish.cpp`](../src/polish.cpp) | Implements the shared correction schedule and joint polishing. | — |
| [`src/polish.hpp`](../src/polish.hpp) | Declares correction scheduling and polishing interfaces. | `outer_solver.cpp`, `curvature.cpp`, `face_repair.cpp`, `reduced_face.cpp`, `polish.cpp`, `solver_tests.cpp` |
| [`src/problem.cpp`](../src/problem.cpp) | Reads and validates models, resolves the five policies and evaluates residuals. | — |
| [`src/reduced_face.cpp`](../src/reduced_face.cpp) | Eliminates private slacks for an optional CPU face search and verifies the reconstructed point. | — |
| [`src/residuals.hpp`](../src/residuals.hpp) | Declares residual evaluation from cached products. | `equality_polish.cpp`, `outer_solver.cpp`, `curvature.cpp`, `face_repair.cpp`, `reduced_face.cpp`, `polish.cpp`, `problem.cpp`, `solver_tests.cpp` |
| [`src/scaling.cpp`](../src/scaling.cpp) | Scales the problem and estimates the proximal shift. | — |
| [`src/scaling.hpp`](../src/scaling.hpp) | Declares the scaled problem and scaling routine. | `inner_solver.cpp`, `outer_solver.cpp`, `scaling.cpp`, `cuda_spmv_tests.cu`, `solver_tests.cpp` |
| [`include/pdnqp/solver.hpp`](../include/pdnqp/solver.hpp) | Defines the public model, settings, solve interface and results. | `cuda_kernels.cu`, `equality_polish.cpp`, `inner_solver.cpp`, `main.cpp`, `outer_solver.cpp`, `polish.cpp`, `reduced_face.cpp`, `problem.cpp`, `scaling.cpp`, `cuda_spmv_tests.cu`, `fused_trial_tests.cpp`, `solver_tests.cpp` |
| [`tests/cuda_spmv_tests.cu`](../tests/cuda_spmv_tests.cu) | Checks CUDA sparse products, mass calculations and fused reduction replay. | — |
| [`tests/fused_trial_tests.cpp`](../tests/fused_trial_tests.cpp) | Compares separate and fused execution on the same backend. | — |
| [`tests/solver_tests.cpp`](../tests/solver_tests.cpp) | Tests solver behavior, policy combinations and replay. | — |
