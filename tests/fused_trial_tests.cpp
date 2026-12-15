// fused_trial=1 must reproduce fused_trial=0 bit for bit on each backend.
#include "pdnqp/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>
#ifdef PDNQP_OPENMP
#include <omp.h>
#endif

namespace {
using namespace pdnqp;

SparseMatrix matrix(int rows, int columns, const std::map<std::pair<int, int>, double>& entries) {
    std::vector<Entry> list;
    for (const auto& [at, value] : entries) list.push_back({at.first, at.second, value});
    return SparseMatrix::from_entries(rows, columns, std::move(list));
}

// Indefinite symmetric Q, boxed variables and feasible equality and inequality
// rows. The first long_rows rows and column 0 have more than eight entries, so
// with short_row_spmv=1 some CUDA products stay on cuSPARSE.
Problem model(int n, int m, int eq, int long_rows, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::map<std::pair<int, int>, double> q, a;
    for (int i = 0; i < n; ++i) {
        q[{i, i}] += 2 * u(rng);
        for (int j : {(7 * i + 3) % n, (13 * i + 5) % n}) {
            if (j == i) continue;
            double v = u(rng);
            q[{i, j}] += v;
            q[{j, i}] += v;
        }
    }
    for (int r = 0; r < m; ++r) {
        int count = r < long_rows ? 24 : 3;
        for (int k = 0; k < count; ++k) a[{r, (5 * r + 2 * k + 1) % n}] += u(rng);
        if (long_rows && r % 3 == 0) a[{r, 0}] += 0.5;
    }
    Problem p;
    p.Q = matrix(n, n, q);
    p.A = matrix(m, n, a);
    p.equalities = eq;
    p.c.resize(n);
    p.lower.resize(n);
    p.upper.resize(n);
    Vector feasible(n);
    for (int i = 0; i < n; ++i) {
        p.c[i] = u(rng);
        p.lower[i] = i % 2 ? -2.0 : 0.0;
        p.upper[i] = i % 2 ? 2.0 : 3.0;
        feasible[i] = std::clamp(0.5 * std::sin(i + 1.0), p.lower[i], p.upper[i]);
    }
    p.b = p.A.multiply(feasible);
    for (int r = eq; r < m; ++r) p.b[r] -= 0.1;
    return p;
}

bool same(const Vector& a, const Vector& b) {
    return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(double)));
}

bool same(const Result& a, const Result& b) {
    return a.status == b.status && a.status != Status::numerical_error &&
           a.completed_outer_updates == b.completed_outer_updates && a.inner_checks == b.inner_checks &&
           a.inner_batches == b.inner_batches && a.inner_continuations == b.inner_continuations &&
           a.inner_restarts == b.inner_restarts && a.outer_calls == b.outer_calls &&
           a.inner_iterations == b.inner_iterations && a.rejected_steps == b.rejected_steps &&
           a.kkt_passes == b.kkt_passes && !std::memcmp(&a.objective, &b.objective, sizeof(double)) &&
           same(a.x, b.x) && same(a.lambda, b.lambda) && same(a.certificate, b.certificate);
}
} // namespace

int main(int argc, char** argv) {
    const auto backend = argc > 1 && std::string(argv[1]) == "cuda" ? Backend::cuda : Backend::cpu;
#ifdef PDNQP_OPENMP
    if (backend == Backend::cpu) {
        // 65,537 inner components exercise a full reduction tile and a one-term tail.
        const Problem p = model(24577, 24576, 8192, 6, 7);
        Settings s;
        s.kkt_pass_limit = 128;
        s.check_interval = 7;
        s.inner_limit = 11;
        omp_set_dynamic(0);
        omp_set_num_threads(1);
        const auto serial = solve(p, s, backend);
        omp_set_num_threads(4);
        for (int fused : {0, 1}) {
            s.fused_trial = fused;
            if (!serial.inner_iterations || !same(serial, solve(p, s, backend))) {
                std::fprintf(stderr, "OpenMP changed the inner trial result (fused_trial=%d)\n", fused);
                return 1;
            }
        }
    }
#endif
    struct Case {
        const char* label;
        int n, m, eq, long_rows;
    };
    const Case cases[] = {{"scalar", 1, 0, 0, 0},         {"box", 320, 0, 0, 0},
                          {"equality", 241, 90, 90, 0},   {"mixed", 307, 120, 50, 0},
                          {"inequality", 211, 150, 0, 0}, {"long rows", 260, 100, 40, 6}};
    int failures = 0;
    unsigned seed = 1;
    for (const auto& c : cases) {
        const Problem p = model(c.n, c.m, c.eq, c.long_rows, seed++);
        for (int variant = 0; variant < 4; ++variant) {
            Settings s;
            s.kkt_pass_limit = 3500;
            s.short_row_spmv = variant & 1;
            if (variant & 2) {
                // Frequent checks and continuations put the deferred commit at every boundary.
                s.check_interval = 7;
                s.stop_check_interval = 3;
                s.inner_limit = 41;
                s.fuse_short_row_dual = s.short_row_spmv;
                s.step_recovery = 0.25;
                s.step_expansion_cap = 1.5;
                s.min_weight_epoch = 3;
                s.persist_primal_weight = s.consistent_dual_start = s.scaled_primal_mass = 1;
            }
            Settings separate = s;
            separate.fused_trial = 0;
            s.fused_trial = 1;
            const Result fused = solve(p, s, backend), reference = solve(p, separate, backend);
            if (!same(fused, reference)) {
                ++failures;
                std::printf("fused trial differs: %s, variant %d (%s vs %s, %lld vs %lld passes)\n", c.label,
                            variant, name(fused.status), name(reference.status),
                            static_cast<long long>(fused.kkt_passes),
                            static_cast<long long>(reference.kkt_passes));
            }
        }
    }
    std::printf("%s: %d fused-trial mismatches\n", backend == Backend::cuda ? "cuda" : "cpu", failures);
    return failures ? 1 : 0;
}
