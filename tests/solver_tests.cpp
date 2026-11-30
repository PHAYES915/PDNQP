#include "pdnqp/solver.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace pdnqp;
namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
Problem make(int n, std::vector<Entry> q, Vector c, int m, std::vector<Entry> a, Vector b, int eq, Vector lo,
             Vector hi) {
    return {SparseMatrix::from_entries(n, n, std::move(q)),
            SparseMatrix::from_entries(m, n, std::move(a)),
            std::move(c),
            std::move(b),
            std::move(lo),
            std::move(hi),
            eq,
            0};
}
void stationary(const Result& r, double tol) {
    if (r.status != Status::stationary) {
        std::cerr << name(r.status) << " after " << r.outer_calls << " calls and " << r.inner_iterations
                  << " inner steps, primal " << r.residuals.primal << ", stationarity "
                  << r.residuals.stationarity;
        for (double v : r.x)
            std::cerr << " x=" << v;
        std::cerr << '\n';
        throw std::runtime_error("expected stationary point");
    }
    check(r.residuals.passes(tol, tol), "original-space KKT");
}
} // namespace
int main(int argc, char** argv) {
    try {
        auto backend = argc == 2 && std::string(argv[1]) == "cuda" ? Backend::cuda : Backend::cpu;
        Settings s;
        s.abs_tol = s.rel_tol = 1e-8;
        s.time_limit = 10;
        auto box = make(2, {{0, 0, -2}, {1, 1, 2}}, {1, -4}, 0, {}, {}, 0, {-1, -5}, {2, 5});
        auto result = solve(box, s, backend);
        stationary(result, 1e-7);
        check(std::abs(result.x[0] + 1) < 1e-7 && std::abs(result.x[1] - 2) < 1e-6,
              "indefinite box solution");
        // QPALM scalar is 1/4 and ||Q_scaled||_inf=0.5, so (11) gives 1/(0.5+0.01).
        check(std::abs(result.gamma - 1 / 0.51) < 1e-9, "Lanczos gamma in scaled units");
        auto mixed = make(2, {{0, 0, 2}, {1, 1, 2}}, {0, 0}, 2, {{0, 0, 1}, {0, 1, 1}, {1, 0, 1}}, {3, 2}, 1,
                          {-infinity, -infinity}, {infinity, infinity});
        result = solve(mixed, s, backend, {{-2, 4}, {1, -3}});
        stationary(result, 1e-7);
        check(std::abs(result.x[0] - 2) < 1e-6 && std::abs(result.x[1] - 1) < 1e-6 &&
                  std::abs(result.lambda[0] + 2) < 1e-5 && std::abs(result.lambda[1] + 2) < 1e-5,
              "mixed row signs");
        auto full = result;
        // Force (31) to reject a trial. The accept branch must leave both the
        // last outer state and the average untouched until a smaller step works.
        Settings backtracking = s;
        backtracking.initial_weight = 0.05;
        auto quadratic = make(1, {{0, 0, 2}}, {-2}, 0, {}, {}, 0, {-4}, {4});
        auto recovered = solve(quadratic, backtracking, backend);
        stationary(recovered, 1e-7);
        check(recovered.rejected_steps > 0 && std::abs(recovered.x[0] - 1) < 1e-6,
              "rejected trial recovers at a smaller step");
        backtracking.rejection_limit = 1;
        auto rejected = solve(quadratic, backtracking, backend);
        check(rejected.status == Status::numerical_error && rejected.rejected_steps == 1 &&
                  rejected.x[0] == 0 && rejected.inner_iterations == 0,
              "rejected trial cannot commit a point");
        s.inner_limit = 1;
        result = solve(mixed, s, backend, {{-2, 4}, {1, -3}});
        stationary(result, 1e-7);
        check(result.outer_calls > full.outer_calls, "inner cap continues the same subproblem");
        s.inner_limit = 40000;
        auto infeasible = make(1, {}, {0}, 1, {{0, 0, 1}}, {2}, 0, {0}, {1});
        result = solve(infeasible, s, backend);
        check(result.status == Status::primal_infeasible && result.certificate.at(0) < 0,
              "box Farkas direction");
        auto linear = make(1, {}, {-1}, 0, {}, {}, 0, {0}, {infinity});
        result = solve(linear, s, backend);
        check(result.status == Status::dual_infeasible && result.certificate.at(0) > 0, "linear recession");
        auto curved = make(1, {{0, 0, -2}}, {-1}, 0, {}, {}, 0, {0}, {infinity});
        result = solve(curved, s, backend);
        check(result.status == Status::dual_infeasible && result.certificate.at(0) > 0,
              "negative curvature recession");
        auto empty_row = make(1, {}, {0}, 1, {}, {1}, 1, {-infinity}, {infinity});
        check(solve(empty_row, s, backend).status == Status::primal_infeasible,
              "inconsistent empty equality");
        auto fixed = make(1, {{0, 0, 1}}, {1}, 0, {}, {}, 0, {4}, {4});
        stationary(solve(fixed, s, backend), 1e-7);
        s.kkt_pass_limit = 1;
        result = solve(mixed, s, backend);
        check(result.status == Status::pass_limit && result.kkt_passes == 1, "pass limit");
        s.kkt_pass_limit = infinity;
        s.time_limit = 0;
        check(solve(mixed, s, backend).status == Status::time_limit, "wall clock limit");
        s.time_limit = 10;
        s.outer_limit = 1;
        s.inner_abs = s.inner_rel = 1e-12;
        s.inner_limit = 1;
        result = solve(mixed, s, backend);
        check(result.status == Status::outer_limit && result.x[0] == 0, "unaccepted outer state");
        check(!evaluate(fixed, {2}, {}).passes(1e-8, 1e-8), "external variable-bound violation");

        // Bound projection alone hides a stale multiplier when x is fixed.
        auto slack_row = make(1, {}, {0}, 1, {{0, 0, 1}}, {0}, 0, {1}, {1});
        Settings defaults;
        result = solve(slack_row, defaults, backend, {{1}, {-100}});
        stationary(result, 1e-3);
        check(result.lambda.at(0) == 0, "inactive inequality must have a zero multiplier");
        defaults.kkt_pass_limit = 0;
        result = solve(slack_row, defaults, backend, {{1}, {100}});
        check(result.status == Status::pass_limit && result.lambda.at(0) == 0,
              "positive inequality warm start must be projected before the first inner solve");

        // A large Hessian in a different coordinate cannot make Qd = (1, 0)
        // a null-space direction. The unique feasible minimum is (1, 0).
        auto well_posed = make(2, {{0, 0, 1}, {1, 1, 1e8}}, {-1, 0}, 1, {{0, 1, 1e8}}, {0}, 1,
                               {-infinity, -infinity}, {infinity, infinity});
        result = solve(well_posed, Settings{}, backend);
        stationary(result, 1e-3);
        check(std::abs(result.x[0] - 1) < 2e-4 && result.certificate.empty(), "positive curvature is bounded");

        // The ninth Ritz estimate stabilizes after the check at iteration eight.
        // The Gershgorin bound is -5.5, distinct from the leftmost eigenvalue.
        std::vector<Entry> spectrum{{0, 0, -4}, {0, 1, 1.5}, {1, 0, 1.5}, {1, 1, 2}};
        for (int i = 2; i < 20; ++i)
            spectrum.push_back({i, i, 1 + 0.03 * i});
        auto lanczos_problem = make(20, std::move(spectrum), Vector(20, 0), 0, {}, {}, 0,
                                    Vector(20, -1), Vector(20, 1));
        defaults.lanczos_steps = 9;
        result = solve(lanczos_problem, defaults, backend);
        check(std::abs(result.gamma - 1 / (1 + std::sqrt(11.25) + 0.055)) < 1e-10,
              "final Lanczos iteration must check for a stabilized Ritz estimate");

        // Missing and mismatched mirrors can occur in either CSR triangle.
        for (const auto& entries : {std::vector<Entry>{{0, 1, 1}}, std::vector<Entry>{{1, 0, 1}},
                                    std::vector<Entry>{{0, 1, 1}, {1, 0, 2}}}) {
            auto asymmetric = make(2, entries, {0, 0}, 0, {}, {}, 0, {-1, -1}, {1, 1});
            bool rejected_asymmetry = false;
            try {
                asymmetric.validate();
            } catch (const std::invalid_argument&) {
                rejected_asymmetry = true;
            }
            check(rejected_asymmetry, "CSR Hessian validation must reject asymmetric input");
        }
        std::cout << "Solver regression checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
