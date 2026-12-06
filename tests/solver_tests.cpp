#include "pdnqp/solver.hpp"
#include "adaptive_penalty.hpp"
#include "equality_polish.hpp"
#include "inner_solver.hpp"
#include "scaling.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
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

void test_equality_polish() {
    // Two proportional equality rows give a rank-deficient multiplier system.
    auto p = make(2, {}, {-2, 0}, 2, {{0, 0, 1}, {1, 0, 2}}, {0, 0}, 2,
                  {-infinity, -infinity}, {infinity, infinity});
    const Vector x{0, 0}, zero{0, 0};
    Vector lambda = zero;
    Settings s;
    Budget budget{Clock::now(), infinity, 100};
    std::int64_t iterations = 0;
    auto audit = [&] { return audit_equality_point(p, x, lambda, s, budget, iterations); };
    check(audit() == EqualityAcceptance::none && lambda == zero, "audit alone cannot fix stationarity");
    s.equality_dual_polish_steps = 8;
    check(audit() == EqualityAcceptance::polished_multipliers &&
              evaluate(p, x, lambda).passes(s.abs_tol, s.rel_tol) && iterations > 0 && iterations <= 8,
          "rank-deficient polish and a zero column");
    const auto certified = lambda;
    check(audit() == EqualityAcceptance::original_point && lambda == certified, "already certified point");
    // The omitted bounded coordinate would reject every corrected multiplier.
    p.A = SparseMatrix::from_entries(2, 2, {{0, 0, 1}, {0, 1, 1}, {1, 0, 2}, {1, 1, 2}});
    p.lower[1] = -1;
    lambda = zero;
    check(audit() == EqualityAcceptance::none && lambda == zero, "rejected polish leaves multipliers intact");
    p.b[0] = 1;
    auto work = iterations;
    check(audit() == EqualityAcceptance::none && iterations == work, "infeasible primal skips LSQR");
    p.equalities = 1;
    auto passes = budget.passes;
    check(audit() == EqualityAcceptance::none && budget.passes == passes, "inequality rows skip audit");
    p.equalities = 2;
    p.b[0] = 0;
    budget.pass_limit = passes + 1;
    check(audit() == EqualityAcceptance::none && budget.passes == passes + 1 && lambda == zero,
          "polishing obeys the shared work limit");
    budget.pass_limit = infinity;
    budget.seconds = 0;
    check(audit() == EqualityAcceptance::none && budget.passes == passes + 1, "expired audit skips work");
}

void test_certified_proximal_shift() {
    // Give Lanczos a starting vector orthogonal to the negative eigenspace.
    std::mt19937_64 rng(2026);
    double v0 = std::generate_canonical<double, 53>(rng) - 0.5;
    double v1 = std::generate_canonical<double, 53>(rng) - 0.5;
    double length = std::hypot(v0, v1);
    double u0 = -v1 / length, u1 = v0 / length;
    auto p = make(2, {{0, 0, 1 - 2 * u0 * u0}, {0, 1, -2 * u0 * u1},
                      {1, 0, -2 * u0 * u1}, {1, 1, 1 - 2 * u1 * u1}},
                  {0, 0}, 0, {}, {}, 0, {-1, -1}, {1, 1});
    Settings settings;
    settings.certified_proximal_shift = 1;
    auto scaled = scale_problem(p, {0, 0}, settings);
    auto image = inner_hessian(scaled.problem, scaled.inverse_gamma).multiply({u0, u1});
    check(u0 * image[0] + u1 * image[1] > 0, "certified shift handles a missed negative eigenspace");
}

void test_slack_multiplier_repair(Backend backend) {
    // The removed fixed variable provides all of the slack in this row.
    auto p = make(2, {{1, 1, 1}}, {0, 0}, 1, {{0, 0, 1}}, {0}, 0, {1, -1}, {1, 1});
    const Start warm{{1, 0}, {-100}};
    Settings s;
    s.eliminate_fixed_variables = 1;
    const auto baseline = solve(p, s, backend, warm);
    stationary(baseline, s.abs_tol);
    s.repair_slack_multipliers = 1;
    const auto repaired = solve(p, s, backend, warm);
    stationary(repaired, s.abs_tol);
    check(repaired.slack_multipliers_repaired && repaired.slack_multiplier_repair_attempts == 1 &&
              repaired.x == Vector({1, 0}) && repaired.lambda[0] == 0 &&
              repaired.outer_calls == 1 && repaired.kkt_passes < baseline.kkt_passes,
          "slack multiplier repair should accept the lifted point early");
    s.kkt_pass_limit = repaired.kkt_passes - 1;
    const auto limited = solve(p, s, backend, warm);
    check(limited.status == Status::pass_limit && limited.kkt_passes == s.kkt_pass_limit &&
              limited.slack_multiplier_repair_attempts == 0 && limited.lambda[0] < 0,
          "slack multiplier repair must obey the shared pass limit");

    // At x=1, the first multiplier update gives -1. Clearing it would
    // expose the linear cost on the free coordinate and fail stationarity.
    auto linear = make(1, {}, {1}, 1, {{0, 0, 1}}, {0}, 0, {-2}, {2});
    const Start slack{{1}, {-21}};
    s.kkt_pass_limit = infinity;
    s.outer_limit = 1;
    s.original_coordinate_stop = 1;
    s.inner_abs = s.inner_rel = 1e-10;
    const auto rejected = solve(linear, s, backend, slack);
    check(rejected.status == Status::outer_limit && !rejected.slack_multipliers_repaired &&
              rejected.slack_multiplier_repair_attempts == 1 && std::abs(rejected.lambda[0] + 1) < 1e-6 &&
              rejected.residuals.passes(s.abs_tol, s.rel_tol) &&
              !evaluate(linear, rejected.x, {0}).passes(s.abs_tol, s.rel_tol),
          "failed multiplier repair must preserve the original iterate");
}

void test_feasibility_forcing(Backend backend) {
    // The weak initial penalty leaves an appreciable equality violation as
    // the inner tolerances tighten. The floor should reduce work on this QP.
    auto p = make(1, {}, {0}, 1, {{0, 0, 1}}, {100}, 1, {-1e4}, {1e4});
    Settings s;
    s.abs_tol = s.rel_tol = 1e-6;
    s.inner_rate_min = s.inner_rate_max = 0.3;
    s.center_tolerance_floor = s.original_coordinate_stop = 1;
    const auto baseline = solve(p, s, backend);
    stationary(baseline, s.abs_tol);
    s.feasibility_forcing_fraction = 0.05;
    const auto forced = solve(p, s, backend);
    stationary(forced, s.abs_tol);
    check(forced.kkt_passes < baseline.kkt_passes && std::abs(forced.x[0] - 100) <= 101 * s.abs_tol,
          "feasibility forcing should reduce work while retaining the original primal target");
}

void test_tolerance_cadence(Backend backend) {
    // The fixed variable keeps the row slack. A large negative multiplier
    // takes many outer updates to clear, even though each inner QP is easy.
    auto p = make(1, {}, {0}, 1, {{0, 0, 1}}, {0}, 0, {1}, {1});
    const Start warm{{1}, {-1e6}};
    Settings s;
    s.inner_tolerance_update_interval = 50;
    s.inner_abs = s.inner_rel = 1e12;
    for (int limit : {49, 50, 100}) {
        s.outer_limit = limit;
        const auto r = solve(p, s, backend, warm);
        check(r.status == Status::outer_limit && r.inner_tolerance_updates == limit / 50,
              "equation (18) must tighten on completed updates 50 and 100");
    }
    const auto early = solve(p, s, backend, {{1}, {-100}});
    stationary(early, s.abs_tol);
    check(early.outer_calls < 50 && early.inner_tolerance_updates == 0,
          "a solve can finish between tolerance updates");

    s.outer_limit = 8;
    s.inner_tolerance_update_interval = 1;
    s.abs_tol = s.rel_tol = 0.1;
    s.inner_floor_ratio = 1;
    s.inner_abs = 0.3;
    s.inner_rel = 0.15;
    s.inner_rate_min = s.inner_rate_max = 0.5;
    const auto floored = solve(p, s, backend, warm);
    check(floored.status == Status::outer_limit && floored.inner_tolerance_updates == 2,
          "tightening ends when both scheduled tolerances reach their floors");
}

void test_adaptive_penalties(Backend backend) {
    PenaltyStall stall;
    check(!stall.observe(4, 2, 0.75) && !stall.observe(3.8, 2, 0.75) && stall.observe(3.6, 2, 0.75),
          "a stall requires a full window");
    check(!stall.observe(3, 2, 0.75) && !stall.observe(1, 2, 0.75) && !stall.observe(5, 2, 0.75),
          "a quarter reduction or a feasible row starts a new observation window");

    // The fixed variable shifts the equality RHS by 16. At the zero free
    // start only the equality is violated. A large feasible slack adds no energy.
    auto p = make(3, {}, {0, 0, 0}, 2, {{0, 0, 4}, {0, 1, 1}, {1, 1, 1}, {1, 2, 1}},
                  {116, -200}, 1, {4, -1e4, -1e4}, {4, 1e4, 1e4});
    Settings s;
    s.adaptive_penalties = s.eliminate_fixed_variables = 1;
    const auto result = solve(p, s, backend);
    stationary(result, 1e-3);
    check(result.adaptive_penalty_start_used && result.x[0] == 4 && std::abs(result.x[1] - 100) < 0.05,
          "a concentrated violation can strengthen the initial penalty after presolve");
    s.penalty_cap = 1e-4;
    s.kkt_pass_limit = 0;
    const auto capped = solve(p, s, backend);
    check(capped.status == Status::pass_limit && !capped.adaptive_penalty_start_used &&
              capped.adaptive_row_increases == 0, "adaptive penalties obey the shared limits");
    s.penalty_cap = 1e9;
    auto warm = solve(p, s, backend, {{4, 100, 0}, {}});
    check(!warm.adaptive_penalty_start_used, "a feasible warm start requires no starting correction");
    s.penalty_start_concentration = 0;
    check(!solve(p, s, backend).adaptive_penalty_start_used, "zero disables only the starting correction");

    auto two_rows = make(2, {{0, 0, 1}, {1, 1, 1}}, {0, 0}, 2, {{0, 0, 1}, {1, 1, 1}},
                         {2, 1}, 2, {-5, -5}, {5, 5});
    s = Settings{};
    s.adaptive_penalties = 1;
    s.outer_limit = 8;
    s.sigma_init = 1e-4;
    s.inner_abs = s.inner_rel = 1e-8;
    s.penalty_stall_window = 2;
    const auto watched = solve(two_rows, s, backend);
    check(watched.adaptive_row_increases >= watched.adaptive_penalty_updates &&
              watched.adaptive_penalty_updates > 0 && !watched.adaptive_penalty_start_used,
          "a persistently underweighted equality should trigger row recovery");
    s.penalty_balance_limit = 1e-12;
    check(solve(two_rows, s, backend).adaptive_row_increases == 0,
          "the stationarity guard can veto growth on a stalled row");
    s.penalty_balance_limit = Settings{}.penalty_balance_limit;
    s.penalty_stall_window = 16;
    check(solve(two_rows, s, backend).adaptive_row_increases == 0,
          "an incomplete observation window cannot trigger row recovery");
}
} // namespace
int main(int argc, char** argv) {
    try {
        test_equality_polish();
        test_certified_proximal_shift();
        auto backend = argc == 2 && std::string(argv[1]) == "cuda" ? Backend::cuda : Backend::cpu;
        test_slack_multiplier_repair(backend);
        test_feasibility_forcing(backend);
        test_tolerance_cadence(backend);
        test_adaptive_penalties(backend);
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
        Settings adaptive_box = s;
        adaptive_box.adaptive_penalties = 1;
        const auto box_check = solve(box, adaptive_box, backend);
        check(box_check.status == result.status && box_check.kkt_passes == result.kkt_passes &&
                  !box_check.adaptive_penalty_start_used && box_check.adaptive_row_increases == 0,
              "a constraint-free box has no row penalties to adapt");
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
        check(result.inner_tolerance_updates == full.inner_tolerance_updates && full.inner_tolerance_updates > 0,
              "continuing an unfinished inner solve must not advance the tolerance schedule");
        s.inner_limit = 40000;

        Settings extra_checks = s;
        extra_checks.stop_check_interval = 12;
        extra_checks.inner_limit = 7;
        auto checked = solve(mixed, extra_checks, backend, {{-2, 4}, {1, -3}});
        stationary(checked, 1e-7);
        check(std::abs(checked.x[0] - 2) < 1e-6 && std::abs(checked.x[1] - 1) < 1e-6,
              "extra stopping checks can span inner continuations");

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

        Settings presolve;
        presolve.eliminate_fixed_variables = 1;
        auto fixed_cross = make(2, {{0, 0, 10}, {0, 1, -1}, {1, 0, -1}, {1, 1, 2}}, {1, -4},
                                1, {{0, 0, 2}, {0, 1, 1}}, {7}, 1, {2, 0}, {2, infinity});
        result = solve(fixed_cross, presolve, backend, {{100, 0}, {0}});
        stationary(result, 1e-4);
        check(result.x.at(0) == 2 && std::abs(result.x.at(1) - 3) < 1e-3 &&
                  std::abs(result.objective - 13) < 1e-5,
              "fixed-variable reduction shifts the cost and constraint, then lifts the point");
        Settings original_stop = presolve;
        original_stop.abs_tol = original_stop.rel_tol = 1e-6;
        original_stop.original_coordinate_stop = original_stop.center_tolerance_floor = 1;
        original_stop.certified_proximal_shift = 1;
        // A nonzero fixed variable contributes to Ax and the free gradient.
        // Its own Hessian row can also dominate the original dual scaling.
        fixed_cross.Q.values[0] = 1e4;
        result = solve(fixed_cross, original_stop, backend, {{100, 0}, {0}});
        stationary(result, 1e-6);
        const auto lifted = evaluate(fixed_cross, result.x, result.lambda);
        check(result.x[0] == 2 && lifted.passes(1e-6, 1e-6) && lifted.dual_scale == result.residuals.dual_scale &&
                  lifted.dual_scale > 1e4,
              "original stopping uses the lifted model and its full dual scale");
        result = solve(slack_row, original_stop, backend, {{1}, {-100}});
        stationary(result, 1e-6);
        check(result.lambda[0] == 0, "original stopping retains inequality complementarity");
        auto fixed_ray = make(2, {{0, 1, 1}, {1, 0, 1}, {1, 1, -2}}, {0, 0}, 0, {}, {}, 0,
                               {2, 0}, {2, infinity});
        result = solve(fixed_ray, presolve, backend, {{2, 3}, {}});
        check(result.status == Status::dual_infeasible && result.certificate.at(0) == 0 &&
                  result.certificate.at(1) > 0, "fixed-variable reduction lifts a recession direction");
        std::cout << "Solver regression checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
