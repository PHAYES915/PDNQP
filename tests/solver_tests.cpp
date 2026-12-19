#include "pdnqp/solver.hpp"
#include "adaptive_penalty.hpp"
#include "anderson.hpp"
#include "certificates.hpp"
#include "equality_polish.hpp"
#include "equality_face.hpp"
#include "inner_solver.hpp"
#include "polish.hpp"
#include "policies.hpp"
#include "outer_residuals.hpp"
#include "scaling.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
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

void test_scaling_and_sparse_products() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(std::isnan(maximum(0, nan)) && std::isnan(minimum(0, nan)) && std::isnan(maximum(nan, 0)) &&
              std::isnan(minimum(nan, 0)) && std::isnan(clip(nan, -1, 1)),
          "a NaN cannot disappear during a bound projection");
    check(relative_slack(1e308, -1e308) == 2 && RowViolation(1e308, -1e308, false).ratio(-3, 1, 1) == 2,
          "opposite finite extremes give a finite relative slack");
    const double tiny = std::numeric_limits<double>::denorm_min();
    const double large = 1 / std::sqrt(tiny);
    check(scaled_entry(tiny, large, large) == 1 && scaled_entry(large, tiny, large) == 1,
          "representable products survive extreme scaling");
    auto p = make(2, {{0, 1, 1e200}, {1, 0, 1e200}}, {0, 0}, 2, {{0, 0, 1e-300}, {1, 1, 1e300}}, {0, 0}, 1,
                  {-1, -1}, {1, 1});
    const auto scaled = scale_problem(p, {0, 0}, Settings{});
    scaled.problem.validate();
    check(std::abs(scaled.inverse_gamma / 1e200 - 1.01) < 1e-12,
          "the scaled Hessian stays symmetric and its Lanczos shift is finite");
    p.Q = SparseMatrix::from_entries(2, 2, {{0, 0, -2}, {0, 1, 3}, {1, 0, 3}});
    const auto h = inner_hessian(p, 2), a = inner_constraints(p);
    h.validate();
    a.validate();
    check(h.offsets == std::vector<int>({0, 1, 3, 3, 4, 5}) &&
              h.multiply({1, 2, 3, 4, 5}) == Vector({6, 7, 0, 4, 5}) &&
              a.multiply({0, 0, 3, 4, 5}) == Vector({-4, -8}),
          "inner CSR merges cancelled and missing diagonals and places slack and residual columns");
    p.b[0] = 1e300;
    bool rejected = false;
    try {
        scale_problem(p, {0, 0}, Settings{});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "a nonfinite scaled right-hand side is rejected before iteration");
    {
        auto ext = make(2, {{0, 1, 1e200}, {1, 0, 1e200}}, {0, 0}, 2, {{0, 0, 1e-300}, {1, 1, 1e300}},
                        {0, 0}, 1, {-1, -1}, {1, 1});
        Cpu cpu;
        Arena<Cpu> arena(cpu);
        InnerSolver<Cpu> inner(arena, ext, 1.0, Settings{});
        const Vector sigma(2, 1.0);
        inner.equilibrate(sigma.data());
        const auto& a = inner.data;
        double h01 = 0, h10 = 0;
        for (int i = 0; i < a.size; ++i) {
            check(std::isfinite(a.primal_mass[i]) && a.primal_mass[i] > 0,
                  "equilibrate produces finite positive primal mass under extreme scaling");
            for (int k = a.H.offsets[i]; k < a.H.offsets[i + 1]; ++k) {
                check(std::isfinite(a.H.values[k]), "equilibrate produces finite H entries");
                if (i == 0 && a.H.indices[k] == 1) h01 = a.H.values[k];
                if (i == 1 && a.H.indices[k] == 0) h10 = a.H.values[k];
            }
        }
        check(h01 == h10 && std::isfinite(h01) && h01 != 0,
              "equilibrate keeps extreme-scaled H symmetric");
        for (int i = 0; i < a.m; ++i)
            check(std::isfinite(a.dual_mass[i]) && a.dual_mass[i] > 0,
                  "equilibrate produces finite positive dual mass under extreme scaling");
    }
}

void test_certificate_budget() {
    // Inconsistent equalities x=0 and x=1, with a second column at a different scale.
    auto p = make(2, {}, {0, 0}, 3, {{0, 0, 1}, {1, 0, 1}, {2, 1, 4}}, {0, 1, 0}, 3, {-infinity, -infinity},
                  {infinity, infinity});
    Cpu cpu;
    Arena<Cpu> arena(cpu);
    const Vector column(2, 1), row(3, 1), x(2), lambda{0, -1, 2}, previous(3);
    Certificates<Cpu> cert(arena, arena.matrix(p.Q), arena.matrix(p.A), arena.matrix(p.A.transpose()), p,
                           column.data(), row.data(), p.c.data(), p.b.data(), p.lower.data(), p.upper.data(),
                           1, 8);
    Budget budget{Clock::now(), 0, 1};
    auto classify = [&] {
        return cert.check(x.data(), x.data(), lambda.data(), previous.data(), 1e-8, 1, budget);
    };
    check(!classify() && budget.passes == 0, "skip an expired certificate check");
    budget = {Clock::now(), infinity, 0};
    check(!classify() && cert.affine_budget == 8, "preserve an unused affine projection allowance");
    budget.pass_limit = 1;
    check(classify() == Status::primal_infeasible && budget.passes == 1 && cert.affine_budget == 0 &&
              cert.dl[0] == 1 && cert.dl[1] == -1 && cert.dl[2] == 0,
          "a single charged projection yields a normalized separating certificate");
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
    // Anti-inflation guard also applies to audit_equality_point (not only face fitting).
    auto inflated = make(3, {}, {-1, 0, 0.02}, 1, {{0, 0, 0.001}, {0, 1, 1e6}}, {0}, 1,
                         {-infinity, 0, -infinity}, {infinity, 0, infinity});
    budget.seconds = infinity;
    lambda = {0};
    check(audit_equality_point(inflated, {0, 0, 0}, lambda, s, budget, iterations) ==
                  EqualityAcceptance::none &&
              lambda[0] == 0,
          "audit_equality_point cannot pass by inflating dual_scale");
    EqualityStall stall;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 64; ++i)
        check(!stall.due({0, nan, 1, 1}, s) && !stall.due({nan, 0, 1, 1}, s),
              "NaN residuals must not advance EqualityStall");
}

void test_reduced_face() {
    Settings s;
    s.abs_tol = s.rel_tol = 1e-6;
    s.reduced_face = 1;
    s.kkt_pass_limit = 20000;
    s.outer_limit = 1;
    // Eliminating t gives x^2/2 - b*x + 0.75*abs(x-k) on [-5,1].
    // The first equality fixes two variables with unequal coefficients.
    auto lifted = [](double scale, double row, double k, double b) {
        return make(4, {{2, 2, 1}}, {0, 1, -b, .75 / scale}, 4,
                    {{0, 0, 2}, {0, 1, 1}, {1, 2, -scale}, {1, 3, 1}, {2, 2, scale}, {2, 3, 1}, {3, 2, -row}},
                    {0, -scale * k, scale * k, -row}, 1, {-infinity, -infinity, -5, 0}, {0, 0, 5, infinity});
    };
    for (double scale : {1e-10, 1e-5, 1., 1e5, 1e10})
        for (double row : {1e-12, 1., 1e8})
            for (double k : {-.5, 0., .5})
                for (double b : {-2., -.6, .2, 1., 2.}) {
                    auto p = lifted(scale, row, k, b);
                    auto r = solve(p, s);
                    stationary(r, s.abs_tol);
                    double x = std::min(1., k + std::copysign(std::max(0., std::abs(b - k) - .75), b - k));
                    double objective = .5 * x * x - b * x + .75 * std::abs(x - k);
                    check(r.equality_acceptance == EqualityAcceptance::reduced_face &&
                              std::abs(r.x[2] - x) < 1e-6 && std::abs(r.objective - objective) < 1e-6 &&
                              evaluate(p, r.x, r.lambda).passes(s.abs_tol, 0),
                          "scaled private slack or forced equality multiplier");
                    auto ax = p.A.multiply(r.x);
                    for (int i = 1; i < p.A.rows; ++i)
                        check(r.lambda[i] <= 0 && std::min(-r.lambda[i], ax[i] - p.b[i]) <= s.abs_tol,
                              "reduced face complementarity");
                    check(r.polish_attempts == 1 && r.polish_passes > 0 &&
                              r.polish_passes <= s.kkt_pass_limit / 2 && r.polish_passes <= r.kkt_passes,
                          "reduced face work accounting");
                }

    auto p = lifted(1, 1, 0, 2);
    const auto accepted = EqualityAcceptance::reduced_face;
    Settings off = s;
    off.reduced_face = 0;
    check(!Settings{}.reduced_face && solve(p, off).equality_acceptance != accepted,
          "reduced face is opt-in");
    check(solve(p, s, Backend::cpu, Start{Vector(4), {}}).polish_attempts == 0 &&
              solve(p, s, Backend::cpu, Start{{}, Vector(4)}).polish_attempts == 0,
          "explicit starts bypass reduced face");
    Settings limited = s;
    limited.kkt_pass_limit = 32;
    auto short_run = solve(p, limited);
    check(short_run.polish_attempts == 0 && short_run.kkt_passes <= 32, "short budget bypasses reduced face");
    limited = s;
    limited.time_limit = 0;
    check(solve(p, limited).status == Status::time_limit, "expired reduced face deadline");
    limited = s;
    limited.polish_pass_fraction = .5;
    check(solve(p, limited).equality_acceptance != accepted, "respect shared polish schedule");

    // The unconstrained reduction would set t=1, above the private cap.
    p.upper[3] = .25;
    Budget budget{Clock::now(), infinity, s.kkt_pass_limit};
    Result stats;
    Start sentinel{{42}, {-42}};
    check(!try_reduced_face(p, s, budget, stats, sentinel) && stats.polish_attempts == 1 &&
              stats.polish_passes == budget.passes && budget.pass_limit == s.kkt_pass_limit &&
              sentinel.x == Vector{42} && sentinel.lambda == Vector{-42},
          "unverified private upper bound must leave the trial intact");
    auto fallback = solve(p, s);
    auto original = solve(p, off);
    check(fallback.x == original.x && fallback.lambda == original.lambda &&
              fallback.status == original.status &&
              fallback.kkt_passes == original.kkt_passes + fallback.polish_passes,
          "failed private trial resumes from the original start");
    p.b[0] = 1;
    check(solve(p, s).polish_attempts == 0, "nonzero first equality bypasses the reduction");
    // Heterogeneous row scales on a feasible cold start with a tight-row paired slack.
    auto scaled_pair = make(
        4, {{2, 2, 1}}, {0, 1, -2, .75}, 5,
        {{0, 0, 2}, {0, 1, 1}, {1, 2, -1}, {1, 3, 1}, {2, 2, 1}, {2, 3, 1}, {3, 2, -1e-12}, {4, 2, -1e8}},
        {0, 0, 0, -1e-12, -1e8}, 1, {-infinity, -infinity, -5, 0}, {0, 0, 5, infinity});
    auto sr = solve(scaled_pair, s);
    stationary(sr, s.abs_tol);
    check(sr.equality_acceptance == EqualityAcceptance::reduced_face &&
              evaluate(scaled_pair, sr.x, sr.lambda).passes(s.abs_tol, 0),
          "reduced face handles heterogeneous unpaired row scales");
}

void test_exchange_face(Backend backend) {
    // Nonadjacent equal columns. The concave exchange leaves both rows invariant.
    auto p = make(3, {{0, 2, 1}, {2, 0, 1}, {1, 1, 1}}, {0, 0, 0}, 2,
                  {{0, 0, 1}, {0, 2, 1}, {1, 0, 2}, {1, 2, 2}}, {0.5, -1}, 1,
                  {-1, -1, -1}, {1, 1, 1});
    Settings s;
    s.abs_tol = s.rel_tol = 1e-7;
    s.equality_face_polish_steps = 32;
    s.kkt_pass_limit = 64;
    auto result = solve(p, s, backend);
    check(result.status == Status::stationary && result.outer_calls == 0 &&
              result.joint_polish_iterations > 0 && std::abs(result.objective + 0.5) < 1e-7,
          "exchange face must escape the symmetric saddle");
    p.b[0] = -0.5; // Fixing the first upper bound now violates the partner's lower bound.
    result = solve(p, s, backend);
    check(result.joint_polish_attempts == 1 && result.outer_calls > 0 && result.kkt_passes <= 64,
          "failed exchange must fall back within the original budget");
    p.A.values.back() = 3;
    check(!solve(p, s, backend).joint_polish_attempts, "different constraint columns forbid exchange");
}

void test_face_repairs(Backend backend) {
    Settings s;
    s.abs_tol = s.rel_tol = 1e-5;
    s.feasibility_polish_sweeps = 256;
    s.multiplier_fit_sweeps = 128;
    s.active_set_fit = 1;
    auto product =
        make(3, {{0, 1, 3}, {1, 0, 3}}, {0, 0, 0}, 2, {{0, 0, 2}, {0, 2, 1}, {1, 1, 1}, {1, 2, -1}}, {0, 2},
             2, {0, 0, -infinity}, {infinity, infinity, infinity});
    auto r = solve(product, s, backend);
    check(r.equality_acceptance == EqualityAcceptance::product_face && r.objective == 0 &&
              r.sparse_solves == 1 && r.residuals.passes(s),
          "product face reaches the lower bound");
    Start warm{{1, 1, 1}, {0, 0}};
    auto limited = s;
    limited.kkt_pass_limit = 1;
    check(!solve(product, limited, backend, warm).product_attempts, "respect warm starts and budget");
    auto invalid = product;
    invalid.Q.values[0] = invalid.Q.values[1] = -3;
    Budget budget{Clock::now(), infinity, 1000};
    Start trial = warm;
    Result stats;
    check(!product_face(invalid, s, budget, stats, trial) && trial.x == warm.x, "reject negative products");
    invalid = product;
    invalid.b = {1, -5};
    check(!product_face(invalid, s, budget, stats, trial) && trial.x == warm.x,
          "infeasible face cannot replace the iterate");

    auto box = make(2, {{0, 0, -4}}, {1, 2}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1, {0, 0}, {1, 1});
    trial = {{0, 0}, {0}};
    check(linear_restoration(box, s, budget, stats, trial) && trial.x[0] > .99 &&
              evaluate(box, trial.x, trial.lambda).passes(s),
          "bounded linear restoration and quadratic line search");
    // A large common linear term is constant on x0+x1=1. It makes the
    // relative threshold wider than the entire box, but the true minimizer
    // and both free-variable stationarity equations remain well determined.
    auto shifted =
        make(2, {{0, 0, 2}, {1, 1, 2}}, {-1e6, -1e6 + .4}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1, {0, 0}, {1, 1});
    trial = {{0, 0}, {0}};
    check(linear_restoration(shifted, s, budget, stats, trial) && std::abs(trial.x[0] - .6) < s.abs_tol &&
              std::abs(trial.x[1] - .4) < s.abs_tol && std::abs(trial.lambda[0] - 999998.8) < s.abs_tol &&
              evaluate(shifted, trial.x, trial.lambda).passes(s.abs_tol, 0),
          "verify raw QP stationarity even when the relative gate cannot fail");
    Result incumbent;
    incumbent.x = {.5, .5};
    incumbent.lambda = {999999.};
    incumbent.status = Status::stationary;
    incumbent.outer_calls = 1;
    incumbent.residuals = evaluate(shifted, incumbent.x, incumbent.lambda);
    check(incumbent.residuals.passes(s) && incumbent.residuals.stationarity > .3,
          "shifted objective exposes projection saturation");
    Budget capped{Clock::now(), infinity, 5};
    check(!refine_saturated_point(shifted, s, capped, incumbent) && incumbent.x[0] == .5 &&
              incumbent.lambda[0] == 999999. && capped.passes <= 5,
          "preserve the incumbent on a truncated refinement");
    incumbent.linear_attempts = 0;
    Budget fresh{Clock::now(), infinity, 1000};
    check(refine_saturated_point(shifted, s, fresh, incumbent) &&
              incumbent.equality_acceptance == (incumbent.quadratic_refinements
                                                    ? EqualityAcceptance::quadratic_refinement
                                                    : EqualityAcceptance::linear_restoration) &&
              std::abs(incumbent.x[0] - .6) < s.abs_tol &&
              evaluate(shifted, incumbent.x, incumbent.lambda).passes(s.abs_tol, 0),
          "a saturated nominal pass triggers an absolute correction");
    trial = {{0, 0}, {0}};
    Budget exhausted{Clock::now(), infinity, 5};
    check(!linear_restoration(shifted, s, exhausted, stats, trial) && exhausted.passes <= 5 &&
              trial.x == Vector({0, 0}) && trial.lambda == Vector({0}),
          "incomplete correction preserves both vectors");
    // A large cost gap makes the linear phase sufficient. Check the objective
    // against the final point, including both diagonal Hessian terms.
    auto linear = shifted;
    linear.c[1] = -1.01e6;
    auto restored = solve(linear, s, backend);
    const double a = restored.x[0], b = restored.x[1];
    check(restored.status == Status::stationary && restored.quadratic_refinements == 0 &&
              restored.equality_acceptance == EqualityAcceptance::linear_restoration &&
              evaluate(linear, restored.x, restored.lambda).passes(s.abs_tol, 0) &&
              std::abs(restored.objective - (a * (a + linear.c[0]) + b * (b + linear.c[1]))) < 1e-8,
          "linear restoration reports the objective of the accepted point");
    // With a smaller gap, snapping the quadratic candidate leaves no free variables.
    auto vertex_exact =
        make(2, {{0, 0, 2}, {1, 1, 2}}, {-1e6, -1e6 - 10}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1, {0, 0}, {1, 1});
    incumbent = {};
    incumbent.x = {.5, .5};
    incumbent.lambda = {1e6 + 4};
    incumbent.status = Status::stationary;
    incumbent.outer_calls = 1;
    incumbent.residuals = evaluate(vertex_exact, incumbent.x, incumbent.lambda);
    fresh = {Clock::now(), infinity, 1000};
    check(refine_saturated_point(vertex_exact, s, fresh, incumbent) && incumbent.quadratic_refinements == 1 &&
              incumbent.equality_acceptance == EqualityAcceptance::quadratic_refinement &&
              incumbent.x == Vector({0, 1}) &&
              evaluate(vertex_exact, incumbent.x, incumbent.lambda).passes(s.abs_tol, 0),
          "quadratic refinement verifies a fully pinned vertex");
    // Unequal curvatures and a feasible start exercise the quadratic correction.
    auto tiny_q = make(2, {{0, 0, .02}, {1, 1, .14}}, {-1e4, -1e4 - .044}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1,
                       {0, 0}, {1, 1});
    trial = {{.5, .5}, {9999.988}};
    const auto qref_before = stats.quadratic_refinements;
    Budget interior{Clock::now(), infinity, 256};
    check(linear_restoration(tiny_q, s, interior, stats, trial) &&
              stats.quadratic_refinements > qref_before && std::abs(trial.x[0] - .6) < s.abs_tol &&
              std::abs(trial.x[1] - .4) < s.abs_tol &&
              evaluate(tiny_q, trial.x, trial.lambda).passes(s.abs_tol, 0),
          "linear_restoration scales when ||Q|| << ||c||");
    auto weighted =
        make(2, {{0, 0, -1}, {1, 1, -1}}, {0, 0}, 1, {{0, 0, 2}, {0, 1, 1}}, {0}, 1, {-1, -1}, {1, 1});
    trial = {{0, 0}, {0}};
    check(curvature_refit(weighted, s, budget, stats, trial) && std::abs(trial.x[1]) == 1 &&
              evaluate(weighted, trial.x, trial.lambda).passes(s),
          "weighted exchange with diagonal Q");
    // Scaled equality coefficients (~1e8) should still cancel within scaled tolerance.
    auto scaled_eq = make(2, {{0, 0, -1}, {1, 1, -1}}, {0, 0}, 1, {{0, 0, 1.3e8}, {0, 1, 2.9e8}}, {0}, 1,
                          {-1, -1}, {1, 1});
    trial = {{0, 0}, {0}};
    check(curvature_refit(scaled_eq, s, budget, stats, trial) && std::abs(trial.x[1]) > 0.4 &&
              evaluate(scaled_eq, trial.x, trial.lambda).passes(s),
          "endpoint cancellation scales with equality row magnitude");
    auto circuit = make(3, {{0, 0, -1}}, {0, 0, 0}, 2, {{0, 0, 1}, {0, 1, 1}, {1, 0, 1}, {1, 2, 1}}, {0, 0},
                        2, {-1, -1, -1}, {1, 1, 1});
    trial = {{0, 0, 0}, {0, 0}};
    check(curvature_refit(circuit, s, budget, stats, trial) && std::abs(trial.x[0]) == 1 &&
              evaluate(circuit, trial.x, trial.lambda).passes(s),
          "three-column equality cancellation");
    auto mixed = make(1, {{0, 0, -2}}, {0}, 1, {{0, 0, -1}}, {-.75}, 0, {0}, {1});
    trial = {{.15}, {0}};
    Budget short_run{Clock::now(), infinity, 4};
    check(!curvature_refit(mixed, s, short_run, stats, trial) && trial.x[0] == .15 && trial.lambda[0] == 0 &&
              short_run.passes <= 4,
          "failed refit rolls back both components");
    check(curvature_refit(mixed, s, budget, stats, trial) && trial.x[0] == .75 && trial.lambda[0] < 0 &&
              evaluate(mixed, trial.x, trial.lambda).passes(s),
          "slack-limited endpoint activates a signed multiplier");
}

void test_first_inner_average() {
    // The first accepted trial projects a feasible 1e16 warm start onto 1.
    // In double precision, adding (1 - 1e16) back to 1e16 gives zero.
    auto p = make(1, {}, {2e16}, 0, {}, {}, 0, {1}, {infinity});
    Settings settings;
    settings.ruiz_sweeps = 0;
    Cpu device;
    Arena<Cpu> arena(device);
    InnerSolver<Cpu> inner(arena, p, 1, settings);
    double x = 1e16, center = 0;
    inner.equilibrate(nullptr);
    inner.start(&x, nullptr, &center, nullptr, nullptr, p.c.data(), nullptr,
                p.lower.data(), p.upper.data(), 1);
    inner.trial();
    check(inner.control->accept && inner.candidate.w[0] == 1 && inner.current.w[0] == x,
          "fused trial defers an accepted candidate");
    inner.check->abs_tol = inner.check->rel_tol = 0;
    inner.check_points(false);
    check(!inner.control->accept, "stop-only check consumes the pending acceptance");
    check(inner.control->accepted == 1 && inner.current.w[0] == 1 && inner.current.Hw[0] == 1,
          "first trial must land on the lower bound");
    check(inner.averaged.w[0] == inner.current.w[0] && inner.averaged.Hw[0] == inner.current.Hw[0],
          "unit-weight average must preserve the accepted point and its sparse product");
}

void test_equality_face_start() {
    // A multiplier that fits the first variable also induces a huge gradient
    // on the fixed variable. The remaining free gradient still exceeds the
    // pre-fit tolerance, even though the inflated relative scale would pass.
    auto inflated = make(3, {}, {-1, 0, 0.02}, 1, {{0, 0, 0.001}, {0, 1, 1e6}},
                         {0}, 1, {-infinity, 0, -infinity}, {infinity, 0, infinity});
    Settings strict;
    strict.equality_face_polish_steps = 8;
    Vector multipliers(1, 0);
    Residuals residuals;
    Budget allowance{Clock::now(), infinity, 16};
    std::int64_t steps = 0;
    check(!fit_equality_face_multipliers(inflated, {0, 0, 0}, multipliers, strict, allowance, steps, residuals) &&
              multipliers[0] == 0 && steps > 0, "a multiplier fit cannot pass by enlarging the relative tolerance");
    auto p = make(2, {}, {1, -1}, 1, {{0, 0, 1}, {0, 1, -1}}, {-2}, 1, {-2, -2}, {2, 2});
    Settings s;
    s.equality_face_polish_steps = 8;
    Budget budget{Clock::now(), infinity, 1};
    std::int64_t iterations = 0;
    Start accepted;
    Residuals checked;
    check(!try_equality_face_start(p, s, budget, iterations, accepted, checked) &&
              accepted.x.empty() && budget.passes == 1,
          "the face trial respects the work cap and discards unfinished candidates");
    budget.pass_limit = 20;
    check(try_equality_face_start(p, s, budget, iterations, accepted, checked) &&
              accepted.x == Vector({-1, 1}) && checked.passes(s.abs_tol, s.rel_tol) &&
              evaluate(p, accepted.x, accepted.lambda).passes(s.abs_tol, s.rel_tol),
          "a signed row displacement and fitted interior multipliers certify the original QP");
    // The proposed row correction violates a second equality. Keep the last
    // verified point and skip the multiplier fit on this infeasible primal.
    p.A = SparseMatrix::from_entries(2, 2, {{0, 0, 1}, {0, 1, -1}, {1, 0, 1}});
    p.equalities = 2;
    p.b.push_back(0);
    auto passes = budget.passes;
    check(!try_equality_face_start(p, s, budget, iterations, accepted, checked) &&
              accepted.x == Vector({-1, 1}) && budget.passes == passes + 1,
          "all original equalities must pass at the new primal point");
}

void test_curvature_objective_scaling(Backend backend) {
    auto p = make(2, {{0, 0, -5}, {0, 1, 2}, {1, 0, 2}, {1, 1, 4}}, {1, 2},
                  2, {{0, 0, 0.25}, {1, 1, 4}}, {0, 0}, 2, {-100, -100}, {100, 100});
    p.constant = 7;
    Settings s;
    const Vector zero{0, 0};
    check(scale_problem(p, zero, s).objective_scale == 0.5, "gradient-only objective scaling");
    s.curvature_objective_scaling = 1;
    auto scaled = scale_problem(p, zero, s);
    const double factor = 1.0 / 22; // D=(2, 1/2), so the first absolute Hessian row sums to 22.
    check(scaled.objective_scale == factor && scaled.problem.constant == 7 * factor &&
              scaled.problem.c[0] == 2 * factor && scaled.problem.c[1] == factor,
          "curvature scaling transforms all objective terms with the same factor");
    auto qx = scaled.problem.Q.multiply({1, 1});
    check(std::abs(qx[0] + 18 * factor) < 1e-14 && std::abs(qx[1] - 3 * factor) < 1e-14,
          "curvature norm uses the Ruiz-scaled full symmetric Hessian");
    check(scale_problem(p, {10, 0}, s).objective_scale == 1.0 / 98,
          "a large warm-start gradient still sets the objective scale");
    p.Q = SparseMatrix::from_entries(2, 2, {});
    p.c = {0, 0};
    check(scale_problem(p, zero, s).objective_scale == 1, "zero curvature and gradient keep a unit scale");

    auto stiff = make(2, {{0, 0, 1e8}, {1, 1, 1}}, {0, -1}, 0, {}, {}, 0,
                      {-infinity, -infinity}, {infinity, infinity});
    s.outer_limit = 5;
    auto result = solve(stiff, s, backend);
    check(result.status == Status::outer_limit && !result.residuals.passes(s.abs_tol, s.rel_tol),
          "curvature scaling verifies stationarity in original units");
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

void test_equality_face_repair() {
    ProjectionProgress progress;
    Settings thresholds;
    thresholds.abs_tol = 1;
    thresholds.rel_tol = 0;
    auto due = [&](double ratio) { return progress.due({0, ratio, 1, 1}, thresholds); };
    check(!due(3.1) && due(3) && !due(3) && !due(2.01) && due(2) && !due(1.6) &&
              due(1.5) && due(1.25) && !due(1.125),
          "short projections require progress and stop after four attempts");
    ProjectionProgress jump;
    check(!jump.due({0, 1, 1, 1}, thresholds) && jump.due({0, 1.5, 1, 1}, thresholds) &&
              !jump.due({0, 1.3, 1, 1}, thresholds),
          "a single improvement across multiple thresholds triggers one projection");

    // Only the positive signed gradient matters at the upper bound. A
    // multiplier correction can satisfy the free and one-sided conditions.
    auto signed_rows = make(2, {}, {-2, -2}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1,
                            {-infinity, 0}, {infinity, 1});
    Settings projection;
    projection.equality_dual_projection_sweeps = 8;
    Vector projected_lambda{0};
    Residuals projected_residuals;
    std::int64_t projected_sweeps = 0;
    Budget short_budget{Clock::now(), infinity, 2};
    check(!project_equality_multipliers(signed_rows, {0, 1}, projected_lambda, projection, short_budget,
                                        projected_sweeps, projected_residuals) && projected_lambda[0] == 0,
          "incomplete multiplier projection preserves the input and respects its budget");
    Budget fit_budget{Clock::now(), infinity, 16};
    check(project_equality_multipliers(signed_rows, {0, 1}, projected_lambda, projection, fit_budget,
                                       projected_sweeps, projected_residuals) && projected_sweeps > 0 &&
              evaluate(signed_rows, {0, 1}, projected_lambda).passes(projection.abs_tol, projection.rel_tol),
          "cyclic multiplier projections satisfy signed stationarity on the full equality model");
    auto p = make(3, {{0, 0, 2}, {1, 1, 2}, {2, 2, -4}}, {1, -1, 1},
                  1, {{0, 0, 1}}, {1}, 1, {0, -2, 0}, {3, 2, 1});
    const Vector start{1, 0, 0}, zero{0};
    Vector x = start, lambda = zero;
    Settings s;
    s.equality_face_polish_steps = 8;
    std::int64_t iterations = 0;
    Residuals verified;
    Budget budget{Clock::now(), infinity, 40};
    auto repair = [&] { return polish_equality_face(p, x, lambda, s, budget, iterations, verified); };
    check(repair() && verified.passes(s.abs_tol, s.rel_tol) && evaluate(p, x, lambda).passes(s.abs_tol, s.rel_tol),
          "a feasible equality point can recover projected stationarity on bounded columns");
    check(x == Vector({1, 0.5, 0}) && std::abs(lambda[0] + 3) < 1e-12,
          "face repair preserves constrained coordinates and stationary concave box endpoints");
    x = start;
    lambda = zero;
    budget.passes = 0;
    budget.pass_limit = 2;
    verified.stationarity = 123;
    check(!repair() && x == start && lambda == zero && verified.stationarity == 123 &&
              budget.passes <= budget.pass_limit,
          "exhausted coordinate repair preserves the caller's state");
    p.Q = SparseMatrix::from_entries(3, 3, {{0, 0, 2}, {2, 2, -4}});
    p.upper[1] = infinity;
    budget.pass_limit = 60;
    check(!repair() && x == start && lambda == zero && verified.stationarity == 123,
          "a linear coordinate with an unbounded descent direction cannot commit a repair");
    // Concave coordinate with positive gradient should still pick the lower-objective opposite bound.
    auto concave = make(2, {{0, 0, 2}, {1, 1, -4}}, {0, 1}, 1, {{0, 0, 1}}, {1}, 1, {0, -1}, {3, 10});
    x = {1, 0};
    lambda = {0};
    budget.passes = 0;
    budget.pass_limit = 60;
    check(polish_equality_face(concave, x, lambda, s, budget, iterations, verified) && x == Vector({1, 10}) &&
              evaluate(concave, x, lambda).passes(s.abs_tol, s.rel_tol),
          "concave face polish checks both finite endpoints");
}

void test_stationary_start(Backend backend) {
    auto p = make(2, {{0, 0, 2}}, {-4, 0}, 1, {{0, 0, 1}}, {1}, 1,
                  {-2, 3}, {2, 3});
    Settings s;
    s.eliminate_fixed_variables = 1;
    s.original_coordinate_stop = 1;
    s.kkt_pass_limit = 2;
    auto warm = solve(p, s, backend, {{1, 3}, {2}});
    stationary(warm, s.abs_tol);
    check(warm.outer_calls == 0 && warm.kkt_passes == 2 && warm.x == Vector({1, 3}) &&
              warm.lambda == Vector({2}) && std::abs(warm.objective + 3) < 1e-12,
          "certified warm start keeps the supplied multipliers and lifted objective");
    s.kkt_pass_limit = 0;
    check(solve(p, s, backend, {{1, 3}, {2}}).status == Status::pass_limit,
          "the initial KKT audit respects the pass budget");
    // The small nonzero gradient at zero already meets the requested accuracy.
    p = make(1, {{0, 0, -1}}, {3e-7}, 0, {}, {}, 0, {-1}, {1});
    s.abs_tol = s.rel_tol = 1e-6;
    s.kkt_pass_limit = 1;
    auto cold = solve(p, s, backend);
    check(cold.status == Status::stationary && cold.outer_calls == 0 && cold.inner_iterations == 0 &&
              cold.x == Vector({0}) && cold.residuals.stationarity == 3e-7,
          "a loose first subproblem cannot displace an accepted zero start");
    s.abs_tol = s.rel_tol = 1e-8;
    check(solve(p, s, backend).status == Status::pass_limit,
          "a tighter requested accuracy rejects the same initial point");

    // The cost scale makes the scaled multiplier tiny on a clearly slack
    // original row. Fixed-variable stationarity alone cannot detect it.
    p = make(1, {}, {1e12}, 1, {{0, 0, 1}}, {0}, 0, {1}, {1});
    s.kkt_pass_limit = 2;
    check(solve(p, s, backend, {{1}, {-1}}).status == Status::pass_limit,
          "original complementarity is required before accepting a starting point");
    s.kkt_pass_limit = 1;
    auto outside = solve(p, s, backend, {{2}, {0}});
    check(outside.status == Status::pass_limit && outside.residuals.primal == 1,
          "an out-of-box start must satisfy full original feasibility");
    p = make(2, {{0, 0, 1e10}}, {0, 1}, 0, {}, {}, 0, {1, -2}, {1, 2});
    const auto fixed = solve(p, s, backend);
    check(fixed.status == Status::stationary && fixed.outer_calls == 0 && fixed.kkt_passes == 1 &&
              fixed.residuals.dual_scale == 1e10 && fixed.x == Vector({1, 0}),
          "a presolved zero start includes omitted fixed gradients in the dual scale");
    p = make(1, {}, {-1}, 0, {}, {}, 0, {0}, {1});
    s.kkt_pass_limit = 3;
    s.outer_trace_interval = 1;
    const auto box = solve(p, s, backend);
    check(box.status == Status::stationary && box.kkt_passes == 3 && box.outer_trace.size() == 1 &&
              box.outer_trace.front().sigma_mean == 0 && box.outer_trace.front().sigma_max == 0,
          "box-only trace and final verification consume the expected work");
    s.kkt_pass_limit = 2;
    check(solve(p, s, backend).status == Status::pass_limit,
          "a scaled candidate cannot bypass the final original-model audit");
}

void test_slack_multiplier_repair(Backend backend) {
    // Ruiz scales the slack from 4e-4 to 4e-5, below the 2e-4 threshold.
    // A nonzero multiplier still violates complementarity in original units.
    auto scaled = make(1, {}, {0}, 1, {{0, 0, 100}}, {-4e-4}, 0, {0}, {0});
    Settings guarded;
    guarded.outer_limit = 1;
    guarded.original_coordinate_stop = 1;
    const Start hidden{{0}, {-1}};
    auto blocked = solve(scaled, guarded, backend, hidden);
    check(blocked.status == Status::outer_limit && blocked.lambda[0] < -0.5,
          "original stopping must check unscaled slack after an outer update");
    guarded.repair_slack_multipliers = 1;
    auto cleared = solve(scaled, guarded, backend, hidden);
    check(cleared.status == Status::stationary && cleared.slack_multipliers_repaired &&
              cleared.lambda[0] == 0 && cleared.slack_multiplier_repair_attempts == 1,
          "slack multiplier repair also detects slack hidden by Ruiz scaling");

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

void test_row_shift(Backend backend) {
    // The first projected x step is zero (zero linear cost and dual start).
    // The first multiplier update then exposes each initial sigma as -lambda/b.
    // A fixed coordinate contributes no curvature, even without presolve.
    auto p = make(4, {}, {0, 0, 0, 0}, 2,
                  {{0, 0, 1}, {0, 3, 10}, {1, 1, 1}, {1, 2, 1}}, {100, 100}, 1,
                  {-1000, -1000, -1000, 0}, {1000, 1000, 1000, 0});
    Settings s;
    s.ruiz_sweeps = 0;
    s.gamma_margin = 1;
    s.outer_limit = 1;
    s.inner_abs = s.inner_rel = 1e6;
    s.row_penalty_shift_ratio = 1;
    auto first = [&] {
        auto r = solve(p, s, backend);
        check(r.completed_outer_updates == 1 && r.inner_iterations == 1 && r.x == Vector(4, 0),
              "initial penalty probe must use one completed zero-primal step");
        return r.lambda;
    };
    check(first() == Vector({-100, -50}), "row shift uses the squared norm on movable coordinates");
    s.eliminate_fixed_variables = 1;
    check(first() == Vector({-100, -50}), "row shift is consistent with eliminating a fixed column");
    s.penalty_shift_ratio = 0.75;
    check(first() == Vector({-100, -75}), "a stronger shared shift floor still applies");
    s.penalty_cap = 0.25;
    check(first() == Vector({-25, -25}), "the row floor respects the configured cap");
    s.penalty_cap = 1e9;
    s.penalty_shift_ratio = 0;
    s.row_penalty_shift_ratio = 1e6;
    check(first() == Vector({-1e6, -1e6}), "the row floor respects the startup ceiling");
    // After presolve and Ruiz scaling the two nonzero rows have squared
    // lengths 1 and 2. Unscaling the multipliers adds a second row factor.
    p.A = SparseMatrix::from_entries(2, 4, {{0, 0, 4}, {0, 3, 10}, {1, 1, 9}, {1, 2, 9}});
    s.ruiz_sweeps = 8;
    s.row_penalty_shift_ratio = 1;
    const auto lambda = first();
    check(std::abs(lambda[0] + 25) < 1e-10 && std::abs(lambda[1] + 50.0 / 9) < 1e-10,
          "penalty normalization uses the scaled matrix");
    for (double invalid : {-1.0, infinity, std::numeric_limits<double>::quiet_NaN()}) {
        s.row_penalty_shift_ratio = invalid;
        bool rejected = false;
        try {
            s.validate();
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "invalid row shift ratio");
    }
    s = Settings{};
    s.row_penalty_shift_ratio = 1;
    s.penalty_metric_anderson = 1;
    s.center_tolerance_floor = s.original_coordinate_stop = 1;
    s.gamma_margin = 1;
    s.kkt_pass_limit = 20000;
    auto solved = solve(p, s, backend);
    stationary(solved, s.abs_tol);
    check(solved.lambda[1] <= 0 && solved.x[3] == 0, "weighted solve respects signs and fixed bounds");
    s.penalty_metric_anderson = 2;
    bool rejected = false;
    try {
        s.validate();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "penalty metric is a binary option");
}

void test_anderson_metric() {
    Cpu device;
    Arena<Cpu> memory(device);
    Settings s;
    const double sigma = 4;
    const AndersonMetric metric{1, 2, &sigma};
    auto step = [&](double gain, int first_inequality) {
        s.anderson_max_gain = gain;
        Anderson<Cpu> aa(memory, 2, s);
        double start[] = {0, 0}, next[] = {1, 0}, output[] = {1, 1};
        aa.apply(start, next, first_inequality, metric);
        aa.apply(next, output, first_inequality, metric);
        check(output[0] == 1, "the Anderson correction uses unscaled state differences");
        return output[1];
    };
    // Weighted residuals (2,0) and (0,1/2) give a coefficient of 1/17
    // before regularization. The same metric must bound the correction.
    check(std::abs(step(0.1, 2) - (1 - 1 / (17 * (1 + s.anderson_ridge)))) < 1e-12,
          "Anderson uses the proximal and inverse penalty weights");
    check(step(0.05, 2) == 1 && step(0.1, 1) == 0,
          "metric Anderson retains the gain safeguard and sign projection");

    s.anderson_memory = 3;
    s.anderson_max_gain = 100;
    Anderson<Cpu> aa(memory, 2, s);
    for (int k = 0; k < 14; ++k) {
        if (k == 7) aa.clear();
        double input[] = {0, 0}, output[] = {double(k), double(k * k)};
        aa.apply(input, output, 2, metric);
        check(aa.count == std::min(3, k % 7), "Anderson history wraps and restarts");
        for (int i = 0; i < aa.count; ++i)
            for (int j = 0; j < aa.count; ++j) {
                const auto u = aa.delta_f[i], v = aa.delta_f[j];
                check(aa.cached_gram[i * aa.capacity + j] == u[0] * v[0] + u[1] * v[1],
                      "cached Gram entries agree with recomputing every dot product");
            }
    }
}

void test_control_policies() {
    auto mixed = make(2, {}, {0, 0}, 2, {{0, 0, 1}, {1, 1, 1}}, {1, 0}, 1, {-2, -2}, {2, 2});
    Settings request;
    request.penalty_policy = Policy::automatic;
    request.penalty_cap = 5;
    request.sigma_init = 2;
    auto row = request.resolved(mixed);
    check(row.stalled_row_growth == 2 && row.penalty_stall_window == 32 && row.original_coordinate_stop &&
              !row.stop_check_interval && row.penalty_cap == 5 && row.sigma_init == 2,
          "penalty policy is independent of the inner policy and preserves explicit limits");
    request.inner_policy = Policy::automatic;
    request.inner_limit = 7;
    auto sparse = request.resolved(mixed);
    check(sparse.consistent_dual_start && sparse.inner_limit == 7 && sparse.stop_check_interval == 8 &&
              sparse.feasibility_forcing_fraction == 0.05 && sparse.tighten_on_center_move &&
              sparse.inner_policy == Policy::manual && sparse.penalty_policy == Policy::manual,
          "sparse mixed controls resolve to a replayable manual configuration");
    auto eq = mixed;
    eq.equalities = 2;
    auto equality = request.resolved(eq);
    check(equality.uniform_penalty_growth && !equality.consistent_dual_start &&
              equality.penalty_stall_window == 16 && !equality.feasibility_polish_sweeps,
          "policy selection does not leak between problems or turn on polishing");
    mixed.equalities = 0;
    auto inequalities = request.resolved(mixed);
    check(!inequalities.uniform_penalty_growth && !inequalities.stalled_slack_clear &&
              !inequalities.consistent_dual_start, "inequality-only controls stay conservative");
    auto box = make(1, {}, {0}, 0, {}, {}, 0, {-1}, {1});
    check(!request.resolved(box).stalled_row_growth, "no penalty recovery on a bound-only model");
    for (int width : {32, 33}) {
        std::vector<Entry> entries;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < width; ++j)
                entries.push_back({i, j, 1});
        auto dense = make(width, {}, Vector(width), 2, entries, {1, 0}, 1, Vector(width, -1), Vector(width, 1));
        auto config = request.resolved(dense);
        check((config.penalty_growth == 2) == (width == 33) &&
                  (config.inner_tolerance_update_interval == 3) == (width == 33),
              "density boundary uses original matrix dimensions");
    }
    request.penalty_policy = Policy::manual;
    request.check_interval = 4;
    auto fast = request.resolved(eq);
    check(fast.stop_check_interval == 4 && !fast.stalled_row_growth,
          "inner policy respects a shorter restart clock and leaves penalties alone");
    request.step_recovery = 0.4;
    bool invalid = false;
    try {
        request.validate();
    } catch (const std::invalid_argument&) {
        invalid = true;
    }
    check(invalid, "reject conflicting manual tuning");

    Settings controls;
    controls.convergence_policy = Policy::automatic;
    auto stop = controls.resolved(mixed);
    check(stop.center_tolerance_floor && stop.original_coordinate_stop && stop.original_complementarity &&
              !stop.multiplier_fit_sweeps && !stop.penalty_metric_anderson && !stop.short_row_spmv,
          "stopping tests can be enabled independently");
    controls.polish_policy = Policy::automatic;
    controls.penalty_metric_anderson = controls.short_row_spmv = 1;
    auto polish = controls.resolved(eq);
    check(polish.feasibility_polish_sweeps == 8192 && polish.equality_face_polish_steps == 300 &&
              !polish.equality_dual_projection_sweeps && !polish.original_complementarity &&
              polish.penalty_metric_anderson && polish.short_row_spmv && !polish.warp_mass &&
              !polish.fuse_short_row_dual && !polish.curvature_objective_scaling,
          "the automatic policies preserve the reference CUDA reductions and equality fit");
    check(polish.resolved(eq).feasibility_polish_sweeps == 8192 &&
              polish.penalty_metric_anderson && polish.short_row_spmv &&
              polish.convergence_policy == Policy::manual && polish.polish_policy == Policy::manual,
          "expanded settings can be used without reapplying any policy");

    constexpr int n = 5001;
    auto fixed = make(n, {}, Vector(n), 1, {{0, n - 1, 1}}, {0}, 1, Vector(n), Vector(n, 1));
    std::fill_n(fixed.upper.begin(), n / 2, 0);
    controls.scaling_policy = Policy::automatic;
    controls.penalty_policy = controls.inner_policy = Policy::automatic;
    check(!controls.resolved(fixed).eliminate_fixed_variables, "the fixed-column gate rounds up");
    fixed.upper[n / 2] = 0;
    auto baseline = controls.resolved(fixed);
    check(baseline.eliminate_fixed_variables && baseline.curvature_objective_scaling &&
              baseline.scale_initial_penalty_by_rows && baseline.sigma_init == 60 && baseline.check_interval == 24 &&
              baseline.equality_dual_projection_sweeps == 8192 && !baseline.equality_face_polish_steps &&
              !baseline.equality_dual_polish_steps && baseline.scaling_policy == Policy::manual,
          "mostly-fixed equality case uses the standard schedule");
    controls.abs_tol = controls.rel_tol = 1e-6;
    auto high = controls.resolved(fixed);
    check(high.sigma_init == 180 && high.equality_dual_polish_steps == 30,
          "high accuracy retains the stronger fixed-variable start and dual fit");
    // All 32 policy subsets must resolve before any solve, with an atomic
    // fixed-equality schedule even if both original controllers are manual.
    for (int mask = 0; mask < 32; ++mask) {
        Settings subset;
        if (mask & 1) subset.scaling_policy = Policy::automatic;
        if (mask & 2) subset.penalty_policy = Policy::automatic;
        if (mask & 4) subset.inner_policy = Policy::automatic;
        if (mask & 8) subset.convergence_policy = Policy::automatic;
        if (mask & 16) subset.polish_policy = Policy::automatic;
        for (double absolute : {1e-4, 1e-5, 1e-6, 1e-7}) {
            for (double relative : {1e-4, 1e-6}) {
                subset.abs_tol = absolute;
                subset.rel_tol = relative;
                const bool tight = absolute <= 1e-6 && relative <= 1e-6;
                auto s = subset.resolved(fixed);
                check(s.eliminate_fixed_variables == (mask & 1) && s.scale_initial_penalty_by_rows == (mask & 1) &&
                          s.check_interval == ((mask & 1) ? 24 : 96) &&
                          s.sigma_init == ((mask & 1) ? (tight ? 180 : 60) : 20) &&
                          s.stalled_row_growth == ((mask & 2) ? 2 : 0) &&
                          s.stop_check_interval == ((mask & 4) ? 8 : 0) &&
                          s.center_tolerance_floor == bool(mask & 8) &&
                          s.equality_dual_polish_steps == ((mask & 16) && tight ? 30 : 0) &&
                          s.equality_dual_projection_sweeps == ((mask & 16) ? 8192 : 0),
                      "policy subset changed another policy's fixed-case controls");
                s.resolved(fixed);
                subset.resolved(mixed);
                subset.resolved(box);
            }
        }
    }
    for (int eq_rows : {18, 19, 20}) {
        auto boundary = make(1, {}, {0}, 20, {}, Vector(20), eq_rows, {-1}, {1});
        auto s = controls.resolved(boundary);
        check(s.curvature_objective_scaling == (eq_rows >= 19) &&
                  s.uniform_penalty_growth == (eq_rows >= 19) &&
                  s.equality_face_polish_steps == (eq_rows >= 19 ? 300 : 0) &&
                  s.feasibility_polish_sweeps == (eq_rows == 20 ? 8192 : 0),
              "95 percent is inclusive but restoration still requires all equalities");
    }
    for (int nnz : {63, 64, 65}) {
        std::vector<Entry> entries{{0, 0, 1}};
        for (int j = 0; j < nnz - 1; ++j)
            entries.push_back({1, j, 1});
        auto linking = make(64, {}, Vector(64), 2, entries, {0, 0}, 1, Vector(64), Vector(64, 1));
        auto s = controls.resolved(linking);
        check(s.multiplier_fit_sweeps == (nnz > 64 ? 32 : 256) &&
                  s.penalty_stall_window == (nnz > 64 ? 16 : 32),
              "a single linking row can cross the strict mean-density threshold");
    }
    Settings legacy;
    legacy.selective_tuning = 1;
    check(legacy.resolved(fixed).sigma_init == 60, "legacy selection still applies at standard accuracy");
    legacy.abs_tol = 1e-6;
    check(!legacy.resolved(fixed).eliminate_fixed_variables, "legacy selection stays off at tighter tolerances");
    fixed.upper = fixed.lower;
    check(!controls.resolved(fixed).eliminate_fixed_variables, "all-fixed problems skip the reduction");
}

void test_policy_matrix(const Problem& p) {
    // Test every selector subset on an actual export without allocating a device.
    for (double tol : {1e-4, 1e-6}) {
        for (unsigned mask = 0; mask < (1u << std::size(policy_fields)); ++mask) {
            Settings request;
            request.abs_tol = request.rel_tol = tol;
            unsigned bit = 1;
            for (const auto& field : policy_fields) {
                if (mask & bit)
                    request.*field.member = Policy::automatic;
                bit <<= 1;
            }
            const auto s = request.resolved(p);
            for (const auto& field : policy_fields)
                check(s.*field.member == Policy::manual, "unresolved selector in manual expansion");
            const bool reduced = s.eliminate_fixed_variables;
            check(s.scale_initial_penalty_by_rows == reduced && s.check_interval == (reduced ? 24 : 96) &&
                      s.sigma_init == (reduced ? (tol == 1e-6 ? 180 : 60) : 20),
                  "partial fixed-variable schedule");
        }
    }
}

void test_policy_replay(Backend backend) {
    // Compare manual and automatic on the same backend. Exercise short-row
    // products and a long linking row, with and without parallel mass sums.
    for (int width : {4, 96}) {
        std::vector<Entry> q, a{{1, 0, 1}};
        for (int i = 0; i < width; ++i) {
            q.push_back({i, i, 1});
            a.push_back({0, i, 1});
        }
        auto p = make(width, q, Vector(width), 2, a, {1, 0.5}, 1, Vector(width, -2), Vector(width, 2));
        Settings request;
        request.scaling_policy = request.penalty_policy = request.inner_policy = Policy::automatic;
        request.convergence_policy = request.polish_policy = Policy::automatic;
        request.short_row_spmv = request.penalty_metric_anderson = 1;
        request.warp_mass = width > 32;
        request.outer_trace_interval = 1;
        request.kkt_pass_limit = 4000;
        const auto manual = request.resolved(p);
        const auto a1 = solve(p, request, backend);
        const auto a2 = solve(p, manual, backend);
        check(a1.inner_iterations > 0 && a1.status != Status::numerical_error && a1.status == a2.status &&
                  a1.kkt_passes == a2.kkt_passes && a1.inner_iterations == a2.inner_iterations &&
                  a1.completed_outer_updates == a2.completed_outer_updates && a1.x == a2.x && a1.lambda == a2.lambda &&
                  a1.outer_trace.size() == a2.outer_trace.size() && !a1.outer_trace.empty(),
              "manual replay changed the solve on the selected backend");
        for (std::size_t i = 0; i < a1.outer_trace.size(); ++i) {
            const auto& x = a1.outer_trace[i];
            const auto& y = a2.outer_trace[i];
            check(x.update == y.update && x.passes == y.passes && x.sigma_max == y.sigma_max &&
                      x.multiplier_inf == y.multiplier_inf && x.primal_ratio == y.primal_ratio &&
                      x.dual_ratio == y.dual_ratio && x.anderson_applied == y.anderson_applied,
                  "manual replay changed an outer iteration");
        }
    }
}

// Keep the small window fixtures independent of benchmark policy defaults.
RecoveryWindow test_window(int updates, double dual = 0, int pass = 0, int pass_window = 0) {
    Settings s;
    s.penalty_stall_window = updates;
    s.penalty_stall_passes = pass_window;
    s.stalled_row_growth = 2;
    s.penalty_stall_fraction = 0.75;
    s.penalty_balance_limit = 10;
    return RecoveryWindow(s, dual, 0, pass);
}

void test_row_windows() {
    check(RowViolation(4, 2, true).ratio(-1, 2, 0.25) == 1 &&
              RowViolation(4, 2, false).ratio(-1, 2, 0.25) == 2 &&
              RowViolation(4, 2, false).ratio(-0.125, 2, 0.25) == 0.5,
          "distinguish feasibility, normalized slack and a small multiplier");
    RowProgress row, second;
    auto observe = [&](RowProgress& r, double penalty, double distance, bool batch, int pass,
                       double dual = 0, int window = 2, int pass_window = 0) {
        auto rule = test_window(window, dual, pass, pass_window);
        rule.cap = 10;
        rule.batch_due = batch;
        const RowViolation v(distance, 0, false);
        return r.observe(rule, penalty, v.ratio(-1, 1, 0.01), v.excess, true).floor;
    };
    for (double initial : {6., 10.}) {
        row = {};
        observe(row, initial, -4, true, 1);
        observe(row, initial, -4, true, 2);
        check(observe(row, initial, -4, true, 3) == 10, "credited floor cannot exceed the cap");
    }
    row = {};
    for (int i = 1; i <= 3; ++i) {
        check(observe(row, 2, -4, i == 2, i) == 2, "ordinary window waits for batch");
        if (i >= 2)
            observe(second, 2, -4, i == 2, i);
    }
    check(observe(row, 2, -4, true, 4) == 4 && observe(second, 2, -4, true, 4) == 4,
          "asynchronous row windows fire on the same batch");
    for (int i = 1; i <= 4; ++i)
        check(observe(row, 2, -4, false, i * 500, 0, 16, 500) == 2, "four-update minimum before bypass");
    check(observe(row, 2, -4, false, 2500, 0, 16, 500) == 4,
          "expensive subproblems can trigger between batches");
    observe(row, 2, -4, true, 0);
    observe(row, 2, -4, true, 1);
    check(observe(row, 2, -4, true, 2, 100) == 2 && observe(row, 2, -4, true, 3) == 4,
          "dual imbalance defers a mature floor without consuming it");
    observe(row, 2, -4, false, 0);
    observe(row, 2, -4, false, 1);
    observe(row, 2, -4, false, 2);
    check(observe(row, 2, -3, true, 3) == 2 && row.stall.age == 0, "25 percent progress resets the window");
    observe(row, 2, -3, true, 4);
    check(observe(row, 2, 3, true, 5) == 2 && row.stall.age == 0 && row.slack, "switch to slack resets history");
    check(observe(row, 2, -0.5, true, 6) == 2 && !row.stall.reference, "feasibility cancels a pending floor");
    check(!row.record_clear(true, -1) && !row.record_clear(false, 0) && row.record_clear(false, -1) &&
              !row.record_clear(false, -1), "reactivation is counted once per clear");
    PrimalTrend trend;
    check(!trend.improving(10) && trend.improving(9) && !trend.improving(infinity) &&
              trend.improving(9.01) && !trend.improving(10.1), "trend tolerates noise and ignores invalid values");
    for (int k = 0; k < 4; ++k)
        trend.improving(8);
    check(!trend.improving(8), "a plateau releases the balance hold");
    EqualityGrowth surge;
    check(!surge.sample(80, 1, 3) && surge.sample(78, 2, 6) && !surge.sample(77, 2, 6) &&
              !surge.sample(30, 5, 15), "a growth hold needs both surges and no material progress");
    RowDecrease decrease{3, 0, 0};
    auto lower = [&](double value, bool eligible) { return decrease.apply(value, 2, 2, 2, eligible); };
    check(lower(8, true) == 8 && lower(8, false) == 8 && lower(8, true) == 8 && lower(8, true) == 4 &&
              lower(4, true) == 4 && lower(4, true) == 3 && lower(10, true) == 10 && lower(10, true) == 10,
          "decreases require consecutive eligibility, respect the initial penalty and spend finite credit");
}

void test_inner_controls() {
    Cpu cpu;
    Arena<Cpu> memory(cpu);
    auto p = make(2, {{0, 0, 3}}, {0, 1}, 3, {{0, 0, 1}, {1, 1, -1}, {2, 0, 2}},
                  {1, 1, -1}, 1, {-3, -3}, {3, 3});
    Settings s;
    s.consistent_dual_start = s.persist_primal_weight = 1;
    s.step_expansion_cap = 4;
    s.min_weight_epoch = 16;
    InnerSolver<Cpu> inner(memory, p, 1, s);
    Vector x{1.25, -0.5}, ax = p.A.multiply(x), lambda{0.1, -2, -1}, sigma{3, 0.5, 2};
    auto start = [&](bool same) {
        inner.start(x.data(), ax.data(), x.data(), lambda.data(), sigma.data(), p.c.data(), p.b.data(),
                    p.lower.data(), p.upper.data(), 1, same);
    };
    inner.equilibrate(sigma.data());
    start(false);
    auto a = inner.data;
    auto cur = inner.current;
    for (int i = 0; i < a.m; ++i)
        check(std::abs(cur.Bw[i] - a.rhs[i]) < 1e-12, "warm start satisfies the split equations");
    for (int j = a.n; j < a.size; ++j) {
        double gradient = cur.Hw[j] + a.cost[j] - cur.Bty[j];
        check(std::abs(cur.w[j] - std::clamp(cur.w[j] - gradient, a.lower[j], a.upper[j])) < 1e-12,
              "warm slack and residual gradients vanish under projection");
    }
    inner.host_control.weight = 3;
    inner.host_control.step_factor = 2;
    start(true);
    check(inner.control->weight == 3 && inner.control->step_factor == 2, "stable scaling retains weight and step");
    inner.control->epoch = 3;
    cur.w[0] += 1;
    cur.y[0] += 2;
    inner.restart(cur);
    check(!inner.control->epoch && inner.control->weight == 3 && inner.control->step_factor == 2,
          "short epochs still restart without changing the weight");
    inner.control->epoch = 16;
    cur.w[0] += 1;
    cur.y[0] += 2;
    inner.restart(cur);
    check(inner.control->weight != 3, "long epochs allow weight adjustment");
    sigma[0] *= 2;
    inner.equilibrate(sigma.data());
    start(false);
    check(inner.control->weight == s.initial_weight && inner.control->step_factor == 1,
          "new penalty scaling discards old weight and step");

    auto box = make(1, {}, {-1}, 0, {}, {}, 0, {-10}, {10});
    InnerSolver<Cpu> scalar(memory, box, 1, s);
    scalar.equilibrate(nullptr);
    double zero = 0;
    scalar.start(&zero, nullptr, &zero, nullptr, nullptr, box.c.data(), nullptr,
                 box.lower.data(), box.upper.data(), 1);
    scalar.control->step_factor = 4;
    scalar.trial();
    check(!scalar.control->accept && scalar.control->step_factor == 2 && scalar.current.w[0] == 0,
          "expanded step still backtracks and leaves the iterate untouched");
    scalar.control->weight = 12;
    for (int i = 0; i < 8; ++i) {
        scalar.trial();
        check(scalar.control->step_factor <= 4, "recovery is capped");
    }
    check(scalar.control->step_factor == 4 && scalar.control->accepted == 8, "safe trials expand above one");
    // Inject a failure after two launches of a longer queued batch.
    scalar.control->accepted = scalar.host_control.accepted = 10;
    int launched = 0;
    auto trial = scalar.trial_graph;
    scalar.trial_graph = [&] {
        if (++launched == 3)
            scalar.control->failed = 1;
        trial();
    };
    Budget budget{Clock::now(), infinity, 7};
    check(scalar.advance(1e-8, 1e-8, budget) == InnerStatus::error && launched == 7 &&
              budget.passes == 7 && scalar.batches == 1 && !scalar.checks, "charge the entire failed batch");
}

void test_original_measurement() {
    struct Counter : Cpu {
        int downloads = 0;
        void download(void* dst, const void* src, std::size_t bytes) {
            ++downloads;
            Cpu::download(dst, src, bytes);
        }
    } cpu;
    double one = 1, zero = 0, multiplier = -1, inv = 1e-6;
    int active = 1;
    OuterPoint point{1, 1, 0, 1, &zero, &multiplier, &one, &zero, &zero, &zero, &zero, &zero, &one,
                     &zero, &zero, &active};
    OriginalCoordinates coords{&one, &inv, &one, &zero, &zero, &zero, &one, nullptr, nullptr, 1, 1, false};
    Maxima<8> scaled;
    Maxima<12> combined;
    Residuals residuals;
    auto measure = [&] { return measure_outer(cpu, point, coords, &scaled, &combined, residuals); };
    check(measure().v[7] == 1 && cpu.downloads == 1, "default complementarity retains both coordinates");
    coords.original_only = true;
    check(measure().v[7] == inv && cpu.downloads == 2, "original complementarity uses the same download");
    inv = 1e6;
    point.equalities = 1;
    check(measure().v[0] == 1 && residuals.primal == inv && cpu.downloads == 3,
          "scaled and original feasibility share a single measurement");
}

void test_polish_pipeline(Backend backend) {
    Settings s;
    s.feasibility_polish_sweeps = 16;
    s.restoration_refit_sweeps = 32;
    s.polish_pass_fraction = 0.1;
    s.joint_polish_steps = 16;
    s.abs_tol = s.rel_tol = 1e-7;
    auto p = make(1, {{0, 0, 2}}, {0}, 1, {{0, 0, 1}}, {1}, 1, {-2}, {2});
    Budget budget{Clock::now(), infinity, 1000};
    budget.full = &p;
    Result stats;
    Start trial{{0}, {0}};
    auto stage = try_corrections(p, trial, s, budget, stats, nullptr, 0, false, false, true, true);
    check(stage == EqualityAcceptance::restoration_refit && stats.restoration_refits == 1 &&
              stats.restoration_fit_sweeps > 0 && stats.restoration_fit_sweeps <= 32 &&
              evaluate(p, trial.x, trial.lambda).passes(s.abs_tol, s.rel_tol) && budget.transposes == 1,
          "restoration refits the multiplier after moving x broke stationarity");
    trial = {{0}, {0}};
    Budget limited{Clock::now(), infinity, 5};
    check(!restore_equalities(p, trial, s, limited, stats.feasibility_sweeps, stats.residuals) &&
              limited.passes <= 5 && trial.x[0] == 0 && trial.lambda[0] == 0,
          "insufficient refit budget preserves both components");
    auto unreachable = make(1, {}, {0}, 1, {{0, 0, 1}}, {1}, 1, {0}, {0});
    check(!restore_equalities(unreachable, trial, s, budget, stats.feasibility_sweeps, stats.residuals) &&
              trial.x[0] == 0 && trial.lambda[0] == 0, "an unreachable equality cannot change the trial");
    // A temporary different problem cannot poison the cached full transpose.
    auto other = make(1, {}, {0}, 1, {{0, 0, 5}}, {1}, 1, {0}, {1});
    check(budget.audit_transpose(other).values[0] == 5 && budget.audit_transpose(p).values[0] == 1,
          "transpose cache follows the actual model");
    std::int64_t iterations = 0;
    Residuals checked;
    check(polish_active_face(p, trial, s, budget, iterations, checked) && iterations == 2 &&
              std::abs(trial.x[0] - 1) < 1e-7 && std::abs(trial.lambda[0] + 2) < 1e-7,
          "symmetric indefinite correction recovers both variables");
    auto mixed = make(3, {{0, 0, 2}, {1, 1, 3}}, {-2, 1, 0}, 3,
                      {{0, 0, 1}, {0, 1, 1}, {1, 1, 1}, {2, 2, 1}}, {1, 0, 1}, 1,
                      {-4, -4, 2}, {4, 4, 2});
    trial = {{0.75, 0, 2}, {0, 0, -1}};
    check(polish_active_face(mixed, trial, s, budget, iterations, checked) &&
              evaluate(mixed, trial.x, trial.lambda).passes(s.abs_tol, s.rel_tol) &&
              trial.x[2] == 2 && trial.lambda[1] < 0 && trial.lambda[2] == 0,
          "joint face fit handles bounds, equality, active and slack inequalities");
    auto wrong_sign = make(1, {}, {-1}, 1, {{0, 0, 1}}, {0}, 0, {-2}, {2});
    trial = {{0}, {0}};
    check(!polish_active_face(wrong_sign, trial, s, budget, iterations, checked) &&
              trial.x[0] == 0 && trial.lambda[0] == 0, "no forbidden multiplier can make a joint fit succeed");
    // Large RHS (> 1e154) must not overflow norm inside minres; set c = 1e160 so
    // initial.dual_scale matches the 1e160 solution scale under non-FMA rounding.
    auto huge_rhs = make(1, {{0, 0, 1}}, {1e160}, 1, {{0, 0, 1}}, {1e160}, 1, {-infinity}, {infinity});
    trial = {{0}, {0}};
    check(polish_active_face(huge_rhs, trial, s, budget, iterations, checked) &&
              std::abs(trial.x[0] - 1e160) <= 1e153 && evaluate(huge_rhs, trial.x, trial.lambda).passes(s),
          "minres norm handles RHS entries above 1e154");

    PolishSchedule schedule;
    check(schedule.due(1, 8, true, true, false, 10) && !schedule.due(2, 7, true, true, false, 10) &&
              schedule.due(3, 4, true, true, false, 10) && schedule.due(4, 0.5, false, true, true, 10) &&
              !schedule.due(5, 0.5, false, true, true, 10), "backoff keeps progress and restoration opportunities");
    Budget finite{Clock::now(), infinity, 100};
    Result accounting;
    {
        PolishWindow window(finite, accounting, schedule.allowance(s, finite, accounting));
        check(finite.pass_limit == 10, "share bounded by global work limit");
        finite.passes = 9;
    }
    check(finite.pass_limit == 100 && accounting.polish_passes == 9 &&
              schedule.allowance(s, finite, accounting) == 1, "unused polish credit survives");
    accounting.kkt_passes = 20;
    PolishSchedule retry{&accounting};
    Budget remaining{Clock::now(), infinity, 80};
    check(retry.allowance(s, remaining, Result{}) == 1, "a presolve retry cannot spend the credit twice");
    Budget unbounded{Clock::now(), infinity, infinity};
    unbounded.passes = 90;
    check(schedule.allowance(s, unbounded, Result{}) == 10, "unlimited runs earn bounded correction credit");

    auto fixed = make(2, {}, {0, 0}, 1, {{0, 0, 1}, {0, 1, 1}}, {1}, 1, {-1, 1}, {2, 1});
    s.original_coordinate_stop = 1;
    for (int eliminate : {0, 1}) {
        s.eliminate_fixed_variables = eliminate;
        auto result = solve(fixed, s, backend, {{0, 1}, {0}});
        check(result.status == Status::stationary && result.audit_transposes == 1 &&
                  result.x == Vector({0, 1}), "full-model check under both presolve paths");
    }
}

void test_update_guards(Backend backend) {
    Settings s;
    s.anderson_residual_limit = 1;
    Cpu cpu;
    Arena<Cpu> memory(cpu);
    Anderson<Cpu> aa(memory, 1, s);
    const double sigma = 1;
    AndersonMetric metric{0, 1, &sigma};
    double a = 0, b = 2, c = 3, d = 10;
    check(!aa.apply(&a, &b, 1, metric) && aa.apply(&b, &c, 1, metric) &&
              !aa.apply(&c, &d, 1, metric) && aa.resets == 1 && !aa.have_last && !aa.count && d == 10,
          "a growing multiplier residual clears Anderson without a penalty change");
    auto p = make(1, {}, {0}, 1, {{0, 0, 1}}, {100}, 1, {-1e4}, {1e4});
    s.center_abs = s.center_rel = 1e-12;
    s.outer_limit = 5;
    s.outer_trace_interval = 1;
    s.tighten_on_center_move = 1;
    s.inner_tolerance_update_interval = 2;
    const auto rejected = solve(p, s, backend);
    check(rejected.completed_outer_updates >= 2 && !rejected.center_moves && !rejected.inner_tolerance_updates &&
              rejected.outer_trace.back().inner_abs == s.inner_abs, "rejected centers do not advance the clock");
    s.center_abs = s.center_rel = 1e6;
    const auto accepted = solve(p, s, backend);
    check(accepted.inner_tolerance_updates == accepted.center_moves / 2 &&
              accepted.outer_trace[1].tightened && !accepted.outer_trace[0].tightened,
          "tighten after every two accepted centers");
}

void test_audit_updates(Backend backend) {
    RowProgress history;
    auto observe = [&](bool eligible, int pass, int window = 2, int pass_window = 0) {
        return history.observe(test_window(window, 0, pass, pass_window), 3, 5, false, eligible).floor;
    };
    check(observe(true, 0) == 3 && observe(false, 1) == 3 && observe(false, 2) == 3 &&
              observe(true, 3) == 6 && observe(true, 4) == 3, "an ineligible update retains mature row history");
    history = {};
    for (int k = 0; k < 4; ++k)
        check(observe(true, k * 200, 16, 500) == 3, "pass fallback still requires four observations");
    check(observe(true, 800, 16, 500) == 6, "expensive windows can mature by pass count");
    Settings s;
    s.feasibility_polish_sweeps = 16;
    auto p = make(2, {}, {0, 0}, 1, {{0, 0, 1}, {0, 1, 2}}, {2}, 1, {0, 0}, {0, 3});
    Budget budget{Clock::now(), infinity, 3};
    budget.full = &p;
    Residuals checked;
    std::int64_t steps = 0;
    Start trial{{0, 0}, {0}};
    check(!restore_equalities(p, trial, s, budget, steps, checked) && budget.passes <= 3 && !steps,
          "reserve verification work before an LSQR correction");
    budget.pass_limit = 40;
    check(restore_equalities(p, trial, s, budget, steps, checked) && trial.x[0] == 0 &&
              evaluate(p, trial.x, trial.lambda).passes(s.abs_tol, s.rel_tol) &&
              steps <= 16 && budget.transposes == 1, "restore equality with fixed column and reuse full transpose");
    auto bad = make(1, {{0, 0, 2}}, {0}, 1, {{0, 0, 1}}, {1}, 1, {-2}, {2});
    trial = {{0}, {0}};
    check(!restore_equalities(bad, trial, s, budget, steps, checked),
          "a feasible LSQR trial that loses stationarity cannot commit");
    // The first correction can only use row 1. An unrestricted denominator
    // would leave 1.0025 times the target after that single sweep.
    auto mixed = make(1, {}, {1.04 * (s.abs_tol + s.rel_tol)}, 2, {{0, 0, -1}, {1, 0, 1}},
                      {0, 0}, 0, {-10}, {10});
    s.multiplier_fit_sweeps = 1;
    s.active_set_fit = 1;
    s.multiplier_fit_stall_checks = 3;
    Vector lambda{0, 0};
    budget.pass_limit = 100;
    check(fit_active_multipliers(mixed, {0}, lambda, s, budget, steps, checked) && lambda[0] == 0 &&
              lambda[1] < 0, "fit excludes the blocked positive direction");
    auto slack = make(1, {}, {0}, 1, {{0, 0, 100}}, {-0.004}, 0, {0}, {0});
    s = Settings{};
    s.stalled_row_growth = 2;
    s.stall_eligibility = s.stalled_slack_clear = s.stalled_row_batch = 1;
    s.penalty_stall_window = 2;
    s.outer_trace_interval = 1;
    s.outer_limit = 10;
    s.anderson_memory = 0;
    s.original_complementarity = s.original_feasibility_guard = s.tighten_on_center_move = 1;
    s.consistent_dual_start = s.persist_primal_weight = s.scaled_primal_mass = 1;
    s.min_weight_epoch = 16;
    s.step_recovery = 0.05;
    s.stop_check_interval = 8;
    auto run = solve(slack, s, backend, {{0}, {-1}});
    check(run.status == Status::stationary && run.lambda[0] == 0 && run.slack_clears == 1 &&
              run.equilibrations == 1 && !run.penalty_updates && run.outer_trace.size() == 4 &&
              run.slack_clear_checks == 1 && run.outer_trace.back().cleared_this_update == 1 &&
              run.outer_trace.back().passes + 1 == run.kkt_passes && run.outer_trace.back().primal_weight_exit > 0 &&
              run.outer_trace[0].inner_abs > 0 && run.outer_trace[0].accepted_this_update > 0 &&
              run.anderson_steps == 0, "batched slack clear verifies immediately without an extra inner solve");
    s.kkt_pass_limit = run.kkt_passes - 1;
    auto short_run = solve(slack, s, backend, {{0}, {-1}});
    check(short_run.status == Status::pass_limit && short_run.slack_clears == 1 &&
              short_run.slack_clear_checks == 0 && short_run.kkt_passes == s.kkt_pass_limit,
          "a clear without verification budget is not an accepted solution");
    s.step_recovery = -1;
    bool rejected = false;
    try {
        s.validate();
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "reject invalid recovery rate");
}

void test_joint_updates(Backend backend) {
    RowProgress history;
    auto observe = [&](double sigma, double violation, double dual = 0) {
        return history.observe(test_window(2, dual), sigma, violation, false, true).floor;
    };
    check(observe(2, 4) == 2 && observe(2.5, 4) == 2.5 && observe(3, 4) == 4,
          "row growth credits partial increases within the window");
    check(observe(4, 4) == 4 && observe(6, 4) == 6 && observe(9, 4) == 9,
          "ordinary growth meeting the floor cannot compound a second increase");
    check(observe(9, 4) == 9 && observe(9, 4) == 9 && observe(9, 4, 80) == 9 &&
              observe(9, 1) == 9 && observe(9, 4) == 9,
          "poor stationarity blocks increases and feasibility resets the window");
    auto mixed = make(2, {}, {1, -2}, 3, {{0, 1, 1}, {1, 0, 1}, {2, 0, 1}},
                      {0, 0, -1}, 1, {-10, -10}, {10, 10});
    Settings s;
    s.multiplier_fit_sweeps = 32;
    const Vector x{0, 0}, start{0, 0, -2};
    Vector lambda = start;
    Residuals checked;
    std::int64_t sweeps = 0;
    Budget budget{Clock::now(), infinity, 2};
    check(!fit_active_multipliers(mixed, x, lambda, s, budget, sweeps, checked) &&
              lambda == start && budget.passes == 2, "incomplete mixed fit leaves multipliers unchanged");
    budget.pass_limit = 60;
    check(fit_active_multipliers(mixed, x, lambda, s, budget, sweeps, checked) &&
              lambda[1] < 0 && lambda[2] == 0 && evaluate(mixed, x, lambda).passes(s.abs_tol, s.rel_tol),
          "fit equality and active inequality multipliers with slack multiplier zero");
    mixed.c[0] = -1; // A fit now requires a forbidden positive multiplier.
    lambda = start;
    budget.passes = 0;
    check(!fit_active_multipliers(mixed, x, lambda, s, budget, sweeps, checked) && lambda == start,
          "no sign-violating fit can commit");
    auto p = make(1, {}, {0}, 1, {{0, 0, 100}}, {-4e-4}, 0, {0}, {0});
    const Start hidden{{0}, {-1}};
    s.stalled_row_growth = 2;
    s.outer_limit = 7;
    s.penalty_stall_window = 2;
    s.penalty_cap = 50;
    s.anderson_memory = 0;
    auto fitted = solve(p, s, backend, hidden);
    check(fitted.status == Status::stationary && fitted.equality_acceptance == EqualityAcceptance::multiplier_fit &&
              fitted.lambda[0] == 0 && fitted.multiplier_fit_attempts == 1,
          "feasible mixed fit ends the solve before growing a slack penalty");
    s.multiplier_fit_sweeps = 0;
    auto plain = solve(p, s, backend, hidden);
    s.outer_trace_interval = 3;
    auto sampled = solve(p, s, backend, hidden);
    check(plain.outer_trace.empty() && sampled.kkt_passes == plain.kkt_passes && sampled.lambda == plain.lambda &&
              sampled.boosted_rows == 2 && sampled.penalty_updates == 2 && sampled.outer_trace.size() == 5 &&
              sampled.outer_trace[2].update == 3 && sampled.outer_trace[3].sigma_max == 40 &&
              sampled.outer_trace[4].update == 6 && sampled.outer_trace[4].sigma_max == 40 &&
              sampled.outer_trace[0].complementarity_ratio > 1,
          "sample the input penalties before a capped update without changing the trajectory");
    for (double value : {-1.0, 0.5, 1.0, infinity}) {
        s.stalled_row_growth = value;
        bool invalid = false;
        try {
            s.validate();
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        check(invalid, "invalid stalled row factor");
    }
}

void test_adaptive_penalties(Backend backend) {
    check(increased_penalty(2, 1, 10, 1.1, 3, false) == 2 &&
              increased_penalty(2, 1, 10, 1.1, 3, true) == 2.2 &&
              increased_penalty(2, 1, 10, 1.1, 2.1, true) == 2.1,
          "uniform growth reaches smaller eligible rows and respects the cap");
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
    s.uniform_penalty_growth = 1;
    check(solve(two_rows, s, backend).adaptive_row_increases == 0,
          "an eligible row that already grew needs no adaptive recovery");
    s.uniform_penalty_growth = 0;
    s.penalty_balance_limit = 1e-12;
    check(solve(two_rows, s, backend).adaptive_row_increases == 0,
          "the stationarity guard can veto growth on a stalled row");
    s.penalty_balance_limit = Settings{}.penalty_balance_limit;
    s.penalty_stall_window = 16;
    check(solve(two_rows, s, backend).adaptive_row_increases == 0,
          "an incomplete observation window cannot trigger row recovery");

    // A strongly scaled objective makes this slack row's solver-space
    // multiplier small while its original multiplier stays near -100.
    auto fixed = make(2, {{0, 0, 1e8}}, {0, 0}, 1, {{0, 1, 1}}, {0}, 0, {-1, 1}, {1, 1});
    s = Settings{};
    s.curvature_objective_scaling = 1;
    s.penalty_cap = 1e-10;
    s.outer_limit = 2;
    Start slack_start{{0, 1}, {-100}};
    auto blocked = solve(fixed, s, backend, slack_start);
    check(blocked.status == Status::outer_limit && blocked.lambda[0] < -1,
          "a small scaled multiplier cannot hide original inequality complementarity");
    s.repair_slack_multipliers = 1;
    auto repaired = solve(fixed, s, backend, slack_start);
    check(repaired.status == Status::stationary && repaired.slack_multipliers_repaired && repaired.lambda[0] == 0,
          "slack multiplier repair verifies complementarity in original units");
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "policies") {
            check(argc > 2, "expected one or more PDNQP1 files");
            for (int i = 2; i < argc; ++i)
                test_policy_matrix(read_problem(argv[i]));
            std::cout << "Checked all policy combinations at both accuracies on " << argc - 2 << " models\n";
            return 0;
        }
        test_scaling_and_sparse_products();
        test_certificate_budget();
        test_equality_polish();
        test_equality_face_repair();
        test_equality_face_start();
        test_first_inner_average();
        test_certified_proximal_shift();
        auto backend = argc == 2 && std::string(argv[1]) == "cuda" ? Backend::cuda : Backend::cpu;
        test_curvature_objective_scaling(backend);
        if (backend == Backend::cpu) test_reduced_face();
        test_exchange_face(backend);
        test_face_repairs(backend);
        test_stationary_start(backend);
        test_slack_multiplier_repair(backend);
        test_feasibility_forcing(backend);
        test_tolerance_cadence(backend);
        test_row_shift(backend);
        test_anderson_metric();
        test_adaptive_penalties(backend);
        test_joint_updates(backend);
        test_row_windows();
        test_control_policies();
        test_policy_replay(backend);
        test_inner_controls();
        test_original_measurement();
        test_polish_pipeline(backend);
        test_update_guards(backend);
        test_audit_updates(backend);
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
        check(result.inner_continuations > 0 && result.completed_outer_updates == full.completed_outer_updates &&
                  result.outer_calls == result.inner_continuations + result.completed_outer_updates,
              "resuming an unfinished subproblem does not count as a completed outer update");
        check(result.inner_iterations == full.inner_iterations && result.rejected_steps == full.rejected_steps &&
                  result.kkt_passes == full.kkt_passes,
              "batch counters survive restarts and inner continuations");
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
