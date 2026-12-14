#include "inner_solver.hpp"
#include "adaptive_penalty.hpp"
#include "anderson.hpp"
#include "certificates.hpp"
#include "equality_polish.hpp"
#include "equality_face.hpp"
#include "outer_residuals.hpp"
#include "polish.hpp"
#include "residuals.hpp"
#include <numeric>
#include <optional>
#include <stdexcept>

namespace pdnqp {
namespace {
Vector starting_vector(const Vector& given, int n) {
    if (given.empty())
        return Vector(n, 0);
    if (given.size() != std::size_t(n) ||
        !std::all_of(given.begin(), given.end(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid start vector");
    return given;
}

struct FixedVariableReduction {
    Problem problem;
    Start start;
    Vector fixed_values;
    std::vector<int> free_columns;
    Vector fixed_image, fixed_gradient;

    Vector lift(const Vector& x, Vector lifted) const {
        for (std::size_t i = 0; i < free_columns.size(); ++i)
            lifted[free_columns[i]] = x[i];
        return lifted;
    }
};

std::optional<FixedVariableReduction> eliminate_fixed(const Problem& p, const Start& start,
                                                      bool keep_original_products) {
    const int n = p.Q.rows;
    std::vector<int> index(n, -1), free;
    Vector fixed(n, 0);
    for (int i = 0; i < n; ++i) {
        if (p.lower[i] == p.upper[i]) {
            fixed[i] = p.lower[i];
        } else {
            index[i] = int(free.size());
            free.push_back(i);
        }
    }
    if (free.empty() || free.size() == std::size_t(n))
        return {};
    FixedVariableReduction reduction;
    if (!start.x.empty()) {
        auto x = starting_vector(start.x, n);
        for (int j : free)
            reduction.start.x.push_back(x[j]);
    }
    reduction.start.lambda = start.lambda;
    auto fixed_gradient = p.Q.multiply(fixed);
    auto fixed_image = p.A.multiply(fixed);
    auto& q = reduction.problem;
    q.b = p.b;
    q.equalities = p.equalities;
    q.constant = p.constant;
    std::vector<Entry> hessian, rows;
    for (int i = 0; i < n; ++i) {
        if (index[i] < 0) {
            q.constant += fixed[i] * (0.5 * fixed_gradient[i] + p.c[i]);
            continue;
        }
        q.c.push_back(p.c[i] + fixed_gradient[i]);
        q.lower.push_back(p.lower[i]);
        q.upper.push_back(p.upper[i]);
        for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1]; ++k) {
            int j = index[p.Q.indices[k]];
            if (j >= 0)
                hessian.push_back({index[i], j, p.Q.values[k]});
        }
    }
    for (int i = 0; i < p.A.rows; ++i) {
        q.b[i] -= fixed_image[i];
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k) {
            int j = index[p.A.indices[k]];
            if (j >= 0)
                rows.push_back({i, j, p.A.values[k]});
        }
    }
    const int size = int(free.size());
    q.Q = SparseMatrix::from_entries(size, size, std::move(hessian));
    q.A = SparseMatrix::from_entries(p.A.rows, size, std::move(rows));
    if (keep_original_products) {
        reduction.fixed_image = std::move(fixed_image);
        reduction.fixed_gradient.reserve(free.size());
        for (int i : free)
            reduction.fixed_gradient.push_back(fixed_gradient[i]);
    }
    reduction.free_columns = std::move(free);
    reduction.fixed_values = std::move(fixed);
    return reduction;
}

bool original_descent_ray(const Problem& p, const Vector& ray, double tol) {
    auto image = p.Q.multiply(ray);
    double curvature = std::inner_product(ray.begin(), ray.end(), image.begin(), 0.0);
    double norm_squared = std::inner_product(ray.begin(), ray.end(), ray.begin(), 0.0);
    double linear = std::inner_product(ray.begin(), ray.end(), p.c.begin(), 0.0);
    if (!std::isfinite(curvature) || !std::isfinite(linear))
        return false;
    return curvature < -tol * tol * norm_squared ||
           (linear < -tol && std::all_of(image.begin(), image.end(),
                                        [tol](double value) { return std::abs(value) <= tol; }));
}

// Shared by the legacy selective_tuning switch and the audited policies.
bool mostly_fixed_equalities(const Problem& p) {
    const int n = p.Q.rows;
    if (n < 5000 || !p.equalities || p.equalities != p.A.rows)
        return false;
    int fixed = 0;
    for (int i = 0; i < n; ++i)
        fixed += p.lower[i] == p.upper[i];
    return fixed >= n / 2 + n % 2 && fixed < n;
}
} // namespace

Settings Settings::resolved(const Problem& p) const {
    validate();
    Settings settings = *this;
    const Settings defaults;
    const int rows = p.A.rows;
    const bool equality = rows && p.equalities == rows;
    const bool mostly_equality = rows && 20LL * p.equalities >= 19LL * rows;
    const bool inequalities = p.equalities < rows;
    const bool mixed = p.equalities > 0 && inequalities;
    const bool dense = mixed && p.A.values.size() > 32ULL * rows;
    const bool sparse = mixed && !dense;
    const bool high = std::max(abs_tol, rel_tol) <= 1e-6;
    const bool legacy = selective_tuning && abs_tol >= defaults.abs_tol && rel_tol >= defaults.rel_tol;
    const bool fixed = (legacy || scaling_policy == Policy::automatic || polish_policy == Policy::automatic) &&
                       mostly_fixed_equalities(p);

    if (scaling_policy == Policy::automatic)
        settings.curvature_objective_scaling = mostly_equality;
    if (fixed && scaling_policy == Policy::automatic) {
        settings.eliminate_fixed_variables = 1;
        settings.scale_initial_penalty_by_rows = 1;
        settings.sigma_init = high ? 180 : 60;
        settings.check_interval = 24;
    } else if (fixed && legacy) {
        // Preserve the original selective_tuning contract for archived manual runs.
        settings.eliminate_fixed_variables = 1;
        settings.scale_initial_penalty_by_rows = 1;
        if (sigma_init == defaults.sigma_init)
            settings.sigma_init = 60;
        if (check_interval == defaults.check_interval && stop_check_interval <= 24)
            settings.check_interval = 24;
    }
    if (penalty_policy == Policy::automatic && rows) {
        settings.row_penalty_shift_ratio = 1;
        settings.stalled_row_growth = 2;
        settings.stall_eligibility = 1;
        settings.original_feasibility_guard = 1;
        settings.penalty_stall_window = sparse ? 32 : 16;
        settings.uniform_penalty_growth = dense || mostly_equality;
        settings.penalty_growth = dense ? 2 : defaults.penalty_growth;
        settings.stalled_slack_clear = dense;
    }
    if (inner_policy == Policy::automatic) {
        settings.stop_check_interval = std::min(8, settings.check_interval);
        settings.step_recovery = dense ? 0.05 : sparse ? 0.01 : 0;
        settings.inner_tolerance_update_interval = dense ? 3 : 1;
        settings.consistent_dual_start = sparse;
        settings.tighten_on_center_move = sparse;
        settings.feasibility_forcing_fraction = sparse ? 0.05 : 0;
    }
    if (convergence_policy == Policy::automatic) {
        settings.center_tolerance_floor = 1;
        settings.original_coordinate_stop = 1;
        settings.original_complementarity = inequalities;
    }
    if (polish_policy == Policy::automatic) {
        settings.equality_dual_polish_steps = high ? 30 : 0;
        settings.equality_face_polish_steps = mostly_equality && !fixed ? 300 : 0;
        settings.equality_dual_projection_sweeps = fixed ? 8192 : 0;
        settings.feasibility_polish_sweeps = equality ? 8192 : 0;
        settings.multiplier_fit_sweeps = sparse ? 256 : 32;
        settings.multiplier_fit_stall_checks = dense ? 2 : 0;
        settings.repair_slack_multipliers = inequalities;
        settings.active_set_fit = inequalities;
    }

    // The expanded settings are a manual configuration for exact replay.
    static_cast<SolverPolicies&>(settings) = {};
    if (settings.original_feasibility_guard || settings.balance_penalty_growth || settings.original_complementarity ||
        settings.polish_pass_fraction || settings.feasibility_polish_sweeps || settings.curvature_objective_scaling ||
        settings.multiplier_fit_sweeps || settings.stalled_row_growth ||
        ((settings.equality_face_polish_steps || settings.equality_dual_projection_sweeps) && equality))
        settings.original_coordinate_stop = 1;
    settings.validate();
    return settings;
}

template <class B>
Result solve_on(B& device, const Problem& full, const Settings& s, const Start& start,
                Clock::time_point begun, const FixedVariableReduction* reduction = nullptr,
                const Result* prior = nullptr) {
    const auto& original = reduction ? reduction->problem : full;
    int n = original.Q.rows, m = original.A.rows, eq = original.equalities;
    Vector initial_x = starting_vector(start.x, n), initial_lambda = starting_vector(start.lambda, m);
    // Section 3.1.1. Scale starts with the same maps used for the data. Keep a
    // supplied primal start (including zero outside a variable bound) as z^0.
    auto scaled = scale_problem(original, initial_x, s);
    const auto& p = scaled.problem;
    double shift = scaled.inverse_gamma, scale = scaled.objective_scale;
    for (int i = 0; i < n; ++i)
        initial_x[i] /= scaled.column[i];
    for (int i = 0; i < m; ++i) {
        if (i >= eq)
            initial_lambda[i] = std::min(0.0, initial_lambda[i]);
        initial_lambda[i] *= scale / scaled.row[i];
    }
    Arena<B> mem(device);
    auto Q = mem.matrix(p.Q), A = mem.matrix(p.A), At = mem.matrix(p.A.transpose());
    auto c = mem.put(p.c), b = mem.put(p.b), lo = mem.put(p.lower), hi = mem.put(p.upper);
    auto dx_scale = mem.put(scaled.column), row_scale = mem.put(scaled.row);
    auto x = mem.put(initial_x), previous_x = mem.make(n);
    auto state = mem.make(n + m), center = state, lambda = state + n, old_state = mem.make(n + m);
    copy(device, n, x, center);
    device.upload(lambda, initial_lambda.data(), m * sizeof(double));
    auto ax = mem.make(m), qx = mem.make(n), atl = mem.make(n);
    auto sigma = mem.make(m), old_residual = mem.make(m), residual = mem.make(m);
    auto active = mem.template make<int>(m);
    auto maxima = mem.template make<Maxima<8>>(1);
    const bool shared = s.polish_pass_fraction > 0;
    const bool repair_slack = s.repair_slack_multipliers && eq < m;
    const bool adapt = s.adaptive_penalties && m > 0;
    const bool boost = s.stalled_row_growth > 0 && m > 0;
    auto original_maxima = (s.original_coordinate_stop || repair_slack || adapt || s.outer_trace_interval)
                               ? mem.template make<Maxima<12>>(1)
                               : nullptr;
    auto change = mem.template make<Maxima<1>>(1);
    auto row_stalls = adapt ? mem.template make<PenaltyStall>(m) : nullptr;
    auto progress = boost ? mem.template make<RowProgress>(m) : nullptr;
    if (boost)
        device.each(m, [=] PD_HD(int i) { progress[i] = RowProgress{}; });
    auto penalty_counts = adapt ? mem.template make<Sums<2>>(1) : nullptr;
    auto boost_counts = boost ? mem.template make<Sums<5>>(1) : nullptr;
    const int decrease_limit = s.penalty_decrease_budget;
    auto decreases = boost && decrease_limit ? mem.template make<RowDecrease>(m) : nullptr;
    PenaltyStall primal_stall;
    auto sums = mem.template make<Sums<2>>(1);
    const bool watch_growth = s.equality_growth_hold && m && m == eq;
    EqualityGrowth growth_monitor;
    auto sample_max = s.outer_trace_interval || watch_growth ? mem.template make<Maxima<5>>(1) : nullptr;
    OriginalCoordinates original_coordinates{};
    if (original_maxima) {
        double cost_norm = 1;
        for (double value : full.c)
            cost_norm = std::max(cost_norm, std::abs(value));
        Vector free_cost;
        if (reduction) {
            free_cost.reserve(n);
            for (int i : reduction->free_columns)
                free_cost.push_back(full.c[i]);
        }
        Vector inverse_row(m), inverse_gradient(n);
        for (int i = 0; i < m; ++i)
            inverse_row[i] = 1 / scaled.row[i];
        for (int i = 0; i < n; ++i)
            inverse_gradient[i] = 1 / (scale * scaled.column[i]);
        original_coordinates = {dx_scale, mem.put(inverse_row), mem.put(inverse_gradient),
            mem.put(reduction ? free_cost : full.c), mem.put(full.b), mem.put(original.lower), mem.put(original.upper),
            reduction ? mem.put(reduction->fixed_gradient) : nullptr,
            reduction ? mem.put(reduction->fixed_image) : nullptr, cost_norm,
            (s.original_coordinate_stop || repair_slack) ? scale : 0, s.original_complementarity != 0};
    }
    device.multiply(A, x, ax);
    device.multiply(Q, x, qx);
    device.reduce(std::max(m, n), sums, [=] PD_HD(int i) {
        double distance = 0;
        if (i < m) {
            distance = ax[i] - b[i];
            if (i >= eq)
                distance = minimum(distance, 0);
            old_residual[i] = distance;
            active[i] = i < eq || ax[i] <= b[i];
        }
        return Sums<2>{{i < n ? x[i] * (0.5 * qx[i] + c[i]) : 0, distance * distance}};
    });
    auto initial = read_scalar(device, sums);
    // Section 3.1.1 refers to QPALM (5.2). Its objective omits the constant.
    double row_multiplier = s.scale_initial_penalty_by_rows ? std::max(1, m) : 1;
    double penalty = s.sigma_init * row_multiplier * std::max(1.0, std::abs(initial.v[0])) /
                     std::max(1.0, 0.5 * initial.v[1]);
    auto bound_penalty = [&](double value) {
        return std::min(s.penalty_cap, std::clamp(value, 1e-4, 1e4));
    };
    double initial_penalty = bound_penalty(penalty);
    if (s.penalty_shift_ratio > 0)
        initial_penalty = std::max(initial_penalty, bound_penalty(s.penalty_shift_ratio * shift));
    bool adaptive_start = false;
    if (adapt && s.penalty_start_concentration > 0 && !s.scale_initial_penalty_by_rows &&
        m > 1 && initial.v[1] > 2 && std::isfinite(initial.v[1])) {
        // A single large starting violation can suppress the shared penalty on
        // every other row in QPALM (5.2). Use mean squared violation in that regime.
        device.reduce(m, change, [=] PD_HD(int i) { return Maxima<1>{{absolute(old_residual[i])}}; });
        double largest = read_scalar(device, change).v[0];
        if (largest >= std::sqrt(s.penalty_start_concentration * initial.v[1])) {
            double average_penalty = s.sigma_init * std::max(1.0, std::abs(initial.v[0])) /
                                     std::max(1.0, 0.5 * initial.v[1] / m);
            double candidate = bound_penalty(average_penalty);
            adaptive_start = candidate > initial_penalty;
            initial_penalty = std::max(initial_penalty, candidate);
        }
    }
    const double row_floor = s.row_penalty_shift_ratio * shift;
    const double start_cap = std::min(s.penalty_cap, 1e4);
    if (initial_penalty < std::min(start_cap, row_floor)) {
        // Use the outer-scaled CSR directly, before the first inner Ruiz sweep.
        // On CUDA the row-specific values stay on the device throughout.
        device.each(m, [=] PD_HD(int i) {
            sigma[i] = initial_row_penalty(A, i, lo, hi, initial_penalty, row_floor, start_cap);
        });
    } else {
        fill(device, m, sigma, initial_penalty);
    }
    if (decreases)
        device.each(m, [=] PD_HD(int i) { decreases[i] = RowDecrease{sigma[i], 0, 0}; });
    InnerSolver<B> inner(mem, p, shift, s);
    Certificates<B> cert(mem, Q, A, At, p, dx_scale, row_scale, c, b, lo, hi, scale,
                         s.certificate_affine_polish_steps);
    Anderson<B> anderson(mem, n + m, s);
    const AndersonMetric anderson_metric{n, std::sqrt(shift), s.penalty_metric_anderson && m ? sigma : nullptr};
    Budget budget{begun, s.time_limit, s.kkt_pass_limit};
    budget.full = &full;
    Result result;
    result.adaptive_penalty_start_used = adaptive_start;
    EqualityStall stall;
    const bool audit_equalities = !shared && m > 0 && m == eq && (s.original_equality_audit || s.equality_dual_polish_steps);
    auto read_iterate = [&] {
        result.x.resize(n);
        result.lambda.resize(m);
        device.download(result.x.data(), x, n * sizeof(double));
        device.download(result.lambda.data(), lambda, m * sizeof(double));
        for (int i = 0; i < n; ++i)
            result.x[i] *= scaled.column[i];
        for (int i = 0; i < m; ++i)
            result.lambda[i] *= scaled.row[i] / scale;
    };
    auto evaluate_full = [&](const Vector& multipliers, double& complementarity) {
        HostTimer timer{result.host_audit_seconds};
        Vector lifted;
        if (reduction)
            lifted = reduction->lift(result.x, reduction->fixed_values);
        const auto& primal = reduction ? lifted : result.x;
        auto ax_full = full.A.multiply(primal);
        complementarity = 0;
        for (int i = full.equalities; i < m; ++i) {
            double row_magnitude = std::max({1.0, std::abs(ax_full[i]), std::abs(full.b[i])});
            double slack = (ax_full[i] - full.b[i]) / row_magnitude;
            complementarity = multipliers[i] > 0 ? infinity :
                              std::max(complementarity, std::min(-multipliers[i], slack));
        }
        return residuals_from_products(full, primal, multipliers, ax_full, full.Q.multiply(primal),
                                       budget.audit_transpose(full).multiply(multipliers));
    };
    auto measure = [&](const OuterPoint& point, Residuals& reconstructed) {
        return measure_outer(device, point, original_coordinates, maxima, original_maxima, reconstructed);
    };
    result.gamma = 1 / shift;
    // Section 3.2.5, (19)-(20). The optional floor keeps the center moving
    // when the iterate already meets the requested outer feasibility target.
    const double center_abs_floor = s.center_tolerance_floor ? s.abs_tol : 0;
    const double center_rel_floor = s.center_tolerance_floor ? s.rel_tol : 0;
    double inner_abs = s.inner_abs, inner_rel = s.inner_rel, center_abs = s.center_abs,
           center_rel = s.center_rel;
    // Our finite-precision floors for (18) allow three extra decimal digits
    // by default, down to roundoff.
    constexpr double roundoff = 32 * std::numeric_limits<double>::epsilon();
    const double min_inner_abs = std::max(roundoff, s.inner_floor_ratio * s.abs_tol);
    const double min_inner_rel = std::max(roundoff, s.inner_floor_ratio * s.rel_tol);
    int updates_until_tightening = s.inner_tolerance_update_interval;
    double feasibility_floor = 0;
    center_abs = std::max(center_abs, center_abs_floor);
    center_rel = std::max(center_rel, center_rel_floor);
    bool new_problem = true, penalties_changed = true, have_previous_update = false;
    Graph equilibrate_graph;
    bool full_kkt_verified = false;
    const bool polish_face = !shared && s.equality_face_polish_steps > 0 && eq > 0 && eq == m;
    const bool project_dual = !shared && s.equality_dual_projection_sweeps > 0 && eq > 0 && eq == m;
    ProjectionProgress projection_progress;
    MultiplierProgress fit_progress;
    std::int64_t next_face_update = 1, face_interval = 16;
    auto accept_face = [&](Start& trial, EqualityAcceptance method) {
        if (reduction) {
            result.x.resize(n);
            for (int j = 0; j < n; ++j)
                result.x[j] = trial.x[reduction->free_columns[j]];
        } else {
            result.x = std::move(trial.x);
        }
        result.lambda = std::move(trial.lambda);
        result.status = Status::stationary;
        result.equality_acceptance = method;
        full_kkt_verified = true;
    };
    const double complementarity_target = s.abs_tol + s.rel_tol;
    // A loose first inner solve can move away from an already stationary start.
    // The penalty initialization has computed Ax and Qx. At zero multipliers
    // the remaining product is zero too. Verify a candidate on the full model
    // because the supplied start has not undergone the inner box projection.
    if (!budget.expired() && budget.pass_limit >= 1 && s.outer_limit > 0) {
        if (std::any_of(initial_lambda.begin(), initial_lambda.end(), [](double v) { return v != 0; })) {
            device.multiply(At, lambda, atl);
            ++budget.passes;
        } else {
            fill(device, n, atl, 0);
        }
        const OuterPoint initial_point{n, m, eq, shift, x, lambda, ax, qx, atl, c, b, lo, hi,
                                       center, old_residual, active};
        Residuals reconstructed;
        const auto norms = measure(initial_point, reconstructed);
        const Residuals initial_kkt{norms.v[0], norms.v[2], norms.v[1], norms.v[3]};
        const bool candidate = s.original_coordinate_stop
            ? (reconstructed.passes(s.abs_tol, s.rel_tol) ||
               (reduction && reconstructed.primal <= s.abs_tol + s.rel_tol * reconstructed.primal_scale))
            : initial_kkt.passes(s.abs_tol, s.rel_tol);
        if (candidate && norms.v[7] <= complementarity_target && budget.passes + 1 <= budget.pass_limit &&
            !budget.expired()) {
            ++budget.passes;
            read_iterate();
            double original_complementarity;
            result.residuals = evaluate_full(result.lambda, original_complementarity);
            if (result.residuals.passes(s.abs_tol, s.rel_tol) && original_complementarity <= complementarity_target &&
                !budget.expired()) {
                full_kkt_verified = true;
                result.status = Status::stationary;
            }
        }
    }
    if (!full_kkt_verified && polish_face && start.x.empty() && start.lambda.empty() &&
        s.outer_limit > 0 && !budget.expired() && budget.passes + 1 <= budget.pass_limit) {
        Start trial;
        HostTimer timer{result.host_fit_seconds};
        if (try_equality_face_start(full, s, budget, result.dual_polish_iterations, trial, result.residuals))
            accept_face(trial, EqualityAcceptance::face_start);
    }
    std::int64_t restart_base = 0, next_restore = 0;
    PenaltyStall feasibility_stall;
    PrimalTrend trend;
    PolishSchedule schedule{prior};
    for (int call = 0; !full_kkt_verified && call < s.outer_limit; ++call) {
        if (budget.expired()) {
            result.status = Status::time_limit;
            break;
        }
        if (budget.passes + 1 > budget.pass_limit) {
            result.status = Status::pass_limit;
            break;
        }
        ++result.outer_calls;
        result.inner_continuations += !new_problem;
        if (new_problem) {
            restart_base = inner.restarts;
            if (penalties_changed) {
                ++result.equilibrations;
                // The Ruiz sweeps use fixed addresses and read live penalties.
                // Defer capture until a new set of penalties actually occurs.
                if (!have_previous_update) {
                    inner.equilibrate(sigma);
                } else {
                    if (!equilibrate_graph)
                        equilibrate_graph = device.capture([&inner, sigma] { inner.equilibrate(sigma); });
                    equilibrate_graph();
                }
            }
            inner.start(x, ax, center, lambda, sigma, c, b, lo, hi, shift, !penalties_changed);
            ++budget.passes; // H*w, B*w, B'*y at initialization constitute one KKT pass.
        }
        const double effective_abs = std::max(inner_abs, std::min(s.inner_abs, feasibility_floor));
        const double effective_rel = std::max(inner_rel, std::min(s.inner_rel, feasibility_floor));
        auto status = inner.advance(effective_abs, effective_rel, budget);
        // Algorithm 3 lines 4-8. Exhausting K_in continues the SAME epoch,
        // steps, averages, and data. Only a converged inner point updates ALM.
        if (status == InnerStatus::continued) {
            new_problem = false;
            continue;
        }
        if (status != InnerStatus::converged) {
            result.status = status == InnerStatus::time     ? Status::time_limit
                            : status == InnerStatus::passes ? Status::pass_limit
                                                            : Status::numerical_error;
            break;
        }
        new_problem = true;
        ++result.completed_outer_updates;
        copy(device, n, x, previous_x);
        copy(device, n + m, state, old_state);
        inner.extract(x);
        device.multiply(A, x, ax);
        device.multiply(Q, x, qx);
        // Section 3.2.1, (13). Keep split residuals for the row penalty test.
        device.each(m, [=] PD_HD(int i) {
            double slack = i < eq ? b[i] : maximum(b[i], ax[i] + lambda[i] / sigma[i]);
            residual[i] = ax[i] - slack;
            active[i] = i < eq || slack == b[i];
            double update = lambda[i] + sigma[i] * (ax[i] - b[i]);
            lambda[i] = i < eq ? update : minimum(0, update);
        });
        device.multiply(At, lambda, atl);
        const OuterPoint point{n, m, eq, shift, x, lambda, ax, qx, atl, c, b, lo, hi, center, residual, active};
        Residuals reconstructed;
        const auto norms = measure(point, reconstructed);
        const bool reconstruction_finite = std::isfinite(reconstructed.primal) &&
            std::isfinite(reconstructed.stationarity) && std::isfinite(reconstructed.primal_scale) &&
            std::isfinite(reconstructed.dual_scale);
        Residuals kkt{norms.v[0], norms.v[2], norms.v[1], norms.v[3]};
        if (!std::all_of(norms.v, norms.v + 8, [](double v) { return std::isfinite(v); })) {
            result.status = Status::numerical_error;
            break;
        }
        const bool primal_feasible = kkt.primal <= s.abs_tol + s.rel_tol * kkt.primal_scale;
        // Observe the AL multiplier step before Anderson, optional terminal
        // fitting and the next penalty decision. Never download the row vectors.
        const auto update = result.completed_outer_updates;
        OuterSample* trace = nullptr;
        const double ratio18 = kkt.stationarity > 0 ? std::min(1.0, norms.v[4] / kkt.stationarity)
                                                    : double(norms.v[4] > 0);
        const double original_target = s.abs_tol + s.rel_tol * reconstructed.primal_scale;
        const double dual_ratio = reconstructed.stationarity / (s.abs_tol + s.rel_tol * reconstructed.dual_scale);
        const bool sample_trace = s.outer_trace_interval &&
                                  ((update & (update - 1)) == 0 || update % s.outer_trace_interval == 0);
        if (watch_growth && (!reconstruction_finite || dual_ratio > 1 || reconstructed.primal <= original_target))
            growth_monitor = {};
        const bool sample_growth = watch_growth && reconstruction_finite && dual_ratio <= 1 &&
            reconstructed.primal > original_target && update % std::max(1, s.penalty_stall_window / 2) == 0;
        bool early_restore = false;
        if (sample_trace || sample_growth) {
            const auto coordinates = original_coordinates;
            device.reduce(m, sample_max, [=] PD_HD(int i) {
                double value = lambda[i] * row_scale[i] / scale;
                double step = (lambda[i] - old_state[n + i]) * row_scale[i] / scale;
                double comp = 0;
                if (i >= eq) {
                    double image = coordinates.row_image(ax[i], i), rhs = coordinates.b[i];
                    double slack = (image - rhs) / maximum(1, maximum(absolute(image), absolute(rhs)));
                    comp = maximum(0, minimum(-value, slack));
                }
                return Maxima<5>{{absolute(value), absolute(step), sigma[i], 1 / sigma[i], comp}};
            });
            if (sample_trace)
                device.reduce(m, sums, [=] PD_HD(int i) { return Sums<2>{{sigma[i] / m, 0}}; });
            auto peaks = read_scalar(device, sample_max);
            if (sample_growth)
                early_restore = growth_monitor.sample(reconstructed.primal / original_target, peaks.v[0], peaks.v[2]);
            if (sample_trace) {
                double mean = read_scalar(device, sums).v[0];
                result.outer_trace.push_back({update, budget.passes, result.penalty_updates, result.boosted_rows,
                    result.multiplier_fit_attempts, result.multiplier_fit_sweeps,
                    std::chrono::duration<double>(Clock::now() - begun).count(),
                    reconstructed.primal / (s.abs_tol + s.rel_tol * reconstructed.primal_scale),
                    reconstructed.stationarity / (s.abs_tol + s.rel_tol * reconstructed.dual_scale),
                    peaks.v[4] / complementarity_target, peaks.v[0], peaks.v[1], mean, peaks.v[2], m ? 1 / peaks.v[3] : 0});
                trace = &result.outer_trace.back();
                trace->inner_abs = effective_abs;
                trace->inner_rel = effective_rel;
                trace->ratio18 = ratio18;
                trace->accepted_this_update = inner.host_control.accepted;
                trace->rejected_this_update = inner.host_control.rejected;
                trace->restarts_this_update = inner.restarts - restart_base;
                trace->primal_weight_exit = inner.host_control.weight;
                trace->step_factor_exit = inner.host_control.step_factor;
                trace->equilibrations = result.equilibrations;
                trace->audit_transposes = budget.transposes;
                trace->slack_clears = result.slack_clears;
                trace->slack_reactivations = result.slack_reactivations;
                trace->growth_hold = growth_monitor.held;
            }
        }
        const bool scaled_passes = kkt.passes(s.abs_tol, s.rel_tol);
        const bool original_candidate = original_maxima &&
            (reconstructed.passes(s.abs_tol, s.rel_tol) || (scaled_passes && (reduction || !reconstruction_finite)));
        if (norms.v[7] <= complementarity_target) {
            if (s.original_coordinate_stop && original_candidate) {
                // Recompute on the full model before returning. This accounts
                // for rounding and for the dual scale at eliminated variables.
                read_iterate();
                double complementarity = 0;
                result.residuals = evaluate_full(result.lambda, complementarity);
                full_kkt_verified = result.residuals.passes(s.abs_tol, s.rel_tol) &&
                                    complementarity <= complementarity_target;
            }
            if (s.original_coordinate_stop ? full_kkt_verified : scaled_passes) {
                result.status = Status::stationary;
                break;
            }
        } else if (!shared && repair_slack && original_candidate && !budget.expired() && budget.passes + 1 <= budget.pass_limit) {
            // After an inexact inner solve, (13c) can retain multipliers on
            // slack rows. Clear them in a trial and verify Section 4.1 on the
            // full original QP before committing the multipliers.
            ++budget.passes;
            ++result.slack_multiplier_repair_attempts;
            read_iterate();
            Vector scaled_ax(m), trial_lambda = result.lambda;
            device.download(scaled_ax.data(), ax, m * sizeof(double));
            for (int i = eq; i < m; ++i) {
                double row_magnitude = std::max({1.0, std::abs(scaled_ax[i]), std::abs(p.b[i])});
                double image = scaled_ax[i] / scaled.row[i] + (reduction ? reduction->fixed_image[i] : 0);
                double magnitude = std::max({1.0, std::abs(image), std::abs(full.b[i])});
                if ((!s.original_complementarity && (scaled_ax[i] - p.b[i]) / row_magnitude > complementarity_target) ||
                    (image - full.b[i]) / magnitude > complementarity_target)
                    trial_lambda[i] = 0;
            }
            double complementarity = 0;
            auto checked = evaluate_full(trial_lambda, complementarity);
            if (budget.expired()) {
                result.status = Status::time_limit;
                break;
            }
            if (checked.passes(s.abs_tol, s.rel_tol) && complementarity <= complementarity_target) {
                result.lambda = std::move(trial_lambda);
                result.residuals = checked;
                result.slack_multipliers_repaired = true;
                full_kkt_verified = true;
                result.status = Status::stationary;
                break;
            }
        }
        // The shared mode has one trigger, one delay and a common pass
        // ceiling. Legacy mode retains the independent fit and LSQR schedules.
        if (m && reconstruction_finite && (shared || s.multiplier_fit_sweeps || s.feasibility_polish_sweeps) &&
            !budget.expired()) {
            const double pr = reconstructed.primal / original_target;
            const bool stalled = eq == m && (s.feasibility_polish_sweeps || s.joint_polish_steps) &&
                feasibility_stall.observe(pr, s.penalty_stall_window, s.penalty_stall_fraction);
            const bool fit = reconstructed.primal <= original_target && (shared
                ? (s.multiplier_fit_sweeps && dual_ratio <= s.multiplier_fit_ratio) ||
                  (repair_slack && dual_ratio <= 1)
                : s.multiplier_fit_sweeps && budget.passes + 3 <= budget.pass_limit &&
                  fit_progress.due(update, dual_ratio, s.multiplier_fit_ratio));
            const bool restore = (stalled || early_restore) && s.feasibility_polish_sweeps && dual_ratio <= 1 &&
                (shared || (update >= next_restore && budget.passes + 4 <= budget.pass_limit));
            const bool joint = shared && s.joint_polish_steps &&
                               ((pr <= 4 && dual_ratio <= 4) || (stalled && dual_ratio <= 1));
            const double allowance = shared ? schedule.allowance(s, budget, result) : infinity;
            if (shared ? schedule.due(update, dual_ratio, fit, joint, restore, allowance) : (fit || restore)) {
                PolishWindow window(budget, result, allowance);
                read_iterate();
                Start trial{reduction ? reduction->lift(result.x, reduction->fixed_values) : result.x, result.lambda};
                const auto method = try_corrections(full, trial, s, budget, result, trace, dual_ratio,
                                                    fit, joint, restore, shared);
                if (method != EqualityAcceptance::none) {
                    accept_face(trial, method);
                    break;
                }
                if (restore && !shared)
                    next_restore = update * 2;
            }
        }
        if (audit_equalities && stall.due(kkt, s) && !budget.expired() && budget.passes + 1 <= budget.pass_limit) {
            read_iterate();
            Vector lifted;
            if (reduction)
                lifted = reduction->lift(result.x, reduction->fixed_values);
            HostTimer timer{result.host_audit_seconds};
            ++result.equality_audits;
            result.equality_acceptance = audit_equality_point(full, reduction ? lifted : result.x,
                result.lambda, s, budget, result.dual_polish_iterations);
            if (result.equality_acceptance != EqualityAcceptance::none) {
                result.status = Status::stationary;
                break;
            }
        }
        double cert_tol = std::min(s.certificate_tol, s.abs_tol > 0 ? s.abs_tol : s.rel_tol);
        // The optional certificate polish is specific to this port. Attempt it
        // only on a persistently infeasible primal iterate and only periodically.
        int polish = update % 8 == 0 && !primal_feasible ? s.certificate_polish_steps : 0;
        if (auto classification = cert.check(x, previous_x, lambda, old_state + n, cert_tol, polish)) {
            result.status = *classification;
            bool primal = *classification == Status::primal_infeasible;
            result.certificate.resize(primal ? m : n);
            device.download(result.certificate.data(), primal ? cert.dl : cert.dx,
                            result.certificate.size() * sizeof(double));
            break;
        }
        const bool feasible_face = (polish_face || project_dual) && reconstruction_finite &&
            reconstructed.primal <= s.abs_tol + s.rel_tol * reconstructed.primal_scale;
        const bool periodic = feasible_face && result.completed_outer_updates >= next_face_update;
        // A short projection needs an initial audit, one sweep and a final check.
        const bool near_target = feasible_face && project_dual && budget.passes + 3 <= budget.pass_limit &&
                                 projection_progress.due(reconstructed, s);
        if ((periodic || near_target) && !budget.expired() && budget.passes + 1 <= budget.pass_limit) {
            read_iterate();
            Start trial{reduction ? reduction->lift(result.x, reduction->fixed_values) : result.x, result.lambda};
            HostTimer timer{result.host_fit_seconds};
            ++result.equality_face_attempts;
            if (periodic && polish_face && polish_equality_face(full, trial.x, trial.lambda, s, budget,
                                                               result.dual_polish_iterations, result.residuals)) {
                accept_face(trial, EqualityAcceptance::face_polish);
                break;
            }
            Settings projection = s;
            if (!periodic)
                projection.equality_dual_projection_sweeps = std::min(32, s.equality_dual_projection_sweeps);
            if (project_dual && project_equality_multipliers(full, trial.x, trial.lambda, projection, budget,
                                                            result.dual_projection_sweeps, result.residuals)) {
                accept_face(trial, EqualityAcceptance::dual_projection);
                break;
            }
            // Extra projections leave the periodic face checks on their original schedule.
            if (periodic) {
                next_face_update = result.completed_outer_updates + face_interval;
                face_interval *= 2;
            }
        }
        // Section 3.2.3, (17). QPALM's proportional update with a slower,
        // configurable growth ceiling. If an inactive row dominates enough to
        // prevent all active rows from growing, normalize by active rows alone.
        double worst = norms.v[5], growth = s.penalty_growth, cap = s.penalty_cap,
               threshold = s.penalty_threshold;
        double active_worst = norms.v[6];
        const bool uniform = s.uniform_penalty_growth != 0;
        if (active_worst > 0 && growth * active_worst <= worst)
            worst = active_worst;
        // QPALM's outer guard skips the first update and freezes penalties once
        // feasible. Applying (17) to roundoff there can drive sigma to its cap.
        const bool original_bad = reconstruction_finite && reconstructed.primal > original_target;
        const bool dual_dominates = reconstruction_finite && dual_ratio >
            s.penalty_balance_limit * std::max(1.0, reconstructed.primal / original_target);
        const bool unbalanced = s.balance_penalty_growth && reconstruction_finite &&
            trend.improving(reconstructed.primal / original_target) && dual_dominates;
        if (trace)
            trace->balance_hold = unbalanced;
        bool raise_penalties = have_previous_update && m > 0 && worst > 0 &&
                               (!primal_feasible || (s.original_feasibility_guard && original_bad));
        result.balanced_skips += raise_penalties && unbalanced;
        result.growth_holds += growth_monitor.held;
        const bool hold = unbalanced || growth_monitor.held;
        raise_penalties = raise_penalties && !hold;
        bool cleared_this_update = false;
        const bool track_rows = adapt && reconstruction_finite && reconstructed.primal > original_target;
        const bool new_episode = primal_stall.reference == 0;
        const int window = s.penalty_stall_window;
        const double progress_fraction = s.penalty_stall_fraction;
        const double primal_ratio = track_rows ? reconstructed.primal / original_target : 0;
        const bool global_stall = adapt && primal_stall.observe(primal_ratio, window, progress_fraction);
        if (boost && !decreases && !s.stalled_slack_clear && !raise_penalties &&
            reconstruction_finite && reconstructed.primal <= original_target &&
            norms.v[7] <= complementarity_target) {
            // The existing outer reduction has already certified all row
            // targets. Reset the histories without a second host round trip.
            device.each(m, [=] PD_HD(int i) {
                progress[i] = RowProgress{};
                old_residual[i] = residual[i];
            });
            penalties_changed = false;
        } else if (boost && reconstruction_finite) {
            const auto coordinates = original_coordinates;
            const double balance = s.penalty_balance_limit, factor = s.stalled_row_growth;
            const auto passes = budget.passes;
            const int pass_window = s.penalty_stall_passes;
            const bool batch_due = !s.stalled_row_batch || update % window == 0;
            const bool allow_clear = s.stalled_slack_clear && !original_bad;
            const bool defer = s.stall_eligibility || s.stalled_row_batch || pass_window || s.stalled_slack_clear;
            device.reduce(m, boost_counts, [=] PD_HD(int i) {
                const double before = sigma[i], magnitude = absolute(residual[i]);
                const bool stagnant = active[i] && magnitude > threshold * absolute(old_residual[i]);
                double next = raise_penalties && stagnant
                                  ? increased_penalty(before, magnitude, worst, growth, cap, uniform) : before;
                const double image = coordinates.row_image(ax[i], i);
                const double distance = image - coordinates.b[i];
                const double physical_lambda = lambda[i] * row_scale[i] / scale;
                const bool slack_row = i >= eq && distance > 0 && physical_lambda < 0;
                const bool eligible = !hold && (stagnant || (defer && slack_row));
                bool fired;
                const double floor = progress[i].floor(before, factor, distance, image, coordinates.b[i],
                    physical_lambda, i < eq, original_target, complementarity_target, dual_ratio,
                    balance, window, progress_fraction, !hold && (!defer || eligible), passes, pass_window, &fired,
                    batch_due, cap);
                const bool clear = allow_clear && slack_row && fired && distance >
                    10 * complementarity_target * maximum(1, maximum(absolute(image), absolute(coordinates.b[i])));
                const bool reactivated = progress[i].record_clear(clear, physical_lambda);
                if (clear)
                    lambda[i] = 0;
                const double boosted = eligible && !clear ? floor : before;
                double after = clear ? before : maximum(next, boosted);
                if (decreases) {
                    const bool feasible = (i < eq ? absolute(distance) : maximum(0, -distance)) <= original_target;
                    const bool give_back = feasible && dual_dominates && !slack_row && !clear && after == before;
                    const double lower = decreases[i].apply(before, factor, decrease_limit, window, give_back);
                    if (lower < before) {
                        after = lower;
                        progress[i].stall = {};
                    }
                }
                sigma[i] = after;
                old_residual[i] = residual[i];
                return Sums<5>{{double(after != before), double(boosted > next), double(clear),
                                double(reactivated), double(after < before)}};
            });
            auto counts = read_scalar(device, boost_counts);
            cleared_this_update = counts.v[2] > 0;
            result.slack_clears += static_cast<std::int64_t>(counts.v[2]);
            result.slack_reactivations += static_cast<std::int64_t>(counts.v[3]);
            penalties_changed = counts.v[0] > 0;
            result.boosted_rows += static_cast<std::int64_t>(counts.v[1]);
            result.penalty_decreases += static_cast<std::int64_t>(counts.v[4]);
            if (trace) {
                trace->boosted_this_update = static_cast<std::int64_t>(counts.v[1]);
                trace->cleared_this_update = static_cast<std::int64_t>(counts.v[2]);
                trace->decreased_this_update = static_cast<std::int64_t>(counts.v[4]);
            }
        } else if (track_rows) {
            // Extension of (17). A row can remain infeasible in original units
            // even when the scaled guard freezes all penalties. Track the row
            // only while the ordinary rule gives it no increase.
            const bool recover_rows = global_stall && !hold && dual_ratio / s.penalty_balance_limit <= primal_ratio;
            auto update_row = [=] PD_HD(int i) {
                double before = sigma[i], magnitude = absolute(residual[i]);
                bool stagnant = active[i] && magnitude > threshold * absolute(old_residual[i]);
                double next = before;
                if (raise_penalties && stagnant)
                    next = increased_penalty(before, magnitude, worst, growth, cap, uniform);
                auto& history = row_stalls[i];
                if (new_episode || !stagnant || next > before)
                    history = PenaltyStall{};
                double distance = (ax[i] - b[i]) / row_scale[i];
                double violation = i < eq ? absolute(distance) : maximum(0, -distance);
                bool row_stall = stagnant && next == before &&
                                 history.observe(violation / original_target, window, progress_fraction);
                bool recover = recover_rows && row_stall && before < cap;
                if (recover)
                    next = minimum(cap, before * growth);
                sigma[i] = next;
                old_residual[i] = residual[i];
                return Sums<2>{{double(next != before), double(recover && next > before)}};
            };
            if (raise_penalties || recover_rows) {
                device.reduce(m, penalty_counts, update_row);
                auto counts = read_scalar(device, penalty_counts);
                penalties_changed = counts.v[0] > 0;
                result.adaptive_penalty_updates += counts.v[1] > 0;
                result.adaptive_row_increases += static_cast<std::int64_t>(counts.v[1]);
            } else {
                // Only the history changes in this regime. CUDA can queue the
                // row scan without downloading anything to the host.
                device.each(m, update_row);
                penalties_changed = false;
            }
        } else if (raise_penalties) {
            device.reduce(m, change, [=] PD_HD(int i) {
                double before = sigma[i], magnitude = absolute(residual[i]);
                if (active[i] && magnitude > threshold * absolute(old_residual[i]))
                    sigma[i] = increased_penalty(before, magnitude, worst, growth, cap, uniform);
                old_residual[i] = residual[i];
                return Maxima<1>{{sigma[i] != before ? 1.0 : 0.0}};
            });
            penalties_changed = read_scalar(device, change).v[0] > 0;
        } else {
            // Remember this residual even if the current update is skipped.
            copy(device, m, residual, old_residual);
            penalties_changed = false;
        }
        result.penalty_updates += penalties_changed;
        if (trace)
            trace->penalties_changed = penalties_changed;
        if (cleared_this_update) {
            anderson.clear();
            // The old A'lambda and dual scale are stale. Check the actual
            // unscaled point before paying for another inner problem.
            if (!original_bad && dual_ratio <= 2 && budget.passes + 1 <= budget.pass_limit && !budget.expired()) {
                ++budget.passes;
                ++result.slack_clear_checks;
                read_iterate();
                double comp;
                auto verified = evaluate_full(result.lambda, comp);
                if (budget.expired()) {
                    result.status = Status::time_limit;
                    break;
                }
                if (verified.passes(s.abs_tol, s.rel_tol) && comp <= complementarity_target) {
                    result.residuals = verified;
                    result.slack_multipliers_repaired = true;
                    full_kkt_verified = true;
                    result.status = Status::stationary;
                    break;
                }
            }
        }
        have_previous_update = true;
        // Section 3.2.4, (18). Sample the displacement from the old center
        // after N completed outer updates and apply one tightening for the next QP.
        const bool moved_center = kkt.primal <= center_abs + center_rel * kkt.primal_scale;
        if ((!s.tighten_on_center_move || moved_center) && updates_until_tightening > 0 &&
            --updates_until_tightening == 0) {
            double rate = s.inner_rate_max - (s.inner_rate_max - s.inner_rate_min) * ratio18;
            inner_abs = std::max(min_inner_abs, inner_abs * rate);
            inner_rel = std::max(min_inner_rel, inner_rel * rate);
            ++result.inner_tolerance_updates;
            if (trace)
                trace->tightened = true;
            // Both floors are fixed for this solve and every admissible rate is below one.
            if (inner_abs > min_inner_abs || inner_rel > min_inner_rel)
                updates_until_tightening = s.inner_tolerance_update_interval;
        }
        if (s.feasibility_forcing_fraction > 0) {
            // Extend (18) for the next inner QP while the outer point is
            // infeasible. Keep the scheduled tolerances so they resume as
            // soon as the primal residual meets the outer target.
            double relative_violation = primal_feasible ? 0 : kkt.primal / (1 + kkt.primal_scale);
            if (s.original_coordinate_stop && reconstruction_finite &&
                reconstructed.primal > s.abs_tol + s.rel_tol * reconstructed.primal_scale) {
                double original_violation = reconstructed.primal / (1 + reconstructed.primal_scale);
                relative_violation = std::max(relative_violation, original_violation);
            }
            feasibility_floor = std::min(0.1, s.feasibility_forcing_fraction * relative_violation);
        }
        // Section 3.2.5, (19)-(20). Tighten the center thresholds only upon acceptance.
        if (moved_center) {
            ++result.center_moves;
            copy(device, n, x, center);
            center_abs = std::max(center_abs_floor, center_abs * s.center_rate);
            center_rel = std::max(center_rel_floor, center_rel * s.center_rate);
        }
        // Section 3.2.7. Discard history whenever the map or feasibility regime changes.
        bool applied = false;
        if (!penalties_changed && !cleared_this_update && moved_center && primal_feasible)
            applied = anderson.apply(old_state, state, n + eq, anderson_metric);
        else
            anderson.clear();
        result.anderson_steps += applied;
        if (trace) {
            trace->center_moved = moved_center;
            trace->anderson_applied = applied;
        }
    }
    if (!full_kkt_verified) {
        if (result.equality_acceptance == EqualityAcceptance::none)
            read_iterate();
        result.residuals = evaluate(original, result.x, result.lambda);
    }
    auto original_qx = original.Q.multiply(result.x);
    result.objective = original.constant;
    for (int i = 0; i < n; ++i)
        result.objective += result.x[i] * (0.5 * original_qx[i] + original.c[i]);
    result.inner_iterations = budget.accepted;
    result.rejected_steps = budget.rejected;
    result.kkt_passes = budget.passes;
    result.audit_transposes = budget.transposes;
    result.inner_restarts = inner.restarts;
    result.inner_checks = inner.checks;
    result.inner_batches = inner.batches;
    result.anderson_resets = anderson.resets;
    return result;
}

template <class B>
Result solve_with_presolve(B& device, const Problem& p, const Settings& s, const Start& start,
                           Clock::time_point began) {
    if (!s.eliminate_fixed_variables)
        return solve_on(device, p, s, start, began);
    const bool keep_original_products =
        s.original_coordinate_stop || s.outer_trace_interval || (s.adaptive_penalties && p.A.rows > 0) ||
        (s.repair_slack_multipliers && p.equalities < p.A.rows);
    auto reduced = eliminate_fixed(p, start, keep_original_products);
    if (!reduced)
        return solve_on(device, p, s, start, began);
    reduced->problem.validate();
    auto result = solve_on(device, p, s, reduced->start, began, &*reduced);
    const auto& free = reduced->free_columns;
    if (result.status == Status::dual_infeasible) {
        Vector lifted(p.Q.rows, 0);
        for (std::size_t i = 0; i < free.size(); ++i)
            lifted[free[i]] = result.certificate[i];
        double tol = std::min(s.certificate_tol, s.abs_tol > 0 ? s.abs_tol : s.rel_tol);
        // The benchmark tests Qd in all original coordinates. A reduced null
        // direction can have a nonzero product in a removed coordinate.
        if (!original_descent_ray(p, lifted, tol)) {
            Settings remaining = s;
            remaining.kkt_pass_limit = std::max(0.0, s.kkt_pass_limit - result.kkt_passes);
            remaining.outer_limit -= int(result.outer_calls);
            auto retry = solve_on(device, p, remaining, start, began, nullptr, &result);
            retry.outer_calls += result.outer_calls;
            retry.completed_outer_updates += result.completed_outer_updates;
            retry.inner_continuations += result.inner_continuations;
            retry.kkt_passes += result.kkt_passes;
            retry.inner_iterations += result.inner_iterations;
            retry.rejected_steps += result.rejected_steps;
            retry.inner_tolerance_updates += result.inner_tolerance_updates;
            retry.adaptive_penalty_start_used |= result.adaptive_penalty_start_used;
            retry.adaptive_penalty_updates += result.adaptive_penalty_updates;
            retry.adaptive_row_increases += result.adaptive_row_increases;
            retry.equilibrations += result.equilibrations;
            retry.audit_transposes += result.audit_transposes;
            retry.slack_clears += result.slack_clears;
            retry.slack_reactivations += result.slack_reactivations;
            retry.balanced_skips += result.balanced_skips;
            retry.feasibility_attempts += result.feasibility_attempts;
            retry.feasibility_sweeps += result.feasibility_sweeps;
            retry.fit_sweep_attempts += result.fit_sweep_attempts;
            retry.inner_restarts += result.inner_restarts;
            retry.center_moves += result.center_moves;
            retry.anderson_steps += result.anderson_steps;
            retry.inner_checks += result.inner_checks;
            retry.inner_batches += result.inner_batches;
            retry.anderson_resets += result.anderson_resets;
            retry.slack_clear_checks += result.slack_clear_checks;
            retry.penalty_decreases += result.penalty_decreases;
            retry.restoration_refits += result.restoration_refits;
            retry.growth_holds += result.growth_holds;
            retry.restoration_fit_sweeps += result.restoration_fit_sweeps;
            retry.joint_polish_attempts += result.joint_polish_attempts;
            retry.joint_polish_iterations += result.joint_polish_iterations;
            retry.polish_attempts += result.polish_attempts;
            retry.polish_passes += result.polish_passes;
            retry.host_audit_seconds += result.host_audit_seconds;
            retry.host_fit_seconds += result.host_fit_seconds;
            retry.host_restore_seconds += result.host_restore_seconds;
            retry.host_joint_seconds += result.host_joint_seconds;
            for (auto& sample : retry.outer_trace) {
                sample.equilibrations += result.equilibrations;
                sample.audit_transposes += result.audit_transposes;
                sample.slack_clears += result.slack_clears;
                sample.slack_reactivations += result.slack_reactivations;
                sample.update += result.completed_outer_updates;
                sample.passes += result.kkt_passes;
                sample.penalty_updates += result.penalty_updates;
                sample.boosted_rows += result.boosted_rows;
                sample.fit_attempts += result.multiplier_fit_attempts;
                sample.fit_sweeps += result.multiplier_fit_sweeps;
            }
            retry.outer_trace.insert(retry.outer_trace.begin(), result.outer_trace.begin(), result.outer_trace.end());
            retry.penalty_updates += result.penalty_updates;
            retry.boosted_rows += result.boosted_rows;
            retry.multiplier_fit_attempts += result.multiplier_fit_attempts;
            retry.multiplier_fit_sweeps += result.multiplier_fit_sweeps;
            retry.equality_audits += result.equality_audits;
            retry.equality_face_attempts += result.equality_face_attempts;
            retry.dual_projection_sweeps += result.dual_projection_sweeps;
            retry.dual_polish_iterations += result.dual_polish_iterations;
            retry.slack_multiplier_repair_attempts += result.slack_multiplier_repair_attempts;
            return retry;
        }
        result.certificate = std::move(lifted);
    }
    // The constraint rows are retained, so their multipliers and Farkas
    // certificates already have the original dimensions.
    result.x = reduced->lift(result.x, std::move(reduced->fixed_values));
    if (!(result.status == Status::stationary && result.equality_acceptance == EqualityAcceptance::none &&
          (s.original_coordinate_stop || result.slack_multipliers_repaired)))
        result.residuals = evaluate(p, result.x, result.lambda);
    return result;
}

Result solve(const Problem& p, const Settings& s, Backend backend, const Start& start) {
    auto began = Clock::now();
    p.validate();
    const auto settings = s.resolved(p);
    Result result;
    if (backend == Backend::cpu) {
        Cpu device;
        result = solve_with_presolve(device, p, settings, start, began);
    } else {
#ifdef __CUDACC__
        Cuda device;
        result = solve_with_presolve(device, p, settings, start, began);
#else
        throw std::runtime_error("CUDA backend unavailable in this build. Configure with -DPDNQP_CUDA=ON.");
#endif
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - began).count();
    // A final audit can cross the deadline after an outcome was determined.
    if (result.seconds >= s.time_limit && result.status == Status::outer_limit)
        result.status = Status::time_limit;
    return result;
}
} // namespace pdnqp
