#include "inner_solver.hpp"
#include "adaptive_penalty.hpp"
#include "anderson.hpp"
#include "certificates.hpp"
#include "equality_polish.hpp"
#include "equality_face.hpp"
#include "outer_residuals.hpp"
#include "polish.hpp"
#include "metrics.hpp"
#include "residuals.hpp"
#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace pdnqp {
namespace {
Vector starting_vector(const Vector& given, int n) {
    if (given.empty()) return Vector(n, 0);
    if (given.size() != std::size_t(n) ||
        !std::all_of(given.begin(), given.end(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid start vector");
    return given;
}

struct RowProposal {
    double before, next;
    bool stagnant;
};

struct FixedVariableReduction {
    Problem problem;
    Start start;
    Vector fixed_values;
    std::vector<int> free_columns;
    Vector fixed_image, fixed_gradient;
    double fixed_gradient_norm = 0;

    Vector restrict_to_free(const Vector& values) const {
        Vector out;
        out.reserve(free_columns.size());
        for (int j : free_columns) out.push_back(values[j]);
        return out;
    }

    Vector lift(const Vector& x, Vector lifted) const {
        for (std::size_t i = 0; i < free_columns.size(); ++i) lifted[free_columns[i]] = x[i];
        return lifted;
    }
};

std::optional<FixedVariableReduction> eliminate_fixed(const Problem& p, const Start& start,
                                                      bool keep_original_products) {
    const int n = p.Q.rows;
    FixedVariableReduction reduction;
    auto& free = reduction.free_columns;
    auto& fixed = reduction.fixed_values;
    std::vector<int> index(n, -1);
    fixed.resize(n);
    for (int i = 0; i < n; ++i) {
        if (p.lower[i] == p.upper[i]) {
            fixed[i] = p.lower[i];
        } else {
            index[i] = int(free.size());
            free.push_back(i);
        }
    }
    if (free.empty() || free.size() == std::size_t(n)) return {};
    if (!start.x.empty()) reduction.start.x = reduction.restrict_to_free(starting_vector(start.x, n));
    reduction.start.lambda = start.lambda;
    auto fixed_gradient = p.Q.multiply(fixed);
    auto fixed_image = p.A.multiply(fixed);
    auto& q = reduction.problem;
    q.b = p.b;
    q.equalities = p.equalities;
    q.constant = p.constant;
    // The free-column map is monotone. Filtering the validated CSR preserves
    // sorted rows and uniqueness, so neither matrix needs a triplet sort.
    const int size = int(reduction.free_columns.size());
    auto restrict_matrix = [&](const SparseMatrix& a, bool hessian) {
        SparseMatrix out{hessian ? size : a.rows, size, {0}, {}, {}};
        out.offsets.reserve(out.rows + 1);
        for (int i = 0; i < a.rows; ++i) {
            if (hessian && index[i] < 0) continue;
            for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k) {
                const int j = index[a.indices[k]];
                if (j >= 0 && a.values[k] != 0) {
                    out.indices.push_back(j);
                    out.values.push_back(a.values[k]);
                }
            }
            out.offsets.push_back(int(out.values.size()));
        }
        return out;
    };
    q.Q = restrict_matrix(p.Q, true);
    q.A = restrict_matrix(p.A, false);
    q.lower = reduction.restrict_to_free(p.lower);
    q.upper = reduction.restrict_to_free(p.upper);
    q.c.resize(size);
    for (int i = 0; i < n; ++i) {
        if (index[i] < 0) {
            q.constant += fixed[i] * (0.5 * fixed_gradient[i] + p.c[i]);
            reduction.fixed_gradient_norm =
                std::max(reduction.fixed_gradient_norm, std::abs(fixed_gradient[i]));
        } else {
            q.c[index[i]] = p.c[i] + fixed_gradient[i];
        }
    }
    for (int i = 0; i < p.A.rows; ++i) q.b[i] -= fixed_image[i];
    if (keep_original_products) {
        reduction.fixed_image = std::move(fixed_image);
        reduction.fixed_gradient = reduction.restrict_to_free(fixed_gradient);
    }
    return reduction;
}

double certificate_tolerance(const Settings& s) {
    return std::min(s.certificate_tol, s.abs_tol > 0 ? s.abs_tol : s.rel_tol);
}

bool original_descent_ray(const Problem& p, const Vector& ray, double tol) {
    auto image = p.Q.multiply(ray);
    double curvature = std::inner_product(ray.begin(), ray.end(), image.begin(), 0.0);
    double norm_squared = std::inner_product(ray.begin(), ray.end(), ray.begin(), 0.0);
    double linear = std::inner_product(ray.begin(), ray.end(), p.c.begin(), 0.0);
    if (!std::isfinite(curvature) || !std::isfinite(linear)) return false;
    return curvature < -tol * tol * norm_squared ||
           (linear < -tol &&
            std::all_of(image.begin(), image.end(), [tol](double value) { return std::abs(value) <= tol; }));
}

} // namespace

// Pointers refer to arena storage. The one active recovery scheme owns its
// history and reduction buffer. No allocation occurs in an outer update.
struct PenaltyRows {
    double *sigma, *previous, *lambda;
    const double* row_scale;
    double scale;
    Maxima<1>* change;
    PenaltyStall* stalls;
    RowProgress* progress;
    RowDecrease* decreases;
    Sums<2>* penalty_counts;
    Sums<5>* boost_counts;
    PenaltyStall primal_stall{};
    PrimalTrend trend{};
};

// Reuse the reconstructed KKT denominators for every decision on this iterate.
struct OriginalError {
    double target, primal, dual;
    bool finite, infeasible;

    OriginalError(const Residuals& r, const Settings& s)
        : target(s.target(r.primal_scale)), primal(r.primal / target),
          dual(r.stationarity / s.target(r.dual_scale)), finite(r.finite()),
          infeasible(finite && r.primal > target) {}
};

struct PenaltyChanges {
    bool changed, cleared;
};

template <class B>
PenaltyChanges update_penalties(B& device, PenaltyRows& rows, const Settings& s, const OuterPoint& point,
                                const OriginalCoordinates& coordinates, const Maxima<8>& norms,
                                bool primal_feasible, const OriginalError& error, bool held,
                                std::int64_t passes, Result& result, OuterSample* trace) {
    const auto update = result.completed_outer_updates;
    const int m = point.rows, eq = point.equalities, decrease_limit = s.penalty_decrease_budget;
    auto sigma = rows.sigma, old_residual = rows.previous, lambda = rows.lambda;
    auto row_stalls = rows.stalls;
    auto progress = rows.progress;
    auto decreases = rows.decreases;
    const auto ax = point.ax, b = point.b, residual = point.split_residual, row_scale = rows.row_scale;
    const auto active = point.active;
    const double scale = rows.scale, complementarity_target = s.abs_tol + s.rel_tol;
    const double original_target = error.target, dual_ratio = error.dual;
    // Section 3.2.3, (17). QPALM's proportional update with a slower,
    // configurable growth ceiling. If an inactive row dominates enough to
    // prevent all active rows from growing, normalize by active rows alone.
    double worst = norms.v[5], growth = s.penalty_growth, cap = s.penalty_cap,
           threshold = s.penalty_threshold;
    double active_worst = norms.v[6];
    const bool uniform = s.uniform_penalty_growth != 0;
    if (active_worst > 0 && growth * active_worst <= worst) worst = active_worst;
    // QPALM's outer guard skips the first update and freezes penalties once
    // feasible. Applying (17) to roundoff there can drive sigma to its cap.
    const bool dual_dominates =
        error.finite && dual_ratio > s.penalty_balance_limit * std::max(1.0, error.primal);
    const bool unbalanced =
        s.balance_penalty_growth && error.finite && rows.trend.improving(error.primal) && dual_dominates;
    bool raise_penalties = update > 1 && m > 0 && worst > 0 &&
                           (!primal_feasible || (s.original_feasibility_guard && error.infeasible));
    if (trace) trace->balance_hold = raise_penalties && unbalanced;
    result.balanced_skips += raise_penalties && unbalanced;
    result.growth_holds += held;
    const bool hold = unbalanced || held;
    raise_penalties = raise_penalties && !hold;
    bool cleared_this_update = false;
    bool penalties_changed = false;
    // Every policy consumes exactly one residual pair per completed update.
    // Capture the old magnitude before advancing history, even on a hold.
    auto propose = [=] PD_HD(int i) {
        const double before = sigma[i], magnitude = absolute(residual[i]);
        const bool stagnant = active[i] && magnitude > threshold * absolute(old_residual[i]);
        old_residual[i] = residual[i];
        const double next = raise_penalties && stagnant
                                ? increased_penalty(before, magnitude, worst, growth, cap, uniform)
                                : before;
        return RowProposal{before, next, stagnant};
    };
    const bool track_rows = row_stalls && error.infeasible;
    const bool new_episode = rows.primal_stall.reference == 0;
    const int window = s.penalty_stall_window;
    const double progress_fraction = s.penalty_stall_fraction;
    const bool global_stall =
        row_stalls && rows.primal_stall.observe(track_rows ? error.primal : 0, window, progress_fraction);
    if (progress && !decreases && !s.stalled_slack_clear && !raise_penalties && error.finite &&
        !error.infeasible && norms.v[7] <= complementarity_target) {
        // The existing outer reduction has already certified all row
        // targets. Reset the histories without a second host round trip.
        device.each(m, [=] PD_HD(int i) {
            progress[i] = RowProgress{};
            old_residual[i] = residual[i];
        });
    } else if (progress && error.finite) {
        const RecoveryWindow recovery(s, dual_ratio, update, passes);
        const bool allow_clear = s.stalled_slack_clear && !error.infeasible;
        const bool defer =
            s.stall_eligibility || s.stalled_row_batch || recovery.pass_window || s.stalled_slack_clear;
        device.reduce(m, rows.boost_counts, [=] PD_HD(int i) {
            const auto [before, next, stagnant] = propose(i);
            const RowViolation row(coordinates.row_image(ax[i], i), coordinates.b[i], i < eq);
            const double physical_lambda = lambda[i] * row_scale[i] / scale;
            const bool slack_row = row.excess && physical_lambda < 0;
            const bool eligible = !hold && (stagnant || (defer && slack_row));
            const double ratio = row.ratio(physical_lambda, original_target, complementarity_target);
            const auto decision =
                progress[i].observe(recovery, before, ratio, row.excess, !hold && (!defer || eligible));
            const bool clear = allow_clear && slack_row && decision.fired &&
                               row.distance > 10 * complementarity_target * row.scale;
            const bool reactivated = progress[i].record_clear(clear, physical_lambda);
            if (clear) lambda[i] = 0;
            const double boosted = eligible && !clear ? decision.floor : before;
            double after = clear ? before : maximum(next, boosted);
            if (decreases) {
                const bool feasible = row.excess || absolute(row.distance) <= original_target;
                const bool give_back = feasible && dual_dominates && !slack_row && !clear && after == before;
                const double lower =
                    decreases[i].apply(before, recovery.growth, decrease_limit, window, give_back);
                if (lower < before) {
                    after = lower;
                    progress[i].stall = {};
                }
            }
            sigma[i] = after;
            return Sums<5>{{double(after != before), double(boosted > next), double(clear),
                            double(reactivated), double(after < before)}};
        });
        const auto counts = read_scalar(device, rows.boost_counts);
        const auto boosted = std::int64_t(counts.v[1]);
        const auto cleared = std::int64_t(counts.v[2]);
        const auto decreased = std::int64_t(counts.v[4]);
        penalties_changed = counts.v[0] > 0;
        cleared_this_update = cleared > 0;
        result.boosted_rows += boosted;
        result.slack_clears += cleared;
        result.slack_reactivations += std::int64_t(counts.v[3]);
        result.penalty_decreases += decreased;
        if (trace) {
            trace->boosted_this_update = boosted;
            trace->cleared_this_update = cleared;
            trace->decreased_this_update = decreased;
        }
    } else if (track_rows) {
        // Extension of (17). A row can remain infeasible in original units
        // even when the scaled guard freezes all penalties. Track the row
        // only while the ordinary rule gives it no increase.
        const bool recover_rows =
            global_stall && !hold && dual_ratio / s.penalty_balance_limit <= error.primal;
        auto update_row = [=] PD_HD(int i) {
            auto [before, next, stagnant] = propose(i);
            auto& history = row_stalls[i];
            if (new_episode || !stagnant || next > before) history = PenaltyStall{};
            double distance = (ax[i] - b[i]) / row_scale[i];
            double violation = i < eq ? absolute(distance) : maximum(0, -distance);
            bool row_stall = stagnant && next == before &&
                             history.observe(violation / original_target, window, progress_fraction);
            bool recover = recover_rows && row_stall && before < cap;
            if (recover) next = minimum(cap, before * growth);
            sigma[i] = next;
            return Sums<2>{{double(next != before), double(recover && next > before)}};
        };
        if (raise_penalties || recover_rows) {
            device.reduce(m, rows.penalty_counts, update_row);
            auto counts = read_scalar(device, rows.penalty_counts);
            penalties_changed = counts.v[0] > 0;
            result.adaptive_penalty_updates += counts.v[1] > 0;
            result.adaptive_row_increases += static_cast<std::int64_t>(counts.v[1]);
        } else {
            // Only the history changes in this regime. CUDA can queue the
            // row scan without downloading anything to the host.
            device.each(m, update_row);
        }
    } else if (raise_penalties) {
        device.reduce(m, rows.change, [=] PD_HD(int i) {
            const auto proposal = propose(i);
            sigma[i] = proposal.next;
            return Maxima<1>{{double(proposal.next != proposal.before)}};
        });
        penalties_changed = read_scalar(device, rows.change).v[0] > 0;
    } else {
        // Remember this residual even if the current update is skipped.
        copy(device, m, residual, old_residual);
    }
    result.penalty_updates += penalties_changed;
    if (trace) trace->penalties_changed = penalties_changed;
    return {penalties_changed, cleared_this_update};
}

template <class B>
Result solve_on(B& device, const Problem& full, const Settings& s, const Start& start,
                Clock::time_point begun, const FixedVariableReduction* reduction = nullptr,
                const Result* prior = nullptr, bool* verified_on_full = nullptr) {
    const auto& original = reduction ? reduction->problem : full;
    int n = original.Q.rows, m = original.A.rows, eq = original.equalities;
    Vector initial_x = starting_vector(start.x, n), initial_lambda = starting_vector(start.lambda, m);
    // Section 3.1.1. Scale starts with the same maps used for the data. Keep a
    // supplied primal start (including zero outside a variable bound) as z^0.
    auto scaled = scale_problem(original, initial_x, s);
    const auto& p = scaled.problem;
    double shift = scaled.inverse_gamma, scale = scaled.objective_scale;
    for (int i = 0; i < n; ++i) initial_x[i] /= scaled.column[i];
    for (int i = 0; i < m; ++i) {
        if (i >= eq) initial_lambda[i] = std::min(0.0, initial_lambda[i]);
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
    auto maxima = mem.template make<Maxima<8>>();
    const bool shared = s.polish_pass_fraction > 0;
    const bool repair_slack = s.repair_slack_multipliers && eq < m;
    const bool adapt = s.adaptive_penalties && m > 0;
    const bool boost = s.stalled_row_growth > 0 && m > 0;
    auto original_maxima = (s.original_coordinate_stop || repair_slack || adapt || s.outer_trace_interval)
                               ? mem.template make<Maxima<12>>()
                               : nullptr;
    auto change = mem.template make<Maxima<1>>();
    PenaltyRows rows{sigma,
                     old_residual,
                     lambda,
                     row_scale,
                     scale,
                     change,
                     adapt ? mem.template make<PenaltyStall>(m) : nullptr,
                     boost ? mem.template make<RowProgress>(m) : nullptr,
                     boost && s.penalty_decrease_budget ? mem.template make<RowDecrease>(m) : nullptr,
                     adapt ? mem.template make<Sums<2>>() : nullptr,
                     boost ? mem.template make<Sums<5>>() : nullptr};
    if (auto progress = rows.progress) device.each(m, [=] PD_HD(int i) { progress[i] = RowProgress{}; });
    auto sums = mem.template make<Sums<2>>();
    const bool watch_growth = s.equality_growth_hold && m && m == eq;
    EqualityGrowth growth_monitor;
    auto sample_max = s.outer_trace_interval || watch_growth ? mem.template make<Maxima<5>>() : nullptr;
    OriginalCoordinates original_coordinates{};
    if (original_maxima) {
        double cost_norm = 1;
        for (double value : full.c) cost_norm = std::max(cost_norm, std::abs(value));
        Vector inverse_row(m), inverse_gradient(n);
        for (int i = 0; i < m; ++i) inverse_row[i] = 1 / scaled.row[i];
        for (int i = 0; i < n; ++i) inverse_gradient[i] = 1 / (scale * scaled.column[i]);
        const auto cost = reduction ? mem.put(reduction->restrict_to_free(full.c)) : mem.put(full.c);
        original_coordinates = {dx_scale,
                                mem.put(inverse_row),
                                mem.put(inverse_gradient),
                                cost,
                                mem.put(full.b),
                                mem.put(original.lower),
                                mem.put(original.upper),
                                reduction ? mem.put(reduction->fixed_gradient) : nullptr,
                                reduction ? mem.put(reduction->fixed_image) : nullptr,
                                cost_norm,
                                (s.original_coordinate_stop || repair_slack) ? scale : 0,
                                s.original_complementarity != 0};
    }
    device.multiply(A, x, ax);
    device.multiply(Q, x, qx);
    device.reduce(std::max(m, n), sums, [=] PD_HD(int i) {
        double distance = 0;
        if (i < m) {
            distance = ax[i] - b[i];
            if (i >= eq) distance = minimum(distance, 0);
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
        if (!std::isfinite(value)) return std::min(s.penalty_cap, 1e4);
        return std::min(s.penalty_cap, std::clamp(value, 1e-4, 1e4));
    };
    double initial_penalty = bound_penalty(penalty);
    if (s.penalty_shift_ratio > 0)
        initial_penalty = std::max(initial_penalty, bound_penalty(s.penalty_shift_ratio * shift));
    bool adaptive_start = false;
    if (adapt && s.penalty_start_concentration > 0 && !s.scale_initial_penalty_by_rows && m > 1 &&
        initial.v[1] > 2 && std::isfinite(initial.v[0]) && std::isfinite(initial.v[1])) {
        // A single large starting violation can suppress the shared penalty on
        // every other row in QPALM (5.2). Use mean squared violation in that regime.
        device.reduce(m, change, [=] PD_HD(int i) { return Maxima<1>{{absolute(old_residual[i])}}; });
        double largest = read_scalar(device, change).v[0];
        if (largest >= std::sqrt(s.penalty_start_concentration * initial.v[1])) {
            double average_penalty =
                s.sigma_init * std::max(1.0, std::abs(initial.v[0])) / std::max(1.0, 0.5 * initial.v[1] / m);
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
    if (auto decreases = rows.decreases)
        device.each(m, [=] PD_HD(int i) { decreases[i] = RowDecrease{sigma[i], 0, 0}; });
    InnerSolver<B> inner(mem, p, shift, s);
    Certificates<B> cert(mem, Q, A, At, p, dx_scale, row_scale, c, b, lo, hi, scale,
                         s.certificate_affine_polish_steps);
    Anderson<B> anderson(mem, n + m, s);
    const AndersonMetric anderson_metric{n, std::sqrt(shift),
                                         s.penalty_metric_anderson && m ? sigma : nullptr};
    Budget budget{begun, s.time_limit, s.kkt_pass_limit};
    budget.full = &full;
    Result result;
    result.adaptive_penalty_start_used = adaptive_start;
    EqualityStall stall;
    const bool audit_equalities =
        !shared && m > 0 && m == eq && (s.original_equality_audit || s.equality_dual_polish_steps);
    auto read_iterate = [&] {
        result.x.resize(n);
        result.lambda.resize(m);
        device.download(result.x.data(), x, n * sizeof(double));
        device.download(result.lambda.data(), lambda, m * sizeof(double));
        for (int i = 0; i < n; ++i) result.x[i] *= scaled.column[i];
        for (int i = 0; i < m; ++i) result.lambda[i] *= scaled.row[i] / scale;
    };
    auto trial_point = [&] {
        read_iterate();
        return Start{reduction ? reduction->lift(result.x, reduction->fixed_values) : result.x,
                     result.lambda};
    };
    // A cheap scaled or reconstructed test can only nominate a candidate.
    // The same audit handles the initial point, ordinary stops and both repairs.
    const double complementarity_target = s.abs_tol + s.rel_tol;
    auto verify = [&](const Vector& multipliers) {
        HostTimer timer{result.host_audit_seconds};
        Vector lifted;
        if (reduction) lifted = reduction->lift(result.x, reduction->fixed_values);
        const auto& primal = reduction ? lifted : result.x;
        const auto image = full.A.multiply(primal);
        for (int i = eq; i < m; ++i) {
            if (!std::isfinite(multipliers[i]) || multipliers[i] > 0 || !std::isfinite(image[i]) ||
                std::min(-multipliers[i], relative_slack(image[i], full.b[i])) > complementarity_target)
                return false;
        }
        const auto r = residuals_from_products(full, primal, multipliers, image, full.Q.multiply(primal),
                                               budget.audit_transpose(full).multiply(multipliers));
        if (!r.passes(s)) return false;
        result.residuals = r;
        return true;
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
    const double min_inner_abs = std::min(s.inner_abs, std::max(roundoff, s.inner_floor_ratio * s.abs_tol));
    const double min_inner_rel = std::min(s.inner_rel, std::max(roundoff, s.inner_floor_ratio * s.rel_tol));
    int updates_until_tightening = s.inner_tolerance_update_interval;
    double feasibility_floor = 0;
    center_abs = std::max(center_abs, center_abs_floor);
    center_rel = std::max(center_rel, center_rel_floor);
    bool new_problem = true, penalties_changed = true, have_previous_update = false;
    Graph equilibrate_graph;
    bool full_kkt_verified = false;
    auto finish_repair = [&](Vector& candidate) {
        const bool passed = verify(candidate);
        if (budget.expired()) {
            result.status = Status::time_limit;
            return true;
        }
        if (!passed) return false;
        if (&candidate != &result.lambda) result.lambda.swap(candidate);
        result.slack_multipliers_repaired = true;
        full_kkt_verified = true;
        result.status = Status::stationary;
        return true;
    };
    const bool polish_face = !shared && s.equality_face_polish_steps > 0 && eq > 0 && eq == m;
    const bool project_dual = !shared && s.equality_dual_projection_sweeps > 0 && eq > 0 && eq == m;
    ProjectionProgress projection_progress;
    MultiplierProgress fit_progress;
    std::int64_t next_face_update = 1, face_interval = 16;
    auto accept_face = [&](Start& trial, EqualityAcceptance method) {
        result.x = reduction ? reduction->restrict_to_free(trial.x) : std::move(trial.x);
        result.lambda = std::move(trial.lambda);
        result.status = Status::stationary;
        result.equality_acceptance = method;
        full_kkt_verified = true;
    };
    // A loose first inner solve can move away from an already stationary start.
    // The penalty initialization has computed Ax and Qx. At zero multipliers
    // the remaining product is zero too. Verify a candidate on the full model
    // because the supplied start has not undergone the inner box projection.
    if (!budget.expired() && budget.pass_limit >= 1 && s.outer_limit > 0) {
        const bool have_lambda =
            std::any_of(initial_lambda.begin(), initial_lambda.end(), [](double v) { return v != 0; });
        if (have_lambda) {
            device.multiply(At, lambda, atl);
            ++budget.passes;
        } else {
            fill(device, n, atl, 0);
        }
        const OuterPoint initial_point{n,   m, eq, shift, x,  lambda, ax,           qx,
                                       atl, c, b,  lo,    hi, center, old_residual, active};
        Residuals reconstructed;
        const auto norms = measure(initial_point, reconstructed);
        const Residuals initial_kkt{norms.v[0], norms.v[2], norms.v[1], norms.v[3]};
        // At a reduced zero start, the omitted Qx entries are exactly the
        // fixed gradient. Avoid spending an audit on a known dual failure.
        const bool initial_zero =
            reduction && !have_lambda &&
            std::all_of(initial_x.begin(), initial_x.end(), [](double v) { return v == 0; });
        const bool reduction_candidate =
            reduction && reconstructed.primal <= s.target(reconstructed.primal_scale) &&
            (!initial_zero ||
             reconstructed.stationarity <=
                 s.target(std::max(reconstructed.dual_scale, reduction->fixed_gradient_norm)));
        const bool candidate = s.original_coordinate_stop ? (reconstructed.passes(s) || reduction_candidate)
                                                          : initial_kkt.passes(s);
        if (candidate && norms.v[7] <= complementarity_target && budget.take_pass()) {
            read_iterate();
            if (verify(result.lambda) && !budget.expired()) {
                full_kkt_verified = true;
                result.status = Status::stationary;
            }
        }
    }
    if constexpr (std::is_same_v<B, Cpu>) {
        // A large data scale can also mask an inaccurate zero start. Keep
        // that verified point if the optional absolute refinement fails.
        if (s.reduced_face && (!full_kkt_verified || !result.residuals.passes(s.abs_tol, 0)) &&
            !shared && !reduction && !prior && eq && eq < m && start.x.empty() && start.lambda.empty()) {
            Start trial;
            HostTimer timer{result.host_joint_seconds};
            if (try_reduced_face(full, s, budget, result, trial))
                accept_face(trial, EqualityAcceptance::reduced_face);
        }
    }
    if (!full_kkt_verified && !shared && !prior && s.feasibility_polish_sweeps && eq && eq == m &&
        start.x.empty() && start.lambda.empty() && s.outer_limit > 0 && budget.available(4)) {
        Start trial;
        if (product_face(full, s, budget, result, trial))
            accept_face(trial, EqualityAcceptance::product_face);
    }
    if (!full_kkt_verified && !shared && !reduction && s.equality_face_polish_steps && eq && eq < m &&
        start.x.empty() && start.lambda.empty() && s.outer_limit > 0 && budget.available(4)) {
        Start trial;
        HostTimer timer{result.host_joint_seconds};
        if (try_exchange_face(full, s, budget, result, trial))
            accept_face(trial, EqualityAcceptance::face_start);
    }
    if (!full_kkt_verified && !prior && polish_face && start.x.empty() && start.lambda.empty() &&
        s.outer_limit > 0 && budget.available()) {
        Start trial;
        HostTimer timer{result.host_fit_seconds};
        if (try_equality_face_start(full, s, budget, result.dual_polish_iterations, trial, result.residuals))
            accept_face(trial, EqualityAcceptance::face_start);
    }
    std::int64_t restart_base = 0, next_restore = 0;
    PenaltyStall feasibility_stall;
    PolishSchedule schedule{prior};
    const bool finite_box =
        !shared && eq == m && s.feasibility_polish_sweeps && !reduction &&
        std::all_of(full.lower.begin(), full.lower.end(), [](double v) { return std::isfinite(v); }) &&
        std::all_of(full.upper.begin(), full.upper.end(), [](double v) { return std::isfinite(v); });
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
        std::swap(x, previous_x);
        if (s.anderson_memory)
            copy(device, n + m, state, old_state);
        else
            copy(device, m, lambda, old_state + n);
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
        const OuterPoint point{n,   m, eq, shift, x,  lambda, ax,       qx,
                               atl, c, b,  lo,    hi, center, residual, active};
        Residuals reconstructed;
        const auto norms = measure(point, reconstructed);
        const OriginalError error(reconstructed, s);
        Residuals kkt{norms.v[0], norms.v[2], norms.v[1], norms.v[3]};
        if (!std::all_of(norms.v, norms.v + 8, [](double v) { return std::isfinite(v); })) {
            result.status = Status::numerical_error;
            break;
        }
        const bool primal_feasible = kkt.primal <= s.target(kkt.primal_scale);
        // Observe the AL multiplier step before Anderson, optional terminal
        // fitting and the next penalty decision. Never download the row vectors.
        const auto update = result.completed_outer_updates;
        OuterSample* trace = nullptr;
        const double ratio18 =
            kkt.stationarity > 0 ? std::min(1.0, norms.v[4] / kkt.stationarity) : double(norms.v[4] > 0);
        const double dual_ratio = error.dual;
        const bool sample_trace =
            s.outer_trace_interval && ((update & (update - 1)) == 0 || update % s.outer_trace_interval == 0);
        if (watch_growth && (!error.finite || dual_ratio > 1 || reconstructed.primal <= error.target))
            growth_monitor = {};
        const bool sample_growth = watch_growth && error.infeasible && dual_ratio <= 1 &&
                                   update % std::max(1, s.penalty_stall_window / 2) == 0;
        bool early_restore = false;
        if (sample_trace || sample_growth) {
            Maxima<5> peaks{};
            double mean = 0;
            if (m > 0) {
                const auto coordinates = original_coordinates;
                device.reduce(m, sample_max, [=] PD_HD(int i) {
                    double value = lambda[i] * row_scale[i] / scale;
                    double step = (lambda[i] - old_state[n + i]) * row_scale[i] / scale;
                    double comp = 0;
                    if (i >= eq) {
                        double image = coordinates.row_image(ax[i], i), rhs = coordinates.b[i];
                        double slack = relative_slack(image, rhs);
                        comp = maximum(0, minimum(-value, slack));
                    }
                    return Maxima<5>{{absolute(value), absolute(step), sigma[i], 1 / sigma[i], comp}};
                });
                if (sample_trace)
                    device.reduce(m, sums, [=] PD_HD(int i) { return Sums<2>{{sigma[i] / m, 0}}; });
                peaks = read_scalar(device, sample_max);
                if (sample_trace) mean = read_scalar(device, sums).v[0];
            }
            if (sample_growth) early_restore = growth_monitor.sample(error.primal, peaks.v[0], peaks.v[2]);
            if (sample_trace) {
                result.outer_trace.push_back({update, budget.passes, result.penalty_updates,
                                              result.boosted_rows, result.multiplier_fit_attempts,
                                              result.multiplier_fit_sweeps, budget.elapsed(), error.primal,
                                              dual_ratio, peaks.v[4] / complementarity_target, peaks.v[0],
                                              peaks.v[1], mean, peaks.v[2], m ? 1 / peaks.v[3] : 0});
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
        const bool scaled_passes = kkt.passes(s);
        const bool original_candidate =
            original_maxima && (reconstructed.passes(s) || (scaled_passes && (reduction || !error.finite)));
        if (norms.v[7] <= complementarity_target) {
            if (s.original_coordinate_stop && original_candidate) {
                if (!budget.take_pass()) {
                    result.status = budget.expired() ? Status::time_limit : Status::pass_limit;
                    break;
                }
                // Recompute on the full model before returning. This accounts
                // for rounding and for the dual scale at eliminated variables.
                read_iterate();
                full_kkt_verified = verify(result.lambda);
                if (budget.expired()) {
                    result.status = Status::time_limit;
                    break;
                }
            }
            if (s.original_coordinate_stop ? full_kkt_verified : scaled_passes) {
                result.status = Status::stationary;
                break;
            }
        } else if (!shared && repair_slack && original_candidate && budget.take_pass()) {
            // After an inexact inner solve, (13c) can retain multipliers on
            // slack rows. Clear them in a trial and verify Section 4.1 on the
            // full original QP before committing the multipliers.
            ++result.slack_multiplier_repair_attempts;
            read_iterate();
            Vector scaled_ax(m), trial_lambda = result.lambda;
            device.download(scaled_ax.data(), ax, m * sizeof(double));
            for (int i = eq; i < m; ++i) {
                const double image =
                    scaled_ax[i] / scaled.row[i] + (reduction ? reduction->fixed_image[i] : 0);
                if ((!s.original_complementarity &&
                     relative_slack(scaled_ax[i], p.b[i]) > complementarity_target) ||
                    relative_slack(image, full.b[i]) > complementarity_target)
                    trial_lambda[i] = 0;
            }
            if (finish_repair(trial_lambda)) break;
        }
        // The shared mode has one trigger, one delay and a common pass
        // ceiling. Legacy mode retains the independent fit and LSQR schedules.
        if (m && error.finite && (shared || s.multiplier_fit_sweeps || s.feasibility_polish_sweeps) &&
            !budget.expired()) {
            const bool stalled =
                eq == m && (s.feasibility_polish_sweeps || s.joint_polish_steps) &&
                feasibility_stall.observe(error.primal, s.penalty_stall_window, s.penalty_stall_fraction);
            const bool fit = reconstructed.primal <= error.target &&
                             (shared ? (s.multiplier_fit_sweeps && dual_ratio <= s.multiplier_fit_ratio) ||
                                           (repair_slack && dual_ratio <= 1)
                                     : s.multiplier_fit_sweeps && budget.passes + 3 <= budget.pass_limit &&
                                           fit_progress.due(update, dual_ratio, s.multiplier_fit_ratio));
            // Slow contraction can evade the relative stall test indefinitely.
            // Allow one finite-box repair once twice the restoration budget has
            // already been spent on the inner problems.
            const bool persistent = finite_box && error.infeasible && update >= s.penalty_stall_window &&
                                    budget.passes >= 2LL * s.feasibility_polish_sweeps &&
                                    !result.feasibility_attempts;
            const bool restore =
                (stalled || early_restore || persistent) && s.feasibility_polish_sweeps && dual_ratio <= 1 &&
                (shared || (update >= next_restore && budget.passes + 4 <= budget.pass_limit));
            const bool joint = shared && s.joint_polish_steps &&
                               ((error.primal <= 4 && dual_ratio <= 4) || (stalled && dual_ratio <= 1));
            const double allowance = shared ? schedule.allowance(s, budget, result) : infinity;
            if (shared ? schedule.due(update, dual_ratio, fit, joint, restore, allowance)
                       : (fit || restore)) {
                PolishWindow window(budget, result, allowance);
                auto trial = trial_point();
                const auto method = try_corrections(full, trial, s, budget, result, trace, dual_ratio, fit,
                                                    joint, restore, shared);
                if (method != EqualityAcceptance::none) {
                    accept_face(trial, method);
                    break;
                }
                if (restore && !shared) next_restore = update * 2;
            }
        }
        if (audit_equalities && stall.due(kkt, s) && budget.available()) {
            read_iterate();
            Vector lifted;
            if (reduction) lifted = reduction->lift(result.x, reduction->fixed_values);
            HostTimer timer{result.host_audit_seconds};
            ++result.equality_audits;
            result.equality_acceptance = audit_equality_point(
                full, reduction ? lifted : result.x, result.lambda, s, budget, result.dual_polish_iterations);
            if (result.equality_acceptance != EqualityAcceptance::none) {
                result.status = Status::stationary;
                break;
            }
        }
        if (budget.expired()) {
            result.status = Status::time_limit;
            break;
        }
        // The optional certificate polish is specific to this port. Attempt it
        // only on a persistently infeasible primal iterate and only periodically.
        int polish = update % 8 == 0 && !primal_feasible ? s.certificate_polish_steps : 0;
        const auto classification =
            cert.check(x, previous_x, lambda, old_state + n, certificate_tolerance(s), polish, budget);
        if (budget.expired()) {
            result.status = Status::time_limit;
            break;
        }
        if (classification) {
            result.status = *classification;
            bool primal = *classification == Status::primal_infeasible;
            result.certificate.resize(primal ? m : n);
            device.download(result.certificate.data(), primal ? cert.dl : cert.dx,
                            result.certificate.size() * sizeof(double));
            break;
        }
        const bool feasible_face =
            (polish_face || project_dual) && error.finite && reconstructed.primal <= error.target;
        const bool periodic = feasible_face && result.completed_outer_updates >= next_face_update;
        // A short projection needs an initial audit, one sweep and a final check.
        const bool near_target = feasible_face && project_dual && budget.passes + 3 <= budget.pass_limit &&
                                 projection_progress.due(reconstructed, s);
        if ((periodic || near_target) && budget.available()) {
            auto trial = trial_point();
            HostTimer timer{result.host_fit_seconds};
            ++result.equality_face_attempts;
            if (periodic && polish_face &&
                polish_equality_face(full, trial.x, trial.lambda, s, budget, result.dual_polish_iterations,
                                     result.residuals)) {
                accept_face(trial, EqualityAcceptance::face_polish);
                break;
            }
            Settings projection = s;
            if (!periodic)
                projection.equality_dual_projection_sweeps = std::min(32, s.equality_dual_projection_sweeps);
            if (project_dual &&
                project_equality_multipliers(full, trial.x, trial.lambda, projection, budget,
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
        const auto changes =
            update_penalties(device, rows, s, point, original_coordinates, norms, primal_feasible, error,
                             growth_monitor.held, budget.passes, result, trace);
        penalties_changed = changes.changed;
        if (changes.cleared) {
            anderson.clear();
            // The old A'lambda and dual scale are stale. Check the actual
            // unscaled point before paying for another inner problem.
            if (!error.infeasible && dual_ratio <= 2 && budget.take_pass()) {
                ++result.slack_clear_checks;
                read_iterate();
                if (finish_repair(result.lambda)) break;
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
            if (trace) trace->tightened = true;
            // Both floors are fixed for this solve and every admissible rate is below one.
            if (inner_abs > min_inner_abs || inner_rel > min_inner_rel)
                updates_until_tightening = s.inner_tolerance_update_interval;
        }
        if (s.feasibility_forcing_fraction > 0) {
            // Extend (18) for the next inner QP while the outer point is
            // infeasible. Keep the scheduled tolerances so they resume as
            // soon as the primal residual meets the outer target.
            double relative_violation = primal_feasible ? 0 : kkt.primal / (1 + kkt.primal_scale);
            if (s.original_coordinate_stop && error.infeasible) {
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
        if (!penalties_changed && !changes.cleared && moved_center && primal_feasible)
            applied = anderson.apply(old_state, state, n + eq, anderson_metric);
        else
            anderson.clear();
        result.anderson_steps += applied;
        if (trace) {
            trace->center_moved = moved_center;
            trace->anderson_applied = applied;
        }
    }
    if (!full_kkt_verified && result.equality_acceptance == EqualityAcceptance::none) read_iterate();
    Vector original_qx;
    if (!full_kkt_verified && !reduction) {
        original_qx = original.Q.multiply(result.x);
        result.residuals =
            residuals_from_products(original, result.x, result.lambda, original.A.multiply(result.x),
                                    original_qx, budget.audit_transpose(full).multiply(result.lambda));
    }
    // Either type of accepted correction replaces x and invalidates its product.
    const bool refined = !reduction && refine_saturated_point(full, s, budget, result);
    if (refined || original_qx.empty()) original_qx = original.Q.multiply(result.x);
    result.objective = original.constant;
    for (int i = 0; i < n; ++i) result.objective += result.x[i] * (0.5 * original_qx[i] + original.c[i]);
    result.inner_iterations = budget.accepted;
    result.rejected_steps = budget.rejected;
    result.kkt_passes = budget.passes;
    result.audit_transposes = budget.transposes;
    result.inner_restarts = inner.restarts;
    result.inner_checks = inner.checks;
    result.inner_batches = inner.batches;
    result.anderson_resets = anderson.resets;
    if (verified_on_full) *verified_on_full = full_kkt_verified;
    return result;
}

template <class B>
Result solve_with_presolve(B& device, const Problem& p, const Settings& s, const Start& start,
                           Clock::time_point began) {
    if (!s.eliminate_fixed_variables) return solve_on(device, p, s, start, began);
    const bool keep_original_products = s.original_coordinate_stop || s.outer_trace_interval ||
                                        (s.adaptive_penalties && p.A.rows > 0) ||
                                        (s.repair_slack_multipliers && p.equalities < p.A.rows);
    auto reduced = eliminate_fixed(p, start, keep_original_products);
    if (!reduced) return solve_on(device, p, s, start, began);
    reduced->problem.validate();
    bool full_kkt_verified = false;
    auto result = solve_on(device, p, s, reduced->start, began, &*reduced, nullptr, &full_kkt_verified);
    if (result.status == Status::dual_infeasible) {
        auto lifted = reduced->lift(result.certificate, Vector(p.Q.rows, 0));
        // The benchmark tests Qd in all original coordinates. A reduced null
        // direction can have a nonzero product in a removed coordinate.
        if (!original_descent_ray(p, lifted, certificate_tolerance(s))) {
            Settings remaining = s;
            remaining.kkt_pass_limit = std::max(0.0, s.kkt_pass_limit - result.kkt_passes);
            remaining.outer_limit -= int(result.outer_calls);
            if (remaining.outer_limit <= 0 || remaining.kkt_pass_limit < 1) {
                result.status = remaining.outer_limit <= 0 ? Status::outer_limit : Status::pass_limit;
                result.certificate.clear();
                full_kkt_verified = false;
            } else {
                auto retry = solve_on(device, p, remaining, start, began, nullptr, &result);
                metrics::prepend(retry, result);
                return retry;
            }
        } else {
            result.certificate = std::move(lifted);
        }
    }
    // The constraint rows are retained, so their multipliers and Farkas
    // certificates already have the original dimensions.
    result.x = reduced->lift(result.x, std::move(reduced->fixed_values));
    if (!full_kkt_verified) result.residuals = evaluate(p, result.x, result.lambda);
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
