#include "equality_polish.hpp"
#include "inner_solver.hpp"
#include "residuals.hpp"

namespace pdnqp {
bool EqualityStall::due(const Residuals& r, const Settings& s) {
    // Experimental extension to Section 3.2.2. Observe accepted outer updates.
    // Start a new observation window after a 10% improvement or loss of feasibility.
    constexpr int windows[] = {32, 128, 512, 2048};
    const double relative_error = r.stationarity / (s.abs_tol + s.rel_tol * r.dual_scale);
    if (attempts == 4)
        return false;
    if (r.primal > s.abs_tol + s.rel_tol * r.primal_scale || relative_error > 8) {
        reference = infinity;
        without_progress = 0;
        return false;
    }
    if (relative_error <= 0.9 * reference) {
        reference = relative_error;
        without_progress = 0;
        return false;
    }
    if (++without_progress < windows[attempts])
        return false;
    ++attempts;
    without_progress = 0;
    reference = relative_error;
    return true;
}

namespace {
bool take_pass(Budget& budget) {
    if (budget.expired() || budget.passes + 1 > budget.pass_limit)
        return false;
    ++budget.passes;
    return true;
}

// Normalize without squaring unscaled components. A zero Lanczos vector is
// a normal termination condition for LSQR, including rank-deficient systems.
double normalize(Vector& v) {
    double largest = 0;
    for (double value : v) {
        if (!std::isfinite(value))
            return infinity;
        largest = std::max(largest, std::abs(value));
    }
    if (largest == 0)
        return 0;
    double sum = 0;
    for (double value : v) {
        double scaled = value / largest;
        sum += scaled * scaled;
    }
    double norm = largest * std::sqrt(sum);
    if (std::isfinite(norm))
        for (double& value : v)
            value /= norm;
    return norm;
}

// LSQR (Paige and Saunders, 1982), started at zero. T holds either normalized
// stationarity equations or weighted feasibility equations.
// Each bidiagonalization step uses only T and T-transpose sparse products.
Vector multiplier_step(const SparseMatrix& T, Vector u, int steps, Budget& budget, std::int64_t& iterations) {
    double beta = normalize(u);
    if (!(beta > 0) || !std::isfinite(beta) || !take_pass(budget))
        return {};
    const auto transpose = T.transpose();
    Vector v = transpose.multiply(u);
    double alpha = normalize(v);
    if (!(alpha > 0) || !std::isfinite(alpha))
        return {};
    Vector direction = v, step(T.columns, 0);
    double rho_bar = alpha, phi_bar = beta;
    for (int k = 0; k < steps; ++k) {
        // Leave one pass for the original-coordinate acceptance check.
        if (budget.passes + 2 > budget.pass_limit || !take_pass(budget))
            break;
        auto next_u = T.multiply(v);
        for (int j = 0; j < T.rows; ++j)
            next_u[j] -= alpha * u[j];
        beta = normalize(next_u);
        if (!std::isfinite(beta))
            return {};
        u.swap(next_u);
        auto next_v = transpose.multiply(u);
        for (int i = 0; i < T.columns; ++i)
            next_v[i] -= beta * v[i];
        alpha = normalize(next_v);
        if (!std::isfinite(alpha))
            return {};
        v.swap(next_v);
        const double rho = std::hypot(rho_bar, beta);
        if (!(rho > 0) || !std::isfinite(rho))
            return {};
        double cosine = rho_bar / rho, sine = beta / rho;
        const double step_size = cosine * phi_bar / rho;
        const double direction_weight = sine * alpha / rho;
        for (int i = 0; i < T.columns; ++i) {
            step[i] += step_size * direction[i];
            direction[i] = v[i] - direction_weight * direction[i];
        }
        phi_bar *= sine;
        rho_bar = -cosine * alpha;
        ++iterations;
        if (alpha == 0 || beta == 0)
            break;
    }
    return step;
}
EqualityAcceptance fit_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                   Budget& budget, std::int64_t& iterations, int steps, Residuals* face_result) {
    if (!p.equalities || p.equalities != p.A.rows || !take_pass(budget))
        return EqualityAcceptance::none;
    const auto& at = budget.audit_transpose(p);
    const auto ax = p.A.multiply(x), qx = p.Q.multiply(x), atl = at.multiply(lambda);
    auto r = residuals_from_products(p, x, lambda, ax, qx, atl);
    if (budget.expired())
        return EqualityAcceptance::none;
    if (r.passes(s.abs_tol, s.rel_tol)) {
        if (face_result)
            *face_result = r;
        return EqualityAcceptance::original_point;
    }
    if (!steps || r.primal > s.abs_tol + s.rel_tol * r.primal_scale || !std::isfinite(r.stationarity))
        return EqualityAcceptance::none;

    // Solve for a multiplier correction at fixed x. A strictly interior
    // coordinate requires zero gradient. At a bound, also fit a gradient
    // whose sign causes a projected violation beyond the stopping tolerance.
    const double target = s.abs_tol + s.rel_tol * r.dual_scale;
    SparseMatrix T{0, p.A.rows, {0}, {}, {}};
    Vector rhs;
    for (int j = 0; j < at.rows; ++j) {
        int first = at.offsets[j], end = at.offsets[j + 1];
        if (first == end)
            continue;
        const double gradient = qx[j] + p.c[j] + atl[j];
        if (face_result) {
            const bool can_decrease = x[j] - p.lower[j] > target;
            const bool can_increase = p.upper[j] - x[j] > target;
            if (!(can_decrease && can_increase) && !(can_decrease && gradient > target) &&
                !(can_increase && gradient < -target))
                continue;
        } else if (std::isfinite(p.lower[j]) || std::isfinite(p.upper[j])) {
            continue;
        }
        double norm = 0;
        for (int k = first; k < end; ++k)
            norm = std::hypot(norm, at.values[k]);
        if (!(norm > 0) || !std::isfinite(norm))
            continue;
        // Face fitting preserves the absolute gradient scale of weak columns.
        const double scale = std::max(norm, face_result ? 1.0 : 1e-12);
        for (int k = first; k < end; ++k) {
            T.indices.push_back(at.indices[k]);
            T.values.push_back(at.values[k] / scale);
        }
        T.offsets.push_back(int(T.values.size()));
        ++T.rows;
        rhs.push_back(-gradient / scale);
    }
    auto step = multiplier_step(T, std::move(rhs), steps, budget, iterations);
    if (step.empty())
        return EqualityAcceptance::none;
    Vector trial(lambda.size());
    for (double fraction : {0.5, 1.0, 0.25}) {
        if (!take_pass(budget))
            break;
        for (std::size_t i = 0; i < trial.size(); ++i)
            trial[i] = lambda[i] + fraction * step[i];
        auto checked = residuals_from_products(p, x, trial, ax, qx, at.multiply(trial));
        if (checked.passes(s.abs_tol, s.rel_tol) && (!face_result || checked.stationarity <= target) &&
            !budget.expired()) {
            lambda.swap(trial);
            if (face_result)
                *face_result = checked;
            return EqualityAcceptance::polished_multipliers;
        }
    }
    return EqualityAcceptance::none;
}
} // namespace

EqualityAcceptance audit_equality_point(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                        Budget& budget, std::int64_t& iterations) {
    return fit_multipliers(p, x, lambda, s, budget, iterations, s.equality_dual_polish_steps, nullptr);
}

bool fit_equality_face_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                   Budget& budget, std::int64_t& iterations, Residuals& checked) {
    if (!s.equality_face_polish_steps)
        return false;
    return fit_multipliers(p, x, lambda, s, budget, iterations, std::min(s.equality_face_polish_steps, p.A.rows),
                           &checked) != EqualityAcceptance::none;
}

static bool project_multipliers(const Problem&, const Vector&, Vector&, const Settings&, Budget&,
                                std::int64_t&, Residuals&, bool, double dual_cap = infinity, Result* shared = nullptr);

// Correct a stalled primal point in a private copy. LSQR resolves coupled
// rows that alternate projections can leave almost unchanged. After clipping,
// damp changes near bounds, without permanently freezing those variables.
bool restore_equalities(const Problem& p, Start& trial, const Settings& s, Budget& budget,
                        std::int64_t& sweeps, Residuals& checked, Result* stats) {
    const int limit = s.feasibility_polish_sweeps;
    if (!p.equalities || p.equalities != p.A.rows || !limit || !take_pass(budget))
        return false;
    Vector x = trial.x;
    std::int64_t fit_used = 0;
    const auto atl = budget.audit_transpose(p).multiply(trial.lambda);
    auto ax = p.A.multiply(x);
    const auto initial = residuals_from_products(p, x, trial.lambda, ax, p.Q.multiply(x), atl);
    const double dual_target = s.abs_tol + s.rel_tol * initial.dual_scale;
    if (!(initial.stationarity <= dual_target) || !std::isfinite(dual_target))
        return false;
    Vector weights(x.size(), 1), rhs(ax.size());
    const auto start = sweeps;
    for (int stage = 0; stage < 4; ++stage) {
        if (budget.expired() || budget.passes + 3 > budget.pass_limit || sweeps - start >= limit)
            break;
        for (int i = 0; i < p.A.rows; ++i)
            rhs[i] = p.b[i] - ax[i];
        auto matrix = p.A;
        for (int j = 0; j < matrix.columns; ++j) {
            const double room = std::min(x[j] - p.lower[j], p.upper[j] - x[j]);
            if (p.lower[j] == p.upper[j])
                weights[j] = 0;
            else if (stage)
                weights[j] = std::clamp(10 * room / std::max(1.0, std::abs(x[j])), 1e-4, 1.0);
        }
        for (std::size_t k = 0; k < matrix.values.size(); ++k)
            matrix.values[k] *= weights[matrix.indices[k]];
        const int remaining = limit - int(sweeps - start);
        const int steps = 1 + (remaining - 1) / (4 - stage);
        auto step = multiplier_step(matrix, rhs, steps, budget, sweeps);
        if (step.empty() || !take_pass(budget))
            return false;
        for (std::size_t j = 0; j < x.size(); ++j)
            x[j] = std::clamp(x[j] + weights[j] * step[j], p.lower[j], p.upper[j]);
        ax = p.A.multiply(x);
        auto candidate = residuals_from_products(p, x, trial.lambda, ax, p.Q.multiply(x), atl);
        // Both the initial and current dual tolerances must pass. Commit x
        // only together with a verified multiplier vector.
        if (candidate.passes(s.abs_tol, s.rel_tol) && candidate.stationarity <= dual_target && !budget.expired()) {
            trial.x.swap(x);
            checked = candidate;
            return true;
        }
        if (fit_used < s.restoration_refit_sweeps && std::isfinite(candidate.stationarity) &&
            candidate.primal <= s.abs_tol + s.rel_tol * candidate.primal_scale &&
            budget.passes + 3 <= budget.pass_limit && !budget.expired()) {
            Settings fit = s;
            fit.multiplier_fit_sweeps = s.restoration_refit_sweeps - int(fit_used);
            const auto before = fit_used;
            const bool success = project_multipliers(p, x, trial.lambda, fit, budget, fit_used,
                                                      checked, true, dual_target);
            if (stats) {
                ++stats->restoration_refits;
                stats->restoration_fit_sweeps += fit_used - before;
            }
            if (success) {
                trial.x.swap(x);
                return true;
            }
        }
    }
    return false;
}

static bool project_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                Budget& budget, std::int64_t& sweeps, Residuals& checked, bool active_fit,
                                double dual_cap, Result* shared) {
    const int limit = active_fit ? s.multiplier_fit_sweeps : s.equality_dual_projection_sweeps;
    if ((!limit && !(shared && s.repair_slack_multipliers)) || !p.A.rows ||
        (!active_fit && p.equalities != p.A.rows) || !take_pass(budget))
        return false;
    const auto& at = budget.audit_transpose(p);
    const auto ax = p.A.multiply(x), qx = p.Q.multiply(x);
    auto initial = residuals_from_products(p, x, lambda, ax, qx, at.multiply(lambda));
    if (!std::isfinite(initial.stationarity) || !std::isfinite(initial.dual_scale) ||
        !std::isfinite(initial.primal) || initial.primal > s.abs_tol + s.rel_tol * initial.primal_scale)
        return false;
    const double target = std::min(dual_cap, s.abs_tol + s.rel_tol * initial.dual_scale);
    const double margin = 0.99 * target;
    const double comp_target = s.abs_tol + s.rel_tol;
    auto slack = [&](int i) {
        return (ax[i] - p.b[i]) / std::max({1.0, std::abs(ax[i]), std::abs(p.b[i])});
    };
    Vector trial = lambda;
    double measured = initial.stationarity, reference = measured;
    int stalls = 0;
    auto verify = [&] {
        if (!take_pass(budget))
            return false;
        for (int i = p.equalities; i < p.A.rows; ++i)
            if (trial[i] > 0 || std::min(-trial[i], slack(i)) > comp_target)
                return false;
        auto residuals = residuals_from_products(p, x, trial, ax, qx, at.multiply(trial));
        measured = residuals.stationarity;
        if (!residuals.passes(s.abs_tol, s.rel_tol) || residuals.stationarity > target || budget.expired())
            return false;
        lambda.swap(trial);
        checked = residuals;
        return true;
    };
    // Keep clearly slack multipliers at zero throughout the fit. Retain
    // all equality directions and sign-constrain the remaining inequalities.
    if (p.equalities < p.A.rows) {
        for (int i = p.equalities; i < p.A.rows; ++i)
            trial[i] = slack(i) > comp_target ? 0 : std::min(0.0, trial[i]);
        if (trial != lambda) {
            if (shared && s.repair_slack_multipliers)
                ++shared->slack_multiplier_repair_attempts;
            if (verify()) {
                if (shared && s.repair_slack_multipliers)
                    shared->slack_multipliers_repaired = true;
                return true;
            }
        }
    }
    if (!limit || budget.passes + 2 > budget.pass_limit || budget.expired())
        return false;
    // Equilibrate multiplier directions in the subspace visible to nonfixed variables.
    Vector row_factor(p.A.rows, 0);
    for (int i = 0; i < p.A.rows; ++i) {
        if (i >= p.equalities && slack(i) > comp_target)
            continue;
        double norm = 0;
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k) {
            int j = p.A.indices[k];
            if (p.lower[j] != p.upper[j])
                norm += std::abs(p.A.values[k]);
        }
        if (norm > 0 && std::isfinite(norm))
            row_factor[i] = 1 / norm;
    }
    Vector norm_squared(p.Q.rows, 0);
    std::vector<int> columns;
    for (int j = 0; j < at.rows; ++j) {
        if (x[j] - p.lower[j] <= target && p.upper[j] - x[j] <= target)
            continue;
        for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k) {
            double entry = at.values[k] * row_factor[at.indices[k]];
            norm_squared[j] += entry * entry;
        }
        if (norm_squared[j] > 0 && std::isfinite(norm_squared[j]))
            columns.push_back(j);
    }
    if (columns.empty())
        return false;
    for (int sweep = 0; sweep < limit; ++sweep) {
        if (budget.passes + 2 > budget.pass_limit || !take_pass(budget))
            break;
        ++sweeps;
        for (std::size_t index = 0; index < columns.size(); ++index) {
            int j = columns[sweep % 2 == 0 ? index : columns.size() - 1 - index];
            double gradient = qx[j] + p.c[j];
            for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k)
                gradient += at.values[k] * trial[at.indices[k]];
            // If a bound is farther than target, it cannot absorb a gradient
            // pointing towards it. Project lambda onto that signed half-space.
            double error = 0;
            if (x[j] - p.lower[j] > target && gradient > margin)
                error = gradient - margin;
            else if (p.upper[j] - x[j] > target && gradient < -margin)
                error = gradient + margin;
            if (error == 0)
                continue;
            double denominator = norm_squared[j];
            if (active_fit && s.active_set_fit && p.equalities < p.A.rows) {
                // A multiplier on its sign bound cannot move in the positive
                // direction. Exclude it from the correction's squared norm.
                denominator = 0;
                for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k) {
                    int i = at.indices[k];
                    if (i >= p.equalities && trial[i] == 0 && error * at.values[k] < 0)
                        continue;
                    double entry = at.values[k] * row_factor[i];
                    denominator += entry * entry;
                }
                if (!(denominator > 0))
                    continue;
            }
            const double step = (active_fit ? 1.5 : 1.0) * error / denominator;
            for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k) {
                int i = at.indices[k];
                trial[i] -= step * (at.values[k] * row_factor[i]) * row_factor[i];
                if (i >= p.equalities && trial[i] > 0)
                    trial[i] = 0;
            }
        }
        // Verify at powers of two, at the requested cap and before the last
        // available verification pass. Each check uses a fresh full A'lambda.
        int done = sweep + 1;
        if ((done & (done - 1)) && done < limit && budget.passes + 2 <= budget.pass_limit)
            continue;
        if (verify())
            return true;
        if (active_fit && s.multiplier_fit_stall_checks) {
            if (measured <= 0.9 * reference) {
                reference = measured;
                stalls = 0;
            } else if (++stalls >= s.multiplier_fit_stall_checks) {
                break;
            }
        }
    }
    return false;
}

bool project_equality_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                  Budget& budget, std::int64_t& sweeps, Residuals& checked) {
    return project_multipliers(p, x, lambda, s, budget, sweeps, checked, false);
}

bool fit_active_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                            Budget& budget, std::int64_t& sweeps, Residuals& checked, Result* shared) {
    return project_multipliers(p, x, lambda, s, budget, sweeps, checked, true, infinity, shared);
}

bool try_equality_face_start(const Problem& p, const Settings& s, Budget& budget, std::int64_t& iterations,
                             Start& accepted, Residuals& checked) {
    if (!s.equality_face_polish_steps || !p.equalities || p.equalities != p.A.rows || budget.expired() ||
        budget.passes + 1 > budget.pass_limit)
        return false;
    int row = -1;
    for (int i = 0; i < p.A.rows; ++i) {
        if (p.b[i] == 0)
            continue;
        if (row >= 0)
            return false;
        row = i;
    }
    if (row < 0)
        return false;
    double row_norm = 0;
    for (int k = p.A.offsets[row]; k < p.A.offsets[row + 1]; ++k)
        row_norm += std::abs(p.A.values[k]);
    if (!(row_norm > 0) || !std::isfinite(row_norm))
        return false;

    // This is the minimum infinity-norm displacement satisfying the one
    // violated equality at zero. Other rows can rule it out in the full test.
    Start trial{Vector(p.Q.rows, 0), Vector(p.A.rows, 0)};
    double extent = p.b[row] / row_norm;
    for (int k = p.A.offsets[row]; k < p.A.offsets[row + 1]; ++k)
        if (p.A.values[k] != 0)
            trial.x[p.A.indices[k]] = std::copysign(1.0, p.A.values[k]) * extent;
    for (int j = 0; j < p.Q.rows; ++j)
        if (!std::isfinite(trial.x[j]) || trial.x[j] < p.lower[j] || trial.x[j] > p.upper[j])
            return false;
    if (!fit_equality_face_multipliers(p, trial.x, trial.lambda, s, budget, iterations, checked))
        return false;
    accepted = std::move(trial);
    return true;
}
} // namespace pdnqp
