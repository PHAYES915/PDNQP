#include "equality_polish.hpp"
#include "polish.hpp"
#include "budget.hpp"
#include "residuals.hpp"

namespace pdnqp {
bool EqualityStall::due(const Residuals& r, const Settings& s) {
    // Experimental extension to Section 3.2.2. Observe accepted outer updates.
    // Start a new observation window after a 10% improvement or loss of feasibility.
    constexpr int windows[] = {32, 128, 512, 2048};
    const double relative_error = r.stationarity / s.target(r.dual_scale);
    if (attempts == 4) return false;
    if (!r.finite() || r.primal > s.target(r.primal_scale) || !(relative_error <= 8)) {
        reference = infinity;
        without_progress = 0;
        return false;
    }
    if (relative_error <= 0.9 * reference) {
        reference = relative_error;
        without_progress = 0;
        return false;
    }
    if (++without_progress < windows[attempts]) return false;
    ++attempts;
    without_progress = 0;
    reference = relative_error;
    return true;
}

namespace {
// Normalize without squaring unscaled components. A zero Lanczos vector is
// a normal termination condition for LSQR, including rank-deficient systems.
double normalize(Vector& v) {
    const double norm = scaled_norm(v);
    if (norm > 0 && std::isfinite(norm))
        for (double& value : v) value /= norm;
    return norm;
}

// LSQR (Paige and Saunders, 1982), started at zero. T holds either normalized
// stationarity equations or weighted feasibility equations.
// Each bidiagonalization step uses only T and T-transpose sparse products.
Vector multiplier_step(const SparseMatrix& T, Vector u, int steps, Budget& budget, std::int64_t& iterations,
                       const SparseMatrix* transpose_ptr = nullptr, const Vector* col_weights = nullptr) {
    double beta = normalize(u);
    if (!(beta > 0) || !std::isfinite(beta) || !budget.take_pass()) return {};
    SparseMatrix local_transpose;
    if (!transpose_ptr) {
        local_transpose = T.transpose();
        transpose_ptr = &local_transpose;
    }
    const SparseMatrix& transpose = *transpose_ptr;
    Vector weighted_v;
    if (col_weights) weighted_v.resize(T.columns);
    auto apply_t = [&](const Vector& in, Vector& out) {
        if (col_weights) {
            for (int i = 0; i < T.columns; ++i) weighted_v[i] = (*col_weights)[i] * in[i];
            multiply_into(T, weighted_v, out);
        } else {
            multiply_into(T, in, out);
        }
    };
    auto apply_tt = [&](const Vector& in, Vector& out) {
        multiply_into(transpose, in, out);
        if (col_weights)
            for (int i = 0; i < T.columns; ++i) out[i] *= (*col_weights)[i];
    };
    Vector v, next_u(T.rows), next_v(T.columns);
    apply_tt(u, v);
    double alpha = normalize(v);
    if (!(alpha > 0) || !std::isfinite(alpha)) return {};
    Vector direction = v, step(T.columns, 0);
    double rho_bar = alpha, phi_bar = beta;
    for (int k = 0; k < steps; ++k) {
        // Leave one pass for the original-coordinate acceptance check.
        if (!budget.take_pass(1)) break;
        apply_t(v, next_u);
        for (int j = 0; j < T.rows; ++j) next_u[j] -= alpha * u[j];
        beta = normalize(next_u);
        if (!std::isfinite(beta)) return {};
        u.swap(next_u);
        apply_tt(u, next_v);
        for (int i = 0; i < T.columns; ++i) next_v[i] -= beta * v[i];
        alpha = normalize(next_v);
        if (!std::isfinite(alpha)) return {};
        v.swap(next_v);
        const double rho = std::hypot(rho_bar, beta);
        if (!(rho > 0) || !std::isfinite(rho)) return {};
        double cosine = rho_bar / rho, sine = beta / rho;
        const double step_size = cosine * phi_bar / rho;
        const double direction_weight = sine * alpha / rho;
        if (!std::isfinite(step_size) || !std::isfinite(direction_weight)) return {};
        for (int i = 0; i < T.columns; ++i) {
            step[i] += step_size * direction[i];
            direction[i] = v[i] - direction_weight * direction[i];
            if (!std::isfinite(step[i]) || !std::isfinite(direction[i])) return {};
        }
        phi_bar *= sine;
        rho_bar = -cosine * alpha;
        ++iterations;
        if (alpha == 0 || beta == 0) break;
    }
    return step;
}
EqualityAcceptance fit_multipliers(const Problem& p, const Vector& x, Vector& lambda, const Settings& s,
                                   Budget& budget, std::int64_t& iterations, int steps,
                                   Residuals* face_result) {
    if (!p.equalities || p.equalities != p.A.rows || !budget.take_pass()) return EqualityAcceptance::none;
    const auto& at = budget.audit_transpose(p);
    const auto ax = p.A.multiply(x), qx = p.Q.multiply(x), atl = at.multiply(lambda);
    auto r = residuals_from_products(p, x, lambda, ax, qx, atl);
    if (budget.expired()) return EqualityAcceptance::none;
    if (r.passes(s)) {
        if (face_result) *face_result = r;
        return EqualityAcceptance::original_point;
    }
    if (!steps || r.primal > s.target(r.primal_scale) || !std::isfinite(r.stationarity))
        return EqualityAcceptance::none;

    // Solve for a multiplier correction at fixed x. A strictly interior
    // coordinate requires zero gradient. At a bound, also fit a gradient
    // whose sign causes a projected violation beyond the stopping tolerance.
    const double target = s.target(r.dual_scale);
    SparseMatrix T{0, p.A.rows, {0}, {}, {}};
    Vector rhs;
    for (int j = 0; j < at.rows; ++j) {
        int first = at.offsets[j], end = at.offsets[j + 1];
        if (first == end) continue;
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
        for (int k = first; k < end; ++k) norm = std::hypot(norm, at.values[k]);
        if (!(norm > 0) || !std::isfinite(norm)) continue;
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
    if (step.empty()) return EqualityAcceptance::none;
    Vector trial(lambda.size());
    for (double fraction : {0.5, 1.0, 0.25}) {
        if (!budget.take_pass()) break;
        for (std::size_t i = 0; i < trial.size(); ++i) trial[i] = lambda[i] + fraction * step[i];
        auto checked = residuals_from_products(p, x, trial, ax, qx, at.multiply(trial));
        if (checked.passes(s) && checked.stationarity <= target && !budget.expired()) {
            lambda.swap(trial);
            if (face_result) *face_result = checked;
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
    if (!s.equality_face_polish_steps) return false;
    return fit_multipliers(p, x, lambda, s, budget, iterations,
                           std::min(s.equality_face_polish_steps, p.A.rows),
                           &checked) != EqualityAcceptance::none;
}

static bool project_multipliers(const Problem&, const Vector&, Vector&, const Settings&, Budget&,
                                std::int64_t&, Residuals&, bool, double dual_cap = infinity,
                                Result* shared = nullptr, const CachedProducts* cached = nullptr);

// Correct a stalled primal point in a private copy. LSQR resolves coupled
// rows that alternate projections can leave almost unchanged. After clipping,
// damp changes near bounds, without permanently freezing those variables.
bool restore_equalities(const Problem& p, Start& trial, const Settings& s, Budget& budget,
                        std::int64_t& sweeps, Residuals& checked, Result* stats) {
    const int limit = s.feasibility_polish_sweeps;
    if (!p.equalities || p.equalities != p.A.rows || !limit || !budget.take_pass()) return false;
    Vector x = trial.x;
    std::int64_t fit_used = 0;
    const auto& at = budget.audit_transpose(p);
    const auto atl = at.multiply(trial.lambda);
    Vector ax = p.A.multiply(x), qx = p.Q.multiply(x);
    const auto initial = residuals_from_products(p, x, trial.lambda, ax, qx, atl);
    const double dual_target = s.target(initial.dual_scale);
    if (!(initial.stationarity <= dual_target) || !std::isfinite(dual_target)) return false;
    Vector weights(x.size(), 1), rhs(ax.size());
    const auto start = sweeps;
    for (int stage = 0; stage < 4; ++stage) {
        if (!budget.available(3) || sweeps - start >= limit) break;
        for (int i = 0; i < p.A.rows; ++i) rhs[i] = p.b[i] - ax[i];
        for (int j = 0; j < p.A.columns; ++j) {
            const double room = std::min(x[j] - p.lower[j], p.upper[j] - x[j]);
            if (p.lower[j] == p.upper[j])
                weights[j] = 0;
            else if (stage)
                weights[j] = std::clamp(10 * room / std::max(1.0, std::abs(x[j])), 1e-4, 1.0);
        }
        const int remaining = limit - int(sweeps - start);
        const int steps = 1 + (remaining - 1) / (4 - stage);
        auto step = multiplier_step(p.A, rhs, steps, budget, sweeps, &at, &weights);
        if (step.empty() || !budget.take_pass()) return false;
        for (std::size_t j = 0; j < x.size(); ++j) {
            const double moved = x[j] + weights[j] * step[j];
            if (!std::isfinite(moved)) return false;
            x[j] = std::clamp(moved, p.lower[j], p.upper[j]);
        }
        multiply_into(p.A, x, ax);
        multiply_into(p.Q, x, qx);
        auto candidate = residuals_from_products(p, x, trial.lambda, ax, qx, atl);
        // Both the initial and current dual tolerances must pass. Commit x
        // only together with a verified multiplier vector.
        if (candidate.passes(s) && candidate.stationarity <= dual_target && !budget.expired()) {
            trial.x.swap(x);
            checked = candidate;
            return true;
        }
        if (fit_used < s.restoration_refit_sweeps && std::isfinite(candidate.stationarity) &&
            candidate.primal <= s.target(candidate.primal_scale) && budget.available(3)) {
            Settings fit = s;
            fit.multiplier_fit_sweeps = s.restoration_refit_sweeps - int(fit_used);
            const auto before = fit_used;
            const CachedProducts cached{&ax, &qx, &atl};
            const bool success = project_multipliers(p, x, trial.lambda, fit, budget, fit_used, checked, true,
                                                     dual_target, nullptr, &cached);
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
                                double dual_cap, Result* shared, const CachedProducts* cached) {
    const int limit = active_fit ? s.multiplier_fit_sweeps : s.equality_dual_projection_sweeps;
    if ((!limit && !(shared && s.repair_slack_multipliers)) || !p.A.rows ||
        (!active_fit && p.equalities != p.A.rows) || !budget.take_pass())
        return false;
    const auto& at = budget.audit_transpose(p);
    Vector local_ax, local_qx, local_atl;
    const Vector& ax = cached && cached->ax ? *cached->ax : (local_ax = p.A.multiply(x));
    const Vector& qx = cached && cached->qx ? *cached->qx : (local_qx = p.Q.multiply(x));
    const Vector& atl = cached && cached->atl ? *cached->atl : (local_atl = at.multiply(lambda));
    auto initial = residuals_from_products(p, x, lambda, ax, qx, atl);
    if (!std::isfinite(initial.stationarity) || !std::isfinite(initial.dual_scale) ||
        !std::isfinite(initial.primal) || initial.primal > s.target(initial.primal_scale))
        return false;
    const double target = std::min(dual_cap, s.target(initial.dual_scale));
    const double margin = 0.99 * target;
    const double comp_target = s.abs_tol + s.rel_tol;
    auto slack = [&](int i) {
        return relative_slack(ax[i], p.b[i]);
    };
    Vector trial = lambda;
    double measured = initial.stationarity, reference = measured;
    int stalls = 0;
    auto verify = [&] {
        if (!budget.take_pass()) return false;
        for (int i = p.equalities; i < p.A.rows; ++i)
            if (trial[i] > 0 || std::min(-trial[i], slack(i)) > comp_target) return false;
        auto residuals = residuals_from_products(p, x, trial, ax, qx, at.multiply(trial));
        measured = residuals.stationarity;
        if (!residuals.passes(s) || residuals.stationarity > target || budget.expired()) return false;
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
            if (shared && s.repair_slack_multipliers) ++shared->slack_multiplier_repair_attempts;
            if (verify()) {
                if (shared && s.repair_slack_multipliers) shared->slack_multipliers_repaired = true;
                return true;
            }
        }
    }
    if (!limit || !budget.available(2)) return false;
    // Equilibrate multiplier directions in the subspace visible to nonfixed variables.
    Vector row_factor(p.A.rows, 0);
    for (int i = 0; i < p.A.rows; ++i) {
        if (i >= p.equalities && slack(i) > comp_target) continue;
        double norm = 0;
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k) {
            int j = p.A.indices[k];
            if (p.lower[j] != p.upper[j]) norm += std::abs(p.A.values[k]);
        }
        if (norm > 0 && std::isfinite(norm)) row_factor[i] = 1 / norm;
    }
    Vector norm_squared(p.Q.rows, 0);
    std::vector<int> columns;
    for (int j = 0; j < at.rows; ++j) {
        if (x[j] - p.lower[j] <= target && p.upper[j] - x[j] <= target) continue;
        for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k) {
            double entry = at.values[k] * row_factor[at.indices[k]];
            norm_squared[j] += entry * entry;
        }
        if (norm_squared[j] > 0 && std::isfinite(norm_squared[j])) columns.push_back(j);
    }
    if (columns.empty()) return false;
    const int* __restrict__ at_off = at.offsets.data();
    const int* __restrict__ at_idx = at.indices.data();
    const double* __restrict__ at_val = at.values.data();
    const double* __restrict__ rf = row_factor.data();
    double* __restrict__ tr = trial.data();
    const int eq = p.equalities;
    const double relax = active_fit ? 1.5 : 1.0;
    const bool check_active = active_fit && s.active_set_fit && eq < p.A.rows;
    for (int sweep = 0; sweep < limit; ++sweep) {
        if (!budget.take_pass(1)) break;
        ++sweeps;
        for (std::size_t index = 0; index < columns.size(); ++index) {
            const int j = columns[sweep % 2 == 0 ? index : columns.size() - 1 - index];
            const int begin = at_off[j], end = at_off[j + 1];
            double gradient = qx[j] + p.c[j];
            for (int k = begin; k < end; ++k) gradient += at_val[k] * tr[at_idx[k]];
            // If a bound is farther than target, it cannot absorb a gradient
            // pointing towards it. Project lambda onto that signed half-space.
            double error = 0;
            if (x[j] - p.lower[j] > target && gradient > margin)
                error = gradient - margin;
            else if (p.upper[j] - x[j] > target && gradient < -margin)
                error = gradient + margin;
            if (error == 0) continue;
            double denominator = norm_squared[j];
            if (check_active) {
                // A multiplier on its sign bound cannot move in the positive
                // direction. Exclude it from the correction's squared norm.
                denominator = 0;
                for (int k = begin; k < end; ++k) {
                    const int i = at_idx[k];
                    const double val = at_val[k];
                    if (i >= eq && tr[i] == 0 && error * val < 0) continue;
                    const double entry = val * rf[i];
                    denominator += entry * entry;
                }
                if (!(denominator > 0)) continue;
            }
            const double step = relax * error / denominator;
            double finite_acc = 0;
            for (int k = begin; k < end; ++k) {
                const int i = at_idx[k];
                const double f = rf[i];
                double t = tr[i] - step * (at_val[k] * f) * f;
                finite_acc += t;
                if (i >= eq && t > 0 && t < infinity) t = 0;
                tr[i] = t;
            }
            if (!std::isfinite(finite_acc)) {
                for (int k = begin; k < end; ++k)
                    if (!std::isfinite(tr[at_idx[k]])) return false;
            }
        }
        // Verify at powers of two, at the requested cap and before the last
        // available verification pass. Each check uses a fresh full A'lambda.
        int done = sweep + 1;
        if ((done & (done - 1)) && done < limit && budget.passes + 2 <= budget.pass_limit) continue;
        if (verify()) return true;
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
                            Budget& budget, std::int64_t& sweeps, Residuals& checked, Result* shared,
                            const CachedProducts* cached) {
    return project_multipliers(p, x, lambda, s, budget, sweeps, checked, true, infinity, shared, cached);
}

bool try_equality_face_start(const Problem& p, const Settings& s, Budget& budget, std::int64_t& iterations,
                             Start& accepted, Residuals& checked) {
    if (!s.equality_face_polish_steps || !p.equalities || p.equalities != p.A.rows || !budget.available())
        return false;
    int row = -1;
    for (int i = 0; i < p.A.rows; ++i) {
        if (p.b[i] == 0) continue;
        if (row >= 0) return false;
        row = i;
    }
    if (row < 0) return false;
    double row_norm = 0;
    for (int k = p.A.offsets[row]; k < p.A.offsets[row + 1]; ++k) row_norm += std::abs(p.A.values[k]);
    if (!(row_norm > 0) || !std::isfinite(row_norm)) return false;

    // This is the minimum infinity-norm displacement satisfying the one
    // violated equality at zero. Other rows can rule it out in the full test.
    Start trial{Vector(p.Q.rows, 0), Vector(p.A.rows, 0)};
    double extent = p.b[row] / row_norm;
    for (int k = p.A.offsets[row]; k < p.A.offsets[row + 1]; ++k)
        if (p.A.values[k] != 0) trial.x[p.A.indices[k]] = std::copysign(1.0, p.A.values[k]) * extent;
    for (int j = 0; j < p.Q.rows; ++j)
        if (!std::isfinite(trial.x[j]) || trial.x[j] < p.lower[j] || trial.x[j] > p.upper[j]) return false;
    if (!fit_equality_face_multipliers(p, trial.x, trial.lambda, s, budget, iterations, checked))
        return false;
    accepted = std::move(trial);
    return true;
}
} // namespace pdnqp
