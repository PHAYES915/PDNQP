#include "polish.hpp"
#include "equality_polish.hpp"
#include "residuals.hpp"
#include <numeric>

namespace pdnqp {
namespace {
double length(const Vector& v) {
    double sum = 0;
    for (double value : v)
        sum += value * value;
    return std::sqrt(sum);
}

// MINRES on a symmetrically scaled active face. The Lanczos column has three
// nonzeros. Two previous Givens rotations and one new rotation suffice to
// update the correction. Verification always uses the original equations.
template <class Multiply, class Verify>
bool minres(Vector v, int limit, Budget& budget, std::int64_t& iterations,
            Multiply multiply, Verify verify) {
    const double initial = length(v);
    if (!std::isfinite(initial))
        return false;
    Vector delta(v.size(), 0);
    if (!initial)
        return verify(delta);
    for (double& value : v)
        value /= initial;
    Vector previous(v.size()), old_direction(v.size()), direction(v.size()), work(v.size());
    double beta = 0, rhs = initial;
    double c0 = 1, c1 = 1, s0 = 0, s1 = 0;
    for (int k = 0; k < limit; ++k) {
        if (budget.expired() || budget.passes + 2 > budget.pass_limit)
            break;
        ++budget.passes;
        ++iterations;
        multiply(v, work);
        for (std::size_t j = 0; j < v.size(); ++j)
            work[j] -= beta * previous[j];
        const double alpha = std::inner_product(v.begin(), v.end(), work.begin(), 0.0);
        for (std::size_t j = 0; j < v.size(); ++j)
            work[j] -= alpha * v[j];
        const double next_beta = length(work);
        const double first = s0 * beta;
        const double second = c1 * c0 * beta + s1 * alpha;
        const double diagonal = c1 * alpha - s1 * c0 * beta;
        const double pivot = std::hypot(diagonal, next_beta);
        if (!(pivot > 0) || !std::isfinite(pivot))
            return k && verify(delta);
        c0 = c1;
        s0 = s1;
        c1 = diagonal / pivot;
        s1 = next_beta / pivot;
        for (std::size_t j = 0; j < v.size(); ++j) {
            const double d = (v[j] - first * old_direction[j] - second * direction[j]) / pivot;
            old_direction[j] = direction[j];
            direction[j] = d;
            delta[j] += (c1 * rhs) * d;
        }
        rhs *= -s1;
        const bool last = next_beta == 0 || k + 1 == limit || budget.passes + 2 > budget.pass_limit;
        if ((last || !(k & (k + 1)) || std::abs(rhs) < 1e-12 * initial) && verify(delta))
            return true;
        if (last)
            break;
        beta = next_beta;
        previous.swap(v);
        for (std::size_t j = 0; j < v.size(); ++j)
            v[j] = work[j] / beta;
    }
    return false;
}
} // namespace

bool polish_active_face(const Problem& p, Start& trial, const Settings& s, Budget& budget,
                        std::int64_t& iterations, Residuals& checked) {
    const int n = p.Q.rows, m = p.A.rows;
    if (!m || !s.joint_polish_steps || budget.expired() || budget.passes + 4 > budget.pass_limit)
        return false;
    const auto& at = budget.audit_transpose(p);
    ++budget.passes;
    const auto ax = p.A.multiply(trial.x), qx = p.Q.multiply(trial.x), atl = at.multiply(trial.lambda);
    const auto initial = residuals_from_products(p, trial.x, trial.lambda, ax, qx, atl);
    const double pt = s.abs_tol + s.rel_tol * initial.primal_scale;
    const double dt = s.abs_tol + s.rel_tol * initial.dual_scale;
    const double ct = s.abs_tol + s.rel_tol;
    if (!std::isfinite(initial.primal) || !std::isfinite(initial.stationarity) ||
        !std::isfinite(pt) || !std::isfinite(dt))
        return false;
    auto relative_slack = [&](int i, double value) {
        return (value - p.b[i]) / std::max({1.0, std::abs(value), std::abs(p.b[i])});
    };
    Start base = trial;
    Vector dx(n), dl(m), sx(n), sl(m);
    for (int j = 0; j < n; ++j) {
        const double g = qx[j] + p.c[j] + atl[j];
        const double tol = ct * std::max(1.0, std::abs(base.x[j]));
        if (p.lower[j] == p.upper[j] || (base.x[j] - p.lower[j] <= tol && g >= 0))
            base.x[j] = p.lower[j];
        else if (p.upper[j] - base.x[j] <= tol && g <= 0)
            base.x[j] = p.upper[j];
        else
            sx[j] = 1;
    }
    for (int i = 0; i < m; ++i) {
        if (i < p.equalities || relative_slack(i, ax[i]) <= ct)
            sl[i] = 1;
        else
            base.lambda[i] = 0;
    }
    // Diagonal congruence preserves symmetry. Zero weights eliminate fixed
    // columns and inactive rows without forming a sparse saddle matrix.
    for (int j = 0; j < n; ++j) {
        if (!sx[j])
            continue;
        double norm = 0;
        for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
            if (sx[p.Q.indices[k]])
                norm = std::max(norm, std::abs(p.Q.values[k]));
        for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k)
            if (sl[at.indices[k]])
                norm = std::max(norm, std::abs(at.values[k]));
        sx[j] = 1 / std::sqrt(std::max(1e-12, norm));
    }
    for (int i = 0; i < m; ++i) {
        if (!sl[i])
            continue;
        double norm = 0;
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k)
            norm = std::max(norm, std::abs(p.A.values[k]) * sx[p.A.indices[k]]);
        sl[i] = norm > 0 ? 1 / std::max(1e-12, norm) : 0;
    }

    if (budget.expired())
        return false;
    ++budget.passes;
    const auto ab = p.A.multiply(base.x), qb = p.Q.multiply(base.x), atb = at.multiply(base.lambda);
    Vector rhs(std::size_t(n) + m);
    for (int j = 0; j < n; ++j)
        rhs[j] = -sx[j] * (qb[j] + p.c[j] + atb[j]);
    for (int i = 0; i < m; ++i)
        rhs[n + i] = sl[i] * (p.b[i] - ab[i]);

    auto multiply = [&](const Vector& v, Vector& out) {
        for (int j = 0; j < n; ++j)
            dx[j] = sx[j] * v[j];
        for (int i = 0; i < m; ++i)
            dl[i] = sl[i] * v[n + i];
        const auto qd = p.Q.multiply(dx), ad = p.A.multiply(dx), atd = at.multiply(dl);
        for (int j = 0; j < n; ++j)
            out[j] = sx[j] * (qd[j] + atd[j]);
        for (int i = 0; i < m; ++i)
            out[n + i] = sl[i] * ad[i] - 1e-10 * v[n + i];
    };
    auto verify = [&](const Vector& delta) {
        if (budget.expired() || budget.passes + 1 > budget.pass_limit)
            return false;
        ++budget.passes;
        Start candidate = base;
        for (int j = 0; j < n; ++j) {
            const double value = base.x[j] + sx[j] * delta[j];
            if (!std::isfinite(value))
                return false;
            candidate.x[j] = std::clamp(value, p.lower[j], p.upper[j]);
        }
        for (int i = 0; i < m; ++i) {
            const double value = base.lambda[i] + sl[i] * delta[n + i];
            if (!std::isfinite(value))
                return false;
            candidate.lambda[i] = i < p.equalities ? value : std::min(0.0, value);
        }
        auto image = p.A.multiply(candidate.x);
        for (int i = p.equalities; i < m; ++i)
            if (std::min(-candidate.lambda[i], relative_slack(i, image[i])) > ct)
                return false;
        const auto q = p.Q.multiply(candidate.x);
        auto r = residuals_from_products(p, candidate.x, candidate.lambda, image, q, at.multiply(candidate.lambda));
        if (!r.passes(s.abs_tol, s.rel_tol) || r.primal > pt || r.stationarity > dt)
            return false;
        // Avoid exchanging a feasible nonconvex point for a worse stationary point.
        if (initial.primal <= pt) {
            long double change = 0;
            for (int j = 0; j < n; ++j)
                change += (static_cast<long double>(candidate.x[j]) - trial.x[j]) *
                          (p.c[j] + 0.5L * q[j] + 0.5L * qx[j]);
            if (!(change <= 0))
                return false;
        }
        if (budget.expired())
            return false;
        trial = std::move(candidate);
        checked = r;
        return true;
    };
    return minres(std::move(rhs), s.joint_polish_steps, budget, iterations, multiply, verify);
}
// All stages operate on the same full-space copy. A failed stage leaves it
// unchanged. The original AL iterate is replaced only on verified success.
EqualityAcceptance try_corrections(const Problem& p, Start& trial, const Settings& s, Budget& budget, Result& r,
                                   OuterSample* trace, double dual_ratio, bool fit, bool joint, bool restore,
                                   bool shared) {
    if (fit && budget.passes + 2 <= budget.pass_limit && !budget.expired()) {
        HostTimer timer{r.host_fit_seconds};
        Settings settings = s;
        if (dual_ratio > s.multiplier_fit_ratio)
            settings.multiplier_fit_sweeps = 0;
        const auto before = r.multiplier_fit_sweeps;
        r.multiplier_fit_attempts += settings.multiplier_fit_sweeps > 0;
        const bool fitted = fit_active_multipliers(p, trial.x, trial.lambda, settings, budget,
                                                    r.multiplier_fit_sweeps, r.residuals, shared ? &r : nullptr);
        r.fit_sweep_attempts += r.multiplier_fit_sweeps > before;
        if (trace) {
            trace->fit_ratio_at_attempt = dual_ratio;
            trace->fit_success = fitted;
        }
        if (fitted)
            return r.slack_multipliers_repaired ? EqualityAcceptance::slack_repair : EqualityAcceptance::multiplier_fit;
    }
    if (joint && budget.passes + 4 <= budget.pass_limit && !budget.expired()) {
        HostTimer timer{r.host_joint_seconds};
        ++r.joint_polish_attempts;
        if (polish_active_face(p, trial, s, budget, r.joint_polish_iterations, r.residuals))
            return EqualityAcceptance::joint_polish;
    }
    if (restore && budget.passes + 4 <= budget.pass_limit && !budget.expired()) {
        HostTimer timer{r.host_restore_seconds};
        const auto before = r.restoration_fit_sweeps;
        ++r.feasibility_attempts;
        if (restore_equalities(p, trial, s, budget, r.feasibility_sweeps, r.residuals, &r))
            return r.restoration_fit_sweeps > before ? EqualityAcceptance::restoration_refit
                                                    : EqualityAcceptance::feasibility_polish;
    }
    return EqualityAcceptance::none;
}
} // namespace pdnqp
