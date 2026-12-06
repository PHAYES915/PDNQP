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

// LSQR (Paige and Saunders, 1982), started at zero. T has one normalized
// stationarity equation per unbounded variable that the multipliers can affect.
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
} // namespace

EqualityAcceptance audit_equality_point(const Problem& p, const Vector& x, Vector& lambda,
                                        const Settings& s, Budget& budget, std::int64_t& iterations) {
    if (!p.equalities || p.equalities != p.A.rows || !take_pass(budget))
        return EqualityAcceptance::none;
    const auto at = p.A.transpose();
    const auto ax = p.A.multiply(x), qx = p.Q.multiply(x), atl = at.multiply(lambda);
    auto r = residuals_from_products(p, x, lambda, ax, qx, atl);
    if (budget.expired())
        return EqualityAcceptance::none;
    if (r.passes(s.abs_tol, s.rel_tol))
        return EqualityAcceptance::original_point;
    if (!s.equality_dual_polish_steps || r.primal > s.abs_tol + s.rel_tol * r.primal_scale ||
        !std::isfinite(r.stationarity))
        return EqualityAcceptance::none;

    // Hold x fixed. Solve T delta = -(Qx+c+A'lambda)_free / ||A_:j||_2.
    // A bounded coordinate may acquire a projected residual even though it
    // contributed no equation here. Every trial is checked on ALL coordinates.
    SparseMatrix T{0, p.A.rows, {0}, {}, {}};
    Vector rhs;
    for (int j = 0; j < at.rows; ++j) {
        int first = at.offsets[j], end = at.offsets[j + 1];
        if (std::isfinite(p.lower[j]) || std::isfinite(p.upper[j]) || first == end)
            continue;
        double norm = 0;
        for (int k = first; k < end; ++k)
            norm = std::hypot(norm, at.values[k]);
        if (!(norm > 0) || !std::isfinite(norm))
            continue;
        const double scale = std::max(norm, 1e-12);
        for (int k = first; k < end; ++k) {
            T.indices.push_back(at.indices[k]);
            T.values.push_back(at.values[k] / scale);
        }
        T.offsets.push_back(int(T.values.size()));
        ++T.rows;
        rhs.push_back(-(qx[j] + p.c[j] + atl[j]) / scale);
    }
    auto step = multiplier_step(T, std::move(rhs), s.equality_dual_polish_steps, budget, iterations);
    if (step.empty())
        return EqualityAcceptance::none;
    Vector trial(lambda.size());
    for (double fraction : {0.5, 1.0, 0.25}) {
        if (!take_pass(budget))
            break;
        for (std::size_t i = 0; i < trial.size(); ++i)
            trial[i] = lambda[i] + fraction * step[i];
        auto checked = residuals_from_products(p, x, trial, ax, qx, at.multiply(trial));
        if (checked.passes(s.abs_tol, s.rel_tol) && !budget.expired()) {
            lambda.swap(trial);
            return EqualityAcceptance::polished_multipliers;
        }
    }
    return EqualityAcceptance::none;
}
} // namespace pdnqp
