#pragma once
#include "equality_polish.hpp"
#include "inner_solver.hpp"
#include "residuals.hpp"

namespace pdnqp {
// In original coordinates, an empty column of A permits a box-coordinate
// move without changing any equality. Only spend work on coordinates that
// already violate the original projected-stationarity target.
inline bool polish_equality_face(const Problem& p, Vector& x, Vector& lambda, const Settings& s,
                                 Budget& budget, std::int64_t& lsqr_iterations, Residuals& checked) {
    if (s.equality_face_polish_steps <= 0 || p.equalities == 0 || p.equalities != p.A.rows)
        return false;
    auto take_pass = [&] {
        if (budget.expired() || budget.passes + 1 > budget.pass_limit)
            return false;
        ++budget.passes;
        return true;
    };
    if (!take_pass())
        return false;
    const auto ax = p.A.multiply(x), original_qx = p.Q.multiply(x);
    const auto initial = residuals_from_products(p, x, lambda, ax, original_qx, budget.audit_transpose(p).multiply(lambda));
    if (!std::isfinite(initial.stationarity) || initial.primal > s.abs_tol + s.rel_tol * initial.primal_scale)
        return false;
    const double tolerance = s.abs_tol + s.rel_tol * initial.dual_scale;
    std::vector<bool> coupled(x.size(), false);
    for (int j : p.A.indices)
        coupled[j] = true;
    Vector candidate = x, qx = original_qx;
    bool moved = false;
    for (int sweep = 0; sweep < std::min(8, s.equality_face_polish_steps); ++sweep) {
        if (!take_pass())
            return false;
        bool changed = false;
        for (int j = 0; j < p.Q.rows; ++j) {
            if (coupled[j])
                continue;
            const double value = candidate[j], gradient = qx[j] + p.c[j];
            const double projected = std::clamp(value - gradient, p.lower[j], p.upper[j]);
            if (std::abs(value - projected) <= tolerance)
                continue;
            double diagonal = 0;
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
                if (p.Q.indices[k] == j)
                    diagonal = p.Q.values[k];
            // On a concave or linear coordinate, move downhill only when
            // the corresponding box endpoint is finite.
            double next = gradient > 0 ? p.lower[j] : p.upper[j];
            if (diagonal > 0)
                next = std::clamp(value - gradient / diagonal, p.lower[j], p.upper[j]);
            const double step = next - value;
            const double decrease = step * (gradient + 0.5 * diagonal * step);
            if (!std::isfinite(next) || !std::isfinite(decrease) || decrease >= 0)
                continue;
            candidate[j] = next;
            changed = moved = true;
            // Q is symmetric. Its j-th CSR row supplies the changed column.
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
                qx[p.Q.indices[k]] += step * p.Q.values[k];
        }
        if (!changed)
            break;
    }
    if (moved) {
        if (!take_pass())
            return false;
        qx = p.Q.multiply(candidate);
        // Check the full quadratic difference, independent of the incremental
        // gradient updates and without subtracting two large objective values.
        long double difference = 0;
        for (std::size_t j = 0; j < x.size(); ++j) {
            if (candidate[j] != x[j])
                difference += (static_cast<long double>(candidate[j]) - x[j]) *
                              (p.c[j] + 0.5L * original_qx[j] + 0.5L * qx[j]);
        }
        if (!std::isfinite(difference) || difference > 0)
            return false;
    }
    Vector multipliers = lambda;
    Residuals verified;
    if (!fit_equality_face_multipliers(p, candidate, multipliers, s, budget, lsqr_iterations, verified) ||
        verified.stationarity > tolerance || budget.expired())
        return false;
    x.swap(candidate);
    lambda.swap(multipliers);
    checked = verified;
    return true;
}
} // namespace pdnqp
