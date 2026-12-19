#pragma once
#include "equality_polish.hpp"
#include "polish.hpp"
#include "budget.hpp"
#include "residuals.hpp"

namespace pdnqp {
// In original coordinates, an empty column of A permits a box-coordinate
// move without changing any equality. Only spend work on coordinates that
// already violate the original projected-stationarity target.
inline bool polish_equality_face(const Problem& p, Vector& x, Vector& lambda, const Settings& s,
                                 Budget& budget, std::int64_t& lsqr_iterations, Residuals& checked) {
    if (s.equality_face_polish_steps <= 0 || p.equalities == 0 || p.equalities != p.A.rows) return false;
    if (!budget.take_pass()) return false;
    const auto ax = p.A.multiply(x), original_qx = p.Q.multiply(x);
    const auto initial =
        residuals_from_products(p, x, lambda, ax, original_qx, budget.audit_transpose(p).multiply(lambda));
    if (!std::isfinite(initial.stationarity) || initial.primal > s.target(initial.primal_scale)) return false;
    const double tolerance = s.target(initial.dual_scale);
    std::vector<bool> coupled(x.size(), false);
    for (int j : p.A.indices) coupled[j] = true;
    Vector candidate = x, qx = original_qx;
    bool moved = false;
    for (int sweep = 0; sweep < std::min(8, s.equality_face_polish_steps); ++sweep) {
        if (!budget.take_pass()) return false;
        bool changed = false;
        for (int j = 0; j < p.Q.rows; ++j) {
            if (coupled[j]) continue;
            const double value = candidate[j], gradient = qx[j] + p.c[j];
            const double projected = std::clamp(value - gradient, p.lower[j], p.upper[j]);
            if (std::abs(value - projected) <= tolerance) continue;
            double diagonal = 0;
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
                if (p.Q.indices[k] == j) diagonal = p.Q.values[k];
            double next = value, decrease = 0;
            if (diagonal > 0) {
                next = std::clamp(value - gradient / diagonal, p.lower[j], p.upper[j]);
                const double step = next - value;
                decrease = step * (gradient + 0.5 * diagonal * step);
            } else {
                // On a concave or linear coordinate, the minimum on a finite box
                // lies at one of the endpoints; compare both to escape saddles.
                for (double bound : {p.lower[j], p.upper[j]}) {
                    if (!std::isfinite(bound)) continue;
                    const double step = bound - value;
                    const double candidate_decrease = step * (gradient + 0.5 * diagonal * step);
                    if (std::isfinite(candidate_decrease) && candidate_decrease < decrease) {
                        next = bound;
                        decrease = candidate_decrease;
                    }
                }
            }
            if (!std::isfinite(next) || !std::isfinite(decrease) || decrease >= 0) continue;
            const double step = next - value;
            candidate[j] = next;
            changed = moved = true;
            // Q is symmetric. Its j-th CSR row supplies the changed column.
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
                qx[p.Q.indices[k]] += step * p.Q.values[k];
        }
        if (!changed) break;
    }
    if (moved) {
        if (!budget.take_pass()) return false;
        qx = p.Q.multiply(candidate);
        // Check the full quadratic difference, independent of the incremental
        // gradient updates and without subtracting two large objective values.
        const long double difference = quadratic_change(p, x, candidate, original_qx, qx);
        if (!std::isfinite(difference) || difference > 0) return false;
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
