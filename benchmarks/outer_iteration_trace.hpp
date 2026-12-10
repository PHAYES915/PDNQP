#pragma once

// CPU-only observer for outer_iteration_probe.py. The production build does
// not include this header. Coordinates and thresholds match the owning solve.
#include "inner_solver.hpp"
#include "adaptive_penalty.hpp"
#include "outer_residuals.hpp"
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace pdnqp {
struct OuterIterationTrace {
    std::ofstream rows;
    std::string mode = "baseline";
    int starts = 0, continuations = 0, completed = 0, center_moves = 0, penalty_changes = 0;

    OuterIterationTrace() {
        if (auto value = std::getenv("PDNQP_OUTER_PROBE_MODE"))
            mode = value;
        auto path = std::getenv("PDNQP_OUTER_TRACE");
        if (!path)
            throw std::runtime_error("set PDNQP_OUTER_TRACE to a new trace file path");
        rows.exceptions(std::ios::failbit | std::ios::badbit);
        rows.open(path);
        rows << std::setprecision(14)
             << "update,call,passes,accepted_inner,inner_abs,primal,stationarity,complementarity,"
                "scaled_primal,center_gate,regularized_stationarity,worst_row,worst_row_sigma,"
                "worst_row_share,center_moves_before,penalty_changes_before,inner_rel,effective_abs,effective_rel,"
                "eligible_rows,rows_receiving_base_growth\n";
    }

    void observe(const OuterPoint& point, const Problem& model, const Vector& column, const Vector& row,
                 double cost_scale, const double* sigma, const Residuals& original, const Residuals& scaled,
                 const Maxima<8>& norms, const Settings& s, double center_abs, double center_rel,
                 double inner_abs, double inner_rel, double feasibility_floor, const double* old_residual,
                 bool have_previous, int call, const Budget& budget) {
        ++completed;
        const double primal_target = s.abs_tol + s.rel_tol * original.primal_scale;
        const double dual_target = s.abs_tol + s.rel_tol * original.dual_scale;
        double regularized = 0;
        for (int j = 0; j < point.variables; ++j) {
            double x = point.x[j] * column[j];
            double gradient = point.qx[j] + point.c[j] + point.atl[j];
            gradient += point.shift * (point.x[j] - point.center[j]);
            gradient /= cost_scale * column[j];
            double projected = x - clip(x - gradient, model.lower[j], model.upper[j]);
            regularized = std::max(regularized, std::abs(projected));
        }
        int worst_row = -1;
        int eligible_rows = 0, growing_rows = 0;
        double normalizer = norms.v[5];
        if (norms.v[6] > 0 && s.penalty_growth * norms.v[6] <= normalizer)
            normalizer = norms.v[6];
        const bool penalty_gate = have_previous && normalizer > 0 &&
            scaled.primal > s.abs_tol + s.rel_tol * scaled.primal_scale;
        double worst_violation = 0, worst_sigma = 0, share = 0;
        for (int i = 0; i < point.rows; ++i) {
            double magnitude = std::abs(point.split_residual[i]);
            if (penalty_gate && point.active[i] && magnitude > s.penalty_threshold * std::abs(old_residual[i])) {
                ++eligible_rows;
                growing_rows += increased_penalty(sigma[i], magnitude, normalizer, s.penalty_growth,
                                                  s.penalty_cap, s.uniform_penalty_growth != 0) > sigma[i];
            }
            double difference = (point.ax[i] - point.b[i]) / row[i];
            double violation = i < point.equalities ? std::abs(difference) : std::max(0.0, -difference);
            if (violation > worst_violation) {
                worst_violation = violation;
                worst_row = i;
            }
        }
        if (worst_row >= 0) {
            worst_sigma = sigma[worst_row];
            if (normalizer > 0)
                share = std::abs(point.split_residual[worst_row]) / normalizer;
        }
        rows << completed << ',' << call << ',' << budget.passes << ',' << budget.accepted << ',' << inner_abs
             << ',' << original.primal / primal_target << ',' << original.stationarity / dual_target
             << ',' << norms.v[7] / (s.abs_tol + s.rel_tol)
             << ',' << scaled.primal / (s.abs_tol + s.rel_tol * scaled.primal_scale)
             << ',' << scaled.primal / (center_abs + center_rel * scaled.primal_scale)
             << ',' << regularized / dual_target << ',' << worst_row << ',' << worst_sigma << ',' << share
             << ',' << center_moves << ',' << penalty_changes << ',' << inner_rel
             << ',' << std::max(inner_abs, std::min(s.inner_abs, feasibility_floor))
             << ',' << std::max(inner_rel, std::min(s.inner_rel, feasibility_floor))
             << ',' << eligible_rows << ',' << growing_rows << '\n';
    }
};
} // namespace pdnqp
