#pragma once
#include "execution.hpp"
#include "residuals.hpp"

namespace pdnqp {

struct OuterPoint {
    int variables, rows, equalities;
    double shift;
    const double *x, *lambda, *ax, *qx, *atl, *c, *b, *lower, *upper;
    const double *center, *split_residual;
    const int* active;

    // Section 3.2.2, (14)-(16). The outer controller uses scaled coordinates.
    PD_HD Maxima<8> operator()(int i) const {
        double primal = 0, primal_scale = 1, dual = 0, dual_scale = 1, proximal = 0;
        double split = 0, active_split = 0, complementarity = 0;
        if (i < rows) {
            double slack = ax[i] - b[i];
            primal = i < equalities ? absolute(slack) : maximum(0, -slack);
            primal_scale = maximum(1, maximum(absolute(ax[i]), absolute(b[i])));
            split = absolute(split_residual[i]);
            active_split = active[i] ? split : 0;
            // A slack inequality can retain a multiplier after an inexact solve.
            if (!finite(lambda[i]))
                complementarity = infinity;
            else if (i >= equalities && slack > 0 && lambda[i] < 0)
                complementarity = minimum(-lambda[i], relative_slack(ax[i], b[i]));
        }
        if (i < variables) {
            dual = absolute(x[i] - clip(x[i] - qx[i] - c[i] - atl[i], lower[i], upper[i]));
            dual_scale = maximum(1, maximum(absolute(qx[i]), maximum(absolute(c[i]), absolute(atl[i]))));
            proximal = shift * absolute(x[i] - center[i]);
        }
        return {{primal, primal_scale, dual, dual_scale, proximal, split, active_split, complementarity}};
    }
};

struct OriginalCoordinates {
    const double *column, *inverse_row, *inverse_gradient, *c, *b, *lower, *upper;
    const double *fixed_gradient, *fixed_image;
    double linear_cost_norm;
    double cost_scale_for_complementarity = 0;
    bool original_only = false;

    PD_HD double row_image(double scaled_ax, int i) const {
        return scaled_ax * inverse_row[i] + (fixed_image ? fixed_image[i] : 0);
    }

    // Section 4.1. Reuse Ax, Qx and A'lambda by undoing the maps in (12).
    // Fixed columns contribute a constant to each row and free gradient.
    // The missing fixed gradient rows can only increase the dual scale.
    PD_HD Maxima<4> residuals(const OuterPoint& point, int i) const {
        double primal = 0, primal_scale = 1, dual = 0, dual_scale = linear_cost_norm;
        if (i < point.rows) {
            double ax = row_image(point.ax[i], i);
            double slack = ax - b[i];
            primal = i < point.equalities ? absolute(slack) : maximum(0, -slack);
            primal_scale = finite(ax) ? maximum(1, maximum(absolute(ax), absolute(b[i]))) : infinity;
        }
        if (i < point.variables) {
            double x = column[i] * point.x[i];
            double qx = point.qx[i] * inverse_gradient[i];
            if (fixed_gradient) qx += fixed_gradient[i];
            double atl = point.atl[i] * inverse_gradient[i];
            primal = maximum(primal, maximum(lower[i] - x, x - upper[i]));
            dual = absolute(x - clip(x - qx - c[i] - atl, lower[i], upper[i]));
            dual_scale = finite(x) && finite(qx) && finite(atl)
                             ? maximum(dual_scale, maximum(absolute(qx), absolute(atl)))
                             : infinity;
        }
        return {{primal, primal_scale, dual, dual_scale}};
    }
};

struct OuterAndOriginalResiduals {
    OuterPoint point;
    OriginalCoordinates coordinates;

    PD_HD Maxima<12> operator()(int i) const {
        auto scaled = point(i);
        auto original = coordinates.residuals(point, i);
        // Scaling can hide either original slack or multiplier magnitude.
        if (coordinates.cost_scale_for_complementarity > 0 && i >= point.equalities && i < point.rows) {
            double ax = coordinates.row_image(point.ax[i], i);
            double lambda =
                (point.lambda[i] / coordinates.inverse_row[i]) / coordinates.cost_scale_for_complementarity;
            const double term = finite(ax) && finite(lambda)
                                    ? minimum(-lambda, relative_slack(ax, coordinates.b[i]))
                                    : infinity;
            scaled.v[7] = maximum(coordinates.original_only ? 0 : scaled.v[7], term);
        }
        return {{scaled.v[0], scaled.v[1], scaled.v[2], scaled.v[3], scaled.v[4], scaled.v[5], scaled.v[6],
                 scaled.v[7], original.v[0], original.v[1], original.v[2], original.v[3]}};
    }
};

// The original-coordinate guards share the same reduction and exactly one
// scalar download with the scaled KKT checks.
template <class B>
Maxima<8> measure_outer(B& device, const OuterPoint& point, const OriginalCoordinates& coordinates,
                        Maxima<8>* scaled, Maxima<12>* combined, Residuals& reconstructed) {
    const int size = std::max(point.rows, point.variables);
    if (!combined) {
        device.reduce(size, scaled, point);
        return read_scalar(device, scaled);
    }
    device.reduce(size, combined, OuterAndOriginalResiduals{point, coordinates});
    auto both = read_scalar(device, combined);
    reconstructed = {both.v[8], both.v[10], both.v[9], both.v[11]};
    Maxima<8> norms;
    std::copy_n(both.v, 8, norms.v);
    return norms;
}
} // namespace pdnqp
