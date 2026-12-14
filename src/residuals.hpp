#pragma once
#include "pdnqp/solver.hpp"
#include <algorithm>
#include <cmath>

namespace pdnqp {
inline double relative_slack(double image, double rhs) {
    return (image - rhs) / std::max({1.0, std::abs(image), std::abs(rhs)});
}

// Use the same Section 4.1 check when several multiplier candidates share x, Ax and Qx.
Residuals residuals_from_products(const Problem&, const Vector& x, const Vector& lambda, const Vector& ax,
                                  const Vector& qx, const Vector& atl);
} // namespace pdnqp
