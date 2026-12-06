#pragma once
#include "pdnqp/solver.hpp"

namespace pdnqp {
// Use the same Section 4.1 check when several multiplier candidates share x, Ax and Qx.
Residuals residuals_from_products(const Problem&, const Vector& x, const Vector& lambda,
                                  const Vector& ax, const Vector& qx, const Vector& atl);
} // namespace pdnqp
