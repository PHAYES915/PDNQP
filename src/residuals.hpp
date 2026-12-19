#pragma once
#include "execution.hpp"

namespace pdnqp {
PD_HD inline double relative_slack(double image, double rhs) {
    const double scale = maximum(1, maximum(absolute(image), absolute(rhs)));
    const double difference = image - rhs;
    return finite(difference) ? difference / scale : image / scale - rhs / scale;
}

// Reuse work vectors for repeated products. The input and output must be distinct.
inline void multiply_into(const SparseMatrix& a, const Vector& x, Vector& out) {
    out.resize(a.rows);
    for (int i = 0; i < a.rows; ++i) {
        double sum = 0;
        for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k) sum += a.values[k] * x[a.indices[k]];
        out[i] = sum;
    }
}

// Use the same Section 4.1 check when several multiplier candidates share x, Ax and Qx.
Residuals residuals_from_products(const Problem&, const Vector& x, const Vector& lambda, const Vector& ax,
                                  const Vector& qx, const Vector& atl);
} // namespace pdnqp
