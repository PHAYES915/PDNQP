#include "scaling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace pdnqp {
namespace {
double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}
double ruiz_factor(double norm) {
    return norm > 0 ? 1 / std::sqrt(norm) : 1;
}

// Sturm counts give the leftmost eigenvalue of the small Lanczos tridiagonal
// without forming eigenvectors or factoring the sparse problem matrix.
double leftmost_ritz(const Vector& diagonal, const Vector& off, double radius) {
    double left = -radius, right = radius;
    for (int iteration = 0; iteration < 64; ++iteration) {
        double middle = 0.5 * left + 0.5 * right, pivot = diagonal[0] - middle;
        bool below = pivot <= 0;
        for (std::size_t i = 1; i < diagonal.size() && !below; ++i) {
            pivot = diagonal[i] - middle - off[i - 1] * off[i - 1] / pivot;
            below = pivot <= 0;
        }
        if (below)
            right = middle;
        else
            left = middle;
    }
    return right;
}

double proximal_shift(const SparseMatrix& Q, const Settings& s) {
    double norm = 0, lower_bound = infinity;
    int widest_row = 0;
    for (int i = 0; i < Q.rows; ++i) {
        double diagonal = 0, off = 0;
        for (int k = Q.offsets[i]; k < Q.offsets[i + 1]; ++k) {
            if (Q.indices[k] == i)
                diagonal = Q.values[k];
            else
                off += std::abs(Q.values[k]);
        }
        norm = std::max(norm, std::abs(diagonal) + off);
        lower_bound = std::min(lower_bound, diagonal - off);
        widest_row = std::max(widest_row, Q.offsets[i + 1] - Q.offsets[i]);
    }
    const double margin = s.gamma_margin * std::max(1.0, norm);
    if (norm == 0)
        return margin;
    if (s.certified_proximal_shift) {
        // Section 3.1.2, (11). A Ritz estimate can miss negative curvature.
        // Gershgorin bounds the entire spectrum. Allow for rounding in the
        // accumulated row sums, the subtraction, and the shifted diagonal.
        const double roundoff = 8 * std::numeric_limits<double>::epsilon() * (widest_row + 2.0) *
                                std::max(1.0, norm);
        return std::max(margin, roundoff) + std::max(0.0, -lower_bound);
    }
    std::mt19937_64 random(2026);
    Vector v(Q.rows), previous(Q.rows), diagonal, off;
    for (double& value : v)
        value = std::generate_canonical<double, 53>(random) - 0.5;
    double length = std::sqrt(dot(v, v));
    for (double& value : v)
        value /= length;
    double beta = 0, previous_ritz = infinity, estimate = lower_bound;
    const int limit = std::min(s.lanczos_steps, Q.rows);
    for (int t = 0; t < limit; ++t) {
        auto w = Q.multiply(v);
        for (int i = 0; i < Q.rows; ++i)
            w[i] -= beta * previous[i];
        double alpha = dot(v, w);
        diagonal.push_back(alpha);
        for (int i = 0; i < Q.rows; ++i)
            w[i] -= alpha * v[i];
        beta = std::sqrt(dot(w, w));
        if (beta <= 1e-14 * norm || t + 1 == limit || (t + 1) % 8 == 0) {
            double ritz = leftmost_ritz(diagonal, off, norm);
            if (beta <= 1e-14 * norm || t + 1 == Q.rows || ritz - lower_bound <= 1e-9 * norm ||
                std::abs(previous_ritz - ritz) <= 1e-8 * norm) {
                estimate = ritz;
                break;
            }
            previous_ritz = ritz;
        }
        if (t + 1 == limit)
            break;
        off.push_back(beta);
        previous.swap(v);
        for (int i = 0; i < Q.rows; ++i)
            v[i] = w[i] / beta;
    }
    // Section 3.1.2, (11), applied to the scaled Q. If the Lanczos budget
    // expires before stabilization, retain the Gershgorin lower bound. For
    // PSD inputs the positive floor extends the paper's indefinite-Q rule.
    return margin + std::max(0.0, -estimate);
}
} // namespace

ScaledProblem scale_problem(const Problem& original, const Vector& x0, const Settings& s) {
    ScaledProblem out{original, Vector(original.Q.rows, 1), Vector(original.A.rows, 1), 1, 0};
    auto& p = out.problem;
    auto& A = p.A;
    Vector row(A.rows), col(A.columns);
    // Section 3.1.3, (12). All row and column norms use the same pre-sweep A.
    for (int sweep = 0; sweep < s.ruiz_sweeps; ++sweep) {
        std::fill(row.begin(), row.end(), 0);
        std::fill(col.begin(), col.end(), 0);
        for (int i = 0; i < A.rows; ++i)
            for (int k = A.offsets[i]; k < A.offsets[i + 1]; ++k) {
                auto j = A.indices[k];
                row[i] = std::max(row[i], std::abs(A.values[k]));
                col[j] = std::max(col[j], std::abs(A.values[k]));
            }
        for (int j = 0; j < A.columns; ++j) {
            col[j] = ruiz_factor(col[j]);
            out.column[j] *= col[j];
        }
        for (int i = 0; i < A.rows; ++i) {
            row[i] = ruiz_factor(row[i]);
            out.row[i] *= row[i];
            for (int k = A.offsets[i]; k < A.offsets[i + 1]; ++k)
                A.values[k] *= row[i] * col[A.indices[k]];
        }
    }
    // QPALM Section 5.2 specifies the additional scalar left open in PDNQP.
    auto gradient = p.Q.multiply(x0);
    double size = 1;
    for (int i = 0; i < p.Q.rows; ++i)
        size = std::max(size, std::abs(out.column[i] * (gradient[i] + p.c[i])));
    if (s.curvature_objective_scaling) {
        // A small gradient at the start says little about the curvature of a
        // quadratic. Include the infinity norm after the Ruiz column map.
        for (int i = 0; i < p.Q.rows; ++i) {
            double row_sum = 0;
            for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1]; ++k)
                row_sum += std::abs(p.Q.values[k] * (out.column[i] * out.column[p.Q.indices[k]]));
            size = std::max(size, row_sum);
        }
        if (!std::isfinite(size))
            throw std::runtime_error("nonfinite objective scaling norm");
    }
    out.objective_scale = 1 / size;
    for (int i = 0; i < p.Q.rows; ++i) {
        p.c[i] *= out.column[i] * out.objective_scale;
        p.lower[i] /= out.column[i];
        p.upper[i] /= out.column[i];
        for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1]; ++k)
            p.Q.values[k] *= (out.column[i] * out.column[p.Q.indices[k]]) * out.objective_scale;
    }
    for (int i = 0; i < A.rows; ++i)
        p.b[i] *= out.row[i];
    p.constant *= out.objective_scale;
    out.inverse_gamma = proximal_shift(p.Q, s);
    if (!std::isfinite(out.inverse_gamma))
        throw std::runtime_error("nonfinite proximal shift");
    return out;
}

SparseMatrix inner_hessian(const Problem& p, double shift) {
    const int n = p.Q.rows, m = p.A.rows, residual = n + m - p.equalities, size = residual + m;
    std::vector<Entry> entries;
    for (int i = 0; i < n; ++i) {
        entries.push_back({i, i, shift});
        for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1]; ++k)
            entries.push_back({i, p.Q.indices[k], p.Q.values[k]});
    }
    // Section 2.2, (8). The residual diagonal is populated with sigma at scaling time.
    for (int i = residual; i < size; ++i)
        entries.push_back({i, i, 1});
    return SparseMatrix::from_entries(size, size, std::move(entries));
}
SparseMatrix inner_constraints(const Problem& p) {
    const int n = p.Q.rows, m = p.A.rows, residual = n + m - p.equalities;
    std::vector<Entry> entries;
    for (int i = 0; i < m; ++i) {
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k)
            entries.push_back({i, p.A.indices[k], p.A.values[k]});
        if (i >= p.equalities)
            entries.push_back({i, n + i - p.equalities, -1});
        entries.push_back({i, residual + i, -1});
    }
    return SparseMatrix::from_entries(m, residual + m, std::move(entries));
}
} // namespace pdnqp
