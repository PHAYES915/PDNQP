#include "polish.hpp"
#include "residuals.hpp"
#include <Eigen/SparseCholesky>
#include <numeric>

namespace pdnqp {
namespace {
using Matrix = Eigen::SparseMatrix<double>;
using Array = Eigen::VectorXd;
using EntryList = std::vector<Eigen::Triplet<double>>;

// Keep the sparse bipartite graph. Forming A*A' can turn a single linking
// column into a dense clique. Only the lower triangle is stored.
Matrix saddle(const SparseMatrix& a, const std::vector<int>& index, int n, double ridge) {
    EntryList entries;
    entries.reserve(n + a.rows + a.values.size());
    for (int j = 0; j < n; ++j) entries.emplace_back(j, j, ridge);
    for (int i = 0; i < a.rows; ++i) {
        entries.emplace_back(n + i, n + i, -ridge);
        for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k) {
            int j = index[a.indices[k]];
            if (j >= 0) entries.emplace_back(n + i, j, a.values[k]);
        }
    }
    Matrix mat(n + a.rows, n + a.rows);
    mat.setFromTriplets(entries.begin(), entries.end());
    return mat;
}

using Factor = Eigen::SimplicialLDLT<Matrix>;
bool solve_step(Factor& factor, const Matrix& mat, Array& rhs, Budget& budget, Result& stats) {
    if (!budget.take_pass(1)) return false;
    ++stats.sparse_solves;
    factor.factorize(mat);
    if (factor.info() != Eigen::Success || budget.expired()) return false;
    rhs = factor.solve(rhs).eval();
    return rhs.allFinite() && !budget.expired();
}

double change(const Problem& p, const Vector& from, const Vector& to, const Vector& q0, const Vector& q1) {
    long double sum = 0;
    for (int j = 0; j < p.Q.rows; ++j) sum += (to[j] - from[j]) * (p.c[j] + 0.5L * (q0[j] + q1[j]));
    return double(sum);
}

// Infeasible-start primal-dual Newton steps for min g'x on Ax=b, l<x<u.
// The logarithmic barrier is only an approximate linear minimization oracle.
// Its stopping test never substitutes for the caller's original QP audit.
bool linear_vertex(const Problem& p, Vector g, Start& vertex, Matrix& mat, Factor& factor, const Settings& s,
                   Budget& budget, Result& stats) {
    const int n = p.Q.rows, m = p.A.rows;
    const auto& at = budget.audit_transpose(p);
    Vector x(n), y(m), z(n, 1), w(n, 1), dz(n), dw(n);
    double scale = 0;
    for (int j = 0; j < n; ++j) {
        x[j] = 0.5 * p.lower[j] + 0.5 * p.upper[j];
        scale = std::max(scale, std::abs(g[j]));
    }
    if (!(scale > 0) || !std::isfinite(scale)) return false;
    for (double& v : g) v /= scale;
    Array rhs(n + m);
    const double tol = std::min(1e-6, 0.01 * s.target(1));
    for (int it = 0; it < 64 && budget.available(2); ++it) {
        const auto ax = p.A.multiply(x), aty = at.multiply(y);
        double mu = 0, residual = 0;
        for (int i = 0; i < m; ++i) {
            rhs[n + i] = p.b[i] - ax[i];
            residual = std::max(residual, std::abs(rhs[n + i]));
        }
        for (int j = 0; j < n; ++j) {
            const double lo = x[j] - p.lower[j], hi = p.upper[j] - x[j];
            if (!(lo > 0 && hi > 0 && z[j] > 0 && w[j] > 0)) return false;
            mu += z[j] * lo + w[j] * hi;
            residual = std::max(residual, std::abs(g[j] + aty[j] - z[j] + w[j]));
        }
        mu /= 2. * n;
        if (!std::isfinite(mu)) return false;
        if (residual <= tol && mu <= tol * .1) {
            for (double& v : y) v *= scale;
            vertex = {std::move(x), std::move(y)};
            return budget.take_pass(1);
        }
        const double center = .15 * mu;
        for (int j = 0; j < n; ++j) {
            const double lo = x[j] - p.lower[j], hi = p.upper[j] - x[j];
            mat.coeffRef(j, j) = z[j] / lo + w[j] / hi;
            rhs[j] = -g[j] - aty[j] + center * (1 / lo - 1 / hi);
        }
        if (!solve_step(factor, mat, rhs, budget, stats)) return false;
        double primal = .995, dual = .995;
        for (int j = 0; j < n; ++j) {
            const double lo = x[j] - p.lower[j], hi = p.upper[j] - x[j];
            dz[j] = (center - z[j] * rhs[j]) / lo - z[j];
            dw[j] = (center + w[j] * rhs[j]) / hi - w[j];
            primal = std::max({primal, -rhs[j] / lo, rhs[j] / hi});
            dual = std::max({dual, -dz[j] / z[j], -dw[j] / w[j]});
        }
        for (int j = 0; j < n; ++j) {
            x[j] += (.995 / primal) * rhs[j];
            z[j] += (.995 / dual) * dz[j];
            w[j] += (.995 / dual) * dw[j];
        }
        for (int i = 0; i < m; ++i) y[i] += (.995 / dual) * rhs[n + i];
    }
    return false;
}
} // namespace

// With fixed zeros removed, a matching of positive products over
// nonnegative variables gives a known lower bound. Guess one zero per
// edge from the smaller single-row intercept, then solve the free face.
bool product_face(const Problem& p, const Settings& s, Budget& budget, Result& stats, Start& trial) {
    int n = p.Q.rows, m = p.A.rows;
    if (!m || p.equalities != m || !budget.available(3)) return false;
    std::vector<int> index(n);
    for (int j = 0; j < n; ++j) {
        if (p.lower[j] == p.upper[j]) {
            if (p.lower[j] != 0) return false;
            index[j] = -1;
        } else if (p.c[j] != 0)
            return false;
    }
    std::vector<int> partner(n, -1);
    int pairs = 0;
    for (int i = 0; i < n; ++i)
        if (index[i] >= 0)
            for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1]; ++k) {
                int j = p.Q.indices[k];
                if (index[j] < 0 || p.Q.values[k] == 0) continue;
                if (i == j || partner[i] >= 0 || p.Q.values[k] < 0 || p.lower[i] != 0) return false;
                partner[i] = j;
                pairs += j > i;
            }
    if (!pairs) return false;
    const auto& at = budget.audit_transpose(p);
    auto score = [&](int j) {
        int k = at.offsets[j];
        return at.offsets[j + 1] == k + 1 && at.values[k] != 0 ? std::abs(p.b[at.indices[k]] / at.values[k])
                                                               : infinity;
    };
    for (int i = 0; i < n; ++i)
        if (partner[i] > i) {
            int j = partner[i];
            const double a = score(i), b = score(j);
            if (!std::isfinite(a) || !std::isfinite(b)) return false;
            index[a < b ? i : j] = -1;
        }
    ++stats.product_attempts;
    HostTimer timer{stats.host_restore_seconds};
    Start point{Vector(n), Vector(m)};
    // Regularized minimum-norm solve also covers redundant equations.
    // If a free variable crosses a bound, pin it and retry on the smaller face.
    const double ridge = std::cbrt(std::numeric_limits<double>::epsilon());
    for (int step = 0; step < 4 && budget.available(2); ++step) {
        int count = 0;
        for (int& j : index)
            if (j >= 0) j = count++;
        auto mat = saddle(p.A, index, count, ridge);
        Factor factor;
        factor.analyzePattern(mat);
        Array rhs = Array::Zero(count + m);
        const auto fixed = p.A.multiply(point.x);
        for (int i = 0; i < m; ++i) rhs[count + i] = p.b[i] - fixed[i];
        if (!solve_step(factor, mat, rhs, budget, stats) || !budget.take_pass()) return false;
        bool pinned = false;
        for (int j = 0; j < n; ++j)
            if (index[j] >= 0) {
                double v = rhs[index[j]];
                point.x[j] = std::clamp(v, p.lower[j], p.upper[j]);
                if (point.x[j] != v) {
                    index[j] = -1;
                    pinned = true;
                }
            }
        auto r = evaluate(p, point.x, point.lambda);
        if (r.passes(s) && !budget.expired()) {
            trial = std::move(point);
            stats.residuals = r;
            return true;
        }
        if (!pinned) return false;
        for (int j = 0; j < n; ++j)
            if (index[j] >= 0) point.x[j] = 0;
    }
    return false;
}

bool linear_restoration(const Problem& p, const Settings& s, Budget& budget, Result& stats, Start& trial) {
    int n = p.Q.rows, m = p.A.rows;
    if (!m || m != p.equalities || !budget.available(4)) return false;
    for (int j = 0; j < n; ++j)
        if (!std::isfinite(p.upper[j] - p.lower[j]) || p.upper[j] <= p.lower[j]) return false;
    if (!budget.take_pass()) return false;
    auto q0 = p.Q.multiply(trial.x);
    const auto& at = budget.audit_transpose(p);
    auto initial = residuals_from_products(p, trial.x, trial.lambda, p.A.multiply(trial.x), q0,
                                           at.multiply(trial.lambda));
    if (!initial.finite() || initial.primal <= s.target(initial.primal_scale) ||
        initial.stationarity > s.target(initial.dual_scale))
        return false;
    ++stats.linear_attempts;
    std::vector<int> index(n);
    std::iota(index.begin(), index.end(), 0);
    auto mat = saddle(p.A, index, n, 1e-7);
    Factor factor;
    factor.analyzePattern(mat);
    Start point = trial, best;
    Vector qx = q0;
    Residuals checked;
    double best_change = 0;
    for (int step = 0; step < 8 && budget.available(4); ++step) {
        Vector g = qx;
        for (int j = 0; j < n; ++j) g[j] += p.c[j];
        Start vertex;
        if (!linear_vertex(p, g, vertex, mat, factor, s, budget, stats) || !budget.take_pass(1)) break;
        // The first point repairs feasibility. Subsequent segments stay
        // feasible, so minimize the quadratic exactly over [0,1].
        if (step) {
            const auto qv = p.Q.multiply(vertex.x);
            double slope = 0, curve = 0;
            for (int j = 0; j < n; ++j) {
                double d = vertex.x[j] - point.x[j];
                slope += d * g[j];
                curve += d * (qv[j] - qx[j]);
            }
            const double t = curve > 0 ? std::clamp(-slope / curve, 0., 1.) : double(slope + .5 * curve < 0);
            if (!(t > 0)) break;
            for (int j = 0; j < n; ++j)
                vertex.x[j] = std::clamp(point.x[j] + t * (vertex.x[j] - point.x[j]), p.lower[j], p.upper[j]);
        }
        point = std::move(vertex);
        if (!budget.take_pass()) break;
        qx = p.Q.multiply(point.x);
        const auto r = residuals_from_products(p, point.x, point.lambda, p.A.multiply(point.x), qx,
                                               at.multiply(point.lambda));
        if (!r.finite() || r.primal > s.target(initial.primal_scale)) break;
        const double delta = change(p, trial.x, point.x, q0, qx);
        if (r.passes(s) && r.stationarity <= s.target(initial.dual_scale) && std::isfinite(delta) &&
            delta <= best_change) {
            double improvement = best_change - delta;
            best_change = delta;
            best = point;
            checked = r;
            double objective = p.constant;
            for (int j = 0; j < n; ++j) objective += point.x[j] * (p.c[j] + .5 * qx[j]);
            if (step >= 2 && improvement <= s.target(std::abs(objective))) break;
        }
    }
    if (best.x.empty() || budget.expired()) return false;
    trial = std::move(best);
    stats.residuals = checked;
    return true;
}
} // namespace pdnqp
