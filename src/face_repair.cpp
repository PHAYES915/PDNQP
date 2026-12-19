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
Matrix saddle(const SparseMatrix& a, const std::vector<int>& index, int n, double primal_ridge,
              double dual_ridge = -1) {
    if (dual_ridge < 0) dual_ridge = primal_ridge;
    EntryList entries;
    entries.reserve(n + a.rows + a.values.size());
    for (int j = 0; j < n; ++j) entries.emplace_back(j, j, primal_ridge);
    for (int i = 0; i < a.rows; ++i) {
        entries.emplace_back(n + i, n + i, -dual_ridge);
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
    return double(quadratic_change(p, from, to, q0, q1));
}

// One bounded GMRES cycle on the preconditioned free variables. The
// reduced Hessian may be indefinite. No explicit null basis or dense
// Schur complement is needed. Only the final full-space audit can accept.
template <class Apply> bool gmres(Array& rhs, Apply apply, Budget& budget) {
    const int n = rhs.size();
    const int columns = int((64LL << 20) / (sizeof(double) * std::max(n, 1)));
    const int limit = std::min({n, 80, columns - 1});
    double beta = rhs.norm();
    if (!std::isfinite(beta) || limit <= 0) return false;
    if (beta == 0) return true;
    Eigen::MatrixXd v(n, limit + 1), h = Eigen::MatrixXd::Zero(limit + 1, limit);
    Array b = Array::Zero(limit + 1), c(limit), s(limit);
    b[0] = beta;
    v.col(0) = rhs / beta;
    for (int j = 0; j < limit; ++j) {
        if (!budget.take_pass(2)) return false;
        Array w = apply(v.col(j));
        if (!w.allFinite()) return false;
        for (int i = 0; i <= j; ++i) {
            h(i, j) = v.col(i).dot(w);
            w -= h(i, j) * v.col(i);
        }
        double tail = w.norm();
        h(j + 1, j) = tail;
        for (int i = 0; i < j; ++i) {
            double a = h(i, j), d = h(i + 1, j);
            h(i, j) = c[i] * a + s[i] * d;
            h(i + 1, j) = c[i] * d - s[i] * a;
        }
        double pivot = std::hypot(h(j, j), tail);
        if (!(pivot > 0)) return false;
        c[j] = h(j, j) / pivot;
        s[j] = tail / pivot;
        h(j, j) = pivot;
        b[j + 1] = -s[j] * b[j];
        b[j] *= c[j];
        if (std::abs(b[j + 1]) <= 1e-11 * beta || j + 1 == limit) {
            Array weights = h.topLeftCorner(j + 1, j + 1).triangularView<Eigen::Upper>().solve(b.head(j + 1));
            rhs = v.leftCols(j + 1) * weights;
            return rhs.allFinite();
        }
        v.col(j + 1) = w / tail;
    }
    return false;
}

// Hold a guessed set of bounds, solve the original quadratic stationarity
// equations, then release bounds with wrong-sign gradients. Redundant
// equalities are common, so regularize only the multiplier displacement.
bool correct_face(const Problem& p, Start& point, double scale, double tol, Budget& budget, Result& stats) {
    const int n = p.Q.rows, m = p.A.rows;
    const auto& at = budget.audit_transpose(p);
    const double threshold = std::sqrt(std::numeric_limits<double>::epsilon());
    std::vector<int> index(n);
    for (int j = 0; j < n; ++j) {
        double x = point.x[j], room = threshold * std::max(1., std::abs(x));
        if (x - p.lower[j] <= room)
            point.x[j] = p.lower[j];
        else if (p.upper[j] - x <= room)
            point.x[j] = p.upper[j];
        if (point.x[j] == p.lower[j] || point.x[j] == p.upper[j]) index[j] = -1;
    }
    for (int it = 0; it < 8 && budget.take_pass(3); ++it) {
        int free = 0;
        for (int j = 0; j < n; ++j)
            if (index[j] >= 0) index[j] = free++;
        // Snapping can leave an exact vertex. There is no free system
        // to solve, but the current multiplier may already certify it.
        if (!free) {
            const auto r = residuals_from_products(p, point.x, point.lambda, p.A.multiply(point.x),
                                                   p.Q.multiply(point.x), at.multiply(point.lambda));
            return r.passes(tol, 0) && !budget.expired();
        }
        Matrix mat = saddle(p.A, index, free, 1.0, 1e-8);
        Factor factor;
        factor.analyzePattern(mat);
        auto ax = p.A.multiply(point.x), qx = p.Q.multiply(point.x), aty = at.multiply(point.lambda);
        Array rhs(free + m);
        for (int i = 0; i < m; ++i) rhs[free + i] = p.b[i] - ax[i];
        for (int j = 0; j < n; ++j)
            if (index[j] >= 0) rhs[index[j]] = -(qx[j] + p.c[j] + aty[j]) / scale;
        Array projected = rhs;
        if (!solve_step(factor, mat, projected, budget, stats)) return false;
        // M has I in the primal block. K differs from M by Q_FF/scale-I.
        // Eliminate the dual part of M^{-1} K, then recover it once.
        Vector d(n);
        auto difference = [&](const Array& v) {
            for (int j = 0; j < n; ++j)
                if (index[j] >= 0) d[j] = v[index[j]];
            auto qd = p.Q.multiply(d);
            Array out = Array::Zero(free + m);
            for (int j = 0; j < n; ++j)
                if (index[j] >= 0) out[index[j]] = qd[j] / scale - d[j];
            return out;
        };
        auto apply = [&](const Array& v) -> Array {
            Array z = factor.solve(difference(v));
            ++stats.sparse_solves;
            return v + z.head(free);
        };
        Array dx = projected.head(free);
        if (!gmres(dx, apply, budget) || !budget.take_pass(1)) return false;
        Array sol = factor.solve(rhs - difference(dx));
        ++stats.sparse_solves;
        if (!sol.allFinite() || !budget.take_pass()) return false;
        for (int i = 0; i < m; ++i) point.lambda[i] += scale * sol[free + i];
        for (int j = 0; j < n; ++j)
            if (index[j] >= 0) point.x[j] += dx[index[j]];
        ax = p.A.multiply(point.x);
        qx = p.Q.multiply(point.x);
        aty = at.multiply(point.lambda);
        auto r = residuals_from_products(p, point.x, point.lambda, ax, qx, aty);
        if (!r.finite()) return false;
        if (r.primal <= tol && r.stationarity <= tol) return true;
        bool changed = false;
        for (int j = 0; j < n; ++j) {
            double& x = point.x[j];
            const double g = qx[j] + p.c[j] + aty[j];
            if (index[j] < 0) {
                if ((x == p.lower[j] && g < -tol) || (x == p.upper[j] && g > tol)) {
                    index[j] = 0;
                    changed = true;
                }
            } else if (x <= p.lower[j] || x >= p.upper[j]) {
                x = std::clamp(x, p.lower[j], p.upper[j]);
                index[j] = -1;
                changed = true;
            }
        }
        if (!changed && it > 0) break;
    }
    return false;
}

// Linear minimization uses a fixed cost. In the quadratic phase recompute
// the true gradient and use damped diagonal curvature to identify the face.
bool barrier_steps(const Problem& p, Vector g, Start& vertex, Matrix& mat, Factor& factor, const Settings& s,
                   Budget& budget, Result& stats) {
    const int n = p.Q.rows, m = p.A.rows;
    const auto& at = budget.audit_transpose(p);
    Vector x(n), y(m), z(n, 1), w(n, 1), dz(n), dw(n);
    const bool quadratic = g.empty();
    Vector curvature(n);
    double scale = 0;
    for (int j = 0; j < n; ++j) {
        if (quadratic) {
            double inset = std::min(1e-6, .25 * (p.upper[j] - p.lower[j]));
            x[j] = std::clamp(vertex.x[j], p.lower[j] + inset, p.upper[j] - inset);
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k) curvature[j] += std::abs(p.Q.values[k]);
            scale = std::max(scale, curvature[j]);
            continue;
        }
        x[j] = 0.5 * p.lower[j] + 0.5 * p.upper[j];
        scale = std::max(scale, std::abs(g[j]));
    }
    // A purely linear model has no curvature to set the quadratic scale.
    if (quadratic && scale == 0)
        for (double cost : p.c) scale = std::max(scale, std::abs(cost));
    if (!(scale > 0) || !std::isfinite(scale)) return false;
    for (double& v : g) v /= scale;
    if (quadratic) {
        for (int i = 0; i < m; ++i) y[i] = vertex.lambda[i] / scale;
        for (double& h : curvature) h = (h / scale) / 1.5;
    }
    Array rhs(n + m);
    const double tol = std::min(1e-6, 0.01 * s.target(1));
    const double fraction = quadratic ? .98 : .995;
    const int limit = quadratic ? std::min(512, s.feasibility_polish_sweeps) : 64;
    for (int it = 0; it < limit && budget.available(2); ++it) {
        const auto ax = p.A.multiply(x), aty = at.multiply(y);
        if (quadratic) {
            g = p.Q.multiply(x);
            for (int j = 0; j < n; ++j) {
                g[j] = (g[j] + p.c[j]) / scale;
                if (!it) {
                    z[j] = std::max(g[j] + aty[j], 1e-7);
                    w[j] = std::max(-g[j] - aty[j], 1e-7);
                }
            }
        }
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
        if (quadratic && ((it + 1 == limit) || (it >= 63 && !(it & (it + 1))))) {
            Start candidate{x, y};
            for (double& v : candidate.lambda) v *= scale;
            if (correct_face(p, candidate, scale * .1, s.abs_tol, budget, stats)) {
                vertex = std::move(candidate);
                return true;
            }
        }
        if (!quadratic && residual <= tol && mu <= tol * .1) {
            for (double& v : y) v *= scale;
            vertex = {std::move(x), std::move(y)};
            return budget.take_pass(1);
        }
        const double center = .15 * (quadratic ? std::max(2e-12, mu) : mu);
        for (int j = 0; j < n; ++j) {
            const double lo = x[j] - p.lower[j], hi = p.upper[j] - x[j];
            mat.coeffRef(j, j) = z[j] / lo + w[j] / hi + curvature[j];
            rhs[j] = -g[j] - aty[j] + center * (1 / lo - 1 / hi);
        }
        if (!solve_step(factor, mat, rhs, budget, stats)) return false;
        double primal = fraction, dual = fraction;
        for (int j = 0; j < n; ++j) {
            const double lo = x[j] - p.lower[j], hi = p.upper[j] - x[j];
            dz[j] = (center - z[j] * rhs[j]) / lo - z[j];
            dw[j] = (center + w[j] * rhs[j]) / hi - w[j];
            primal = std::max({primal, -rhs[j] / lo, rhs[j] / hi});
            dual = std::max({dual, -dz[j] / z[j], -dw[j] / w[j]});
        }
        for (int j = 0; j < n; ++j) {
            x[j] += (fraction / primal) * rhs[j];
            z[j] += (fraction / dual) * dz[j];
            w[j] += (fraction / dual) * dw[j];
        }
        for (int i = 0; i < m; ++i) y[i] += (fraction / dual) * rhs[n + i];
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
        const Vector fixed = step == 0 ? Vector(m, 0) : p.A.multiply(point.x);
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
        auto r = residuals_from_products(p, point.x, point.lambda, p.A.multiply(point.x),
                                         p.Q.multiply(point.x), Vector(n, 0));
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
    if (!initial.finite() || initial.stationarity > s.target(initial.dual_scale)) return false;
    ++stats.linear_attempts;
    std::vector<int> index(n);
    std::iota(index.begin(), index.end(), 0);
    auto mat = saddle(p.A, index, n, 1e-7);
    Factor factor;
    factor.analyzePattern(mat);
    Start point = trial, best;
    Vector qx = q0;
    Residuals checked;
    // Feasibility can cost objective value. Compare against the input
    // objective only when the input was itself feasible.
    const bool feasible = initial.primal <= s.target(initial.primal_scale);
    double best_change = feasible ? 0 : infinity;
    for (int step = 0; step < 8 && budget.available(4); ++step) {
        Vector g = qx;
        for (int j = 0; j < n; ++j) g[j] += p.c[j];
        Start vertex;
        if (!barrier_steps(p, g, vertex, mat, factor, s, budget, stats) || !budget.take_pass(1)) break;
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
    // An LP multiplier does not certify the QP, particularly after an
    // interior line-search step. Box projection can hide the entire error
    // if the relative tolerance exceeds the width of the box.
    if (s.abs_tol > 0 && (checked.stationarity > s.abs_tol || checked.primal > s.abs_tol)) {
        ++stats.quadratic_refinements;
        if (!barrier_steps(p, {}, best, mat, factor, s, budget, stats) || !budget.take_pass()) return false;
        for (int j = 0; j < n; ++j) best.x[j] = std::clamp(best.x[j], p.lower[j], p.upper[j]);
        const auto qb = p.Q.multiply(best.x);
        checked = residuals_from_products(p, best.x, best.lambda, p.A.multiply(best.x), qb,
                                          at.multiply(best.lambda));
        if (!checked.passes(s) || checked.stationarity > s.abs_tol || checked.primal > s.abs_tol ||
            (feasible && !(change(p, trial.x, best.x, q0, qb) <= 0)) || budget.expired())
            return false;
    }
    trial = std::move(best);
    stats.residuals = checked;
    return true;
}

// For x in the box the projected residual cannot exceed the box diameter.
// If the relative test permits that entire diameter, try to improve the
// incumbent under an absolute test before returning it. Never replace a
// verified point with a worse one or repeat a failed linear restoration.
bool refine_saturated_point(const Problem& p, const Settings& s, Budget& budget, Result& result) {
    if (result.status != Status::stationary || !result.outer_calls || result.linear_attempts || !s.abs_tol ||
        !p.equalities || p.equalities != p.A.rows || !s.feasibility_polish_sweeps || s.polish_pass_fraction ||
        !budget.available(4))
        return false;
    const auto& r = result.residuals;
    if (!r.finite() || r.stationarity <= s.abs_tol) return false;
    const double threshold = s.target(r.dual_scale);
    for (int j = 0; j < p.Q.rows; ++j)
        if (p.upper[j] - p.lower[j] > threshold || p.lower[j] == p.upper[j]) return false;
    PolishWindow window(budget, result, s.feasibility_polish_sweeps);
    HostTimer timer{result.host_restore_seconds};
    Start trial{result.x, result.lambda};
    const auto before = result.quadratic_refinements;
    const bool accepted = linear_restoration(p, s, budget, result, trial);
    if (accepted) {
        result.x = std::move(trial.x);
        result.lambda = std::move(trial.lambda);
        result.equality_acceptance = result.quadratic_refinements > before
                                         ? EqualityAcceptance::quadratic_refinement
                                         : EqualityAcceptance::linear_restoration;
    }
    if (budget.expired()) result.status = Status::time_limit;
    return accepted;
}
} // namespace pdnqp
