#include "polish.hpp"
#include "equality_polish.hpp"
#include "residuals.hpp"

namespace pdnqp {
namespace {
using Direction = std::vector<std::pair<int, double>>;
struct Interval {
    double lo = -infinity, hi = infinity;
    void intersect(double d, double lower, double upper) {
        if (d == 0) return;
        if (d < 0) std::swap(lower, upper);
        lo = std::max(lo, lower / d);
        hi = std::min(hi, upper / d);
    }
};

// Search sparse equality-null directions without constructing a null basis.
// The full rows and the variable box determine the two reachable endpoints.
bool endpoint(const Problem& p, const SparseMatrix& at, Start& point, const Vector& ax, const Vector& qx,
              Budget& budget) {
    const int n = p.Q.rows, m = p.A.rows;
    Vector diag(n), row(m), row_abs(m), d(n);
    std::vector<int> touched, stamp(m, -1), pivot(p.equalities, -1), count(n);
    Vector coeff(p.equalities);
    for (int j = 0; j < n; ++j) {
        if (p.lower[j] == p.upper[j]) continue;
        for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
            if (p.Q.indices[k] == j) diag[j] = p.Q.values[k];
        const int first = at.offsets[j];
        for (int k = first; k < at.offsets[j + 1] && at.indices[k] < p.equalities; ++k) ++count[j];
        if (count[j] == 1) {
            int i = at.indices[first];
            if (std::abs(at.values[first]) > std::abs(coeff[i])) {
                coeff[i] = at.values[first];
                pivot[i] = j;
            }
        }
    }
    int number = 0;
    double best = 0, step = 0;
    Direction chosen;
    // Bound work on dense incidence graphs by a small number of full scans.
    std::int64_t remaining = 64LL * (n + p.A.values.size() + p.Q.values.size());
    auto consider = [&](const Direction& dir, double curvature) {
        if (!(curvature < 0) || !std::isfinite(curvature) || remaining <= 0) return;
        Interval span;
        double slope = 0;
        touched.clear();
        ++number;
        for (auto [j, v] : dir) {
            if (!std::isfinite(v)) return;
            slope += v * (qx[j] + p.c[j]);
            span.intersect(v, p.lower[j] - point.x[j], p.upper[j] - point.x[j]);
            remaining -= at.offsets[j + 1] - at.offsets[j];
            for (int k = at.offsets[j]; k < at.offsets[j + 1]; ++k) {
                int i = at.indices[k];
                if (stamp[i] != number) {
                    stamp[i] = number;
                    touched.push_back(i);
                    row[i] = 0;
                    row_abs[i] = 0;
                }
                const double term = v * at.values[k];
                row[i] += term;
                row_abs[i] += std::abs(term);
            }
        }
        for (int i : touched) {
            if (!std::isfinite(row[i]) || !std::isfinite(row_abs[i])) return;
            if (i < p.equalities) {
                if (std::abs(row[i]) >
                    64 * std::numeric_limits<double>::epsilon() * std::max(1.0, row_abs[i]))
                    return;
            } else
                span.intersect(row[i], std::min(0., p.b[i] - ax[i]), infinity);
        }
        if (span.lo > span.hi) return;
        for (double t : {span.lo, span.hi}) {
            if (!std::isfinite(t)) continue;
            double change = t * (slope + 0.5 * t * curvature);
            if (std::isfinite(change) && change < best) {
                best = change;
                step = t;
                chosen = dir;
            }
        }
    };
    Direction dir;
    std::vector<int> anchor(p.equalities, -1);
    for (int i = 0; i < n && remaining > 0; ++i) {
        if (budget.expired()) return false;
        if (p.lower[i] == p.upper[i]) continue;
        if (!count[i]) consider({{i, 1}}, diag[i]);
        // A diagonal Hessian has no edge to enumerate. Try a sparse star
        // per leading equality and let the row check reject nonproportional columns.
        if (count[i]) {
            int a = at.offsets[i];
            int& j = anchor[at.indices[a]];
            if (j >= 0 && count[i] == count[j] && at.values[at.offsets[j]] != 0) {
                double ratio = -at.values[a] / at.values[at.offsets[j]];
                const auto end = p.Q.indices.begin() + p.Q.offsets[i + 1];
                const auto k = std::lower_bound(p.Q.indices.begin() + p.Q.offsets[i], end, j);
                if (k == end || *k != j) consider({{i, 1}, {j, ratio}}, diag[i] + ratio * ratio * diag[j]);
            }
            if (j < 0 || std::abs(at.values[a]) > std::abs(at.values[at.offsets[j]])) j = i;
        }
        for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1] && remaining > 0; ++k) {
            int j = p.Q.indices[k];
            if (j <= i || p.lower[j] == p.upper[j] || count[i] != count[j]) continue;
            // Proportional equality columns fix the ratio. With two empty
            // columns choose the lower-curvature sum or difference.
            double ratio = -std::copysign(1., p.Q.values[k]);
            if (count[i]) {
                int a = at.offsets[i], b = at.offsets[j];
                if (at.indices[a] != at.indices[b] || at.values[b] == 0) continue;
                ratio = -at.values[a] / at.values[b];
            }
            consider({{i, 1}, {j, ratio}}, diag[i] + ratio * (2 * p.Q.values[k] + ratio * diag[j]));
        }
        if (count[i] < 2) continue;
        // Cancel each occupied equality by a singleton pivot on that row.
        dir = {{i, 1}};
        for (int k = at.offsets[i]; k < at.offsets[i] + count[i]; ++k) {
            int r = at.indices[k];
            if (pivot[r] < 0) break;
            dir.emplace_back(pivot[r], -at.values[k] / coeff[r]);
        }
        if (int(dir.size()) != count[i] + 1) continue;
        for (auto [j, v] : dir) d[j] = v;
        double curve = 0;
        for (auto [j, v] : dir) {
            remaining -= p.Q.offsets[j + 1] - p.Q.offsets[j];
            for (int k = p.Q.offsets[j]; k < p.Q.offsets[j + 1]; ++k)
                curve += v * p.Q.values[k] * d[p.Q.indices[k]];
        }
        for (auto [j, v] : dir) d[j] = 0;
        consider(dir, curve);
    }
    for (auto [i, v] : chosen) point.x[i] = std::clamp(point.x[i] + step * v, p.lower[i], p.upper[i]);
    return !chosen.empty() && !budget.expired();
}
} // namespace

// Move and refit on a private copy. A failed fit must not leak a different
// primal point or an invalid active set into the outer iteration.
bool curvature_refit(const Problem& p, const Settings& s, Budget& budget, Result& stats, Start& trial) {
    if (!s.multiplier_fit_sweeps || !budget.take_pass(3)) return false;
    ++stats.curvature_attempts;
    const auto& at = budget.audit_transpose(p);
    auto ax = p.A.multiply(trial.x), qx = p.Q.multiply(trial.x);
    auto initial = residuals_from_products(p, trial.x, trial.lambda, ax, qx, at.multiply(trial.lambda));
    if (!initial.finite() || initial.primal > s.target(initial.primal_scale)) return false;
    Start candidate = trial;
    const auto before = qx;
    for (int move = 0; move < 4 && budget.available(4); ++move) {
        if (!endpoint(p, at, candidate, ax, qx, budget) || !budget.take_pass(2)) return false;
        ++stats.curvature_moves;
        ax = p.A.multiply(candidate.x);
        qx = p.Q.multiply(candidate.x);
        const long double delta = quadratic_change(p, trial.x, candidate.x, before, qx);
        if (!(delta < 0) || !std::isfinite(delta)) return false;
        ++stats.curvature_refits;
        // Discard inactive multipliers, then project onto signed stationarity
        // half-spaces with the new active rows and bound normals.
        Residuals checked;
        const CachedProducts cached{&ax, &qx, nullptr};
        if (fit_active_multipliers(p, candidate.x, candidate.lambda, s, budget, stats.multiplier_fit_sweeps,
                                   checked, nullptr, &cached) &&
            checked.stationarity <= s.target(initial.dual_scale) &&
            checked.primal <= s.target(initial.primal_scale) && !budget.expired()) {
            trial = std::move(candidate);
            stats.residuals = checked;
            return true;
        }
    }
    return false;
}
} // namespace pdnqp
