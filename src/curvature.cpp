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
    void intersect_lower(double d, double lower) {
        if (d > 0)
            lo = std::max(lo, lower / d);
        else if (d < 0)
            hi = std::min(hi, lower / d);
    }
};

// Search sparse equality-null directions without constructing a null basis.
// The full rows and the variable box determine the two reachable endpoints.
bool endpoint(const Problem& p, const SparseMatrix& at, Start& point, const Vector& ax, const Vector& qx,
              Budget& budget) {
    const int n = p.Q.rows, m = p.A.rows;
    Vector diag(n), row(m), row_abs(p.equalities), d(n), ineq_lo(m);
    for (int i = p.equalities; i < m; ++i) ineq_lo[i] = std::min(0., p.b[i] - ax[i]);
    const int* at_off = at.offsets.data();
    const int* at_idx = at.indices.data();
    const double* at_val = at.values.data();
    const double* ineq_lo_p = ineq_lo.data();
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
    auto consider = [&](const std::pair<int, double>* entries, int len, double curvature) {
        if (!(curvature < 0) || !std::isfinite(curvature) || remaining <= 0) return;
        Interval span;
        double slope = 0;
        for (int idx = 0; idx < len; ++idx) {
            const int j = entries[idx].first;
            const double v = entries[idx].second;
            if (!std::isfinite(v)) return;
            slope += v * (qx[j] + p.c[j]);
            span.intersect(v, p.lower[j] - point.x[j], p.upper[j] - point.x[j]);
            remaining -= at_off[j + 1] - at_off[j];
        }
        if (span.lo > span.hi) return;
        if (p.equalities > 0) {
            touched.clear();
            ++number;
            for (int idx = 0; idx < len; ++idx) {
                const int j = entries[idx].first;
                const double v = entries[idx].second;
                const int begin = at_off[j], end = begin + count[j];
                for (int k = begin; k < end; ++k) {
                    const int i = at_idx[k];
                    if (stamp[i] != number) {
                        stamp[i] = number;
                        touched.push_back(i);
                        row[i] = 0;
                        row_abs[i] = 0;
                    }
                    const double term = v * at_val[k];
                    row[i] += term;
                    row_abs[i] += std::abs(term);
                }
            }
            for (int i : touched) {
                if (!std::isfinite(row[i]) || !std::isfinite(row_abs[i]) ||
                    std::abs(row[i]) >
                        64 * std::numeric_limits<double>::epsilon() * std::max(1.0, row_abs[i]))
                    return;
            }
        }
        if (len == 1) {
            const int j = entries[0].first;
            const double v = entries[0].second;
            for (int k = at_off[j] + count[j], end = at_off[j + 1]; k < end; ++k) {
                const double term = v * at_val[k];
                if (!std::isfinite(term)) return;
                span.intersect_lower(term, ineq_lo_p[at_idx[k]]);
                if (span.lo > span.hi) return;
            }
        } else if (len == 2) {
            const int j0 = entries[0].first, j1 = entries[1].first;
            const double v0 = entries[0].second, v1 = entries[1].second;
            int k0 = at_off[j0] + count[j0];
            const int e0 = at_off[j0 + 1];
            int k1 = at_off[j1] + count[j1];
            const int e1 = at_off[j1 + 1];
            while (k0 < e0 && k1 < e1) {
                const int i0 = at_idx[k0], i1 = at_idx[k1];
                int i;
                double val;
                if (i0 < i1) {
                    i = i0;
                    val = v0 * at_val[k0++];
                    if (!std::isfinite(val)) return;
                } else if (i1 < i0) {
                    i = i1;
                    val = v1 * at_val[k1++];
                    if (!std::isfinite(val)) return;
                } else {
                    i = i0;
                    const double t0 = v0 * at_val[k0++];
                    const double t1 = v1 * at_val[k1++];
                    if (!std::isfinite(std::abs(t0) + std::abs(t1))) return;
                    val = t0 + t1;
                    if (!std::isfinite(val)) return;
                }
                span.intersect_lower(val, ineq_lo_p[i]);
                if (span.lo > span.hi) return;
            }
            for (; k0 < e0; ++k0) {
                const double val = v0 * at_val[k0];
                if (!std::isfinite(val)) return;
                span.intersect_lower(val, ineq_lo_p[at_idx[k0]]);
                if (span.lo > span.hi) return;
            }
            for (; k1 < e1; ++k1) {
                const double val = v1 * at_val[k1];
                if (!std::isfinite(val)) return;
                span.intersect_lower(val, ineq_lo_p[at_idx[k1]]);
                if (span.lo > span.hi) return;
            }
        } else {
            touched.clear();
            ++number;
            for (int idx = 0; idx < len; ++idx) {
                const int j = entries[idx].first;
                const double v = entries[idx].second;
                for (int k = at_off[j] + count[j], end = at_off[j + 1]; k < end; ++k) {
                    const int i = at_idx[k];
                    if (stamp[i] != number) {
                        stamp[i] = number;
                        touched.push_back(i);
                        row[i] = 0;
                    }
                    row[i] += v * at_val[k];
                }
            }
            for (int i : touched) {
                if (!std::isfinite(row[i])) return;
                span.intersect_lower(row[i], ineq_lo_p[i]);
                if (span.lo > span.hi) return;
            }
        }
        if (span.lo > span.hi) return;
        for (double t : {span.lo, span.hi}) {
            if (!std::isfinite(t)) continue;
            double change = t * (slope + 0.5 * t * curvature);
            if (std::isfinite(change) && change < best) {
                best = change;
                step = t;
                chosen.assign(entries, entries + len);
            }
        }
    };
    Direction dir;
    std::vector<int> anchor(p.equalities, -1);
    for (int i = 0; i < n && remaining > 0; ++i) {
        if (budget.expired()) return false;
        if (p.lower[i] == p.upper[i]) continue;
        if (!count[i]) {
            const std::pair<int, double> d1[1] = {{i, 1}};
            consider(d1, 1, diag[i]);
        }
        // A diagonal Hessian has no edge to enumerate. Try a sparse star
        // per leading equality and let the row check reject nonproportional columns.
        if (count[i]) {
            int a = at_off[i];
            int& j = anchor[at_idx[a]];
            if (j >= 0 && count[i] == count[j] && at_val[at_off[j]] != 0) {
                double ratio = -at_val[a] / at_val[at_off[j]];
                const auto end = p.Q.indices.begin() + p.Q.offsets[i + 1];
                const auto k = std::lower_bound(p.Q.indices.begin() + p.Q.offsets[i], end, j);
                if (k == end || *k != j) {
                    const std::pair<int, double> d2[2] = {{i, 1}, {j, ratio}};
                    consider(d2, 2, diag[i] + ratio * ratio * diag[j]);
                }
            }
            if (j < 0 || std::abs(at_val[a]) > std::abs(at_val[at_off[j]])) j = i;
        }
        for (int k = p.Q.offsets[i]; k < p.Q.offsets[i + 1] && remaining > 0; ++k) {
            int j = p.Q.indices[k];
            if (j <= i || p.lower[j] == p.upper[j] || count[i] != count[j]) continue;
            // Proportional equality columns fix the ratio. With two empty
            // columns choose the lower-curvature sum or difference.
            double ratio = -std::copysign(1., p.Q.values[k]);
            if (count[i]) {
                int a = at_off[i], b = at_off[j];
                if (at_idx[a] != at_idx[b] || at_val[b] == 0) continue;
                ratio = -at_val[a] / at_val[b];
            }
            const std::pair<int, double> d2[2] = {{i, 1}, {j, ratio}};
            consider(d2, 2, diag[i] + ratio * (2 * p.Q.values[k] + ratio * diag[j]));
        }
        if (count[i] < 2) continue;
        // Cancel each occupied equality by a singleton pivot on that row.
        dir = {{i, 1}};
        for (int k = at_off[i]; k < at_off[i] + count[i]; ++k) {
            int r = at_idx[k];
            if (pivot[r] < 0) break;
            dir.emplace_back(pivot[r], -at_val[k] / coeff[r]);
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
        consider(dir.data(), int(dir.size()), curve);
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
