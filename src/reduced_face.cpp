#include "polish.hpp"
#include "residuals.hpp"
#include <array>
#include <numeric>

namespace pdnqp {
namespace {
// Work limits for growing the face from zero and rebuilding near ties.
constexpr int first_steps = 3200, restart_steps = 8000;

double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
void add(Vector& a, const Vector& b, double scale) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] += scale * b[i];
}
bool finite_vector(const Vector& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

// The first equality fixes nonpositive variables to zero. All other equalities
// must involve only these columns. Private variables have disjoint pairs of
// positive coefficients and a separable, nondecreasing cost on [0, upper].
struct Partition {
    std::vector<int> core, slack, index;
    std::vector<bool> paired;
    SparseMatrix at;

    bool identify(const Problem& p) {
        const auto& a = p.A;
        const auto& q = p.Q;
        // Bound both the sparse copies and the dense QR workspace.
        if (!p.equalities || p.equalities == a.rows || !a.offsets[1] || p.b[0] != 0 || a.columns > 8192 ||
            a.rows > 16384 || a.values.size() + q.values.size() > 2000000)
            return false;
        index.assign(a.columns, -1);
        for (int k = 0; k < a.offsets[1]; ++k) {
            int j = a.indices[k];
            if (a.values[k] <= 0 || p.upper[j] != 0) return false;
            index[j] = -2;
        }
        for (int i = 1; i < p.equalities; ++i) {
            if (p.b[i] != 0) return false;
            for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k)
                if (index[a.indices[k]] != -2) return false;
        }
        at = a.transpose();
        paired.assign(a.rows, false);
        for (int j = 0; j < a.columns; ++j) {
            if (index[j] == -2) continue;
            if (p.lower[j] > 0 || p.upper[j] < 0) return false;
            int k = at.offsets[j], count = at.offsets[j + 1] - k;
            int h = q.offsets[j];
            bool separable =
                h == q.offsets[j + 1] || (h + 1 == q.offsets[j + 1] && q.indices[h] == j && q.values[h] >= 0);
            if (!count) {
                if (!separable || (p.c[j] > 0 && p.lower[j] != 0) || (p.c[j] < 0 && p.upper[j] != 0))
                    return false;
            } else if (count == 2 && p.lower[j] == 0 && p.c[j] >= 0 && separable && at.values[k] > 0 &&
                       at.values[k + 1] > 0) {
                int i = at.indices[k], t = at.indices[k + 1];
                if (paired[i] || paired[t]) return false;
                paired[i] = paired[t] = true;
                slack.push_back(j);
            } else {
                if (core.size() == 512) return false;
                index[j] = int(core.size());
                core.push_back(j);
            }
        }
        for (int i = p.equalities; i < a.rows; ++i)
            if (!paired[i] && p.b[i] > 0) return false;
        return !slack.empty() && !core.empty();
    }
};

struct Row {
    std::vector<std::pair<int, double>> entries;
    double dot_with(const Vector& x) const {
        double sum = 0;
        for (auto [j, v] : entries) sum += v * x[j];
        return sum;
    }
    void accumulate(Vector& x, double scale) const {
        for (auto [j, v] : entries) x[j] += scale * v;
    }
    double norm() const {
        double sum = 0;
        for (auto [j, v] : entries) sum += v * v;
        return std::sqrt(sum);
    }
};

Row difference(const Row& a, const Row& b, int n) {
    Vector dense(n);
    a.accumulate(dense, 1);
    b.accumulate(dense, -1);
    Row result;
    for (int j = 0; j < n; ++j)
        if (dense[j] != 0) result.entries.emplace_back(j, dense[j]);
    return result;
}

struct Plane {
    Row normal;
    double offset = 0;
    int row = -1;
    double weight = 1, length = 1, mu = 0;
    bool active = false;
    double value(const Vector& x) const { return normal.dot_with(x) + offset; }
};

// For fixed core x the smallest feasible private slack is max(0,f1(x),f2(x)).
// Its current maximizing plane contributes to the gradient. A tie contributes
// the difference of two normals to the active set.
struct Slack {
    int column, ref = 0, pick = -1;
    double quadratic = 0, height = 0, cost = 0, left = 0;
    std::array<Plane, 3> planes;
    double distance[3][3]{};
    double reference_length() const { return pick < 0 ? 0 : distance[ref][pick]; }
};
struct Active {
    Plane* plane = nullptr;
    Slack* group = nullptr;
};

// Rows of basis are the orthonormal directions. The leading ones span
// the active normals. R is upper triangular, stored by columns.
struct WorkingSet {
    int n;
    std::vector<Vector> basis, r;
    std::vector<Active> work;
    bool restart;

    explicit WorkingSet(int n, bool restart) : n(n), basis(n, Vector(n)), restart(restart) {
        for (int i = 0; i < n; ++i) basis[i][i] = 1;
    }
    int size() const { return int(work.size()); }
    double rotate(int i, double f, double g, bool update) {
        double length = std::hypot(f, g);
        if (!length) return 0;
        double c = f / length, s = g / length;
        auto apply = [&](double& a, double& b) {
            double t = a;
            a = c * t + s * b;
            b = -s * t + c * b;
        };
        for (int j = 0; j < n; ++j) apply(basis[i][j], basis[i + 1][j]);
        if (update)
            for (int j = i; j < size(); ++j) apply(r[j][i], r[j][i + 1]);
        return length;
    }
    bool insert(Active a) {
        if (size() == n) return false;
        Row tie;
        if (a.group) tie = difference(a.group->planes[a.group->ref].normal, a.plane->normal, n);
        const Row& v = a.group ? tie : a.plane->normal;
        double norm = v.norm();
        if (!(norm > 0) || !std::isfinite(norm)) return false;
        Vector col(n);
        for (int k = 0; k < n; ++k) col[k] = v.dot_with(basis[k]);
        for (int k = n - 1; k > size(); --k) {
            if (col[k] == 0) continue;
            col[k - 1] = rotate(k - 1, col[k - 1], col[k], false);
            col[k] = 0;
        }
        if (!std::isfinite(col[size()]) || std::abs(col[size()]) / norm < (restart ? 1e-10 : 1e-12))
            return false;
        r.push_back(std::move(col));
        work.push_back(a);
        a.plane->length = norm;
        a.plane->active = true;
        return true;
    }
    void drop(int h) {
        work[h].plane->active = false;
        work.erase(work.begin() + h);
        r.erase(r.begin() + h);
        for (int i = h; i < size(); ++i) {
            rotate(i, r[i][i], r[i][i + 1], true);
            r[i][i + 1] = 0;
        }
    }
    void change_reference(Slack& g) {
        std::vector<Active> keep;
        for (int i = size() - 1; i >= 0; --i) {
            if (work[i].group != &g) continue;
            keep.push_back(work[i]);
            drop(i);
        }
        g.ref = g.pick;
        for (auto a : keep)
            if (a.plane != &g.planes[g.ref]) insert(a);
    }
    bool multipliers(const Vector& gradient, std::vector<Slack>& groups) {
        Vector y(size());
        for (int i = 0; i < size(); ++i) y[i] = dot(basis[i], gradient);
        for (int i = size() - 1; i >= 0; --i) {
            y[i] /= r[i][i];
            for (int k = 0; k < i; ++k) y[k] -= r[i][k] * y[i];
        }
        if (!finite_vector(y)) return false;
        for (auto& g : groups) {
            g.left = g.cost;
            g.pick = -1;
        }
        for (int i = 0; i < size(); ++i) {
            auto [o, g] = work[i];
            o->mu = y[i];
            if (!g) continue;
            g->left -= y[i];
            if (g->pick < 0 || y[i] > g->planes[g->pick].mu) g->pick = int(o - g->planes.data());
        }
        return true;
    }
};

struct Search {
    const Problem& p;
    const Partition& part;
    int n;
    Vector x, c;
    std::vector<Row> q;
    std::vector<Plane> hard;
    std::vector<Slack> groups;

    explicit Search(const Problem& p, const Partition& part)
        : p(p), part(part), n(int(part.core.size())), x(n) {}

    Row restrict_row(const SparseMatrix& a, int i, double scale = 1) const {
        Row r;
        for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k) {
            int j = part.index[a.indices[k]];
            if (j >= 0) r.entries.emplace_back(j, a.values[k] * scale);
        }
        return r;
    }
    bool prepare() {
        const auto& at = part.at;
        for (int j : part.core) {
            q.push_back(restrict_row(p.Q, j));
            c.push_back(p.c[j]);
        }
        for (int i = p.equalities; i < p.A.rows; ++i) {
            if (part.paired[i]) continue;
            auto v = restrict_row(p.A, i);
            if (v.entries.empty()) continue;
            double length = v.norm();
            if (!(length > 0) || !std::isfinite(length)) return false;
            hard.push_back({std::move(v), -p.b[i], i, 1, length});
        }
        for (int k = 0; k < n; ++k) {
            int j = part.core[k];
            if (std::isfinite(p.lower[j])) hard.push_back({Row{{{k, 1}}}, -p.lower[j]});
            if (std::isfinite(p.upper[j])) hard.push_back({Row{{{k, -1}}}, p.upper[j]});
        }
        for (int j : part.slack) {
            Slack g{};
            g.column = j;
            if (p.Q.offsets[j] != p.Q.offsets[j + 1]) g.quadratic = p.Q.values[p.Q.offsets[j]];
            for (int t = 1; t < 3; ++t) {
                int k = at.offsets[j] + t - 1, i = at.indices[k];
                double w = at.values[k];
                auto& o = g.planes[t];
                o = {restrict_row(p.A, i, -1 / w), p.b[i] / w, i, w};
                if (!std::isfinite(o.offset) || o.offset > p.upper[j]) return false;
                if (o.offset > g.planes[g.ref].offset) g.ref = t;
                for (int z = 0; z < t; ++z) {
                    double len = difference(o.normal, g.planes[z].normal, n).norm();
                    if (!std::isfinite(len)) return false;
                    g.distance[t][z] = g.distance[z][t] = len;
                }
            }
            groups.push_back(std::move(g));
        }
        return true;
    }

    bool rebuild(WorkingSet& ws, Budget& budget) {
        for (auto& h : hard) {
            h.active = false;
            if (h.value(x) < 1e-8) ws.insert({&h});
            if (budget.expired()) return false;
        }
        for (auto& g : groups) {
            g.ref = 0;
            for (int i = 0; i < 3; ++i) {
                g.planes[i].active = false;
                if (g.planes[i].value(x) >= g.planes[g.ref].value(x)) g.ref = i;
            }
            for (int i = 0; i < 3; ++i)
                if (i != g.ref && g.planes[g.ref].value(x) - g.planes[i].value(x) < 1e-7)
                    ws.insert({&g.planes[i], &g});
            if (budget.expired()) return false;
        }
        return true;
    }
    Vector gradient() {
        Vector v = c;
        for (int j = 0; j < n; ++j) v[j] += q[j].dot_with(x);
        for (auto& g : groups) {
            auto& ref = g.planes[g.ref];
            g.height = ref.value(x);
            g.cost = p.c[g.column] + g.quadratic * g.height;
            ref.normal.accumulate(v, g.cost);
        }
        return v;
    }

    bool step(const Vector& grad, const Vector& d, Active& block) {
        double curvature = 0;
        for (int j = 0; j < n; ++j) curvature += d[j] * q[j].dot_with(d);
        for (auto& g : groups) {
            double v = g.planes[g.ref].normal.dot_with(d);
            curvature += g.quadratic * (v * v);
        }
        double alpha = curvature > 0 ? -dot(grad, d) / curvature : infinity;
        double dn = std::sqrt(dot(d, d));
        if (!std::isfinite(dn) || !std::isfinite(curvature) || !(alpha >= 0)) return false;
        for (auto& h : hard) {
            if (!alpha) break;
            if (h.active) continue;
            double w = h.normal.dot_with(d);
            if (w >= -1e-11 * dn * h.length) continue;
            double r = std::max(0., h.value(x)) / -w;
            if (r < alpha) {
                alpha = r;
                block = {&h};
            }
        }
        for (auto& g : groups) {
            if (!alpha) break;
            double slope = g.planes[g.ref].normal.dot_with(d);
            for (int i = 0; i < 3; ++i) {
                auto& o = g.planes[i];
                if (o.active || i == g.ref) continue;
                double w = o.normal.dot_with(d) - slope;
                if (w <= 1e-10 * dn * g.distance[i][g.ref]) continue;
                double r = std::max(0., g.height - o.offset - o.normal.dot_with(x)) / w;
                if (r < alpha) {
                    alpha = r;
                    block = {&o, &g};
                }
            }
        }
        if (!std::isfinite(alpha)) return false;
        if (alpha > 0) {
            add(x, d, alpha);
            if (!finite_vector(x)) return false;
            // Private upper limits are outside this reduction. Veto a trial
            // segment if either affine endpoint would exceed its limit.
            for (const auto& g : groups)
                for (int i = 1; i < 3; ++i)
                    if (!(g.planes[i].value(x) <= p.upper[g.column])) return false;
        }
        return true;
    }

    // Restore the full point without relying on the reduced residuals. The QR
    // multipliers of a tie allocate the private cost among the maximizing rows.
    bool verify(WorkingSet& ws, const Settings& s, Budget& budget, Result& result, Start& trial) {
        if (!budget.take_pass()) return false;
        const Vector grad = gradient();
        if (!finite_vector(grad) || !ws.multipliers(grad, groups)) return false;
        // A small wrong-sign tie multiplier can have a large effect on
        // the reduced gradient. Do not hide that error by clipping the dual.
        for (const auto& a : ws.work)
            if (-a.plane->mu * a.plane->length > s.abs_tol) return false;
        for (const auto& g : groups)
            if (-g.left * g.reference_length() > s.abs_tol) return false;
        Vector z(p.Q.rows), y(p.A.rows);
        for (int k = 0; k < n; ++k) {
            int j = part.core[k];
            z[j] = std::clamp(x[k], p.lower[j], p.upper[j]);
        }
        for (const auto& h : hard)
            if (h.active && h.row >= 0) y[h.row] = std::min(0., -h.mu);
        for (const auto& g : groups) {
            double height = 0;
            for (int i = 1; i < 3; ++i) {
                const auto& o = g.planes[i];
                height = std::max(height, o.value(x));
                y[o.row] = -(i == g.ref ? g.left : o.active ? o.mu : 0) / o.weight;
            }
            z[g.column] = height;
            if (height > p.upper[g.column]) return false;
        }
        if (!finite_vector(y)) return false;
        for (int i = p.equalities; i < p.A.rows; ++i)
            if (y[i] > 0) y[i] = 0;
        const auto qx = p.Q.multiply(z);
        const auto aty = part.at.multiply(y);
        // One multiplier must make every forced upper-bound gradient
        // nonpositive. The coefficient is specific to the column.
        for (int k = 0; k < p.A.offsets[1]; ++k) {
            int j = p.A.indices[k];
            y[0] = std::min(y[0], -(qx[j] + p.c[j] + aty[j]) / p.A.values[k]);
        }
        const auto ax = p.A.multiply(z);
        const auto dual = part.at.multiply(y);
        Residuals residual;
        auto check = [&](const Vector& point, const Vector& image, const Vector& hessian) {
            auto r = residuals_from_products(p, point, y, image, hessian, dual);
            if (!r.passes(s) || std::max(r.primal, r.stationarity) > s.abs_tol) return infinity;
            double product = 0;
            for (int i = p.equalities; i < p.A.rows; ++i) {
                double slack = image[i] - p.b[i];
                if (y[i] > 0 || std::min(-y[i], slack) > s.abs_tol ||
                    std::min(-y[i], relative_slack(image[i], p.b[i])) > s.abs_tol + s.rel_tol)
                    return infinity;
                product = std::max(product, std::abs(slack * y[i]));
            }
            double objective = p.constant;
            for (int j = 0; j < p.Q.rows; ++j) objective += point[j] * (0.5 * hessian[j] + p.c[j]);
            if (!std::isfinite(objective)) return infinity;
            residual = r;
            return product;
        };
        const double product = check(z, ax, qx);
        if (!std::isfinite(product)) return false;

        // A large multiplier can amplify roundoff on a tight row. Try one
        // projection sweep on core variables only. Retain the original point
        // unless the full audit passes and the largest product decreases.
        if (product > s.abs_tol && budget.take_pass()) {
            Vector corrected = z;
            for (const auto& h : hard) {
                int i = h.row;
                if (i < 0 || !h.active || std::abs(y[i] * (ax[i] - p.b[i])) <= s.abs_tol) continue;
                double step = (p.b[i] - ax[i]) / (h.length * h.length);
                for (auto [k, v] : h.normal.entries) {
                    int j = part.core[k];
                    corrected[j] = std::clamp(corrected[j] + step * v, p.lower[j], p.upper[j]);
                }
            }
            auto original = residual;
            if (check(corrected, p.A.multiply(corrected), p.Q.multiply(corrected)) < product)
                z.swap(corrected);
            else
                residual = original;
        }
        if (budget.expired()) return false;
        result.residuals = residual;
        trial = {std::move(z), std::move(y)};
        return true;
    }

    enum class Outcome { reject, restart, accept };
    Outcome solve(bool restart, const Settings& s, Budget& budget, Result& result, Start& trial) {
        WorkingSet ws(n, restart);
        if (restart && (!budget.take_pass(2) || !rebuild(ws, budget))) return Outcome::reject;
        int stuck = 0;
        Vector previous;
        double last = 0;
        // A reduced pass includes the projected gradient and, when needed,
        // one conjugate-gradient step with a blocker scan and QR update.
        // Setup, rebuilding and full-space checks are charged separately.
        const int limit = restart ? restart_steps : first_steps;
        for (int iter = 0; iter < limit && budget.take_pass(1); ++iter) {
            if (restart && iter && iter % 500 == 0 && budget.available(2)) {
                if (verify(ws, s, budget, result, trial)) return Outcome::accept;
                if (budget.expired()) return Outcome::reject;
            }
            Vector grad = gradient(), d(n);
            for (int k = ws.size(); k < n; ++k) add(d, ws.basis[k], -dot(grad, ws.basis[k]));
            double nr = dot(d, d);
            if (!std::isfinite(nr)) return Outcome::reject;
            // Release constraints only after resolving the projected gradient.
            // A loose threshold on the second pass causes repeated tie changes.
            if (nr < 1e-12 || stuck > 3) {
                if (!ws.multipliers(grad, groups)) return Outcome::reject;
                double worst = 0;
                auto violates = [&](double mu, double length) {
                    return mu < worst && mu * std::max(1., length) < -1e-8;
                };
                int drop = -1;
                Slack* change = nullptr;
                for (int k = 0; k < ws.size(); ++k) {
                    double mu = ws.work[k].plane->mu;
                    if (violates(mu, ws.work[k].plane->length)) {
                        worst = mu;
                        drop = k;
                    }
                }
                for (auto& g : groups)
                    if (g.pick >= 0 && violates(g.left, g.reference_length())) {
                        worst = g.left;
                        change = &g;
                    }
                if (change || drop >= 0) {
                    if (change)
                        ws.change_reference(*change);
                    else
                        ws.drop(drop);
                    previous.clear();
                    stuck = 0;
                    continue;
                }
                if (!restart || nr < 1e-14 || stuck > 3) break;
            }
            if (!previous.empty()) add(d, previous, nr / last);
            Active block;
            if (!step(grad, d, block)) return Outcome::reject;
            if (block.plane) {
                stuck = ws.insert(block) ? 0 : stuck + 1;
                previous.clear();
            } else {
                previous = std::move(d);
                last = nr;
            }
        }
        if (verify(ws, s, budget, result, trial)) return Outcome::accept;
        return restart ? Outcome::reject : Outcome::restart;
    }
};
} // namespace

bool try_reduced_face(const Problem& p, const Settings& s, Budget& budget, Result& result, Start& trial) {
    Partition part;
    // Reserve room for the first stage, setup and verification.
    if (s.abs_tol <= 0 || !budget.available(2 * (first_steps + 2)) || !part.identify(p) || budget.expired())
        return false;
    // Keep at least half of a finite pass allowance available for normal PDNQP.
    PolishWindow window(budget, result, std::floor((budget.pass_limit - budget.passes) / 2));
    if (!budget.take_pass(2)) return false;
    Search search(p, part);
    if (!search.prepare()) return false;
    auto outcome = search.solve(false, s, budget, result, trial);
    if (outcome == Search::Outcome::restart && budget.available(3))
        outcome = search.solve(true, s, budget, result, trial);
    return outcome == Search::Outcome::accept;
}
} // namespace pdnqp
