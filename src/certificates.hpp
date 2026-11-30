#pragma once
#include "execution.hpp"
#include <optional>

namespace pdnqp {
// Section 3.2.6. Check the outer increments in the original units. For PI the
// minimum of (A' dl)'x over the box must exceed b'dl, with dl_I <= 0.
// For DI the direction must lie in the recession cone and decrease f at infinity.
template <class B> struct Certificates {
    B& d;
    int n, m, eq;
    Csr Q, A, At;
    const double *column, *row, *c, *b, *lower, *upper;
    double objective_scale;
    double *dx, *dl, *adx, *qdx, *atdl;
    Maxima<3>* maxima;
    Sums<4>* sums;
    int affine_budget;
    Certificates(Arena<B>& mem, Csr Q, Csr A, Csr At, const Problem& p, const double* column,
                 const double* row, const double* c, const double* b, const double* lower,
                 const double* upper, double scale, int affine_steps)
        : d(mem.device), n(Q.rows), m(A.rows), eq(p.equalities), Q(Q), A(A), At(At), column(column), row(row),
          c(c), b(b), lower(lower), upper(upper), objective_scale(scale), dx(mem.make(n)), dl(mem.make(m)),
          adx(mem.make(m)), qdx(mem.make(n)), atdl(mem.make(n)), maxima(mem.template make<Maxima<3>>(1)),
          sums(mem.template make<Sums<4>>(1)), affine_budget(eq == m ? affine_steps : 0) {
        // With only equalities and fixed/free variables, the left null space
        // of the free columns is the entire space of candidate Farkas normals.
        // Permit one longer projection for an ill-conditioned affine system.
        for (int i = 0; i < n && affine_budget; ++i) {
            bool free = !finite(p.lower[i]) && !finite(p.upper[i]);
            if (!free && p.lower[i] != p.upper[i])
                affine_budget = 0;
        }
    }

    // A free variable requires A_free' dl = 0. A raw multiplier difference
    // can separate the finite bounds while roundoff or inner-solve error
    // spoils this condition. CGLS projects the candidate off range(A_free)
    // using only A and A'. Every resulting certificate is tested afresh.
    bool polish_primal(double tol, int iterations) {
        auto direction = dx, image = adx, normal = atdl, candidate = dl;
        auto lo = lower, hi = upper, D = column, E = row, rhs = b;
        double scale = objective_scale;
        d.reduce(n, sums, [=] PD_HD(int i) {
            direction[i] = !finite(lo[i]) && !finite(hi[i]) ? normal[i] : 0;
            return Sums<4>{{square(direction[i]), 0, 0, 0}};
        });
        double g2 = read_scalar(d, sums).v[0], initial = g2;
        if (!(g2 > 0) || !finite(g2))
            return false;
        for (int k = 0; k < iterations; ++k) {
            d.multiply(A, direction, image);
            d.reduce(m, sums, [=] PD_HD(int i) { return Sums<4>{{square(image[i]), 0, 0, 0}}; });
            double image_sq = read_scalar(d, sums).v[0];
            if (!(image_sq > 0) || !finite(image_sq))
                break;
            double alpha = g2 / image_sq;
            d.each(m, [=] PD_HD(int i) { candidate[i] -= alpha * image[i]; });
            d.multiply(At, candidate, normal);
            d.reduce(n, sums, [=] PD_HD(int i) {
                double grad = !finite(lo[i]) && !finite(hi[i]) ? normal[i] : 0;
                return Sums<4>{{square(grad), 0, 0, 0}};
            });
            double next = read_scalar(d, sums).v[0];
            if (!finite(next))
                return false;
            if (next <= initial * 1e-24)
                break;
            double beta = next / g2;
            d.each(n, [=] PD_HD(int i) {
                double grad = !finite(lo[i]) && !finite(hi[i]) ? normal[i] : 0;
                direction[i] = grad + beta * direction[i];
            });
            g2 = next;
        }
        int rows = m, cols = n, equalities = eq;
        d.reduce(std::max(n, m), maxima, [=] PD_HD(int i) {
            double y = i < rows ? candidate[i] * E[i] / scale : 0, violation = 0;
            if (i < cols) {
                double a = normal[i] / (scale * D[i]);
                if (!finite(lo[i]))
                    violation = maximum(violation, a);
                if (!finite(hi[i]))
                    violation = maximum(violation, -a);
            }
            return Maxima<3>{{absolute(y), i >= equalities ? maximum(violation, y) : violation, 0}};
        });
        auto norms = read_scalar(d, maxima);
        double length = norms.v[0];
        if (!(length > 0) || !finite(length) || norms.v[1] > tol * length)
            return false;
        d.reduce(std::max(n, m), sums, [=] PD_HD(int i) {
            double value = i < rows ? -rhs[i] * candidate[i] / scale : 0;
            if (i < cols) {
                double bound = normal[i] > 0 ? lo[i] : hi[i];
                if (finite(bound))
                    value += normal[i] * bound / scale;
            }
            return Sums<4>{{value, 0, 0, 0}};
        });
        double separation = read_scalar(d, sums).v[0];
        if (!finite(separation) || separation <= tol * length)
            return false;
        d.each(m, [=] PD_HD(int i) { candidate[i] = candidate[i] * E[i] / (scale * length); });
        return true;
    }

    std::optional<Status> check(const double* x, const double* old_x, const double* lambda,
                                const double* old_lambda, double tol, int polish_steps) {
        auto step = dx, dual = dl;
        auto D = column, E = row;
        const int rows = m, cols = n, equalities = eq;
        const double scale = objective_scale;
        d.each(n, [=] PD_HD(int i) { step[i] = x[i] - old_x[i]; });
        d.each(m, [=] PD_HD(int i) { dual[i] = lambda[i] - old_lambda[i]; });
        d.reduce(std::max(n, m), maxima, [=] PD_HD(int i) {
            return Maxima<3>{{i < cols ? absolute(step[i] * D[i]) : 0,
                              i < rows ? absolute(dual[i] * E[i] / scale) : 0, 0}};
        });
        auto sizes = read_scalar(d, maxima);
        double sn = sizes.v[0], ln = sizes.v[1];
        if ((!finite(sn) || !finite(ln)) || (sn == 0 && ln == 0))
            return {};
        auto ad = adx, qd = qdx, at = atdl;
        auto cost = c, rhs = b, lo = lower, hi = upper;
        if (sn) {
            d.multiply(A, step, ad);
            d.multiply(Q, step, qd);
        }
        if (ln)
            d.multiply(At, dual, at);
        d.reduce(std::max(n, m), maxima, [=] PD_HD(int i) {
            double recession = 0, polar = 0, hessian = 0;
            if (i < cols) {
                if (sn) {
                    double v = step[i] * D[i] / sn;
                    if (finite(lo[i]))
                        recession = maximum(recession, -v);
                    if (finite(hi[i]))
                        recession = maximum(recession, v);
                    hessian = absolute(qd[i] / (scale * D[i]) / sn);
                }
                if (ln) {
                    double a = at[i] / (scale * D[i]) / ln;
                    if (!finite(lo[i]))
                        polar = maximum(polar, a);
                    if (!finite(hi[i]))
                        polar = maximum(polar, -a);
                }
            }
            if (i < rows) {
                if (sn) {
                    double v = ad[i] / E[i] / sn;
                    recession = maximum(recession, i < equalities ? absolute(v) : -v);
                }
                if (ln && i >= equalities)
                    polar = maximum(polar, dual[i] * E[i] / scale / ln);
            }
            return Maxima<3>{{recession, polar, hessian}};
        });
        auto v = read_scalar(d, maxima);
        bool try_primal = ln > 0 && v.v[1] <= tol, try_dual = sn > 0 && v.v[0] <= tol;
        bool screen_primal = try_primal || (ln > 0 && polish_steps > 0);
        if (!screen_primal && !try_dual)
            return {};
        d.reduce(std::max(n, m), sums, [=] PD_HD(int i) {
            double separation = 0, curvature = 0, linear = 0, norm_sq = 0;
            if (screen_primal) {
                if (i < rows)
                    separation -= (rhs[i] / E[i]) * (dual[i] * E[i] / scale / ln);
                if (i < cols) {
                    double a = at[i] / (scale * D[i]) / ln;
                    double bound = a > 0 ? lo[i] : hi[i];
                    if (finite(bound))
                        separation += a * (bound * D[i]);
                }
            }
            if (try_dual && i < cols) {
                double v = step[i] * D[i] / sn;
                curvature = v * (qd[i] / (scale * D[i]) / sn);
                linear = v * cost[i] / (scale * D[i]);
                norm_sq = v * v;
            }
            return Sums<4>{{separation, curvature, linear, norm_sq}};
        });
        auto s = read_scalar(d, sums);
        if (try_primal && finite(s.v[0]) && s.v[0] > tol) {
            d.each(m, [=] PD_HD(int i) { dual[i] = dual[i] * E[i] / scale / ln; });
            return Status::primal_infeasible;
        }
        if (try_dual && finite(s.v[1]) && finite(s.v[2]) &&
            (s.v[1] < -square(tol) * s.v[3] || (v.v[2] <= tol && s.v[2] < -tol))) {
            d.each(n, [=] PD_HD(int i) { step[i] = step[i] * D[i] / sn; });
            return Status::dual_infeasible;
        }
        if (polish_steps && ln > 0 && finite(s.v[0]) && s.v[0] > tol) {
            int steps = std::max(polish_steps, affine_budget);
            affine_budget = 0;
            if (polish_primal(tol, steps))
                return Status::primal_infeasible;
        }
        return {};
    }
};
} // namespace pdnqp
