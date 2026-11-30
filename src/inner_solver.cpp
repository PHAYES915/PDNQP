#include "inner_solver.hpp"
#include <cmath>

namespace pdnqp {
namespace {
PD_HD double row_max(Csr a, int i) {
    double norm = 0;
    for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k)
        norm = maximum(norm, absolute(a.values[k]));
    return norm;
}
PD_HD inline void commit_component(double& current, double& mean, double trial, double alpha) {
    current = trial;
    mean += alpha * (trial - mean);
}

// Section 3.3.3, (23)-(25). Inner dual sign is opposite the outer sign.
PD_HD inline Maxima<4> point_residual(const InnerData& a, const Point& p, int i) {
    double rp = 0, sp = 1;
    if (i < a.m) {
        rp = absolute(p.Bw[i] - a.rhs[i]);
        sp = maximum(1, maximum(absolute(p.Bw[i]), absolute(a.rhs[i])));
    }
    double grad = p.Hw[i] + a.cost[i] - p.Bty[i];
    double rd = absolute(p.w[i] - clip(p.w[i] - grad, a.lower[i], a.upper[i]));
    double sd = maximum(1, maximum(absolute(p.Hw[i]), maximum(absolute(a.cost[i]), absolute(p.Bty[i]))));
    return Maxima<4>{{rp, sp, rd, sd}};
}
} // namespace

template <class B>
InnerSolver<B>::InnerSolver(Arena<B>& mem, const Problem& p, double shift, const Settings& s)
    : device(mem.device), settings(s) {
    auto hessian = inner_hessian(p, shift), rows = inner_constraints(p), cols = rows.transpose();
    auto& a = data;
    a.n = p.Q.rows;
    a.m = p.A.rows;
    a.eq = p.equalities;
    a.residual = a.n + a.m - a.eq;
    a.size = a.residual + a.m;
    a.H = mem.matrix(hessian);
    a.B = mem.matrix(rows);
    a.Bt = mem.matrix(cols);
    a.base_H = mem.put(hessian.values);
    a.base_B = mem.put(rows.values);
    a.base_Bt = mem.put(cols.values);
    a.column = mem.make(a.size);
    a.row = mem.make(a.m);
    a.lower = mem.make(a.size);
    a.upper = mem.make(a.size);
    a.cost = mem.make(a.size);
    a.rhs = mem.make(a.m);
    a.primal_mass = mem.make(a.size);
    a.dual_mass = mem.make(a.m);
    auto point = [&] {
        return Point{mem.make(a.size), mem.make(a.m), mem.make(a.size), mem.make(a.m), mem.make(a.size)};
    };
    current = point();
    averaged = point();
    candidate = point();
    reference_w = mem.make(a.size);
    reference_y = mem.make(a.m);
    warm_dual = mem.make(a.m);
    fill(device, a.m, warm_dual, 0);
    control = mem.template make<TrialControl>(1);
    check = mem.template make<CheckControl>(1);
    metrics = mem.template make<CheckMetrics>(1);
    energy = mem.template make<Sums<2>>(1);
    movement = mem.template make<Sums<2>>(1);
}

template <class B> void InnerSolver<B>::materialize(const double* sigma) {
    const auto a = data;
    // Section 3.4. Scale numerical values in place. No CSR index, descriptor,
    // graph, or transpose is reconstructed when penalties change.
    device.each(a.size, [=] PD_HD(int i) {
        for (int k = a.H.offsets[i]; k < a.H.offsets[i + 1]; ++k) {
            double h = i < a.residual ? a.base_H[k] : sigma[i - a.residual];
            a.H.values[k] = h * (a.column[i] * a.column[a.H.indices[k]]);
        }
        for (int k = a.Bt.offsets[i]; k < a.Bt.offsets[i + 1]; ++k)
            a.Bt.values[k] = a.base_Bt[k] * (a.column[i] * a.row[a.Bt.indices[k]]);
    });
    device.each(a.m, [=] PD_HD(int i) {
        for (int k = a.B.offsets[i]; k < a.B.offsets[i + 1]; ++k)
            a.B.values[k] = a.base_B[k] * (a.row[i] * a.column[a.B.indices[k]]);
    });
}
template <class B> void InnerSolver<B>::equilibrate(const double* sigma) {
    const auto a = data;
    // Section 3.3.2, (22): physical w = D*w_scaled, so D_r = 1/sqrt(sigma).
    device.each(a.size,
                [=] PD_HD(int i) { a.column[i] = i < a.residual ? 1 : 1 / sqrt(sigma[i - a.residual]); });
    fill(device, a.m, a.row, 1);
    materialize(sigma);
    for (int sweep = 0; sweep < settings.ruiz_sweeps; ++sweep) {
        device.each(a.size, [=] PD_HD(int i) {
            double norm = maximum(row_max(a.H, i), row_max(a.Bt, i));
            if (norm > 0)
                a.column[i] /= sqrt(norm);
        });
        device.each(a.m, [=] PD_HD(int i) {
            double norm = row_max(a.B, i);
            if (norm > 0)
                a.row[i] /= sqrt(norm);
        });
        materialize(sigma);
    }
    // Section 3.3.5, (28a,b). H is symmetric so its CSR row is also its column.
    device.each(a.size, [=] PD_HD(int i) {
        double h_norm = 0, b_norm = 0, weighted = 0;
        for (int k = a.H.offsets[i]; k < a.H.offsets[i + 1]; ++k)
            h_norm += absolute(a.H.values[k]);
        for (int k = a.Bt.offsets[i]; k < a.Bt.offsets[i + 1]; ++k) {
            double v = a.Bt.values[k];
            b_norm += absolute(v);
            if (i < a.residual)
                weighted += sigma[a.Bt.indices[k]] * v * v;
        }
        double mass = h_norm + maximum(b_norm, sqrt(weighted));
        a.primal_mass[i] = mass > 0 ? mass : 1;
    });
    device.each(a.m, [=] PD_HD(int i) {
        double mass = 0;
        for (int k = a.B.offsets[i]; k < a.B.offsets[i + 1]; ++k)
            mass += square(a.B.values[k]) / a.primal_mass[a.B.indices[k]];
        a.dual_mass[i] = mass > 0 ? mass : 1;
    });
}

template <class B>
void InnerSolver<B>::start(const double* x, const double* ax, const double* center, const double* lambda,
                           const double* sigma, const double* c, const double* b, const double* lower,
                           const double* upper, double shift) {
    auto a = data;
    auto p = current;
    auto last_y = warm_dual;
    device.each(a.n, [=] PD_HD(int i) {
        p.w[i] = x[i] / a.column[i];
        a.cost[i] = a.column[i] * (c[i] - shift * center[i]);
        a.lower[i] = lower[i] / a.column[i];
        a.upper[i] = upper[i] / a.column[i];
    });
    // Section 3.3.1, (21). Reconstruct the split at the new lambda and sigma.
    // Inner y has the sign in (10) and its own history, independent of lambda.
    device.each(a.m, [=] PD_HD(int i) {
        double slack = b[i];
        if (i >= a.eq) {
            slack = maximum(b[i], ax[i] + lambda[i] / sigma[i]);
            int j = a.n + i - a.eq;
            p.w[j] = slack / a.column[j];
            a.cost[j] = 0;
            a.lower[j] = b[i] / a.column[j];
            a.upper[j] = infinity;
        }
        int j = a.residual + i;
        p.w[j] = (ax[i] - slack) / a.column[j];
        p.y[i] = last_y[i] / a.row[i];
        a.cost[j] = lambda[i] * a.column[j];
        a.lower[j] = -infinity;
        a.upper[j] = infinity;
        a.rhs[i] = i < a.eq ? a.row[i] * b[i] : 0;
    });
    device.multiply(a.H, p.w, p.Hw);
    device.multiply(a.B, p.w, p.Bw);
    device.multiply(a.Bt, p.y, p.Bty);
    set_point(p, averaged);
    copy(device, a.size, p.w, reference_w);
    copy(device, a.m, p.y, reference_y);
    TrialControl initial{settings.initial_weight, 1, 1, 0, 0, 0, 0, 0, 0};
    // Algorithm 4 takes an initial positive weight. It is configurable because
    // the residual-QP linear cost contains outer multipliers and changes at every call.
    device.upload(control, &initial, sizeof(initial));
    if (!trial_graph) {
        trial_graph = device.capture([this] { trial(); });
        check_graph = device.capture([this] { check_points(); });
        restart_graph[0] = device.capture([this] { restart(current); });
        restart_graph[1] = device.capture([this] { restart(averaged); });
    }
    auto measured = &metrics->initial;
    device.reduce(a.size, measured, [=] PD_HD(int i) { return point_residual(a, p, i); });
    auto result = check;
    device.each(1, [=] PD_HD(int) {
        auto r = measured->v;
        result->baseline = maximum(r[0] / r[1], r[2] / r[3]);
        result->previous_ratio = infinity;
    });
}

template <class B> void InnerSolver<B>::trial() {
    auto a = data;
    auto p = current, avg = averaged, next = candidate;
    auto state = control;
    auto terms = energy;
    double safety = settings.step_safety, shrink = settings.step_shrink;
    int rejection_limit = settings.rejection_limit;
    // PDQP.jl solver_gpu.jl primal and dual kernels, with (29)-(30) replacing
    // the scalar steps. Cached products make (31) cost no additional SpMV.
    device.each(a.size, [=] PD_HD(int i) {
        double alpha = 2.0 / (state->epoch + 2);
        double tau = safety * state->step_factor / (state->weight * a.primal_mass[i]);
        double grad = a.cost[i] + (1 - alpha) * avg.Hw[i] + alpha * p.Hw[i] - p.Bty[i];
        next.w[i] = clip(p.w[i] - tau * grad, a.lower[i], a.upper[i]);
    });
    device.multiply(a.H, next.w, next.Hw);
    device.multiply(a.B, next.w, next.Bw);
    device.each(a.m, [=] PD_HD(int i) {
        double beta = double(state->epoch) / (state->epoch + 1);
        double eta = safety * state->step_factor * state->weight / a.dual_mass[i];
        next.y[i] = p.y[i] + eta * (a.rhs[i] - next.Bw[i] - beta * (next.Bw[i] - p.Bw[i]));
    });
    device.multiply(a.Bt, next.y, next.Bty);
    device.reduce(a.size, terms, [=] PD_HD(int i) {
        double dw = next.w[i] - p.w[i];
        double metric = state->weight * a.primal_mass[i] * square(dw);
        if (i < a.m)
            metric += a.dual_mass[i] * square(next.y[i] - p.y[i]) / state->weight;
        double interaction =
            0.5 * absolute(dw * (next.Hw[i] - p.Hw[i])) + absolute(dw * (next.Bty[i] - p.Bty[i]));
        return Sums<2>{{metric, interaction}};
    });
    device.each(1, [=] PD_HD(int) {
        // Section 3.3.6, (31), sums of elementwise absolute interactions.
        state->accept = 0;
        if (state->failed)
            return;
        double movement_energy = 0.5 * terms->v[0] / (safety * state->step_factor);
        if (!finite(movement_energy) || !finite(terms->v[1])) {
            state->failed = 1;
            return;
        }
        if (movement_energy < terms->v[1]) {
            state->step_factor *= shrink;
            ++state->rejected;
            if (++state->consecutive_rejections >= rejection_limit)
                state->failed = 1;
            return;
        }
        state->accept = 1;
        state->average_weight = 2.0 / (state->epoch + 2);
        ++state->accepted;
        ++state->epoch;
        state->consecutive_rejections = 0;
    });
    device.each(a.size, [=] PD_HD(int i) {
        if (!state->accept)
            return;
        double alpha = state->average_weight;
        commit_component(p.w[i], avg.w[i], next.w[i], alpha);
        commit_component(p.Hw[i], avg.Hw[i], next.Hw[i], alpha);
        commit_component(p.Bty[i], avg.Bty[i], next.Bty[i], alpha);
        if (i < a.m) {
            commit_component(p.y[i], avg.y[i], next.y[i], alpha);
            commit_component(p.Bw[i], avg.Bw[i], next.Bw[i], alpha);
        }
    });
}
template <class B> void InnerSolver<B>::set_point(Point from, Point to) {
    int m = data.m;
    device.each(data.size, [=] PD_HD(int i) {
        to.w[i] = from.w[i];
        to.Hw[i] = from.Hw[i];
        to.Bty[i] = from.Bty[i];
        if (i < m) {
            to.y[i] = from.y[i];
            to.Bw[i] = from.Bw[i];
        }
    });
}
template <class B> void InnerSolver<B>::check_points() {
    auto a = data;
    auto cur = current, avg = averaged;
    auto measured = &metrics->candidates;
    // Compare both points in one pass over the bounds and right-hand side.
    // Both points already have all three sparse products cached.
    device.reduce(a.size, measured, [=] PD_HD(int i) {
        auto c = point_residual(a, cur, i);
        auto m = point_residual(a, avg, i);
        return Maxima<8>{{c.v[0], c.v[1], c.v[2], c.v[3], m.v[0], m.v[1], m.v[2], m.v[3]}};
    });
    auto result = check;
    auto trial_state = control;
    double sufficient = settings.restart_sufficient, necessary = settings.restart_necessary;
    double fraction = settings.restart_fraction;
    device.each(1, [=] PD_HD(int) {
        // Sections 3.3.3 and 3.3.7. Prefer a passing point, then the one with
        // the smaller relative KKT residual. PDQP's restart tests use progress
        // since the last restart and the fraction of iterations in this epoch.
        double scores[2];
        bool passes[2];
        for (int i = 0; i < 2; ++i) {
            auto r = measured->v + 4 * i;
            if (!finite(r[0]) || !finite(r[1]) || !finite(r[2]) || !finite(r[3])) {
                result->action = CheckAction::error;
                return;
            }
            passes[i] = r[0] <= result->abs_tol + result->rel_tol * r[1] &&
                        r[2] <= result->abs_tol + result->rel_tol * r[3];
            scores[i] = maximum(r[0] / r[1], r[2] / r[3]);
        }
        int best = scores[1] < scores[0] ? 1 : 0;
        if (passes[0] || passes[1]) {
            result->best = passes[best] ? best : 1 - best;
            result->action = CheckAction::finish;
            return;
        }
        result->best = best;
        double score = scores[best];
        double ratio = result->baseline > 0 ? score / result->baseline : infinity;
        if (trial_state->epoch >= fraction * trial_state->accepted || ratio < sufficient ||
            (ratio < necessary && ratio > result->previous_ratio)) {
            result->baseline = score;
            result->previous_ratio = infinity;
            result->action = CheckAction::restart;
        } else {
            result->previous_ratio = ratio;
            result->action = CheckAction::keep_iterating;
        }
    });
}
template <class B> void InnerSolver<B>::restart(Point chosen) {
    auto rw = reference_w, ry = reference_y;
    int m = data.m;
    device.reduce(data.size, movement, [=] PD_HD(int i) {
        double dw = chosen.w[i] - rw[i];
        rw[i] = chosen.w[i];
        double dy = 0;
        if (i < m) {
            dy = chosen.y[i] - ry[i];
            ry[i] = chosen.y[i];
        }
        return Sums<2>{{dw * dw, dy * dy}};
    });
    auto length = movement;
    auto state = control;
    double smoothing = settings.weight_smoothing;
    device.each(1, [=] PD_HD(int) {
        // Section 3.3.4, (26)-(27). Logs of squared distances avoid a ratio overflow.
        double primal = length->v[0], dual = length->v[1];
        if (primal > 0 && dual > 0 && finite(primal) && finite(dual)) {
            double log_ratio = 0.5 * (log(dual) - log(primal));
            state->weight = exp(smoothing * log_ratio + (1 - smoothing) * log(state->weight));
        }
        state->epoch = 0;
        state->step_factor = 1;
    });
    if (chosen.w != current.w)
        set_point(chosen, current);
    set_point(current, averaged);
}

template <class B> InnerStatus InnerSolver<B>::advance(double abs_tol, double rel_tol, Budget& budget) {
    auto result = check;
    device.each(1, [=] PD_HD(int) {
        result->abs_tol = abs_tol;
        result->rel_tol = rel_tol;
    });
    TrialControl ctl = read_scalar(device, control);
    const auto end = ctl.accepted + settings.inner_limit;
    while (ctl.accepted < end) {
        if (budget.expired())
            return InnerStatus::time;
        if (budget.passes + 1 > budget.pass_limit)
            return InnerStatus::passes;
        // PDQP.jl checks the first few iterates, then periodically. Queue graphs
        // up to the next check. Rejections never advance an accepted-step limit.
        int batch =
            ctl.accepted < 10 ? 1 : settings.check_interval - int(ctl.accepted % settings.check_interval);
        batch = int(std::min<std::int64_t>(batch, end - ctl.accepted));
        if (budget.pass_limit - budget.passes < batch)
            batch = int(budget.pass_limit - budget.passes);
        auto before = ctl;
        for (int j = 0; j < batch; ++j)
            trial_graph();
        budget.passes += batch;
        ctl = read_scalar(device, control);
        budget.accepted += ctl.accepted - before.accepted;
        budget.rejected += ctl.rejected - before.rejected;
        if (ctl.failed)
            return InnerStatus::error;
        if (budget.expired())
            return InnerStatus::time;
        if (ctl.accepted == before.accepted)
            continue;
        // A work-budget boundary can split an epoch. Keep the restart/check
        // schedule independent of K_in when Algorithm 3 continues that epoch.
        if (ctl.accepted >= 10 && ctl.accepted % settings.check_interval != 0)
            continue;
        check_graph();
        auto decision = read_scalar(device, check);
        if (decision.action == CheckAction::error)
            return InnerStatus::error;
        if (decision.action == CheckAction::finish) {
            if (decision.best)
                set_point(averaged, current);
            return InnerStatus::converged;
        }
        if (decision.action == CheckAction::restart)
            restart_graph[decision.best]();
    }
    return InnerStatus::continued;
}
template <class B> void InnerSolver<B>::extract(double* x) {
    auto a = data;
    auto p = current;
    auto y = warm_dual;
    device.each(a.n, [=] PD_HD(int i) { x[i] = p.w[i] * a.column[i]; });
    device.each(a.m, [=] PD_HD(int i) { y[i] = p.y[i] * a.row[i]; });
}
template class InnerSolver<Cpu>;
#ifdef __CUDACC__
template class InnerSolver<Cuda>;
#endif
} // namespace pdnqp
