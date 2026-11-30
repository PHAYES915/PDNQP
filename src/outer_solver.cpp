#include "inner_solver.hpp"
#include "anderson.hpp"
#include "certificates.hpp"
#include <numeric>
#include <stdexcept>

namespace pdnqp {
namespace {
Vector starting_vector(const Vector& given, int n) {
    if (given.empty())
        return Vector(n, 0);
    if (given.size() != std::size_t(n) ||
        !std::all_of(given.begin(), given.end(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid start vector");
    return given;
}
} // namespace

template <class B>
Result solve_on(B& device, const Problem& original, const Settings& s, const Start& start,
                Clock::time_point begun) {
    int n = original.Q.rows, m = original.A.rows, eq = original.equalities;
    Vector initial_x = starting_vector(start.x, n), initial_lambda = starting_vector(start.lambda, m);
    // Section 3.1.1. Scale starts with the same maps used for the data. Keep a
    // supplied primal start (including zero outside a variable bound) as z^0.
    auto scaled = scale_problem(original, initial_x, s);
    const auto& p = scaled.problem;
    double shift = scaled.inverse_gamma, scale = scaled.objective_scale;
    for (int i = 0; i < n; ++i)
        initial_x[i] /= scaled.column[i];
    for (int i = 0; i < m; ++i) {
        if (i >= eq)
            initial_lambda[i] = std::min(0.0, initial_lambda[i]);
        initial_lambda[i] *= scale / scaled.row[i];
    }
    Arena<B> mem(device);
    auto Q = mem.matrix(p.Q), A = mem.matrix(p.A), At = mem.matrix(p.A.transpose());
    auto c = mem.put(p.c), b = mem.put(p.b), lo = mem.put(p.lower), hi = mem.put(p.upper);
    auto dx_scale = mem.put(scaled.column), row_scale = mem.put(scaled.row);
    auto x = mem.put(initial_x), previous_x = mem.make(n);
    auto state = mem.make(n + m), center = state, lambda = state + n, old_state = mem.make(n + m);
    copy(device, n, x, center);
    device.upload(lambda, initial_lambda.data(), m * sizeof(double));
    auto ax = mem.make(m), qx = mem.make(n), atl = mem.make(n);
    auto sigma = mem.make(m), old_residual = mem.make(m), residual = mem.make(m);
    auto active = mem.template make<int>(m);
    auto maxima = mem.template make<Maxima<8>>(1);
    auto change = mem.template make<Maxima<1>>(1);
    auto sums = mem.template make<Sums<2>>(1);
    device.multiply(A, x, ax);
    device.multiply(Q, x, qx);
    device.reduce(std::max(m, n), sums, [=] PD_HD(int i) {
        double distance = 0;
        if (i < m) {
            distance = ax[i] - b[i];
            if (i >= eq)
                distance = minimum(distance, 0);
            old_residual[i] = distance;
        }
        return Sums<2>{{i < n ? x[i] * (0.5 * qx[i] + c[i]) : 0, distance * distance}};
    });
    auto initial = read_scalar(device, sums);
    // Section 3.1.1 refers to QPALM (5.2). Its objective omits the constant.
    double penalty = s.sigma_init * std::max(1.0, std::abs(initial.v[0])) / std::max(1.0, 0.5 * initial.v[1]);
    fill(device, m, sigma, std::min(s.penalty_cap, std::clamp(penalty, 1e-4, 1e4)));
    InnerSolver<B> inner(mem, p, shift, s);
    Certificates<B> cert(mem, Q, A, At, p, dx_scale, row_scale, c, b, lo, hi, scale,
                         s.certificate_affine_polish_steps);
    Anderson<B> anderson(mem, n + m, s);
    Budget budget{begun, s.time_limit, s.kkt_pass_limit};
    Result result;
    result.gamma = 1 / shift;
    double inner_abs = s.inner_abs, inner_rel = s.inner_rel, center_abs = s.center_abs,
           center_rel = s.center_rel;
    bool new_problem = true, penalties_changed = true, have_previous_update = false;
    for (int call = 0; call < s.outer_limit; ++call) {
        if (budget.expired()) {
            result.status = Status::time_limit;
            break;
        }
        if (budget.passes + 1 > budget.pass_limit) {
            result.status = Status::pass_limit;
            break;
        }
        ++result.outer_calls;
        if (new_problem) {
            if (penalties_changed)
                inner.equilibrate(sigma);
            inner.start(x, ax, center, lambda, sigma, c, b, lo, hi, shift);
            ++budget.passes; // H*w, B*w, B'*y at initialization constitute one KKT pass.
        }
        auto status = inner.advance(inner_abs, inner_rel, budget);
        // Algorithm 3 lines 4-8. Exhausting K_in continues the SAME epoch,
        // steps, averages, and data. Only a converged inner point updates ALM.
        if (status == InnerStatus::continued) {
            new_problem = false;
            continue;
        }
        if (status != InnerStatus::converged) {
            result.status = status == InnerStatus::time     ? Status::time_limit
                            : status == InnerStatus::passes ? Status::pass_limit
                                                            : Status::numerical_error;
            break;
        }
        new_problem = true;
        copy(device, n, x, previous_x);
        copy(device, n + m, state, old_state);
        inner.extract(x);
        device.multiply(A, x, ax);
        device.multiply(Q, x, qx);
        // Section 3.2.1, (13). Keep split residuals for the row penalty test.
        device.each(m, [=] PD_HD(int i) {
            double slack = i < eq ? b[i] : maximum(b[i], ax[i] + lambda[i] / sigma[i]);
            residual[i] = ax[i] - slack;
            active[i] = i < eq || slack == b[i];
            double update = lambda[i] + sigma[i] * (ax[i] - b[i]);
            lambda[i] = i < eq ? update : minimum(0, update);
        });
        device.multiply(At, lambda, atl);
        // Section 3.2.2, (14)-(16), on the outer-scaled problem. Finite inner
        // accuracy can leave a negative multiplier on a slack inequality.
        device.reduce(std::max(m, n), maxima, [=] PD_HD(int i) {
            double rp = 0, sp = 1, rd = 0, sd = 1, proximal = 0;
            double split = 0, active_split = 0, complementarity = 0;
            if (i < m) {
                double slack = ax[i] - b[i];
                rp = i < eq ? absolute(slack) : maximum(0, -slack);
                sp = maximum(1, maximum(absolute(ax[i]), absolute(b[i])));
                split = absolute(residual[i]);
                active_split = active[i] ? split : 0;
                // This is the projected complementarity residual after scaling
                // slack by its row magnitude. Small slack or a small multiplier
                // can satisfy the test independently.
                if (i >= eq && slack > 0 && lambda[i] < 0)
                    complementarity = minimum(-lambda[i], slack / sp);
            }
            if (i < n) {
                rd = absolute(x[i] - clip(x[i] - qx[i] - c[i] - atl[i], lo[i], hi[i]));
                sd = maximum(1, maximum(absolute(qx[i]), maximum(absolute(c[i]), absolute(atl[i]))));
                proximal = shift * absolute(x[i] - center[i]);
            }
            return Maxima<8>{{rp, sp, rd, sd, proximal, split, active_split, complementarity}};
        });
        auto norms = read_scalar(device, maxima);
        Residuals kkt{norms.v[0], norms.v[2], norms.v[1], norms.v[3]};
        if (!std::all_of(norms.v, norms.v + 8, [](double v) { return std::isfinite(v); })) {
            result.status = Status::numerical_error;
            break;
        }
        if (kkt.passes(s.abs_tol, s.rel_tol) && norms.v[7] <= s.abs_tol + s.rel_tol) {
            result.status = Status::stationary;
            break;
        }
        double cert_tol = std::min(s.certificate_tol, s.abs_tol > 0 ? s.abs_tol : s.rel_tol);
        // The optional certificate polish is specific to this port. Attempt it
        // only on a persistently infeasible primal iterate and only periodically.
        int polish = (call + 1) % 8 == 0 && kkt.primal > s.abs_tol + s.rel_tol * kkt.primal_scale
                         ? s.certificate_polish_steps
                         : 0;
        if (auto classification = cert.check(x, previous_x, lambda, old_state + n, cert_tol, polish)) {
            result.status = *classification;
            bool primal = *classification == Status::primal_infeasible;
            result.certificate.resize(primal ? m : n);
            device.download(result.certificate.data(), primal ? cert.dl : cert.dx,
                            result.certificate.size() * sizeof(double));
            break;
        }
        // Section 3.2.3, (17). QPALM's proportional update with a slower,
        // configurable growth ceiling. If an inactive row dominates enough to
        // prevent all active rows from growing, normalize by active rows alone.
        double worst = norms.v[5], growth = s.penalty_growth, cap = s.penalty_cap,
               threshold = s.penalty_threshold;
        double active_worst = norms.v[6];
        if (active_worst > 0 && growth * active_worst <= worst)
            worst = active_worst;
        // QPALM's outer guard skips the first update and freezes penalties once
        // feasible. Applying (17) to roundoff there can drive sigma to its cap.
        bool raise_penalties = have_previous_update && kkt.primal > s.abs_tol + s.rel_tol * kkt.primal_scale;
        device.reduce(m, change, [=] PD_HD(int i) {
            double before = sigma[i], magnitude = absolute(residual[i]);
            if (raise_penalties && active[i] && magnitude > threshold * absolute(old_residual[i]) &&
                worst > 0)
                sigma[i] = minimum(cap, before * maximum(1, growth * magnitude / worst));
            old_residual[i] = residual[i];
            return Maxima<1>{{sigma[i] != before ? 1.0 : 0.0}};
        });
        penalties_changed = read_scalar(device, change).v[0] > 0;
        have_previous_update = true;
        // Section 3.2.4, (18). Use the old center in the numerator. Define
        // 0/0 as zero and a positive numerator over zero as the fast rate.
        double ratio =
            kkt.stationarity > 0 ? std::min(1.0, norms.v[4] / kkt.stationarity) : double(norms.v[4] > 0);
        double rate = s.inner_rate_max - (s.inner_rate_max - s.inner_rate_min) * ratio;
        constexpr double roundoff = 32 * std::numeric_limits<double>::epsilon();
        // The floor is an exposed finite-precision choice. QPALM also floors
        // inner tolerances. Here the default allows three extra decimal digits.
        inner_abs = std::max({roundoff, s.inner_floor_ratio * s.abs_tol, inner_abs * rate});
        inner_rel = std::max({roundoff, s.inner_floor_ratio * s.rel_tol, inner_rel * rate});
        // Section 3.2.5, (19)-(20). Tighten the center thresholds only upon acceptance.
        bool moved_center = kkt.primal <= center_abs + center_rel * kkt.primal_scale;
        if (moved_center) {
            copy(device, n, x, center);
            center_abs *= s.center_rate;
            center_rel *= s.center_rate;
        }
        // Section 3.2.7. Discard history whenever the map or feasibility regime changes.
        if (!penalties_changed && moved_center && kkt.primal <= s.abs_tol + s.rel_tol * kkt.primal_scale)
            anderson.apply(old_state, state, n + eq);
        else
            anderson.clear();
    }
    result.x.resize(n);
    result.lambda.resize(m);
    device.download(result.x.data(), x, n * sizeof(double));
    device.download(result.lambda.data(), lambda, m * sizeof(double));
    for (int i = 0; i < n; ++i)
        result.x[i] *= scaled.column[i];
    for (int i = 0; i < m; ++i)
        result.lambda[i] *= scaled.row[i] / scale;
    result.residuals = evaluate(original, result.x, result.lambda);
    auto original_qx = original.Q.multiply(result.x);
    result.objective = original.constant;
    for (int i = 0; i < n; ++i)
        result.objective += result.x[i] * (0.5 * original_qx[i] + original.c[i]);
    result.inner_iterations = budget.accepted;
    result.rejected_steps = budget.rejected;
    result.kkt_passes = budget.passes;
    return result;
}

Result solve(const Problem& p, const Settings& s, Backend backend, const Start& start) {
    auto began = Clock::now();
    p.validate();
    s.validate();
    Result result;
    if (backend == Backend::cpu) {
        Cpu device;
        result = solve_on(device, p, s, start, began);
    } else {
#ifdef __CUDACC__
        Cuda device;
        result = solve_on(device, p, s, start, began);
#else
        throw std::runtime_error("CUDA backend unavailable in this build. Configure with -DPDNQP_CUDA=ON.");
#endif
    }
    result.seconds = std::chrono::duration<double>(Clock::now() - began).count();
    // A final audit can cross the deadline after an outcome was determined.
    if (result.seconds >= s.time_limit && result.status == Status::outer_limit)
        result.status = Status::time_limit;
    return result;
}
} // namespace pdnqp
