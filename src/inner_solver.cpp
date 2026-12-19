#include "inner_solver.hpp"
#include <cmath>
#include <type_traits>

namespace pdnqp {
namespace {
#if (defined(__clang__) || defined(__GNUC__)) && !defined(__CUDACC__)
#define PD_LAMBDA_INLINE __attribute__((always_inline))
#else
#define PD_LAMBDA_INLINE
#endif
constexpr int warp_row_threshold = 128;

template <class Offsets> PD_HD bool long_scaling_row(Offsets h, Offsets bt, Offsets b, int m, int i) {
    return h[i + 1] - h[i] >= warp_row_threshold || bt[i + 1] - bt[i] >= warp_row_threshold ||
           (i < m && b[i + 1] - b[i] >= warp_row_threshold);
}

// Section 3.4. A Ruiz sweep measures the values that materialization would
// write. Specialize at compile time so only the final sweep writes to CSR.
// The residual block of H consists entirely of the live penalty diagonal.
struct ScalingRow {
    int row, lane, stride;

    template <bool write, bool fuse_mass = false, bool safe = true>
    PD_HD inline double apply(Csr a, const double* base, double left, const double* right,
                              const double* diagonal = nullptr, double* row_abs = nullptr,
                              const double* sigma = nullptr, double* row_weighted = nullptr) const {
        double norm = 0, sum_abs = 0, sum_weighted = 0;
        const int* __restrict__ idx = a.indices;
        const double* __restrict__ base_p = base;
        const double* __restrict__ right_p = right;
        double* __restrict__ val_p = a.values;
        for (auto k = std::int64_t(a.offsets[row]) + lane; k < a.offsets[row + 1]; k += stride) {
            const double entry = diagonal ? *diagonal : base_p[k];
            const int col = idx[k];
            const double value =
                safe ? scaled_entry(entry, left, right_p[col]) : entry * (left * right_p[col]);
            if constexpr (write) {
                val_p[k] = value;
                if constexpr (fuse_mass) {
                    sum_abs += absolute(value);
                    if (sigma) sum_weighted += sigma[col] * value * value;
                }
            } else if constexpr (safe) {
                norm = !finite(value) ? infinity : maximum(norm, absolute(value));
            } else {
#ifdef __CUDA_ARCH__
                norm = fmax(norm, absolute(value));
#else
                const double av = absolute(value);
                if (av > norm) norm = av;
#endif
            }
        }
        if constexpr (write && fuse_mass) {
            *row_abs = sum_abs;
            if (row_weighted) *row_weighted = sum_weighted;
        }
        return norm;
    }
};

PD_HD inline void commit_value(double& current, double& mean, double trial, double alpha, bool alpha_one) {
    current = trial;
    // The first trial after initialization or a restart carries the entire
    // weight. Subtracting a much larger old value can erase the accepted one.
    mean = alpha_one ? trial : mean + alpha * (trial - mean);
}
PD_HD inline void commit_component(double& current, double& mean, double trial, double alpha) {
    commit_value(current, mean, trial, alpha, alpha == 1);
}
PD_HD inline void copy_component(Point from, Point to, int m, int i) {
    to.w[i] = from.w[i];
    to.Hw[i] = from.Hw[i];
    to.Bty[i] = from.Bty[i];
    if (i < m) {
        to.y[i] = from.y[i];
        to.Bw[i] = from.Bw[i];
    }
}

PD_HD inline Maxima<4> point_residual_values(double w, double hw, double cost, double bty,
                                             double lo, double hi, bool has_row,
                                             double bw, double rhs) {
    double rp = 0, sp = 1;
    if (has_row) {
        rp = absolute(bw - rhs);
        sp = maximum(1, maximum(absolute(bw), absolute(rhs)));
    }
    const double grad = hw + cost - bty;
    const double rd = absolute(w - clip(w - grad, lo, hi));
    const double sd = maximum(1, maximum(absolute(hw), maximum(absolute(cost), absolute(bty))));
    return Maxima<4>{{rp, sp, rd, sd}};
}

// Section 3.3.3, (23)-(25). Inner dual sign is opposite the outer sign.
PD_HD inline Maxima<4> point_residual(const InnerData& a, const Point& p, int i) {
    const bool has_row = i < a.m;
    return point_residual_values(p.w[i], p.Hw[i], a.cost[i], p.Bty[i], a.lower[i], a.upper[i],
                                 has_row, has_row ? p.Bw[i] : 0, has_row ? a.rhs[i] : 0);
}
// An accepted candidate is consumed exactly once. Only the same component
// is read here and overwritten by the following primal step.
PD_HD inline void commit_accepted(Point p, Point avg, Point next, const TrialControl* state, int m, int i) {
    if (!state->accept) return;
    double alpha = state->average_weight;
    commit_component(p.w[i], avg.w[i], next.w[i], alpha);
    commit_component(p.Hw[i], avg.Hw[i], next.Hw[i], alpha);
    commit_component(p.Bty[i], avg.Bty[i], next.Bty[i], alpha);
    if (i < m) {
        commit_component(p.y[i], avg.y[i], next.y[i], alpha);
        commit_component(p.Bw[i], avg.Bw[i], next.Bw[i], alpha);
    }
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
    a.H = mem.matrix(hessian, true, s.short_row_spmv);
    a.B = mem.matrix(rows, true, s.short_row_spmv);
    a.Bt = mem.matrix(cols, true, s.short_row_spmv);
#ifdef __CUDACC__
    if constexpr (std::is_same_v<B, Cuda>) {
        // The sparsity pattern persists through penalty updates. List the long
        // rows once so each sweep can give them a full warp.
        std::vector<int> rows_for_warps;
        for (int i = 0; i < a.size; ++i)
            if (long_scaling_row(hessian.offsets.data(), cols.offsets.data(), rows.offsets.data(), a.m, i))
                rows_for_warps.push_back(i);
        long_row_count = int(rows_for_warps.size());
        if (long_row_count) long_rows = mem.put(rows_for_warps);
    }
#endif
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
    a.scaling_unsafe = mem.template make<int>(1);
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
    control = mem.template make<TrialControl>();
    check = mem.template make<CheckControl>();
    metrics = mem.template make<CheckMetrics>();
    energy = mem.template make<Sums<2>>();
    movement = mem.template make<Sums<2>>();
}

// Keep extended device lambdas outside if constexpr for NVCC's Windows host
// frontend. The same row partition is reused by every captured sweep.
#ifdef __CUDACC__
template <class F>
void dispatch_scaling_rows(Cuda& device, InnerData a, int size, const int* rows, int count, F operation) {
    device.each(size, [=] __device__(int i) {
        if (!long_scaling_row(a.H.offsets, a.Bt.offsets, a.B.offsets, a.m, i)) operation(i, 0, 1);
    });
    device.each_warp(count, [=] __device__(int j, int lane) {
        if (rows[j] < size) operation(rows[j], lane, 32);
    });
}
#endif

template <class B>
template <class F>
void InnerSolver<B>::for_scaling_rows(F operation, bool parallel, int count) {
    const auto a = data;
    const int size = count < 0 ? a.size : count;
    if (!size) return;
#ifdef __CUDACC__
    if constexpr (std::is_same_v<B, Cuda>) {
        if (parallel && long_row_count) {
            dispatch_scaling_rows(device, a, size, long_rows, long_row_count, operation);
            return;
        }
    }
#else
    (void)parallel;
#endif
    device.each(size, [=] PD_HD(int i) { operation(i, 0, 1); });
}

template <class B> template <bool write, bool safe> void InnerSolver<B>::scale_rows(const double* sigma) {
    const auto a = data;
    if constexpr (std::is_same_v<B, Cpu> && !write && !safe) {
        bool run_serial = true;
#ifdef PDNQP_OPENMP
        run_serial = !Cpu::parallel(a.size);
#endif
        if (run_serial) {
            const int* __restrict__ h_off = a.H.offsets;
            const int* __restrict__ h_idx = a.H.indices;
            const double* __restrict__ base_h = a.base_H;
            const int* __restrict__ b_off = a.B.offsets;
            const int* __restrict__ b_idx = a.B.indices;
            const double* __restrict__ base_b = a.base_B;
            const double* __restrict__ col = a.column;
            const double* __restrict__ row = a.row;
            const double* __restrict__ sig = sigma;
            double* __restrict__ pm = a.primal_mass;
            double* __restrict__ dm = a.dual_mass;

            for (int i = 0; i < a.residual; ++i) {
                const double ci = col[i];
                const int begin = h_off[i], end = h_off[i + 1];
                double norm0 = 0, norm1 = 0;
                int k = begin;
                for (; k + 1 < end; k += 2) {
                    const double av0 = absolute(base_h[k] * (ci * col[h_idx[k]]));
                    const double av1 = absolute(base_h[k + 1] * (ci * col[h_idx[k + 1]]));
                    if (av0 > norm0) norm0 = av0;
                    if (av1 > norm1) norm1 = av1;
                }
                if (k < end) {
                    const double av = absolute(base_h[k] * (ci * col[h_idx[k]]));
                    if (av > norm0) norm0 = av;
                }
                pm[i] = norm1 > norm0 ? norm1 : norm0;
            }
            for (int i = a.residual; i < a.size; ++i) {
                const double ci = col[i];
                const double entry = sig[i - a.residual];
                const int begin = h_off[i], end = h_off[i + 1];
                double norm = 0;
                for (int k = begin; k < end; ++k) {
                    const double av = absolute(entry * (ci * col[h_idx[k]]));
                    if (av > norm) norm = av;
                }
                pm[i] = norm;
            }
            for (int i = 0; i < a.m; ++i) {
                const double ri = row[i];
                double rnorm = 0;
                const int begin = b_off[i], end = b_off[i + 1];
                for (int k = begin; k < end; ++k) {
                    const int j = b_idx[k];
                    const double av = absolute(base_b[k] * (ri * col[j]));
                    if (av > rnorm) rnorm = av;
                    if (av > pm[j]) pm[j] = av;
                }
                dm[i] = rnorm;
            }
            return;
        }
    }
    for_scaling_rows([=] PD_HD(int i, int lane, int stride) {
        const ScalingRow row{i, lane, stride};
        const auto diagonal = i < a.residual ? nullptr : sigma + (i - a.residual);
        double col = row.apply<write, false, safe>(a.H, a.base_H, a.column[i], a.column, diagonal);
        col = maximum(col, row.apply<write, false, safe>(a.Bt, a.base_Bt, a.column[i], a.row));
        double norm = i < a.m ? row.apply<write, false, safe>(a.B, a.base_B, a.row[i], a.column) : 0;
        if constexpr (write) return;
#ifdef __CUDA_ARCH__
        if (stride == 32) {
            for (int step = 16; step; step /= 2) {
                col = maximum(col, __shfl_down_sync(0xffffffffu, col, step));
                norm = maximum(norm, __shfl_down_sync(0xffffffffu, norm, step));
            }
        }
#endif
        if (lane == 0) {
            a.primal_mass[i] = col;
            if (i < a.m) a.dual_mass[i] = norm;
        }
    });
}

template <class B>
template <bool safe>
void InnerSolver<B>::write_and_mass(const double* sigma, bool weighted_mass, bool fuse_mass) {
    if (!fuse_mass) {
        scale_rows<true, safe>(sigma);
        return;
    }
    const auto a = data;
    auto row_op = [=] PD_HD(int i, int lane, int stride) PD_LAMBDA_INLINE {
        const ScalingRow row{i, lane, stride};
        const auto diagonal = i < a.residual ? nullptr : sigma + (i - a.residual);
        double h_norm = 0, b_norm = 0, weighted = 0;
        row.apply<true, true, safe>(a.H, a.base_H, a.column[i], a.column, diagonal, &h_norm);
        row.apply<true, true, safe>(a.Bt, a.base_Bt, a.column[i], a.row, nullptr, &b_norm,
                                    weighted_mass && i < a.residual ? sigma : nullptr, &weighted);
        if (i < a.m) row.apply<true, false, safe>(a.B, a.base_B, a.row[i], a.column);
        const auto sums = row_sum(stride, Sums<3>{{h_norm, b_norm, weighted}});
        if (lane == 0) {
            const double mass = sums.v[0] + maximum(sums.v[1], sqrt(sums.v[2]));
            a.primal_mass[i] = finite(mass) && mass > 0 ? mass : 1;
        }
    };
    if constexpr (std::is_same_v<B, Cpu>) {
        device.each(a.size, [=](int i) PD_LAMBDA_INLINE { row_op(i, 0, 1); });
    } else {
        for_scaling_rows(row_op, settings.warp_mass);
    }
}

template <class B>
void reset_scaling_flag(B& device, int* flag) {
    device.each(1, [=] PD_HD(int) { *flag = 0; });
}

template <class B> template <bool write> void InnerSolver<B>::scale_rows_device(const double* sigma) {
    const auto a = data;
    for_scaling_rows([=] PD_HD(int i, int lane, int stride) {
        const ScalingRow row{i, lane, stride};
        const auto diagonal = i < a.residual ? nullptr : sigma + (i - a.residual);
        const bool safe_now = *a.scaling_unsafe != 0;
        double col = 0, norm = 0;
        if (!safe_now) {
            col = row.apply<write, false, false>(a.H, a.base_H, a.column[i], a.column, diagonal);
            const double bt_norm = row.apply<write, false, false>(a.Bt, a.base_Bt, a.column[i], a.row);
#ifdef __CUDA_ARCH__
            col = fmax(col, bt_norm);
#else
            col = maximum(col, bt_norm);
#endif
            norm = i < a.m ? row.apply<write, false, false>(a.B, a.base_B, a.row[i], a.column) : 0;
            if constexpr (write) return;
#ifdef __CUDA_ARCH__
            if (stride == 32) {
                for (int step = 16; step; step /= 2) {
                    col = fmax(col, __shfl_down_sync(0xffffffffu, col, step));
                    norm = fmax(norm, __shfl_down_sync(0xffffffffu, norm, step));
                }
            }
#endif
        } else {
            col = row.apply<write, false, true>(a.H, a.base_H, a.column[i], a.column, diagonal);
            col = maximum(col, row.apply<write, false, true>(a.Bt, a.base_Bt, a.column[i], a.row));
            norm = i < a.m ? row.apply<write, false, true>(a.B, a.base_B, a.row[i], a.column) : 0;
            if constexpr (write) return;
#ifdef __CUDA_ARCH__
            if (stride == 32) {
                for (int step = 16; step; step /= 2) {
                    col = maximum(col, __shfl_down_sync(0xffffffffu, col, step));
                    norm = maximum(norm, __shfl_down_sync(0xffffffffu, norm, step));
                }
            }
#endif
        }
        if (lane == 0) {
            a.primal_mass[i] = col;
            if (i < a.m) a.dual_mass[i] = norm;
        }
    });
}

template <class B>
void InnerSolver<B>::write_and_mass_device(const double* sigma, bool weighted_mass, bool fuse_mass) {
    if (!fuse_mass) {
        scale_rows_device<true>(sigma);
        return;
    }
    const auto a = data;
    for_scaling_rows(
        [=] PD_HD(int i, int lane, int stride) {
            const ScalingRow row{i, lane, stride};
            const auto diagonal = i < a.residual ? nullptr : sigma + (i - a.residual);
            const bool safe_now = *a.scaling_unsafe != 0;
            double h_norm = 0, b_norm = 0, weighted = 0;
            if (!safe_now) {
                row.apply<true, true, false>(a.H, a.base_H, a.column[i], a.column, diagonal, &h_norm);
                row.apply<true, true, false>(a.Bt, a.base_Bt, a.column[i], a.row, nullptr, &b_norm,
                                             weighted_mass && i < a.residual ? sigma : nullptr, &weighted);
                if (i < a.m) row.apply<true, false, false>(a.B, a.base_B, a.row[i], a.column);
            } else {
                row.apply<true, true, true>(a.H, a.base_H, a.column[i], a.column, diagonal, &h_norm);
                row.apply<true, true, true>(a.Bt, a.base_Bt, a.column[i], a.row, nullptr, &b_norm,
                                            weighted_mass && i < a.residual ? sigma : nullptr, &weighted);
                if (i < a.m) row.apply<true, false, true>(a.B, a.base_B, a.row[i], a.column);
            }
            const auto sums = row_sum(stride, Sums<3>{{h_norm, b_norm, weighted}});
            if (lane == 0) {
                const double mass = sums.v[0] + maximum(sums.v[1], sqrt(sums.v[2]));
                a.primal_mass[i] = finite(mass) && mass > 0 ? mass : 1;
            }
        },
        settings.warp_mass);
}

template <class B> void InnerSolver<B>::equilibrate(const double* sigma) {
    const auto a = data;
    if constexpr (!std::is_same_v<B, Cpu>) reset_scaling_flag(device, a.scaling_unsafe);
    // Section 3.3.2, (22): physical w = D*w_scaled, so D_r = 1/sqrt(sigma).
    device.each(a.size, [=] PD_HD(int i) {
        const double c = i < a.residual ? 1 : 1 / sqrt(sigma[i - a.residual]);
        a.column[i] = c;
        if (i < a.m) a.row[i] = 1;
#ifdef __CUDA_ARCH__
        bool bad = !(c >= 1e-150 && c <= 1e150);
        if (i >= a.residual) {
            const double s = sigma[i - a.residual];
            bad = bad || !(s > 0 && finite(s));
        }
        if (bad) atomicExch(a.scaling_unsafe, 1);
#endif
    });
    bool sigma_safe = true;
    if constexpr (std::is_same_v<B, Cpu>) {
        for (int i = 0; i < a.m; ++i) {
            if (!std::isfinite(sigma[i]) || !(sigma[i] > 0)) {
                sigma_safe = false;
                break;
            }
        }
    }
    auto need_safe = [&]() {
        if constexpr (std::is_same_v<B, Cpu>) {
            if (!sigma_safe) return true;
            for (int i = 0; i < a.size; ++i) {
                const double s = a.column[i];
                if (!(s >= 1e-150 && s <= 1e150)) return true;
            }
            for (int i = 0; i < a.m; ++i) {
                const double s = a.row[i];
                if (!(s >= 1e-150 && s <= 1e150)) return true;
            }
            return false;
        } else {
            return true;
        }
    };
    for (int sweep = 0; sweep < settings.ruiz_sweeps; ++sweep) {
        // The mass buffers temporarily hold pre-sweep norms on both sides.
        if constexpr (std::is_same_v<B, Cpu>) {
            if (need_safe())
                scale_rows<false, true>(sigma);
            else
                scale_rows<false, false>(sigma);
        } else {
            scale_rows_device<false>(sigma);
        }
        device.each(a.size, [=] PD_HD(int i) {
            if (a.primal_mass[i] > 0) a.column[i] /= sqrt(a.primal_mass[i]);
            if (i < a.m && a.dual_mass[i] > 0) a.row[i] /= sqrt(a.dual_mass[i]);
#ifdef __CUDA_ARCH__
            const double c = a.column[i];
            bool bad = !(c >= 1e-150 && c <= 1e150);
            if (i < a.m) {
                const double r = a.row[i];
                bad = bad || !(r >= 1e-150 && r <= 1e150);
            }
            if (bad) atomicExch(a.scaling_unsafe, 1);
#endif
        });
    }
    // Section 3.3.5, (28a,b). H is symmetric so its CSR row is also its column.
    const bool weighted_mass = !settings.scaled_primal_mass;
    const bool fuse_mass = settings.warp_mass || !long_row_count;
    if constexpr (std::is_same_v<B, Cpu>) {
        if (need_safe())
            write_and_mass<true>(sigma, weighted_mass, fuse_mass);
        else
            write_and_mass<false>(sigma, weighted_mass, fuse_mass);
    } else {
        write_and_mass_device(sigma, weighted_mass, fuse_mass);
    }
    if (!fuse_mass) {
        for_scaling_rows(
            [=] PD_HD(int i, int lane, int stride) {
                double h_norm = 0, b_norm = 0, weighted = 0;
                for (auto k = std::int64_t(a.H.offsets[i]) + lane; k < a.H.offsets[i + 1]; k += stride)
                    h_norm += absolute(a.H.values[k]);
                for (auto k = std::int64_t(a.Bt.offsets[i]) + lane; k < a.Bt.offsets[i + 1]; k += stride) {
                    double v = a.Bt.values[k];
                    b_norm += absolute(v);
                    if (weighted_mass && i < a.residual) weighted += sigma[a.Bt.indices[k]] * v * v;
                }
                const auto sums = row_sum(stride, Sums<3>{{h_norm, b_norm, weighted}});
                if (lane == 0) {
                    const double mass = sums.v[0] + maximum(sums.v[1], sqrt(sums.v[2]));
                    a.primal_mass[i] = finite(mass) && mass > 0 ? mass : 1;
                }
            },
            settings.warp_mass);
    }
    // The dual rows read arbitrary primal entries. Keep a kernel boundary
    // between the two reductions, including during CUDA graph replay.
    for_scaling_rows(
        [=] PD_HD(int i, int lane, int stride) {
            double mass = 0;
            for (auto k = std::int64_t(a.B.offsets[i]) + lane; k < a.B.offsets[i + 1]; k += stride)
                mass += square(a.B.values[k]) / a.primal_mass[a.B.indices[k]];
            mass = row_sum(stride, Sums<1>{{mass}}).v[0];
            if (lane == 0) a.dual_mass[i] = finite(mass) && mass > 0 ? mass : 1;
        },
        settings.warp_mass, a.m);
}

template <class B>
void InnerSolver<B>::start(const double* x, const double* ax, const double* center, const double* lambda,
                           const double* sigma, const double* c, const double* b, const double* lower,
                           const double* upper, double shift, bool same_scaling) {
    auto a = data;
    auto p = current;
    auto last_y = warm_dual;
    const bool consistent = settings.consistent_dual_start;
    // Section 3.3.1, (21). Reconstruct the split at the new lambda and sigma.
    // Inner y has the sign in (10) and its own history, independent of lambda.
    device.each(std::max(a.n, a.m), [=] PD_HD(int i) {
        if (i < a.n) {
            p.w[i] = x[i] / a.column[i];
            a.cost[i] = a.column[i] * (c[i] - shift * center[i]);
            a.lower[i] = lower[i] / a.column[i];
            a.upper[i] = upper[i] / a.column[i];
        }
        if (i < a.m) {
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
            double y0 = last_y[i];
            if (consistent) {
                double predicted = lambda[i] + sigma[i] * (ax[i] - b[i]);
                if (finite(predicted)) y0 = i < a.eq ? -predicted : maximum(0, -predicted);
            }
            p.y[i] = y0 / a.row[i];
            a.cost[j] = lambda[i] * a.column[j];
            a.lower[j] = -infinity;
            a.upper[j] = infinity;
            a.rhs[i] = i < a.eq ? a.row[i] * b[i] : 0;
        }
    });
    device.multiply(a.H, p.w, p.Hw);
    device.multiply(a.B, p.w, p.Bw);
    device.multiply(a.Bt, p.y, p.Bty);
    const double weight = settings.persist_primal_weight && same_scaling && host_control.weight > 0 &&
                                  std::isfinite(host_control.weight)
                              ? host_control.weight
                              : settings.initial_weight;
    const double factor = settings.step_expansion_cap > 1 && same_scaling && host_control.step_factor > 0 &&
                                  std::isfinite(host_control.step_factor)
                              ? std::min(settings.step_expansion_cap, host_control.step_factor)
                              : 1;
    const TrialControl initial{weight, factor, 1, 0, 0, 0, 0, 0, 0};
    host_control = initial;
    if (!trial_graph) {
        trial_graph = device.capture([this] { trial(); });
        check_graph = device.capture([this] { check_points(true); });
        if (settings.stop_check_interval > 0 && settings.stop_check_interval < settings.check_interval)
            stop_graph = device.capture([this] { check_points(false); });
        restart_graph[0] = device.capture([this] { restart(current); });
        restart_graph[1] = device.capture([this] { restart(averaged); });
    }
    // Initialize the average and restart references in the same traversal as
    // the initial residual. All products are ready before this kernel runs.
    auto measured = &metrics->initial;
    auto avg = averaged;
    auto rw = reference_w, ry = reference_y;
    device.reduce(a.size, measured, [=] PD_HD(int i) {
        copy_component(p, avg, a.m, i);
        rw[i] = p.w[i];
        if (i < a.m) ry[i] = p.y[i];
        return point_residual(a, p, i);
    });
    auto state = control;
    auto result = check;
    device.each(1, [=] PD_HD(int) {
        *state = initial;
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
    double recovery = settings.step_recovery;
    const double expansion = settings.step_expansion_cap;
    // PDQP.jl solver_gpu.jl primal and dual kernels, with (29)-(30) replacing
    // the scalar steps. Cached products make (31) cost no additional SpMV.
    const bool fused = settings.fused_trial;
    auto update_primal = [=] PD_HD(int i) {
        if (fused) commit_accepted(p, avg, next, state, a.m, i);
        double alpha = 2.0 / (state->epoch + 2);
        double tau = safety * state->step_factor / (state->weight * a.primal_mass[i]);
        double grad = a.cost[i] + (1 - alpha) * avg.Hw[i] + alpha * p.Hw[i] - p.Bty[i];
        next.w[i] = clip(p.w[i] - tau * grad, a.lower[i], a.upper[i]);
    };
    auto update_dual = [=] PD_HD(int i, double next_Bw) {
        double beta = double(state->epoch) / (state->epoch + 1);
        double eta = safety * state->step_factor * state->weight / a.dual_mass[i];
        next.y[i] = p.y[i] + eta * (a.rhs[i] - next_Bw - beta * (next_Bw - p.Bw[i]));
    };
    const bool rows_bt = fused && device.row_products(a.Bt);
    auto movement_terms = [=] PD_HD(int i) {
        if (rows_bt) next.Bty[i] = a.Bt.dot(i, next.y);
        double dw = next.w[i] - p.w[i];
        double metric = state->weight * a.primal_mass[i] * square(dw);
        if (i < a.m) metric += a.dual_mass[i] * square(next.y[i] - p.y[i]) / state->weight;
        double interaction =
            0.5 * absolute(dw * (next.Hw[i] - p.Hw[i])) + absolute(dw * (next.Bty[i] - p.Bty[i]));
        return Sums<2>{{metric, interaction}};
    };
    auto decide = [=] PD_HD(int) {
        // Section 3.3.6, (31), sums of elementwise absolute interactions.
        state->accept = 0;
        if (state->failed) return;
        double movement_energy = 0.5 * terms->v[0] / (safety * state->step_factor);
        if (!finite(movement_energy) || !finite(terms->v[1])) {
            state->failed = 1;
            return;
        }
        if (movement_energy < terms->v[1]) {
            state->step_factor *= shrink;
            ++state->rejected;
            if (++state->consecutive_rejections >= rejection_limit) state->failed = 1;
            return;
        }
        state->accept = 1;
        // Only the next trial uses this larger step. It must still pass (31).
        if (expansion > 1 && movement_energy > 1.1 * terms->v[1] && state->step_factor < expansion) {
            // Diminishing growth limited by the observed margin. No extra
            // device read. Restarting never exempts the next trial from (31).
            const double rate = 1 + pow(2.0 + state->accepted, -0.6);
            const double allowed = terms->v[1] > 0 ? movement_energy / (1.1 * terms->v[1]) : rate;
            state->step_factor = minimum(expansion, state->step_factor * minimum(rate, allowed));
        } else if (recovery && state->step_factor < 1 && movement_energy > 2 * terms->v[1])
            state->step_factor = minimum(1, state->step_factor * (1 + recovery));
        state->average_weight = 2.0 / (state->epoch + 2);
        ++state->accepted;
        ++state->epoch;
        state->consecutive_rejections = 0;
    };

    // A cuSPARSE plan owns its product and its summation order. Only inline
    // products already computed one row per thread in the original path.
    const bool rows_h = fused && device.row_products(a.H);
    const bool rows_b = fused ? device.row_products(a.B) : settings.fuse_short_row_dual && a.B.short_rows;
    auto spmv_and_dual = [=] PD_HD(int i) {
        if (rows_h) next.Hw[i] = a.H.dot(i, next.w);
        if (i < a.m) {
            if (rows_b) next.Bw[i] = a.B.dot(i, next.w);
            update_dual(i, next.Bw[i]);
        }
    };
    auto commit_all = [=] PD_HD(int i) { commit_accepted(p, avg, next, state, a.m, i); };

    if constexpr (std::is_same_v<B, Cpu>) {
        const TrialControl st = *control;
        const bool do_commit = fused && st.accept != 0;
        const double w_alpha = st.average_weight;
        const bool w_alpha_one = w_alpha == 1.0;
        const double alpha = 2.0 / (st.epoch + 2);
        const double one_minus_alpha = 1.0 - alpha;
        const double step_num = safety * st.step_factor;
        const double weight = st.weight;
        const double beta = double(st.epoch) / (st.epoch + 1);
        const double eta_num = step_num * weight;
        const int m = a.m, size = a.size;

        double* __restrict__ pw = p.w;
        double* __restrict__ py = p.y;
        double* __restrict__ phw = p.Hw;
        double* __restrict__ pbw = p.Bw;
        double* __restrict__ pbty = p.Bty;
        double* __restrict__ aw = avg.w;
        double* __restrict__ ay = avg.y;
        double* __restrict__ ahw = avg.Hw;
        double* __restrict__ abw = avg.Bw;
        double* __restrict__ abty = avg.Bty;
        double* __restrict__ nw = next.w;
        double* __restrict__ ny = next.y;
        double* __restrict__ nhw = next.Hw;
        double* __restrict__ nbw = next.Bw;
        double* __restrict__ nbty = next.Bty;
        const double* __restrict__ pm = a.primal_mass;
        const double* __restrict__ dm = a.dual_mass;
        const double* __restrict__ cost = a.cost;
        const double* __restrict__ lo = a.lower;
        const double* __restrict__ hi = a.upper;
        const double* __restrict__ rhs = a.rhs;

        auto primal_step = [=](int i, double hw_cur, double bty_cur) {
            const double tau = step_num / (weight * pm[i]);
            const double grad = cost[i] + one_minus_alpha * ahw[i] + alpha * hw_cur - bty_cur;
            nw[i] = clip(pw[i] - tau * grad, lo[i], hi[i]);
        };
        auto run_primal = [&](auto commit_tag, auto one_tag) {
            constexpr bool commit = decltype(commit_tag)::value;
            constexpr bool is_one = decltype(one_tag)::value;
            device.each_range(0, m, [=](int i) {
                if constexpr (commit) {
                    const double hw_next = nhw[i];
                    const double bty_next = nbty[i];
                    commit_value(pw[i], aw[i], nw[i], w_alpha, is_one);
                    commit_value(phw[i], ahw[i], hw_next, w_alpha, is_one);
                    commit_value(pbty[i], abty[i], bty_next, w_alpha, is_one);
                    commit_value(py[i], ay[i], ny[i], w_alpha, is_one);
                    commit_value(pbw[i], abw[i], nbw[i], w_alpha, is_one);
                    primal_step(i, hw_next, bty_next);
                } else {
                    primal_step(i, phw[i], pbty[i]);
                }
            });
            device.each_range(m, size, [=](int i) {
                if constexpr (commit) {
                    const double hw_next = nhw[i];
                    const double bty_next = nbty[i];
                    commit_value(pw[i], aw[i], nw[i], w_alpha, is_one);
                    commit_value(phw[i], ahw[i], hw_next, w_alpha, is_one);
                    commit_value(pbty[i], abty[i], bty_next, w_alpha, is_one);
                    primal_step(i, hw_next, bty_next);
                } else {
                    primal_step(i, phw[i], pbty[i]);
                }
            });
        };
        if (do_commit) {
            if (w_alpha_one)
                run_primal(std::true_type{}, std::true_type{});
            else
                run_primal(std::true_type{}, std::false_type{});
        } else {
            run_primal(std::false_type{}, std::false_type{});
        }

        if (fused) {
            const Csr h_csr = a.H, b_csr = a.B;
            device.each_range(0, m, [=](int i) {
                nhw[i] = h_csr.dot(i, nw);
                const double bw_next = b_csr.dot(i, nw);
                nbw[i] = bw_next;
                const double eta = eta_num / dm[i];
                ny[i] = py[i] + eta * (rhs[i] - bw_next - beta * (bw_next - pbw[i]));
            });
            device.each_range(m, size, [=](int i) { nhw[i] = h_csr.dot(i, nw); });
        } else {
            const bool rows_b = settings.fuse_short_row_dual && a.B.short_rows;
            device.multiply(a.H, next.w, next.Hw);
            if (!rows_b) device.multiply(a.B, next.w, next.Bw);
            const Csr b_csr = a.B;
            device.each_range(0, m, [=](int i) {
                const double bw_next = rows_b ? (nbw[i] = b_csr.dot(i, nw)) : nbw[i];
                const double eta = eta_num / dm[i];
                ny[i] = py[i] + eta * (rhs[i] - bw_next - beta * (bw_next - pbw[i]));
            });
        }

        if (!fused) device.multiply(a.Bt, next.y, next.Bty);
        Sums<2> total{};
        const Csr bt_csr = a.Bt;
        if (fused) {
            device.reduce_range(0, m, total, [=](int i) {
                const double bty_next = bt_csr.dot(i, ny);
                nbty[i] = bty_next;
                const double dw = nw[i] - pw[i];
                const double dy = ny[i] - py[i];
                const double metric = weight * pm[i] * square(dw) + dm[i] * square(dy) / weight;
                const double interaction =
                    0.5 * absolute(dw * (nhw[i] - phw[i])) + absolute(dw * (bty_next - pbty[i]));
                return Sums<2>{{metric, interaction}};
            });
            device.reduce_range(m, size, total, [=](int i) {
                const double bty_next = bt_csr.dot(i, ny);
                nbty[i] = bty_next;
                const double dw = nw[i] - pw[i];
                const double metric = weight * pm[i] * square(dw);
                const double interaction =
                    0.5 * absolute(dw * (nhw[i] - phw[i])) + absolute(dw * (bty_next - pbty[i]));
                return Sums<2>{{metric, interaction}};
            });
        } else {
            device.reduce_range(0, m, total, [=](int i) {
                const double dw = nw[i] - pw[i];
                const double dy = ny[i] - py[i];
                const double metric = weight * pm[i] * square(dw) + dm[i] * square(dy) / weight;
                const double interaction =
                    0.5 * absolute(dw * (nhw[i] - phw[i])) + absolute(dw * (nbty[i] - pbty[i]));
                return Sums<2>{{metric, interaction}};
            });
            device.reduce_range(m, size, total, [=](int i) {
                const double dw = nw[i] - pw[i];
                const double metric = weight * pm[i] * square(dw);
                const double interaction =
                    0.5 * absolute(dw * (nhw[i] - phw[i])) + absolute(dw * (nbty[i] - pbty[i]));
                return Sums<2>{{metric, interaction}};
            });
        }
        *terms = total;
        decide(0);
        if (!fused && control->accept) {
            const double alpha_after = control->average_weight;
            const bool is_one = alpha_after == 1.0;
            auto commit_after = [&](auto one_tag) {
                constexpr bool one = decltype(one_tag)::value;
                device.each_range(0, m, [=](int i) {
                    commit_value(pw[i], aw[i], nw[i], alpha_after, one);
                    commit_value(phw[i], ahw[i], nhw[i], alpha_after, one);
                    commit_value(pbty[i], abty[i], nbty[i], alpha_after, one);
                    commit_value(py[i], ay[i], ny[i], alpha_after, one);
                    commit_value(pbw[i], abw[i], nbw[i], alpha_after, one);
                });
                device.each_range(m, size, [=](int i) {
                    commit_value(pw[i], aw[i], nw[i], alpha_after, one);
                    commit_value(phw[i], ahw[i], nhw[i], alpha_after, one);
                    commit_value(pbty[i], abty[i], nbty[i], alpha_after, one);
                });
            };
            if (is_one)
                commit_after(std::true_type{});
            else
                commit_after(std::false_type{});
        }
    } else {
        device.each(a.size, update_primal);
        if (!rows_h) device.multiply(a.H, next.w, next.Hw);
        if (!rows_b) device.multiply(a.B, next.w, next.Bw);
        device.each(rows_h ? a.size : a.m, spmv_and_dual);
        if (!rows_bt) device.multiply(a.Bt, next.y, next.Bty);
        if (fused) {
            device.reduce_then(a.size, terms, movement_terms, decide);
        } else {
            device.reduce(a.size, terms, movement_terms);
            device.each(1, decide);
            device.each(a.size, commit_all);
        }
    }
}
template <class B> void InnerSolver<B>::set_point(Point from, Point to) {
    int m = data.m;
    device.each(data.size, [=] PD_HD(int i) { copy_component(from, to, m, i); });
}
template <class B> void InnerSolver<B>::check_points(bool allow_restart) {
    auto a = data;
    auto cur = current, avg = averaged, next = candidate;
    auto measured = &metrics->candidates;
    // Compare both points in one pass over the bounds and right-hand side.
    // Both points already have all three sparse products cached.
    auto trial_state = control;
    const bool fused = settings.fused_trial;
    auto residuals = [=] PD_HD(int i) {
        if (fused) commit_accepted(cur, avg, next, trial_state, a.m, i);
        auto c = point_residual(a, cur, i);
        auto m = point_residual(a, avg, i);
        return Maxima<8>{{c.v[0], c.v[1], c.v[2], c.v[3], m.v[0], m.v[1], m.v[2], m.v[3]}};
    };
    auto result = check;
    double sufficient = settings.restart_sufficient, necessary = settings.restart_necessary;
    double fraction = settings.restart_fraction;
    auto decide = [=] PD_HD(int) {
        // Even a stop-only check consumes the pending acceptance.
        if (fused) trial_state->accept = 0;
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
        if (!allow_restart) {
            result->action = CheckAction::keep_iterating;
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
    };
    if constexpr (std::is_same_v<B, Cpu>) {
        const TrialControl st = *trial_state;
        const bool do_commit = fused && st.accept != 0;
        const double alpha = st.average_weight;
        const bool alpha_one = alpha == 1.0;
        const int m = a.m, size = a.size;
        struct CheckRefs {
            Point cur, avg, next;
            const double *cost, *lo, *hi, *rhs;
        };
        const CheckRefs refs{cur, avg, next, a.cost, a.lower, a.upper, a.rhs};

        Maxima<8> acc = size > 0 ? Maxima<8>{{0, 1, 0, 1, 0, 1, 0, 1}} : Maxima<8>{};
        auto run_check = [&](auto commit_tag, auto one_tag) {
            constexpr bool commit = decltype(commit_tag)::value;
            constexpr bool is_one = decltype(one_tag)::value;
            device.reduce_range(0, m, acc, [=](int i) PD_LAMBDA_INLINE {
                double cw_i = refs.cur.w[i], aw_i = refs.avg.w[i];
                double chw_i = refs.cur.Hw[i], ahw_i = refs.avg.Hw[i];
                double cbty_i = refs.cur.Bty[i], abty_i = refs.avg.Bty[i];
                double cy_i = refs.cur.y[i], ay_i = refs.avg.y[i];
                double cbw_i = refs.cur.Bw[i], abw_i = refs.avg.Bw[i];
                if constexpr (commit) {
                    cw_i = refs.next.w[i];
                    aw_i = is_one ? cw_i : aw_i + alpha * (cw_i - aw_i);
                    chw_i = refs.next.Hw[i];
                    ahw_i = is_one ? chw_i : ahw_i + alpha * (chw_i - ahw_i);
                    cbty_i = refs.next.Bty[i];
                    abty_i = is_one ? cbty_i : abty_i + alpha * (cbty_i - abty_i);
                    cy_i = refs.next.y[i];
                    ay_i = is_one ? cy_i : ay_i + alpha * (cy_i - ay_i);
                    cbw_i = refs.next.Bw[i];
                    abw_i = is_one ? cbw_i : abw_i + alpha * (cbw_i - abw_i);
                    refs.cur.w[i] = cw_i;
                    refs.avg.w[i] = aw_i;
                    refs.cur.Hw[i] = chw_i;
                    refs.avg.Hw[i] = ahw_i;
                    refs.cur.Bty[i] = cbty_i;
                    refs.avg.Bty[i] = abty_i;
                    refs.cur.y[i] = cy_i;
                    refs.avg.y[i] = ay_i;
                    refs.cur.Bw[i] = cbw_i;
                    refs.avg.Bw[i] = abw_i;
                }
                const double cost_i = refs.cost[i], lo_i = refs.lo[i], hi_i = refs.hi[i],
                             rhs_i = refs.rhs[i];
                const auto c =
                    point_residual_values(cw_i, chw_i, cost_i, cbty_i, lo_i, hi_i, true, cbw_i, rhs_i);
                const auto avg_r =
                    point_residual_values(aw_i, ahw_i, cost_i, abty_i, lo_i, hi_i, true, abw_i, rhs_i);
                return Maxima<8>{{c.v[0], c.v[1], c.v[2], c.v[3], avg_r.v[0], avg_r.v[1], avg_r.v[2], avg_r.v[3]}};
            });
            Maxima<4> tail = m < size ? Maxima<4>{{0, 1, 0, 1}} : Maxima<4>{};
            device.reduce_range(m, size, tail, [=](int i) PD_LAMBDA_INLINE {
                double cw_i = refs.cur.w[i], aw_i = refs.avg.w[i];
                double chw_i = refs.cur.Hw[i], ahw_i = refs.avg.Hw[i];
                double cbty_i = refs.cur.Bty[i], abty_i = refs.avg.Bty[i];
                if constexpr (commit) {
                    cw_i = refs.next.w[i];
                    aw_i = is_one ? cw_i : aw_i + alpha * (cw_i - aw_i);
                    chw_i = refs.next.Hw[i];
                    ahw_i = is_one ? chw_i : ahw_i + alpha * (chw_i - ahw_i);
                    cbty_i = refs.next.Bty[i];
                    abty_i = is_one ? cbty_i : abty_i + alpha * (cbty_i - abty_i);
                    refs.cur.w[i] = cw_i;
                    refs.avg.w[i] = aw_i;
                    refs.cur.Hw[i] = chw_i;
                    refs.avg.Hw[i] = ahw_i;
                    refs.cur.Bty[i] = cbty_i;
                    refs.avg.Bty[i] = abty_i;
                }
                const double cost_i = refs.cost[i], lo_i = refs.lo[i], hi_i = refs.hi[i];
                const auto c =
                    point_residual_values(cw_i, chw_i, cost_i, cbty_i, lo_i, hi_i, false, 0, 0);
                const auto avg_r =
                    point_residual_values(aw_i, ahw_i, cost_i, abty_i, lo_i, hi_i, false, 0, 0);
                return Maxima<4>{{c.v[2], c.v[3], avg_r.v[2], avg_r.v[3]}};
            });
            acc.v[2] = maximum(acc.v[2], tail.v[0]);
            acc.v[3] = maximum(acc.v[3], tail.v[1]);
            acc.v[6] = maximum(acc.v[6], tail.v[2]);
            acc.v[7] = maximum(acc.v[7], tail.v[3]);
        };
        if (do_commit) {
            if (alpha_one)
                run_check(std::true_type{}, std::true_type{});
            else
                run_check(std::true_type{}, std::false_type{});
        } else {
            run_check(std::false_type{}, std::false_type{});
        }
        *measured = acc;
        decide(0);
    } else {
        if (fused) {
            device.reduce_then(a.size, measured, residuals, decide);
        } else {
            device.reduce(a.size, measured, residuals);
            device.each(1, decide);
        }
    }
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
    const int min_epoch = settings.min_weight_epoch;
    const bool carry_step = settings.step_expansion_cap > 1;
    device.each(1, [=] PD_HD(int) {
        // Section 3.3.4, (26)-(27). Logs of squared distances avoid a ratio overflow.
        double primal = length->v[0], dual = length->v[1];
        if (smoothing > 0 && state->epoch >= min_epoch && primal > 0 && dual > 0 && finite(primal) &&
            finite(dual)) {
            double log_ratio = 0.5 * (log(dual) - log(primal));
            state->weight = exp(smoothing * log_ratio + (1 - smoothing) * log(state->weight));
        }
        state->epoch = 0;
        if (!carry_step) state->step_factor = 1;
    });
    if (chosen.w != current.w)
        set_point(chosen, current);
    else
        set_point(current, averaged);
}

template <class B> InnerStatus InnerSolver<B>::advance(double abs_tol, double rel_tol, Budget& budget) {
    // The captured checks read this persistent record. Held tolerances and
    // continuations can reuse it without a device launch.
    if (abs_tol != last_abs_tol || rel_tol != last_rel_tol) {
        auto result = check;
        device.each(1, [=] PD_HD(int) {
            result->abs_tol = abs_tol;
            result->rel_tol = rel_tol;
        });
        last_abs_tol = abs_tol;
        last_rel_tol = rel_tol;
    }
    // start() resets the counts. Only trial batches change them, and each
    // batch already downloads them. A restart never changes either count.
    auto& ctl = host_control;
    const auto end = ctl.accepted + settings.inner_limit;
    while (ctl.accepted < end) {
        if (budget.expired()) return InnerStatus::time;
        if (budget.passes + 1 > budget.pass_limit) return InnerStatus::passes;
        // Queue through the first check that may be due. Rejections never
        // advance the accepted-step clock used by either schedule.
        int batch = 1;
        if (ctl.accepted >= 10) {
            batch = settings.check_interval - int(ctl.accepted % settings.check_interval);
            if (stop_graph) {
                int interval = settings.stop_check_interval;
                batch = std::min(batch, interval - int(ctl.accepted % interval));
            }
        }
        batch = int(std::min<std::int64_t>(batch, end - ctl.accepted));
        if (budget.pass_limit - budget.passes < batch) batch = int(budget.pass_limit - budget.passes);
        auto before = ctl;
        for (int j = 0; j < batch; ++j) trial_graph();
        budget.passes += batch;
        ++batches;
        ctl = read_scalar(device, control);
        budget.accepted += ctl.accepted - before.accepted;
        budget.rejected += ctl.rejected - before.rejected;
        if (ctl.failed) return InnerStatus::error;
        if (budget.expired()) return InnerStatus::time;
        if (ctl.accepted == before.accepted) continue;
        // Sections 3.3.3 and 3.3.7. An extra stop check can accept an iterate
        // without moving the regular restart schedule or its progress history.
        // Algorithm 3 continuations keep both schedules on the same clock.
        bool restart_due = ctl.accepted < 10 || ctl.accepted % settings.check_interval == 0;
        if (restart_due)
            check_graph();
        else if (stop_graph && ctl.accepted % settings.stop_check_interval == 0)
            stop_graph();
        else
            continue;
        ++checks;
        auto decision = read_scalar(device, check);
        if (decision.action == CheckAction::error) return InnerStatus::error;
        if (decision.action == CheckAction::finish) {
            if (decision.best) set_point(averaged, current);
            return InnerStatus::converged;
        }
        if (decision.action == CheckAction::restart) {
            ++restarts;
            restart_graph[decision.best]();
        }
    }
    return InnerStatus::continued;
}
template <class B> void InnerSolver<B>::extract(double* x) {
    auto a = data;
    auto p = current;
    auto y = warm_dual;
    device.each(std::max(a.n, a.m), [=] PD_HD(int i) {
        if (i < a.n) x[i] = p.w[i] * a.column[i];
        if (i < a.m) y[i] = p.y[i] * a.row[i];
    });
}
template class InnerSolver<Cpu>;
#ifdef __CUDACC__
template class InnerSolver<Cuda>;
#endif
} // namespace pdnqp
