#pragma once
#include "execution.hpp"
#include <cmath>

namespace pdnqp {
// The proximal metric weights center differences by 1/gamma and multiplier
// differences by 1/sigma. Transform the residuals, never the state vectors.
struct AndersonMetric {
    int variables;
    double root_shift;
    const double* sigma;

    PD_HD double scale(int i, double value) const {
        if (!sigma) return value;
        return value * (i < variables ? root_shift : 1 / sqrt(sigma[i - variables]));
    }
};

// Section 3.2.7. Type-II Anderson on u=(z,lambda). Columns contain successive
// differences of F=G(u)-u and of G(u). The only host solve is memory-by-memory.
template <class B> class Anderson {
  public:
    Anderson(Arena<B>& mem, int size, const Settings& s)
        : device(mem.device), size(size), capacity(s.anderson_memory), ridge(s.anderson_ridge),
          max_gain(s.anderson_max_gain), limit(s.anderson_residual_limit) {
        if (!capacity) return;
        last_f = mem.make(size);
        last_g = mem.make(size);
        residual = mem.make(size);
        correction = mem.make(size);
        for (int j = 0; j < capacity; ++j) {
            delta_f.push_back(mem.make(size));
            delta_g.push_back(mem.make(size));
        }
        // Downloads contain the updated row/column of the Gram matrix, the right-hand side and ||f||².
        // Reserve all host scratch here so apply() never allocates in the loop.
        const auto k = std::size_t(capacity);
        products.resize(2 * k + 1);
        dots = mem.template make<Sums<1>>(products.size());
        cached_gram.assign(k * k, 0);
        gram.resize(k * k);
        rhs.resize(k);
    }
    void clear() {
        count = next = 0;
        have_last = false;
        last_applied = false;
    }
    bool apply(const double* input, double* output, int first_inequality, AndersonMetric metric) {
        if (!capacity) return false;
        auto f = residual, prev_f = last_f, prev_g = last_g;
        bool has_difference = have_last;
        const std::size_t updated = next;
        auto df = delta_f[updated], dg = delta_g[updated];
        device.each(size, [=] PD_HD(int i) {
            f[i] = metric.scale(i, output[i] - input[i]);
            if (has_difference) {
                df[i] = f[i] - prev_f[i];
                dg[i] = output[i] - prev_g[i];
            }
            prev_f[i] = f[i];
            prev_g[i] = output[i];
        });
        have_last = true;
        if (!has_difference) return false;
        next = (next + 1) % capacity;
        count = std::min(capacity, count + 1);
        // Only column `updated` of delta_f changed since the previous call.
        std::size_t slot = 0;
        for (int j = 0; j < count; ++j) dot(delta_f[updated], delta_f[j], slot++);
        for (int i = 0; i < count; ++i) dot(delta_f[i], f, slot++);
        dot(f, f, slot++);
        device.download(products.data(), dots, slot * sizeof(Sums<1>));
        slot = 0;
        for (int j = 0; j < count; ++j) {
            const double value = products[slot++].v[0];
            if (!std::isfinite(value)) {
                clear();
                return false;
            }
            cached_gram[updated * capacity + j] = value;
            cached_gram[j * std::size_t(capacity) + updated] = value;
        }
        const std::size_t stride = count;
        double scale = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j <= i; ++j) gram[i * stride + j] = cached_gram[i * std::size_t(capacity) + j];
            scale = std::max(scale, gram[i * stride + i]);
            rhs[i] = products[slot++].v[0];
        }
        double residual_sq = products[slot].v[0];
        // Reuse the norm already downloaded for the gain bound. A residual
        // increase after extrapolation invalidates the whole secant history.
        if (limit && last_applied &&
            (!std::isfinite(residual_sq) || std::sqrt(residual_sq) > limit * std::sqrt(last_residual_sq))) {
            clear();
            ++resets;
            return false;
        }
        last_applied = false;
        if (!std::isfinite(scale) || !std::isfinite(residual_sq)) {
            clear();
            return false;
        }
        if (!(scale > 0)) return false;
        // Scale-relative Tikhonov regularization stabilizes dependent differences.
        for (int i = 0; i < count; ++i) gram[i * stride + i] += ridge * scale;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j <= i; ++j) {
                double value = gram[i * stride + j];
                for (int k = 0; k < j; ++k) value -= gram[i * stride + k] * gram[j * stride + k];
                if (!std::isfinite(value) || (i == j && !(value > 0))) {
                    clear();
                    return false;
                }
                gram[i * stride + j] = i == j ? std::sqrt(value) : value / gram[j * stride + j];
            }
            for (int j = 0; j < i; ++j) rhs[i] -= gram[i * stride + j] * rhs[j];
            rhs[i] /= gram[i * stride + i];
        }
        for (int i = count - 1; i >= 0; --i) {
            for (int j = i + 1; j < count; ++j) rhs[i] -= gram[j * stride + i] * rhs[j];
            rhs[i] /= gram[i * stride + i];
        }
        auto step = correction;
        fill(device, size, step, 0);
        for (int j = 0; j < count; ++j) {
            auto column = delta_g[j];
            double coefficient = rhs[j];
            device.each(size, [=] PD_HD(int i) { step[i] += coefficient * column[i]; });
        }
        // Use the same norm for the fit and the correction safeguard. Compare
        // roots so max_gain^2 * residual_sq cannot overflow to +inf.
        device.reduce(size, dots, [=] PD_HD(int i) { return Sums<1>{{square(metric.scale(i, step[i]))}}; });
        const double step_sq = read_scalar(device, dots).v[0];
        if (!std::isfinite(step_sq) || !(std::sqrt(step_sq) <= max_gain * std::sqrt(residual_sq))) {
            clear();
            return false;
        }
        device.each(size, [=] PD_HD(int i) {
            double trial = output[i] - step[i];
            output[i] = i < first_inequality ? trial : minimum(trial, 0);
        });
        last_applied = true;
        last_residual_sq = residual_sq;
        return true;
    }
    void dot(const double* a, const double* b, std::size_t slot) {
        device.reduce(size, dots + slot, [=] PD_HD(int i) { return Sums<1>{{a[i] * b[i]}}; });
    }
    B& device;
    int size, capacity, count = 0, next = 0;
    double ridge, max_gain, limit, last_residual_sq = 0;
    bool have_last = false, last_applied = false;
    std::int64_t resets = 0;
    double *last_f{}, *last_g{}, *residual{}, *correction{};
    std::vector<double*> delta_f, delta_g;
    Sums<1>* dots{};
    std::vector<Sums<1>> products;
    Vector cached_gram, gram, rhs;
};
} // namespace pdnqp
