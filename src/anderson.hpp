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
        if (!sigma)
            return value;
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
        if (!capacity)
            return;
        last_f = mem.make(size);
        last_g = mem.make(size);
        residual = mem.make(size);
        correction = mem.make(size);
        for (int j = 0; j < capacity; ++j) {
            delta_f.push_back(mem.make(size));
            delta_g.push_back(mem.make(size));
        }
        dots = mem.template make<Sums<1>>(std::size_t(capacity) * (capacity + 1) + 2);
    }
    void clear() {
        count = next = 0;
        have_last = false;
        last_applied = false;
    }
    bool apply(const double* input, double* output, int first_inequality, AndersonMetric metric) {
        if (!capacity)
            return false;
        auto f = residual, prev_f = last_f, prev_g = last_g;
        bool has_difference = have_last;
        auto df = delta_f[next], dg = delta_g[next];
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
        if (!has_difference)
            return false;
        next = (next + 1) % capacity;
        count = std::min(capacity, count + 1);
        int slot = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j <= i; ++j)
                dot(delta_f[i], delta_f[j], slot++);
            dot(delta_f[i], f, slot++);
        }
        dot(f, f, slot++);
        std::vector<Sums<1>> products(slot);
        device.download(products.data(), dots, products.size() * sizeof(Sums<1>));
        Vector gram(std::size_t(count) * count), rhs(count);
        double scale = 0;
        slot = 0;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j <= i; ++j)
                gram[i * count + j] = gram[j * count + i] = products[slot++].v[0];
            scale = std::max(scale, gram[i * count + i]);
            rhs[i] = products[slot++].v[0];
        }
        double residual_sq = products[slot].v[0];
        // Reuse the norm already downloaded for the gain bound. A residual
        // increase after extrapolation invalidates the whole secant history.
        if (limit && last_applied && (!std::isfinite(residual_sq) ||
                                     std::sqrt(residual_sq) > limit * std::sqrt(last_residual_sq))) {
            clear();
            ++resets;
            return false;
        }
        last_applied = false;
        if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(residual_sq))
            return false;
        // Scale-relative Tikhonov regularization stabilizes dependent differences.
        for (int i = 0; i < count; ++i)
            gram[i * count + i] += ridge * scale;
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j <= i; ++j) {
                double value = gram[i * count + j];
                for (int k = 0; k < j; ++k)
                    value -= gram[i * count + k] * gram[j * count + k];
                if (i == j && !(value > 0))
                    return false;
                gram[i * count + j] = i == j ? std::sqrt(value) : value / gram[j * count + j];
            }
            for (int j = 0; j < i; ++j)
                rhs[i] -= gram[i * count + j] * rhs[j];
            rhs[i] /= gram[i * count + i];
        }
        for (int i = count - 1; i >= 0; --i) {
            for (int j = i + 1; j < count; ++j)
                rhs[i] -= gram[j * count + i] * rhs[j];
            rhs[i] /= gram[i * count + i];
        }
        auto step = correction;
        fill(device, size, step, 0);
        for (int j = 0; j < count; ++j) {
            auto column = delta_g[j];
            double coefficient = rhs[j];
            device.each(size, [=] PD_HD(int i) { step[i] += coefficient * column[i]; });
        }
        // Use the same norm for the fit and the correction safeguard.
        device.reduce(size, dots, [=] PD_HD(int i) {
            return Sums<1>{{square(metric.scale(i, step[i]))}};
        });
        const double step_sq = read_scalar(device, dots).v[0];
        if (!std::isfinite(step_sq) || !(step_sq <= max_gain * max_gain * residual_sq)) {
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
    void dot(const double* a, const double* b, int slot) {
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
};
} // namespace pdnqp
