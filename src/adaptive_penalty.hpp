#pragma once
#include "execution.hpp"

namespace pdnqp {
// The rank-one quadratic from row i has curvature sigma_i * ||A_i||^2
// along that row. Only columns that can move contribute to this curvature.
// Keep the shared start on zero rows and never amplify sub-unit rows.
PD_HD inline double initial_row_penalty(Csr a, int row, const double* lower, const double* upper,
                                        double shared, double shift_floor, double cap) {
    double norm_squared = 0;
    for (int k = a.offsets[row]; k < a.offsets[row + 1]; ++k) {
        int j = a.indices[k];
        if (lower[j] != upper[j])
            norm_squared += square(a.values[k]);
    }
    if (!(norm_squared > 0) || !finite(norm_squared))
        return shared;
    return maximum(shared, minimum(cap, shift_floor / maximum(1, norm_squared)));
}

// Applied to normalized original-coordinate feasibility, both globally and
// per constraint. Only completed outer updates advance these observations.
struct PenaltyStall {
    double reference = 0;
    int age = 0;

    PD_HD bool observe(double ratio, int window, double progress_fraction) {
        if (!(ratio > 1) || !finite(ratio)) {
            reference = 0;
            age = 0;
        } else if (reference == 0 || ratio <= progress_fraction * reference) {
            reference = ratio;
            age = 0;
        } else if (age < window) {
            ++age;
        }
        return age >= window;
    }
};

// Permit a small rebound during a descending four-update trend. A sustained
// plateau must not freeze ordinary growth indefinitely. Missing observations
// cannot replace a valid history entry.
struct PrimalTrend {
    double ratios[4]{};
    int count = 0, next = 0;
    bool improving(double ratio) {
        if (!std::isfinite(ratio) || ratio < 0)
            return false;
        const double previous = ratios[(next + 3) % 4];
        const double oldest = ratios[count == 4 ? next : 0];
        const bool better = count && ratio <= 1.05 * previous && ratio < oldest;
        ratios[next] = ratio;
        next = (next + 1) % 4;
        if (count < 4)
            ++count;
        return better;
    }
};

// Compare like-spaced observations only. One hold lasts through the next
// observation, and feasibility or lost stationarity cancels it immediately.
struct EqualityGrowth {
    double primal = 0, lambda = 0, sigma = 0;
    bool held = false;
    bool sample(double ratio, double multiplier, double penalty) {
        held = primal > 1 && ratio > 1 && ratio >= 0.9 * primal && lambda > 0 &&
               multiplier >= 1.5 * lambda && penalty >= 1.5 * sigma;
        primal = ratio;
        lambda = multiplier;
        sigma = penalty;
        return held;
    }
};

// Optional row-local reversal. Only give back growth already received and
// require a new, uninterrupted window before spending another reversal.
struct RowDecrease {
    double initial = 0;
    int streak = 0, spent = 0;
    PD_HD double apply(double before, double factor, int limit, int window, bool eligible) {
        if (!initial)
            initial = before;
        if (!eligible || spent >= limit || before <= initial) {
            streak = 0;
            return before;
        }
        if (++streak < window)
            return before;
        streak = 0;
        ++spent;
        return maximum(initial, before / factor);
    }
};

// Track the original row violation even when (17) gives the row a small
// increase. A positive slack with a persistent negative multiplier is also
// a row error. A change of sign starts a fresh observation window.
struct RowProgress {
    PenaltyStall stall;
    bool slack = false;
    double start_penalty = 0;
    std::int64_t start_pass = 0;
    bool cleared = false;

    PD_HD bool record_clear(bool clear, double multiplier) {
        const bool reactivated = cleared && multiplier < 0;
        cleared = clear || (cleared && !reactivated);
        return reactivated;
    }

    PD_HD double floor(double penalty, double factor, double distance, double image, double rhs,
                       double multiplier, bool equality, double primal_target, double comp_target,
                       double dual_ratio, double balance, int window, double fraction,
                       bool eligible = true, std::int64_t passes = 0, int pass_window = 0,
                       bool* fired = nullptr, bool batch_due = true, double cap = infinity) {
        if (fired)
            *fired = false;
        bool excess = !equality && distance > 0;
        if (slack != excess)
            stall = {};
        slack = excess;
        double ratio = absolute(distance) / primal_target;
        if (excess) {
            double scale = maximum(1, maximum(absolute(image), absolute(rhs)));
            ratio = minimum(-multiplier, distance / scale) / comp_target;
        }
        stall.observe(ratio, pass_window && window < 4 ? 4 : window, fraction);
        const bool due = stall.age >= window && batch_due;
        if (stall.age == 0) {
            start_penalty = penalty;
            start_pass = passes;
        }
        // Keep a mature observation until an eligible update. Long inner
        // solves can exhaust a pass window before the update window.
        const bool expensive = pass_window > 0 && stall.age >= 4 && passes - start_pass >= pass_window;
        if (!eligible || !(due || expensive) || !(dual_ratio <= balance * ratio))
            return penalty;
        if (fired)
            *fired = true;
        // Credit every ordinary increase since this window started. Do not
        // compound a full extra factor on top of growth already received.
        stall = {};
        return minimum(cap, maximum(penalty, start_penalty * factor));
    }
};

// Equation (17) after the active-row and previous-residual tests.
PD_HD inline double increased_penalty(double before, double magnitude, double worst, double growth,
                                      double cap, bool uniform) {
    const double factor = uniform ? growth : maximum(1, growth * magnitude / worst);
    return minimum(cap, before * factor);
}
} // namespace pdnqp
