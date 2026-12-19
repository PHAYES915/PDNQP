#pragma once
#include "execution.hpp"
#include "residuals.hpp"

namespace pdnqp {
// The rank-one quadratic from row i has curvature sigma_i * ||A_i||^2
// along that row. Only columns that can move contribute to this curvature.
// Keep the shared start on zero rows and never amplify sub-unit rows.
PD_HD inline double initial_row_penalty(Csr a, int row, const double* lower, const double* upper,
                                        double shared, double shift_floor, double cap) {
    double norm_squared = 0;
    for (int k = a.offsets[row]; k < a.offsets[row + 1]; ++k) {
        int j = a.indices[k];
        if (lower[j] != upper[j]) norm_squared += square(a.values[k]);
    }
    if (!(norm_squared > 0) || !finite(norm_squared)) return shared;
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
        if (!std::isfinite(ratio) || ratio < 0) return false;
        const double previous = ratios[(next + 3) % 4];
        const double oldest = ratios[count == 4 ? next : 0];
        const bool better = count && ratio <= 1.05 * previous && ratio < oldest;
        ratios[next] = ratio;
        next = (next + 1) % 4;
        if (count < 4) ++count;
        return better;
    }
};

// Compare like-spaced observations only. One hold lasts through the next
// observation, and feasibility or lost stationarity cancels it immediately.
struct EqualityGrowth {
    double primal = 0, lambda = 0, sigma = 0;
    bool held = false;
    bool sample(double ratio, double multiplier, double penalty) {
        held = primal > 1 && ratio > 1 && ratio >= 0.9 * primal && lambda > 0 && multiplier >= 1.5 * lambda &&
               penalty >= 1.5 * sigma;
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
        if (!initial) initial = before;
        if (!eligible || spent >= limit || before <= initial) {
            streak = 0;
            return before;
        }
        if (++streak < window) return before;
        streak = 0;
        ++spent;
        return maximum(initial, before / factor);
    }
};

// Equalities and violated inequalities use the primal target. For slack
// inequalities it is the smaller of slack and multiplier that must vanish.
struct RowViolation {
    double distance, scale, slack;
    bool excess;
    PD_HD RowViolation(double image, double rhs, bool equality)
        : distance(image - rhs), scale(maximum(1, maximum(absolute(image), absolute(rhs)))),
          slack(relative_slack(image, rhs)), excess(!equality && distance > 0) {}
    PD_HD double ratio(double multiplier, double primal, double complementarity) const {
        if (!finite(multiplier) || !finite(slack)) return infinity;
        return excess ? minimum(-multiplier, slack) / complementarity : absolute(distance) / primal;
    }
};

// One immutable snapshot per sweep. Device threads only need these fields,
// not the entire settings object. A pass window can mature between batches.
struct RecoveryWindow {
    int updates, pass_window;
    double fraction, growth, cap, balance, dual_ratio;
    std::int64_t passes;
    bool batch_due;

    RecoveryWindow(const Settings& s, double dual, std::int64_t update, std::int64_t work)
        : updates(s.penalty_stall_window), pass_window(s.penalty_stall_passes),
          fraction(s.penalty_stall_fraction), growth(s.stalled_row_growth), cap(s.penalty_cap),
          balance(s.penalty_balance_limit), dual_ratio(dual), passes(work),
          batch_due(!s.stalled_row_batch || update % updates == 0) {}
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

    struct Decision {
        double floor;
        bool fired; // A window can fire even if ordinary growth already reached the floor.
    };

    PD_HD Decision observe(const RecoveryWindow& w, double penalty, double ratio, bool excess,
                           bool eligible) {
        if (slack != excess) stall = {};
        slack = excess;
        stall.observe(ratio, w.pass_window && w.updates < 4 ? 4 : w.updates, w.fraction);
        if (stall.age == 0) {
            start_penalty = penalty;
            start_pass = w.passes;
        }
        const bool due = stall.age >= w.updates && w.batch_due;
        const bool expensive = w.pass_window && stall.age >= 4 && w.passes - start_pass >= w.pass_window;
        // Retain mature windows until eligible. Credit all growth since the
        // start rather than multiplying the latest penalty a second time.
        if (!eligible || !(due || expensive) || !(w.dual_ratio <= w.balance * ratio)) return {penalty, false};
        stall = {};
        return {minimum(w.cap, maximum(penalty, start_penalty * w.growth)), true};
    }
};

// Equation (17) after the active-row and previous-residual tests.
PD_HD inline double increased_penalty(double before, double magnitude, double worst, double growth,
                                      double cap, bool uniform) {
    const double factor = uniform ? growth : maximum(1, growth * magnitude / worst);
    return minimum(cap, before * factor);
}
} // namespace pdnqp
