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

// Track the original row violation even when (17) gives the row a small
// increase. A positive slack with a persistent negative multiplier is also
// a row error. A change of sign starts a fresh observation window.
struct RowProgress {
    PenaltyStall stall;
    bool slack = false;
    double start_penalty = 0;
    std::int64_t start_pass = 0;
    bool cleared = false;

    PD_HD double floor(double penalty, double factor, double distance, double image, double rhs,
                       double multiplier, bool equality, double primal_target, double comp_target,
                       double dual_ratio, double balance, int window, double fraction,
                       bool eligible = true, std::int64_t passes = 0, int pass_window = 0,
                       bool* fired = nullptr) {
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
        const bool due = stall.observe(ratio, window, fraction);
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
        return maximum(penalty, start_penalty * factor);
    }
};

// Equation (17) after the active-row and previous-residual tests.
PD_HD inline double increased_penalty(double before, double magnitude, double worst, double growth,
                                      double cap, bool uniform) {
    const double factor = uniform ? growth : maximum(1, growth * magnitude / worst);
    return minimum(cap, before * factor);
}
} // namespace pdnqp
