#pragma once
#include "execution.hpp"

namespace pdnqp {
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

// Equation (17) after the active-row and previous-residual tests.
PD_HD inline double increased_penalty(double before, double magnitude, double worst, double growth,
                                      double cap, bool uniform) {
    const double factor = uniform ? growth : maximum(1, growth * magnitude / worst);
    return minimum(cap, before * factor);
}
} // namespace pdnqp
