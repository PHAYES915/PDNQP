#pragma once
#include "budget.hpp"
#include <algorithm>
#include <cmath>

namespace pdnqp {
inline double scaled_norm(const Vector& v) {
    double largest = 0;
    for (double value : v) {
        if (!std::isfinite(value)) return infinity;
        largest = std::max(largest, std::abs(value));
    }
    if (largest == 0) return 0;
    double sum = 0;
    for (double value : v) {
        const double scaled = value / largest;
        sum += scaled * scaled;
    }
    return largest * std::sqrt(sum);
}

inline long double quadratic_change(const Problem& p, const Vector& from, const Vector& to,
                                    const Vector& q_from, const Vector& q_to) {
    long double sum = 0;
    for (std::size_t j = 0; j < from.size(); ++j)
        if (to[j] != from[j])
            sum += (static_cast<long double>(to[j]) - from[j]) * (p.c[j] + 0.5L * q_from[j] + 0.5L * q_to[j]);
    return sum;
}

// Count only host work after the iterate download. Do not synchronize CUDA
// to measure time. The caller keeps the solver clock running throughout.
struct HostTimer {
    double& seconds;
    Clock::time_point start = Clock::now();
    ~HostTimer() { seconds += std::chrono::duration<double>(Clock::now() - start).count(); }
};

// One clock for all optional terminal stages. Reserve only part of the
// original solve allowance. With no finite cap, earn credit from inner work.
struct PolishSchedule {
    // A presolve retry shares the original cap, even when the first attempt
    // spent its entire polishing allowance before abandoning the reduction.
    const Result* prefix = nullptr;
    std::int64_t next = 0, delay = 16;
    double threshold = -1;
    bool tried_fit = false, tried_restore = false;
    double allowance(const Settings& s, const Budget& budget, const Result& r) const {
        const double f = s.polish_pass_fraction;
        const auto used = r.polish_passes + (prefix ? prefix->polish_passes : 0);
        const auto prior = prefix ? prefix->kkt_passes : 0;
        const double limit = std::isfinite(budget.pass_limit) ? (budget.pass_limit + prior) * f
                             : f == 1                         ? infinity
                                                              : (budget.passes + prior - used) * f / (1 - f);
        return std::max(0.0, std::min(budget.pass_limit - budget.passes, std::floor(limit) - used));
    }
    bool due(std::int64_t update, double dual, bool fit, bool joint, bool restore, double credit) {
        if (!(fit || joint || restore) || credit < (fit ? 2 : 4)) return false;
        // Do not miss the first feasible iterate, a halving of the remaining
        // dual gap, or the first restoration opportunity during backoff.
        const bool progress = (fit && (!tried_fit || dual <= threshold)) || (restore && !tried_restore);
        if (update < next && !progress) return false;
        if (fit) {
            threshold = dual > 1 ? 1 + (dual - 1) / 2 : -1;
            tried_fit = true;
        }
        tried_restore |= restore;
        next = update + delay;
        delay = std::min<std::int64_t>(256, delay * 2);
        return true;
    }
};

// The local ceiling cannot raise the global pass limit. All stages draw on
// the same pass counter and deadline, even if a stage fails.
struct PolishWindow {
    Budget& budget;
    Result& stats;
    double original;
    std::int64_t before;
    PolishWindow(Budget& b, Result& r, double allowance)
        : budget(b), stats(r), original(b.pass_limit), before(b.passes) {
        b.pass_limit = std::min(original, b.passes + allowance);
        ++stats.polish_attempts;
    }
    ~PolishWindow() {
        stats.polish_passes += budget.passes - before;
        budget.pass_limit = original;
    }
};

bool polish_active_face(const Problem&, Start&, const Settings&, Budget&, std::int64_t& iterations,
                        Residuals& checked, const Vector* anchors = nullptr);
bool try_reduced_face(const Problem&, const Settings&, Budget&, Result&, Start&);
bool try_exchange_face(const Problem&, const Settings&, Budget&, Result&, Start&);
bool product_face(const Problem&, const Settings&, Budget&, Result&, Start&);
bool linear_restoration(const Problem&, const Settings&, Budget&, Result&, Start&);
bool refine_saturated_point(const Problem&, const Settings&, Budget&, Result&);
bool curvature_refit(const Problem&, const Settings&, Budget&, Result&, Start&);
EqualityAcceptance try_corrections(const Problem&, Start&, const Settings&, Budget&, Result&, OuterSample*,
                                   double dual_ratio, bool fit, bool joint, bool restore, bool shared);
} // namespace pdnqp
