#pragma once
#include "pdnqp/solver.hpp"

namespace pdnqp::metrics {
// All additive work is listed once, in the existing JSON order. A presolve
// retry inherits the same counters we report, never the abandoned solution.
template <class T> struct Metric {
    const char* name;
    T Result::* member;
};
// clang-format off
#define METRIC(key) {#key, &Result::key}
inline constexpr Metric<std::int64_t> iterations[] = {
    METRIC(outer_calls), METRIC(inner_iterations), METRIC(completed_outer_updates),
    METRIC(inner_continuations), METRIC(rejected_steps), METRIC(kkt_passes),
    METRIC(inner_tolerance_updates),
};
inline constexpr Metric<std::int64_t> updates[] = {
    METRIC(adaptive_penalty_updates), METRIC(adaptive_row_increases), METRIC(penalty_updates),
    METRIC(equilibrations), METRIC(audit_transposes), METRIC(slack_clears), METRIC(slack_reactivations),
    METRIC(balanced_skips), METRIC(feasibility_attempts), METRIC(feasibility_sweeps),
    METRIC(fit_sweep_attempts), METRIC(inner_restarts), METRIC(center_moves), METRIC(anderson_steps),
    METRIC(inner_checks), METRIC(inner_batches), METRIC(anderson_resets), METRIC(slack_clear_checks),
    METRIC(penalty_decreases), METRIC(restoration_refits), METRIC(growth_holds),
    METRIC(restoration_fit_sweeps), METRIC(joint_polish_attempts), METRIC(joint_polish_iterations),
    METRIC(polish_attempts), METRIC(polish_passes),
    METRIC(product_attempts), METRIC(linear_attempts), METRIC(sparse_solves),
    METRIC(quadratic_refinements),
    METRIC(curvature_attempts), METRIC(curvature_moves), METRIC(curvature_refits),
};
inline constexpr Metric<double> timers[] = {
    METRIC(host_audit_seconds), METRIC(host_fit_seconds), METRIC(host_restore_seconds),
    METRIC(host_joint_seconds),
};
inline constexpr Metric<std::int64_t> corrections[] = {
    METRIC(boosted_rows), METRIC(multiplier_fit_attempts), METRIC(multiplier_fit_sweeps),
    METRIC(equality_audits), METRIC(dual_polish_iterations), METRIC(equality_face_attempts),
    METRIC(dual_projection_sweeps), METRIC(slack_multiplier_repair_attempts),
};
#undef METRIC
// clang-format on

inline void prepend(Result& retry, const Result& first) {
    auto add = [&](const auto& fields) {
        for (const auto& f : fields) retry.*f.member += first.*f.member;
    };
    add(iterations);
    add(updates);
    add(timers);
    add(corrections);
    retry.adaptive_penalty_start_used |= first.adaptive_penalty_start_used;

    // Only cumulative columns need offsets. Local decisions and the elapsed
    // time (both attempts share a start time) already have the right values.
    for (auto& sample : retry.outer_trace) {
        sample.equilibrations += first.equilibrations;
        sample.audit_transposes += first.audit_transposes;
        sample.slack_clears += first.slack_clears;
        sample.slack_reactivations += first.slack_reactivations;
        sample.update += first.completed_outer_updates;
        sample.passes += first.kkt_passes;
        sample.penalty_updates += first.penalty_updates;
        sample.boosted_rows += first.boosted_rows;
        sample.fit_attempts += first.multiplier_fit_attempts;
        sample.fit_sweeps += first.multiplier_fit_sweeps;
    }
    retry.outer_trace.insert(retry.outer_trace.begin(), first.outer_trace.begin(), first.outer_trace.end());
}
} // namespace pdnqp::metrics
