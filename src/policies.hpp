#pragma once
#include "pdnqp/solver.hpp"
#include <set>
#include <stdexcept>
#include <type_traits>

namespace pdnqp {
struct PolicyField {
    const char* name;
    Policy SolverPolicies::* member;
};

namespace options {
inline constexpr PolicyField penalty{"penalty_policy", &SolverPolicies::penalty_policy};
inline constexpr PolicyField inner{"inner_policy", &SolverPolicies::inner_policy};
inline constexpr PolicyField scaling{"scaling_policy", &SolverPolicies::scaling_policy};
inline constexpr PolicyField convergence{"convergence_policy", &SolverPolicies::convergence_policy};
inline constexpr PolicyField polish{"polish_policy", &SolverPolicies::polish_policy};

// The declaring class determines visibility. Ownership is fixed across models.
// One ordered registry drives parsing, validation and reproducible exports.
template <class T> struct Field {
    const char* name;
    T Settings::* member;
    const PolicyField* owner;
    bool expert, toggle;

    template <class Base>
    constexpr Field(const char* key, T Base::* value, const PolicyField* policy = nullptr,
                    bool binary = false)
        : name(key), member(value), owner(policy), expert(!std::is_same_v<Base, Settings>), toggle(binary) {}
};

// clang-format off
#define TOGGLE(key, owner) {#key, &Settings::key, owner, true}
#define FIELD(key) {#key, &Settings::key}
#define OWNED(group, key) {#key, &Settings::key, &group}
inline constexpr Field<double> reals[] = {
    FIELD(abs_tol), FIELD(anderson_max_gain), FIELD(anderson_residual_limit), FIELD(anderson_ridge),
    FIELD(center_abs), FIELD(center_rate), FIELD(center_rel), FIELD(certificate_tol),
    OWNED(inner, feasibility_forcing_fraction), FIELD(gamma_margin), FIELD(initial_weight),
    FIELD(inner_abs), FIELD(inner_floor_ratio), FIELD(inner_rate_max), FIELD(inner_rate_min),
    FIELD(inner_rel), FIELD(kkt_pass_limit), FIELD(multiplier_fit_ratio), FIELD(penalty_balance_limit),
    FIELD(penalty_cap), OWNED(penalty, penalty_growth), FIELD(penalty_shift_ratio),
    FIELD(penalty_stall_fraction), FIELD(penalty_start_concentration), FIELD(penalty_threshold),
    FIELD(polish_pass_fraction), FIELD(rel_tol), FIELD(restart_fraction), FIELD(restart_necessary),
    FIELD(restart_sufficient), OWNED(penalty, row_penalty_shift_ratio), OWNED(scaling, sigma_init),
    OWNED(penalty, stalled_row_growth), FIELD(step_expansion_cap), OWNED(inner, step_recovery),
    FIELD(step_safety), FIELD(step_shrink), FIELD(time_limit), FIELD(weight_smoothing),
};
inline constexpr Field<int> integers[] = {
    TOGGLE(active_set_fit, &polish), TOGGLE(adaptive_penalties, &penalty), FIELD(anderson_memory),
    TOGGLE(balance_penalty_growth, nullptr), TOGGLE(center_tolerance_floor, &convergence),
    FIELD(certificate_affine_polish_steps), FIELD(certificate_polish_steps),
    TOGGLE(certified_proximal_shift, nullptr), OWNED(scaling, check_interval),
    TOGGLE(consistent_dual_start, &inner), TOGGLE(curvature_objective_scaling, &scaling),
    TOGGLE(eliminate_fixed_variables, &scaling), OWNED(polish, equality_dual_polish_steps),
    OWNED(polish, equality_dual_projection_sweeps), OWNED(polish, equality_face_polish_steps),
    TOGGLE(equality_growth_hold, nullptr), OWNED(polish, feasibility_polish_sweeps),
    TOGGLE(fuse_short_row_dual, nullptr), TOGGLE(fused_trial, nullptr), FIELD(inner_limit), OWNED(inner, inner_tolerance_update_interval),
    FIELD(joint_polish_steps), FIELD(lanczos_steps), FIELD(min_weight_epoch),
    OWNED(polish, multiplier_fit_stall_checks), OWNED(polish, multiplier_fit_sweeps),
    TOGGLE(original_complementarity, &convergence), TOGGLE(original_coordinate_stop, &convergence),
    TOGGLE(original_equality_audit, nullptr), TOGGLE(original_feasibility_guard, &penalty),
    FIELD(outer_limit), FIELD(outer_trace_interval), FIELD(penalty_decrease_budget),
    TOGGLE(penalty_metric_anderson, nullptr), FIELD(penalty_stall_passes),
    OWNED(penalty, penalty_stall_window), TOGGLE(persist_primal_weight, nullptr), TOGGLE(reduced_face, nullptr),
    FIELD(rejection_limit),
    TOGGLE(repair_slack_multipliers, &polish), FIELD(restoration_refit_sweeps), FIELD(ruiz_sweeps),
    TOGGLE(scale_initial_penalty_by_rows, &scaling), TOGGLE(scaled_primal_mass, nullptr),
    TOGGLE(selective_tuning, &scaling), TOGGLE(short_row_spmv, nullptr),
    TOGGLE(stall_eligibility, &penalty), TOGGLE(stalled_row_batch, nullptr),
    TOGGLE(stalled_slack_clear, &penalty), OWNED(inner, stop_check_interval),
    TOGGLE(tighten_on_center_move, &inner), TOGGLE(uniform_penalty_growth, &penalty),
    TOGGLE(warp_mass, nullptr),
};
#undef OWNED
#undef FIELD
#undef TOGGLE
// clang-format on
} // namespace options

inline constexpr PolicyField policy_fields[] = {options::penalty, options::inner, options::scaling,
                                                options::convergence, options::polish};

inline void validate_policies(const Settings& s, const std::set<std::string>& assigned = {}) {
    bool automatic = false;
    for (const auto& field : policy_fields) {
        const auto mode = s.*field.member;
        if (mode != Policy::manual && mode != Policy::automatic)
            throw std::invalid_argument(std::string("invalid ") + field.name);
        automatic |= mode == Policy::automatic;
    }
    if (!automatic) return;
    const Settings defaults;
    auto check = [&](const auto& fields) {
        for (const auto& f : fields)
            if (f.owner && s.*(f.owner->member) == Policy::automatic &&
                (s.*f.member != defaults.*f.member || (!assigned.empty() && assigned.count(f.name))))
                throw std::invalid_argument(std::string(f.owner->name) + "=auto conflicts with explicit " +
                                            f.name);
    };
    check(options::reals);
    check(options::integers);
    // A manually requested stop interval must also fit the fixed-case schedule.
    if (s.scaling_policy == Policy::automatic && s.stop_check_interval > 24)
        throw std::invalid_argument("scaling_policy=auto requires stop_check_interval <= 24");
}
} // namespace pdnqp
