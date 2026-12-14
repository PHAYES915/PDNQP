#pragma once
#include "pdnqp/solver.hpp"
#include <initializer_list>
#include <set>
#include <stdexcept>

namespace pdnqp {
struct PolicyControl {
    const char* name;
    bool (*changed)(const Settings&, const Settings&);
};
struct PolicyField {
    const char* name;
    Policy SolverPolicies::*member;
    std::initializer_list<PolicyControl> controls;
};

// Ownership is independent of the model. Keep the CLI spelling and the C++
// field together so the two entry points enforce the same list.
#define PDNQP_CONTROL(key) {#key, [](const Settings& s, const Settings& d) { return s.key != d.key; }}
inline const PolicyField policy_fields[] = {
    {"penalty_policy", &SolverPolicies::penalty_policy,
     {PDNQP_CONTROL(adaptive_penalties), PDNQP_CONTROL(stalled_row_growth), PDNQP_CONTROL(stall_eligibility),
      PDNQP_CONTROL(original_feasibility_guard), PDNQP_CONTROL(penalty_stall_window),
      PDNQP_CONTROL(uniform_penalty_growth), PDNQP_CONTROL(penalty_growth), PDNQP_CONTROL(stalled_slack_clear),
      PDNQP_CONTROL(row_penalty_shift_ratio)}},
    {"inner_policy", &SolverPolicies::inner_policy,
     {PDNQP_CONTROL(stop_check_interval), PDNQP_CONTROL(step_recovery), PDNQP_CONTROL(inner_tolerance_update_interval),
      PDNQP_CONTROL(consistent_dual_start), PDNQP_CONTROL(tighten_on_center_move),
      PDNQP_CONTROL(feasibility_forcing_fraction)}},
    {"scaling_policy", &SolverPolicies::scaling_policy,
     {PDNQP_CONTROL(selective_tuning), PDNQP_CONTROL(eliminate_fixed_variables),
      PDNQP_CONTROL(curvature_objective_scaling), PDNQP_CONTROL(scale_initial_penalty_by_rows),
      PDNQP_CONTROL(sigma_init), PDNQP_CONTROL(check_interval)}},
    {"convergence_policy", &SolverPolicies::convergence_policy,
     {PDNQP_CONTROL(original_complementarity), PDNQP_CONTROL(center_tolerance_floor),
      PDNQP_CONTROL(original_coordinate_stop)}},
    {"polish_policy", &SolverPolicies::polish_policy,
     {PDNQP_CONTROL(equality_dual_polish_steps), PDNQP_CONTROL(equality_face_polish_steps),
      PDNQP_CONTROL(equality_dual_projection_sweeps), PDNQP_CONTROL(multiplier_fit_sweeps),
      PDNQP_CONTROL(multiplier_fit_stall_checks), PDNQP_CONTROL(active_set_fit),
      PDNQP_CONTROL(repair_slack_multipliers), PDNQP_CONTROL(feasibility_polish_sweeps)}},
};
#undef PDNQP_CONTROL

inline void validate_policies(const Settings& s, const std::set<std::string>& assigned = {}) {
    const Settings defaults;
    for (const auto& field : policy_fields) {
        const auto mode = s.*field.member;
        if (mode == Policy::manual)
            continue;
        if (mode != Policy::automatic)
            throw std::invalid_argument(std::string("invalid ") + field.name);
        for (const auto& control : field.controls)
            if (assigned.count(control.name) || control.changed(s, defaults))
                throw std::invalid_argument(std::string(field.name) + "=auto conflicts with explicit " + control.name);
    }
    // A manually requested stop interval must also fit the fixed-case schedule.
    if (s.scaling_policy == Policy::automatic && s.stop_check_interval > 24)
        throw std::invalid_argument("scaling_policy=auto requires stop_check_interval <= 24");
}
} // namespace pdnqp
