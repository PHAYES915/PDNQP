#pragma once
#include "pdnqp/solver.hpp"

namespace pdnqp {
struct PolicyField {
    const char* name;
    Policy SolverPolicies::*member;
};

// The CLI and the library validate the same set of selectors.
inline constexpr PolicyField policy_fields[] = {
    {"penalty_policy", &SolverPolicies::penalty_policy},
    {"inner_policy", &SolverPolicies::inner_policy},
    {"scaling_policy", &SolverPolicies::scaling_policy},
    {"convergence_policy", &SolverPolicies::convergence_policy},
    {"polish_policy", &SolverPolicies::polish_policy},
};
} // namespace pdnqp
