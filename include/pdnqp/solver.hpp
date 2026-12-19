#pragma once
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace pdnqp {
using Vector = std::vector<double>;
inline constexpr double infinity = std::numeric_limits<double>::infinity();

struct Entry {
    int row, column;
    double value;
};

struct SparseMatrix {
    int rows = 0, columns = 0;
    std::vector<int> offsets, indices;
    Vector values;

    static SparseMatrix from_entries(int rows, int columns, std::vector<Entry> entries);
    SparseMatrix transpose() const;
    Vector multiply(const Vector& x) const;
    void validate() const;
};

// Equation (1). Q is stored in full symmetric CSR. Equality rows come first,
// followed by A_i x >= b_i. An inequality multiplier is nonpositive.
struct Problem {
    SparseMatrix Q, A;
    Vector c, b, lower, upper;
    int equalities = 0;
    double constant = 0;
    void validate() const;
};

// Automatic policies are resolved once on the original, unscaled model.
// The inherited tuning fields preserve source compatibility for experiments.
enum class Policy { manual, automatic };

struct PenaltyTuning {
    double penalty_threshold = 0.25;
    double penalty_growth = 1.1;
    int scale_initial_penalty_by_rows = 0;
    int adaptive_penalties = 0;               // Adapt the start and recover stalled original rows.
    int penalty_stall_window = 16;            // Completed updates to wait before extra growth.
    double penalty_stall_fraction = 0.75;     // Progress means error at or below this share of the reference.
    double penalty_start_concentration = 0.5; // Minimum share of squared error in one row. Zero disables.
    double penalty_shift_ratio = 0;           // Initial penalty floor relative to the scaled proximal shift.
    double penalty_balance_limit = 10;        // Maximum dual/primal error ratio for extra growth.
    int uniform_penalty_growth = 0;           // Use the full factor for each row passing (17).
    double row_penalty_shift_ratio = 0;       // Shift floor over max(1, squared scaled free-row norm).
    double stalled_row_growth = 0;            // Factor > 1 once per stalled window. Zero disables.
    int original_feasibility_guard = 0;
    int balance_penalty_growth = 0, stalled_row_batch = 0, penalty_stall_passes = 0;
    int stall_eligibility = 0;       // Preserve an ineligible row's window and recognize stale slack.
    int stalled_slack_clear = 0;     // Clear persistently slack multipliers on feasible iterates.
    int equality_growth_hold = 0;    // Try restoration and pause growth when both sigma and lambda surge.
    int penalty_decrease_budget = 0; // Growth reversals per row feasible in original units.
};

struct InnerTuning {
    double inner_abs = 1, inner_rel = 1;
    double inner_rate_min = 0.3, inner_rate_max = 0.95;
    double step_safety = 0.99, weight_smoothing = 0.25;
    double inner_floor_ratio = 0.001;
    double step_shrink = 0.5, initial_weight = 1;
    int rejection_limit = 24, check_interval = 96;
    double restart_sufficient = 0.2, restart_necessary = 0.8, restart_fraction = 0.36;
    int stop_check_interval = 0;             // Optional extra inner KKT checks between restart checks.
    double feasibility_forcing_fraction = 0; // Floor inner targets using primal infeasibility.
    int inner_tolerance_update_interval = 1; // Completed updates per inner tolerance change.
    int scaled_primal_mass = 0;              // Use the scaled H and B column sums alone.
    int consistent_dual_start = 0;           // Use the negative projected AL multiplier at the warm-start x.
    int persist_primal_weight = 0, min_weight_epoch = 0;
    double step_recovery = 0; // Fractional recovery below the base step.
    int tighten_on_center_move = 0;
    double step_expansion_cap = 1; // Above one, keep step growth while scaling is fixed.
};

struct ScalingTuning {
    double gamma_margin = 0.01;
    int lanczos_steps = 96;
    int eliminate_fixed_variables = 0;
    int selective_tuning = 0;            // Legacy standard-accuracy, mostly-fixed equality policy.
    int curvature_objective_scaling = 0; // Include the scaled Hessian infinity norm.
};

struct ConvergenceTuning {
    double center_abs = 1, center_rel = 1;
    double center_rate = 0.95;
    int center_tolerance_floor = 0;   // Keep the center target at least as large as the outer target.
    int original_coordinate_stop = 0; // Require original-model KKT for stationarity.
    int original_complementarity = 0;
    int certificate_polish_steps = 32, certificate_affine_polish_steps = 4096;
};

struct PolishTuning {
    int original_equality_audit = 0;         // Check a stalled feasible point in original coordinates.
    int equality_dual_polish_steps = 0;      // Positive values also enable the audit and cap each LSQR solve.
    int repair_slack_multipliers = 0;        // Try clearing inactive multipliers before the last KKT check.
    int equality_face_polish_steps = 0;      // LSQR cap per equality face candidate. Zero disables.
    int equality_dual_projection_sweeps = 0; // Multiplier projection sweeps per feasible audit.
    int multiplier_fit_sweeps = 0;           // Original-coordinate fits, including inequalities.
    int active_set_fit = 0, multiplier_fit_stall_checks = 0;
    double multiplier_fit_ratio = 16;
    int feasibility_polish_sweeps = 0; // Bounded box/equality restoration with full KKT verification.
    int restoration_refit_sweeps = 0;  // Total corrective multiplier sweeps per restoration attempt.
    double polish_pass_fraction = 0;   // Positive selects the shared terminal schedule and work ceiling.
    int joint_polish_steps = 0;        // Optional active-face MINRES iterations under the shared ceiling.
    int reduced_face = 0; // Opt-in CPU cold start for pairs of private slack rows.
};

struct AndersonTuning {
    double anderson_ridge = 1e-10, anderson_max_gain = 5;
    double anderson_residual_limit = 0; // Zero disables the next-residual safeguard.
};

struct CudaTuning {
    int fused_trial = 1;         // Commit on the next point read and combine eligible sparse products.
    int fuse_short_row_dual = 0; // Fuse eligible B*w with the trial dual update.
    int warp_mass = 0;           // Parallel CUDA mass sums on long rows. Changes summation order.
};

struct SolverPolicies {
    Policy penalty_policy = Policy::manual;
    Policy inner_policy = Policy::manual;
    Policy scaling_policy = Policy::manual;
    Policy convergence_policy = Policy::manual;
    Policy polish_policy = Policy::manual;
};

struct Settings : SolverPolicies,
                  PenaltyTuning,
                  InnerTuning,
                  ScalingTuning,
                  ConvergenceTuning,
                  PolishTuning,
                  AndersonTuning,
                  CudaTuning {
    double abs_tol = 1e-4, rel_tol = 1e-4;
    int outer_limit = 2147483647;
    double time_limit = infinity, kkt_pass_limit = infinity;
    int inner_limit = 40000;
    double sigma_init = 20, penalty_cap = 1e9;
    int anderson_memory = 5, ruiz_sweeps = 8;
    int penalty_metric_anderson = 0; // Use proximal and dual metrics for the fit and gain bound.
    int short_row_spmv = 0;          // Experimental CUDA path for repeated products with short CSR rows.
    double certificate_tol = 1e-7;
    int certified_proximal_shift = 0; // Guarantee positive shifted curvature using a sparse row bound.
    int outer_trace_interval = 0;     // Updates per sample. Zero avoids diagnostic reductions.

    // One tolerance rule for stopping and all original-coordinate corrections.
    double target(double scale) const { return abs_tol + rel_tol * scale; }
    Settings resolved(const Problem&) const;
    void validate() const;
};

enum class Backend { cpu, cuda };
enum class EqualityAcceptance {
    none,
    original_point,
    polished_multipliers,
    face_start,
    face_polish,
    dual_projection,
    multiplier_fit,
    feasibility_polish,
    restoration_refit,
    joint_polish,
    slack_repair,
    product_face,
    linear_restoration,
    curvature_refit,
    quadratic_refinement,
    reduced_face
};
enum class Status {
    stationary,
    primal_infeasible,
    dual_infeasible,
    time_limit,
    outer_limit,
    pass_limit,
    numerical_error
};
const char* name(Status status);

// Empty vectors request the Section 3.1.1 zero starts. Inequality multipliers
// are projected onto the nonpositive half-line before scaling.
struct Start {
    Vector x, lambda;
};
struct Residuals {
    double primal = 0, stationarity = 0, primal_scale = 1, dual_scale = 1;
    bool finite() const;
    bool passes(double absolute, double relative) const;
    bool passes(const Settings& s) const { return passes(s.abs_tol, s.rel_tol); }
};
struct OuterSample {
    std::int64_t update, passes, penalty_updates, boosted_rows, fit_attempts, fit_sweeps;
    double seconds, primal_ratio, dual_ratio, complementarity_ratio;
    double multiplier_inf, multiplier_step_inf, sigma_mean, sigma_max, sigma_min;
    double inner_abs = 0, inner_rel = 0, ratio18 = 0, primal_weight_exit = 0, step_factor_exit = 0;
    double fit_ratio_at_attempt = 0;
    std::int64_t accepted_this_update = 0, rejected_this_update = 0, restarts_this_update = 0;
    std::int64_t equilibrations = 0, audit_transposes = 0, slack_clears = 0, slack_reactivations = 0;
    bool center_moved = false, anderson_applied = false, penalties_changed = false, fit_success = false;
    std::int64_t boosted_this_update = 0, decreased_this_update = 0, cleared_this_update = 0;
    bool balance_hold = false, tightened = false, growth_hold = false;
};
struct Result {
    Status status = Status::outer_limit;
    Vector x, lambda, certificate; // All returned in the original coordinates.
    Residuals residuals;
    double objective = 0, gamma = 0, seconds = 0;
    std::int64_t outer_calls = 0, inner_iterations = 0, rejected_steps = 0, kkt_passes = 0;
    std::int64_t equality_audits = 0, dual_polish_iterations = 0;
    EqualityAcceptance equality_acceptance = EqualityAcceptance::none;
    std::int64_t slack_multiplier_repair_attempts = 0;
    bool slack_multipliers_repaired = false;
    std::int64_t inner_tolerance_updates = 0; // Evaluations of the adaptive rule in Section 3.2.4.
    bool adaptive_penalty_start_used = false;
    std::int64_t adaptive_penalty_updates = 0, adaptive_row_increases = 0;
    std::int64_t completed_outer_updates = 0, inner_continuations = 0, equality_face_attempts = 0;
    std::int64_t dual_projection_sweeps = 0;
    std::int64_t penalty_updates = 0, boosted_rows = 0, multiplier_fit_attempts = 0,
                 multiplier_fit_sweeps = 0;
    std::int64_t equilibrations = 0, audit_transposes = 0, slack_clears = 0, slack_reactivations = 0;
    std::int64_t balanced_skips = 0, feasibility_attempts = 0, feasibility_sweeps = 0, fit_sweep_attempts = 0;
    std::int64_t inner_restarts = 0, center_moves = 0, anderson_steps = 0;
    std::int64_t inner_checks = 0, inner_batches = 0, anderson_resets = 0;
    std::int64_t slack_clear_checks = 0, penalty_decreases = 0;
    std::int64_t restoration_refits = 0, restoration_fit_sweeps = 0;
    std::int64_t growth_holds = 0;
    std::int64_t joint_polish_attempts = 0, joint_polish_iterations = 0;
    std::int64_t polish_attempts = 0, polish_passes = 0;
    std::int64_t product_attempts = 0, linear_attempts = 0, sparse_solves = 0;
    std::int64_t quadratic_refinements = 0;
    std::int64_t curvature_attempts = 0, curvature_moves = 0, curvature_refits = 0;
    double host_audit_seconds = 0, host_fit_seconds = 0, host_restore_seconds = 0, host_joint_seconds = 0;
    std::vector<OuterSample> outer_trace;
};

Problem read_problem(const std::string& path);
// Evaluates primal and bound violations and projected stationarity.
// Callers must check inequality multiplier signs and complementarity separately.
Residuals evaluate(const Problem& problem, const Vector& x, const Vector& lambda);
Result solve(const Problem& problem, const Settings& settings = {}, Backend backend = Backend::cpu,
             const Start& start = {});
} // namespace pdnqp
