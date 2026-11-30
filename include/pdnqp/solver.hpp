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

struct Settings {
    // PDNQP Appendix A, Table 3, in table order.
    double abs_tol = 1e-4, rel_tol = 1e-4;
    int outer_limit = 2147483647;
    double time_limit = infinity, kkt_pass_limit = infinity;
    int inner_limit = 40000;
    double inner_abs = 1, inner_rel = 1, center_abs = 1, center_rel = 1;
    double sigma_init = 20, penalty_threshold = 0.25, gamma_margin = 0.01;
    double inner_rate_min = 0.3, inner_rate_max = 0.95, center_rate = 0.95;
    int anderson_memory = 5, ruiz_sweeps = 8;

    // Section 3 and implementation choices not specified in Table 3.
    double step_safety = 0.99, weight_smoothing = 0.25;
    double penalty_growth = 1.1, penalty_cap = 1e9;
    double inner_floor_ratio = 0.001;
    double step_shrink = 0.5, initial_weight = 1;
    int rejection_limit = 24, check_interval = 96, lanczos_steps = 96;
    double restart_sufficient = 0.2, restart_necessary = 0.8, restart_fraction = 0.36;
    double certificate_tol = 1e-7, anderson_ridge = 1e-10, anderson_max_gain = 5;
    int certificate_polish_steps = 32, certificate_affine_polish_steps = 4096;
    void validate() const;
};

enum class Backend { cpu, cuda };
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
    bool passes(double absolute, double relative) const;
};
struct Result {
    Status status = Status::outer_limit;
    Vector x, lambda, certificate; // All returned in the original coordinates.
    Residuals residuals;
    double objective = 0, gamma = 0, seconds = 0;
    std::int64_t outer_calls = 0, inner_iterations = 0, rejected_steps = 0, kkt_passes = 0;
};

Problem read_problem(const std::string& path);
Residuals evaluate(const Problem& problem, const Vector& x, const Vector& lambda);
Result solve(const Problem& problem, const Settings& settings = {}, Backend backend = Backend::cpu,
             const Start& start = {});
} // namespace pdnqp
