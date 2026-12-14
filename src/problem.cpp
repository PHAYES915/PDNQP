#include "pdnqp/solver.hpp"
#include "policies.hpp"
#include "residuals.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace pdnqp {
namespace {
void require(bool ok, const char* why) {
    if (!ok)
        throw std::invalid_argument(why);
}

double number(std::istream& input) {
    std::string token;
    if (!(input >> token))
        throw std::runtime_error("truncated problem file");
    std::size_t used;
    double value = std::stod(token, &used);
    require(used == token.size() && !std::isnan(value), "invalid numeric field");
    return value;
}
Vector read_vector(std::istream& input, int size) {
    Vector result(size);
    for (double& value : result)
        value = number(input);
    return result;
}
bool all_finite(const Vector& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}
} // namespace

SparseMatrix SparseMatrix::from_entries(int m, int n, std::vector<Entry> entries) {
    require(m >= 0 && n >= 0 && entries.size() < INT32_MAX, "CSR dimensions exceed 32-bit indexing");
    std::sort(entries.begin(), entries.end(),
              [](Entry a, Entry b) { return std::tie(a.row, a.column) < std::tie(b.row, b.column); });
    SparseMatrix out{m, n, std::vector<int>(std::size_t(m) + 1), {}, {}};
    for (std::size_t k = 0; k < entries.size();) {
        Entry e = entries[k++];
        require(e.row >= 0 && e.row < m && e.column >= 0 && e.column < n, "entry outside matrix");
        while (k < entries.size() && entries[k].row == e.row && entries[k].column == e.column)
            e.value += entries[k++].value;
        require(std::isfinite(e.value), "nonfinite matrix entry");
        if (e.value == 0)
            continue;
        ++out.offsets[e.row + 1];
        out.indices.push_back(e.column);
        out.values.push_back(e.value);
    }
    std::partial_sum(out.offsets.begin(), out.offsets.end(), out.offsets.begin());
    return out;
}

void SparseMatrix::validate() const {
    require(rows >= 0 && columns >= 0 && offsets.size() == std::size_t(rows) + 1 &&
                values.size() == indices.size() && values.size() < INT32_MAX && offsets.front() == 0 &&
                offsets.back() == int(values.size()),
            "invalid CSR dimensions");
    for (int row = 0; row < rows; ++row) {
        require(offsets[row] >= 0 && offsets[row] <= offsets[row + 1] &&
                    offsets[row + 1] <= int(values.size()),
                "invalid CSR offsets");
        int previous = -1;
        for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
            require(indices[k] > previous && indices[k] < columns && std::isfinite(values[k]),
                    "CSR columns must be sorted, unique, and finite-valued");
            previous = indices[k];
        }
    }
}
SparseMatrix SparseMatrix::transpose() const {
    SparseMatrix out{columns, rows, std::vector<int>(std::size_t(columns) + 1),
                     std::vector<int>(indices.size()), Vector(values.size())};
    for (int col : indices)
        ++out.offsets[col + 1];
    std::partial_sum(out.offsets.begin(), out.offsets.end(), out.offsets.begin());
    auto next = out.offsets;
    for (int row = 0; row < rows; ++row)
        for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
            int j = next[indices[k]]++;
            out.indices[j] = row;
            out.values[j] = values[k];
        }
    return out;
}
Vector SparseMatrix::multiply(const Vector& x) const {
    require(x.size() == std::size_t(columns), "matrix-vector size mismatch");
    Vector y(rows);
    for (int i = 0; i < rows; ++i)
        for (int k = offsets[i]; k < offsets[i + 1]; ++k)
            y[i] += values[k] * x[indices[k]];
    return y;
}

void Problem::validate() const {
    Q.validate();
    A.validate();
    int n = Q.rows, m = A.rows;
    require(n > 0 && Q.columns == n && A.columns == n && equalities >= 0 && equalities <= m &&
                std::int64_t(n) + 2LL * m - equalities < INT32_MAX,
            "invalid QP dimensions");
    require(c.size() == std::size_t(n) && lower.size() == c.size() && upper.size() == c.size() &&
                b.size() == std::size_t(m),
            "invalid QP vector sizes");
    require(all_finite(c) && all_finite(b) && std::isfinite(constant), "nonfinite QP data");
    for (int i = 0; i < n; ++i)
        require(lower[i] <= upper[i] && lower[i] != infinity && upper[i] != -infinity, "invalid bounds");
    // CSR columns are strictly sorted. As we scan upper entries by row,
    // their mirrors must appear in order at the front of the target rows.
    std::vector<int> next_lower(Q.offsets.begin(), Q.offsets.end() - 1);
    for (int row = 0; row < n; ++row) {
        for (int k = next_lower[row]; k < Q.offsets[row + 1]; ++k) {
            int col = Q.indices[k];
            if (col == row)
                continue;
            require(col > row, "Q must be fully symmetric");
            int& lower_entry = next_lower[col];
            require(lower_entry < Q.offsets[col + 1] && Q.indices[lower_entry] == row &&
                        Q.values[lower_entry] == Q.values[k],
                    "Q must be fully symmetric");
            ++lower_entry;
        }
    }
}
void Settings::validate() const {
    for (const auto& field : policy_fields) {
        Policy policy = this->*field.member;
        require(policy == Policy::manual || policy == Policy::automatic, "invalid solver policy");
    }
    if (penalty_policy == Policy::automatic) {
        const PenaltyTuning d;
        require(!adaptive_penalties && !stalled_row_growth && !stall_eligibility && !original_feasibility_guard &&
                    penalty_stall_window == d.penalty_stall_window && !uniform_penalty_growth &&
                    penalty_growth == d.penalty_growth && !stalled_slack_clear && !row_penalty_shift_ratio,
                "automatic penalty policy conflicts with explicit growth settings");
    }
    if (inner_policy == Policy::automatic)
        require(!stop_check_interval && !step_recovery && inner_tolerance_update_interval == 1 &&
                    !consistent_dual_start && !tighten_on_center_move && !feasibility_forcing_fraction,
                "automatic inner policy conflicts with explicit step or tolerance settings");
    if (scaling_policy == Policy::automatic)
        require(!selective_tuning && !eliminate_fixed_variables && !curvature_objective_scaling,
                "automatic scaling conflicts with explicit scaling or presolve settings");
    if (convergence_policy == Policy::automatic)
        require(!original_complementarity && !center_tolerance_floor && !original_coordinate_stop,
                "automatic convergence conflicts with explicit stopping settings");
    if (polish_policy == Policy::automatic)
        require(!equality_dual_polish_steps && !equality_face_polish_steps && !equality_dual_projection_sweeps &&
                    !multiplier_fit_sweeps && !multiplier_fit_stall_checks && !active_set_fit &&
                    !repair_slack_multipliers && !feasibility_polish_sweeps,
                "automatic polish conflicts with explicit fitting or restoration settings");
    auto positive = [](double x) {
        return std::isfinite(x) && x > 0;
    };
    auto unit = [&](double x) {
        return positive(x) && x <= 1;
    };
    require(std::isfinite(abs_tol) && std::isfinite(rel_tol) && abs_tol >= 0 && rel_tol >= 0 &&
                abs_tol + rel_tol > 0,
            "invalid outer tolerances");
    require(outer_limit > 0 && inner_limit > 0 && time_limit >= 0 && kkt_pass_limit >= 0,
            "invalid solve limits");
    require(positive(inner_abs) && positive(inner_rel) && positive(center_abs) && positive(center_rel) &&
                positive(sigma_init) && unit(penalty_threshold) && positive(gamma_margin),
            "invalid initial parameters");
    require(unit(inner_rate_min) && inner_rate_min <= inner_rate_max && inner_rate_max < 1 &&
                unit(center_rate) && anderson_memory >= 0 && ruiz_sweeps >= 0,
            "invalid outer updates");
    require(inner_tolerance_update_interval > 0, "inner_tolerance_update_interval must be positive");
    require(equality_face_polish_steps >= 0, "equality_face_polish_steps must be nonnegative");
    require(equality_dual_projection_sweeps >= 0, "equality_dual_projection_sweeps must be nonnegative");
    require(penalty_stall_window > 0, "penalty_stall_window must be positive");
    for (int flag : {warp_mass, equality_growth_hold, scaled_primal_mass, consistent_dual_start, persist_primal_weight,
                     tighten_on_center_move,
                     original_feasibility_guard, original_complementarity, balance_penalty_growth,
                     stalled_row_batch, stalled_slack_clear, stall_eligibility, active_set_fit})
        require(flag == 0 || flag == 1, "experimental switches must be 0 or 1");
    require(penalty_stall_passes >= 0 && min_weight_epoch >= 0 && multiplier_fit_stall_checks >= 0 &&
                feasibility_polish_sweeps >= 0, "negative observation or polish limit");
    require(step_recovery >= 0 && step_recovery <= 1 && positive(multiplier_fit_ratio),
            "invalid step recovery or multiplier fit ratio");
    require(stalled_row_growth || !(stalled_slack_clear || stalled_row_batch || penalty_stall_passes || stall_eligibility),
            "stall controls require stalled_row_growth");
    require(stalled_row_growth == 0 || (std::isfinite(stalled_row_growth) && stalled_row_growth > 1),
            "stalled_row_growth must be zero or a finite number above one");
    require(positive(step_expansion_cap) && step_expansion_cap >= 1 &&
                (anderson_residual_limit == 0 || positive(anderson_residual_limit)),
            "invalid step expansion or Anderson residual limit");
    require(restoration_refit_sweeps >= 0 && (!(equality_growth_hold || restoration_refit_sweeps) ||
                                              feasibility_polish_sweeps),
            "the equality growth guard and refitting require equality restoration");
    require(penalty_decrease_budget >= 0 && (!penalty_decrease_budget || stalled_row_growth),
            "penalty decreases require stalled row growth");
    require(polish_pass_fraction >= 0 && polish_pass_fraction <= 1 && joint_polish_steps >= 0 &&
                (!joint_polish_steps || polish_pass_fraction > 0),
            "joint polishing requires a positive shared work fraction at most one");
    require(!adaptive_penalties || !stalled_row_growth, "choose one row recovery policy");
    require(multiplier_fit_sweeps >= 0 && outer_trace_interval >= 0,
            "multiplier_fit_sweeps and outer_trace_interval must be nonnegative");
    require(adaptive_penalties == 0 || adaptive_penalties == 1, "adaptive_penalties must be 0 or 1");
    require(uniform_penalty_growth == 0 || uniform_penalty_growth == 1, "uniform_penalty_growth must be 0 or 1");
    require(curvature_objective_scaling == 0 || curvature_objective_scaling == 1,
            "curvature_objective_scaling must be 0 or 1");
    require(positive(penalty_stall_fraction) && penalty_stall_fraction < 1,
            "penalty_stall_fraction must be between zero and one, exclusively");
    require(penalty_start_concentration >= 0 && penalty_start_concentration <= 1,
            "penalty_start_concentration must be between zero and one");
    require(positive(penalty_balance_limit), "penalty_balance_limit must be finite and positive");
    require(std::isfinite(penalty_shift_ratio) && penalty_shift_ratio >= 0,
            "penalty_shift_ratio must be finite and nonnegative");
    require(std::isfinite(row_penalty_shift_ratio) && row_penalty_shift_ratio >= 0,
            "row_penalty_shift_ratio must be finite and nonnegative");
    require(penalty_metric_anderson == 0 || penalty_metric_anderson == 1,
            "penalty_metric_anderson must be 0 or 1");
    require((eliminate_fixed_variables == 0 || eliminate_fixed_variables == 1) &&
                (scale_initial_penalty_by_rows == 0 || scale_initial_penalty_by_rows == 1) &&
                (short_row_spmv == 0 || short_row_spmv == 1) &&
                (fuse_short_row_dual == 0 || (fuse_short_row_dual == 1 && short_row_spmv)) &&
                (center_tolerance_floor == 0 || center_tolerance_floor == 1) &&
                (original_coordinate_stop == 0 || original_coordinate_stop == 1) &&
                (repair_slack_multipliers == 0 || repair_slack_multipliers == 1) &&
                (certified_proximal_shift == 0 || certified_proximal_shift == 1) &&
                (original_equality_audit == 0 || original_equality_audit == 1) &&
                (selective_tuning == 0 || selective_tuning == 1),
            "experimental switches must be 0 or 1");
    require(unit(step_safety) && weight_smoothing >= 0 && weight_smoothing <= 1 && positive(penalty_growth) &&
                penalty_growth > 1 && positive(penalty_cap) && positive(step_shrink) && step_shrink < 1 &&
                positive(initial_weight),
            "invalid step parameters");
    require(rejection_limit > 0 && check_interval > 0 && lanczos_steps > 0 && certificate_polish_steps >= 0 &&
                certificate_affine_polish_steps >= 0 && equality_dual_polish_steps >= 0 &&
                inner_floor_ratio >= 0 && inner_floor_ratio <= 1 &&
                feasibility_forcing_fraction >= 0 && feasibility_forcing_fraction <= 1 &&
                unit(restart_sufficient) && restart_sufficient <= restart_necessary &&
                unit(restart_necessary) && unit(restart_fraction) && positive(certificate_tol) &&
                positive(anderson_ridge) && positive(anderson_max_gain),
            "invalid numerical safeguards");
    require(0 <= stop_check_interval && stop_check_interval <= check_interval,
            "stop_check_interval must be between zero and check_interval");
}

bool Residuals::passes(double absolute, double relative) const {
    return std::isfinite(primal) && std::isfinite(stationarity) && std::isfinite(primal_scale) &&
           std::isfinite(dual_scale) && primal <= absolute + relative * primal_scale &&
           stationarity <= absolute + relative * dual_scale;
}
Residuals evaluate(const Problem& p, const Vector& x, const Vector& lambda) {
    auto ax = p.A.multiply(x), qx = p.Q.multiply(x), atl = p.A.transpose().multiply(lambda);
    return residuals_from_products(p, x, lambda, ax, qx, atl);
}
Residuals residuals_from_products(const Problem& p, const Vector& x, const Vector& lambda,
                                  const Vector& ax, const Vector& qx, const Vector& atl) {
    Residuals r;
    if (!all_finite(x) || !all_finite(lambda) || !all_finite(ax) || !all_finite(qx) || !all_finite(atl))
        return {infinity, infinity, 1, 1};
    for (int i = 0; i < p.A.rows; ++i) {
        double violation = p.b[i] - ax[i];
        r.primal = std::max(r.primal, i < p.equalities ? std::abs(violation) : violation);
        r.primal_scale = std::max({r.primal_scale, std::abs(ax[i]), std::abs(p.b[i])});
    }
    for (int i = 0; i < p.Q.rows; ++i) {
        // Section 4.1 includes variable-bound violations in the external primal test.
        r.primal = std::max({r.primal, p.lower[i] - x[i], x[i] - p.upper[i]});
        double projected = std::clamp(x[i] - qx[i] - p.c[i] - atl[i], p.lower[i], p.upper[i]);
        r.stationarity = std::max(r.stationarity, std::abs(x[i] - projected));
        r.dual_scale = std::max({r.dual_scale, std::abs(qx[i]), std::abs(p.c[i]), std::abs(atl[i])});
    }
    return r;
}
const char* name(Status status) {
    switch (status) {
    case Status::stationary:
        return "stationary";
    case Status::primal_infeasible:
        return "primal_infeasible";
    case Status::dual_infeasible:
        return "dual_infeasible";
    case Status::time_limit:
        return "time_limit";
    case Status::outer_limit:
        return "outer_limit";
    case Status::pass_limit:
        return "pass_limit";
    default:
        return "numerical_error";
    }
}

Problem read_problem(const std::string& path) {
    std::ifstream f(path);
    std::string magic;
    int n, m, eq, nq, na;
    if (!(f >> magic >> n >> m >> eq >> nq >> na) || magic != "PDNQP1" || n <= 0 || m < 0 || eq < 0 ||
        eq > m || nq < 0 || na < 0)
        throw std::runtime_error("invalid PDNQP1 header in " + path);
    Problem p;
    p.equalities = eq;
    p.constant = number(f);
    p.c = read_vector(f, n);
    p.lower = read_vector(f, n);
    p.upper = read_vector(f, n);
    p.b = read_vector(f, m);
    auto read_matrix = [&](int rows, int count, bool triangle) {
        std::vector<Entry> entries;
        entries.reserve(count);
        for (int k = 0; k < count; ++k) {
            int i, j;
            if (!(f >> i >> j))
                throw std::runtime_error("truncated matrix");
            double value = number(f);
            require(!triangle || i <= j, "file must store the upper triangle of Q");
            entries.push_back({i, j, value});
            if (triangle && i != j)
                entries.push_back({j, i, value});
        }
        return SparseMatrix::from_entries(rows, n, std::move(entries));
    };
    p.Q = read_matrix(n, nq, true);
    p.A = read_matrix(m, na, false);
    require(!(f >> magic), "trailing data after QP");
    p.validate();
    return p;
}
} // namespace pdnqp
