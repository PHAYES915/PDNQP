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
    if (!ok) throw std::invalid_argument(why);
}

double number(std::istream& input) {
    std::string token;
    if (!(input >> token)) throw std::runtime_error("truncated problem file");
    std::size_t used;
    double value = std::stod(token, &used);
    require(used == token.size() && !std::isnan(value), "invalid numeric field");
    return value;
}
Vector read_vector(std::istream& input, int size) {
    Vector result(size);
    for (double& value : result) value = number(input);
    return result;
}
bool all_finite(const Vector& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

// Shared by the legacy selective_tuning switch and the audited policies.
bool mostly_fixed_equalities(const Problem& p) {
    const int n = p.Q.rows;
    if (n < 5000 || !p.equalities || p.equalities != p.A.rows) return false;
    int fixed = 0;
    for (int i = 0; i < n; ++i) fixed += p.lower[i] == p.upper[i];
    return fixed >= n / 2 + n % 2 && fixed < n;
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
        if (e.value == 0) continue;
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
    for (int col : indices) ++out.offsets[col + 1];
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
    Vector y;
    multiply_into(*this, x, y);
    return y;
}

void Problem::validate() const {
    Q.validate();
    A.validate();
    int n = Q.rows, m = A.rows;
    require(n > 0 && Q.columns == n && A.columns == n && equalities >= 0 && equalities <= m &&
                std::int64_t(n) + 2LL * m - equalities < INT32_MAX &&
                std::uint64_t(Q.values.size()) + std::uint64_t(n) + std::uint64_t(m) < INT32_MAX &&
                std::uint64_t(A.values.size()) + 2ULL * m - equalities < INT32_MAX,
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
            if (col == row) continue;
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
    validate_policies(*this);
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
    for (const auto& f : options::integers)
        if (f.toggle && ((*this).*f.member < 0 || (*this).*f.member > 1))
            throw std::invalid_argument(std::string(f.name) + " must be 0 or 1");
    require(!fuse_short_row_dual || short_row_spmv, "fuse_short_row_dual requires short_row_spmv");
    require(penalty_stall_passes >= 0 && min_weight_epoch >= 0 && multiplier_fit_stall_checks >= 0 &&
                feasibility_polish_sweeps >= 0,
            "negative observation or polish limit");
    require(step_recovery >= 0 && step_recovery <= 1 && positive(multiplier_fit_ratio),
            "invalid step recovery or multiplier fit ratio");
    require(stalled_row_growth ||
                !(stalled_slack_clear || stalled_row_batch || penalty_stall_passes || stall_eligibility),
            "stall controls require stalled_row_growth");
    require(stalled_row_growth == 0 || (std::isfinite(stalled_row_growth) && stalled_row_growth > 1),
            "stalled_row_growth must be zero or a finite number above one");
    require(positive(step_expansion_cap) && step_expansion_cap >= 1 &&
                (anderson_residual_limit == 0 || positive(anderson_residual_limit)),
            "invalid step expansion or Anderson residual limit");
    require(restoration_refit_sweeps >= 0 &&
                (!(equality_growth_hold || restoration_refit_sweeps) || feasibility_polish_sweeps),
            "the equality growth guard and refitting require equality restoration");
    require(penalty_decrease_budget >= 0 && (!penalty_decrease_budget || stalled_row_growth),
            "penalty decreases require stalled row growth");
    require(polish_pass_fraction >= 0 && polish_pass_fraction <= 1 && joint_polish_steps >= 0 &&
                (!joint_polish_steps || polish_pass_fraction > 0),
            "joint polishing requires a positive shared work fraction at most one");
    require(!adaptive_penalties || !stalled_row_growth, "choose one row recovery policy");
    require(multiplier_fit_sweeps >= 0 && outer_trace_interval >= 0,
            "multiplier_fit_sweeps and outer_trace_interval must be nonnegative");
    require(positive(penalty_stall_fraction) && penalty_stall_fraction < 1,
            "penalty_stall_fraction must be between zero and one, exclusively");
    require(penalty_start_concentration >= 0 && penalty_start_concentration <= 1,
            "penalty_start_concentration must be between zero and one");
    require(positive(penalty_balance_limit), "penalty_balance_limit must be finite and positive");
    require(std::isfinite(penalty_shift_ratio) && penalty_shift_ratio >= 0,
            "penalty_shift_ratio must be finite and nonnegative");
    require(std::isfinite(row_penalty_shift_ratio) && row_penalty_shift_ratio >= 0,
            "row_penalty_shift_ratio must be finite and nonnegative");
    require(unit(step_safety) && weight_smoothing >= 0 && weight_smoothing <= 1 && positive(penalty_growth) &&
                penalty_growth > 1 && positive(penalty_cap) && positive(step_shrink) && step_shrink < 1 &&
                positive(initial_weight),
            "invalid step parameters");
    require(rejection_limit > 0 && check_interval > 0 && lanczos_steps > 0 && certificate_polish_steps >= 0 &&
                certificate_affine_polish_steps >= 0 && equality_dual_polish_steps >= 0 &&
                inner_floor_ratio >= 0 && inner_floor_ratio <= 1 && feasibility_forcing_fraction >= 0 &&
                feasibility_forcing_fraction <= 1 && unit(restart_sufficient) &&
                restart_sufficient <= restart_necessary && unit(restart_necessary) &&
                unit(restart_fraction) && positive(certificate_tol) && positive(anderson_ridge) &&
                positive(anderson_max_gain),
            "invalid numerical safeguards");
    require(0 <= stop_check_interval && stop_check_interval <= check_interval,
            "stop_check_interval must be between zero and check_interval");
}

Settings Settings::resolved(const Problem& p) const {
    validate();
    Settings settings = *this;
    const Settings defaults;
    const int rows = p.A.rows;
    const bool equality = rows && p.equalities == rows;
    const bool mostly_equality = rows && 20LL * p.equalities >= 19LL * rows;
    const bool inequalities = p.equalities < rows;
    const bool mixed = p.equalities > 0 && inequalities;
    const bool dense = mixed && p.A.values.size() > 32ULL * rows;
    const bool sparse = mixed && !dense;
    const bool high = std::max(abs_tol, rel_tol) <= 1e-6;
    const bool legacy = selective_tuning && abs_tol >= defaults.abs_tol && rel_tol >= defaults.rel_tol;
    const bool fixed =
        (legacy || scaling_policy == Policy::automatic || polish_policy == Policy::automatic) &&
        mostly_fixed_equalities(p);

    if (scaling_policy == Policy::automatic) settings.curvature_objective_scaling = mostly_equality;
    if (fixed && scaling_policy == Policy::automatic) {
        settings.eliminate_fixed_variables = 1;
        settings.scale_initial_penalty_by_rows = 1;
        settings.sigma_init = high ? 180 : 60;
        settings.check_interval = 24;
    } else if (fixed && legacy) {
        // Preserve the original selective_tuning contract for archived manual runs.
        settings.eliminate_fixed_variables = 1;
        settings.scale_initial_penalty_by_rows = 1;
        if (sigma_init == defaults.sigma_init) settings.sigma_init = 60;
        if (check_interval == defaults.check_interval && stop_check_interval <= 24)
            settings.check_interval = 24;
    }
    if (penalty_policy == Policy::automatic && rows) {
        settings.row_penalty_shift_ratio = 1;
        settings.stalled_row_growth = 2;
        settings.stall_eligibility = 1;
        settings.original_feasibility_guard = 1;
        settings.penalty_stall_window = sparse ? 32 : 16;
        settings.uniform_penalty_growth = dense || mostly_equality;
        settings.penalty_growth = dense ? 2 : defaults.penalty_growth;
        settings.stalled_slack_clear = dense;
    }
    if (inner_policy == Policy::automatic) {
        settings.stop_check_interval = std::min(8, settings.check_interval);
        settings.step_recovery = dense ? 0.05 : sparse ? 0.01 : 0;
        settings.inner_tolerance_update_interval = dense ? 3 : 1;
        settings.consistent_dual_start = sparse;
        settings.tighten_on_center_move = sparse;
        settings.feasibility_forcing_fraction = sparse ? 0.05 : 0;
    }
    if (convergence_policy == Policy::automatic) {
        settings.center_tolerance_floor = 1;
        settings.original_coordinate_stop = 1;
        settings.original_complementarity = inequalities;
    }
    if (polish_policy == Policy::automatic) {
        settings.equality_dual_polish_steps = high ? 30 : 0;
        settings.equality_face_polish_steps = mostly_equality && !fixed ? 300 : 0;
        settings.equality_dual_projection_sweeps = fixed ? 8192 : 0;
        settings.feasibility_polish_sweeps = equality ? 8192 : 0;
        settings.multiplier_fit_sweeps = sparse ? 256 : 32;
        settings.multiplier_fit_stall_checks = dense ? 2 : 0;
        settings.repair_slack_multipliers = inequalities;
        settings.active_set_fit = inequalities;
    }

    // The expanded settings are a manual configuration for exact replay.
    static_cast<SolverPolicies&>(settings) = {};
    if (settings.original_feasibility_guard || settings.balance_penalty_growth ||
        settings.original_complementarity || (inequalities && settings.repair_slack_multipliers) ||
        settings.polish_pass_fraction || settings.feasibility_polish_sweeps ||
        settings.curvature_objective_scaling || settings.multiplier_fit_sweeps ||
        settings.stalled_row_growth ||
        ((settings.equality_face_polish_steps || settings.equality_dual_projection_sweeps) && equality))
        settings.original_coordinate_stop = 1;
    settings.validate();
    return settings;
}

bool Residuals::finite() const {
    return std::isfinite(primal) && std::isfinite(stationarity) && std::isfinite(primal_scale) &&
           std::isfinite(dual_scale);
}
bool Residuals::passes(double absolute, double relative) const {
    return finite() && primal <= absolute + relative * primal_scale &&
           stationarity <= absolute + relative * dual_scale;
}
Residuals evaluate(const Problem& p, const Vector& x, const Vector& lambda) {
    auto ax = p.A.multiply(x), qx = p.Q.multiply(x);
    require(lambda.size() == std::size_t(p.A.rows), "matrix-vector size mismatch");
    Vector atl(p.A.columns, 0.0);
    for (int i = 0; i < p.A.rows; ++i)
        for (int k = p.A.offsets[i]; k < p.A.offsets[i + 1]; ++k)
            atl[p.A.indices[k]] += p.A.values[k] * lambda[i];
    return residuals_from_products(p, x, lambda, ax, qx, atl);
}
Residuals residuals_from_products(const Problem& p, const Vector& x, const Vector& lambda, const Vector& ax,
                                  const Vector& qx, const Vector& atl) {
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
    case Status::stationary: return "stationary";
    case Status::primal_infeasible: return "primal_infeasible";
    case Status::dual_infeasible: return "dual_infeasible";
    case Status::time_limit: return "time_limit";
    case Status::outer_limit: return "outer_limit";
    case Status::pass_limit: return "pass_limit";
    default: return "numerical_error";
    }
}

Problem read_problem(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open problem file: " + path);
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
            if (!(f >> i >> j)) throw std::runtime_error("truncated matrix");
            double value = number(f);
            require(!triangle || i <= j, "file must store the upper triangle of Q");
            entries.push_back({i, j, value});
            if (triangle && i != j) entries.push_back({j, i, value});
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
