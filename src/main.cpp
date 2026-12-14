#include "pdnqp/solver.hpp"
#include "model_digest.hpp"
#include "policies.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#ifdef PDNQP_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using pdnqp::Settings;
using pdnqp::Policy;
// The declaring type determines the expert listing. Keep a single parser
// and a single field registry for old and new configuration files.
template <class T> struct Field {
    T Settings::*member;
    bool expert;
    template <class Owner> Field(T Owner::*field) : member(field), expert(!std::is_same_v<Owner, Settings>) {}
};
const std::map<std::string, Field<double>> real_options{
    {"step_expansion_cap", &Settings::step_expansion_cap},
    {"anderson_residual_limit", &Settings::anderson_residual_limit},
    {"polish_pass_fraction", &Settings::polish_pass_fraction},
    {"step_recovery", &Settings::step_recovery},
    {"multiplier_fit_ratio", &Settings::multiplier_fit_ratio},
    {"abs_tol", &Settings::abs_tol},
    {"rel_tol", &Settings::rel_tol},
    {"time_limit", &Settings::time_limit},
    {"kkt_pass_limit", &Settings::kkt_pass_limit},
    {"inner_abs", &Settings::inner_abs},
    {"inner_rel", &Settings::inner_rel},
    {"center_abs", &Settings::center_abs},
    {"center_rel", &Settings::center_rel},
    {"sigma_init", &Settings::sigma_init},
    {"penalty_threshold", &Settings::penalty_threshold},
    {"gamma_margin", &Settings::gamma_margin},
    {"inner_rate_min", &Settings::inner_rate_min},
    {"inner_rate_max", &Settings::inner_rate_max},
    {"center_rate", &Settings::center_rate},
    {"step_safety", &Settings::step_safety},
    {"weight_smoothing", &Settings::weight_smoothing},
    {"penalty_growth", &Settings::penalty_growth},
    {"stalled_row_growth", &Settings::stalled_row_growth},
    {"penalty_stall_fraction", &Settings::penalty_stall_fraction},
    {"penalty_start_concentration", &Settings::penalty_start_concentration},
    {"penalty_shift_ratio", &Settings::penalty_shift_ratio},
    {"row_penalty_shift_ratio", &Settings::row_penalty_shift_ratio},
    {"penalty_balance_limit", &Settings::penalty_balance_limit},
    {"penalty_cap", &Settings::penalty_cap},
    {"inner_floor_ratio", &Settings::inner_floor_ratio},
    {"feasibility_forcing_fraction", &Settings::feasibility_forcing_fraction},
    {"step_shrink", &Settings::step_shrink},
    {"initial_weight", &Settings::initial_weight},
    {"restart_sufficient", &Settings::restart_sufficient},
    {"restart_necessary", &Settings::restart_necessary},
    {"restart_fraction", &Settings::restart_fraction},
    {"certificate_tol", &Settings::certificate_tol},
    {"anderson_ridge", &Settings::anderson_ridge},
    {"anderson_max_gain", &Settings::anderson_max_gain}};
const std::map<std::string, Field<int>> int_options{
    {"warp_mass", &Settings::warp_mass},
    {"restoration_refit_sweeps", &Settings::restoration_refit_sweeps},
    {"equality_growth_hold", &Settings::equality_growth_hold},
    {"penalty_decrease_budget", &Settings::penalty_decrease_budget},
    {"joint_polish_steps", &Settings::joint_polish_steps},
    {"scaled_primal_mass", &Settings::scaled_primal_mass},
    {"consistent_dual_start", &Settings::consistent_dual_start},
    {"persist_primal_weight", &Settings::persist_primal_weight},
    {"tighten_on_center_move", &Settings::tighten_on_center_move},
    {"original_feasibility_guard", &Settings::original_feasibility_guard},
    {"original_complementarity", &Settings::original_complementarity},
    {"balance_penalty_growth", &Settings::balance_penalty_growth},
    {"stalled_row_batch", &Settings::stalled_row_batch},
    {"stalled_slack_clear", &Settings::stalled_slack_clear},
    {"active_set_fit", &Settings::active_set_fit},
    {"stall_eligibility", &Settings::stall_eligibility},
    {"penalty_stall_passes", &Settings::penalty_stall_passes},
    {"min_weight_epoch", &Settings::min_weight_epoch},
    {"multiplier_fit_stall_checks", &Settings::multiplier_fit_stall_checks},
    {"feasibility_polish_sweeps", &Settings::feasibility_polish_sweeps},
    {"certificate_polish_steps", &Settings::certificate_polish_steps},
    {"certificate_affine_polish_steps", &Settings::certificate_affine_polish_steps},
    {"outer_limit", &Settings::outer_limit},
    {"inner_limit", &Settings::inner_limit},
    {"inner_tolerance_update_interval", &Settings::inner_tolerance_update_interval},
    {"adaptive_penalties", &Settings::adaptive_penalties},
    {"multiplier_fit_sweeps", &Settings::multiplier_fit_sweeps},
    {"outer_trace_interval", &Settings::outer_trace_interval},
    {"uniform_penalty_growth", &Settings::uniform_penalty_growth},
    {"curvature_objective_scaling", &Settings::curvature_objective_scaling},
    {"equality_face_polish_steps", &Settings::equality_face_polish_steps},
    {"equality_dual_projection_sweeps", &Settings::equality_dual_projection_sweeps},
    {"penalty_stall_window", &Settings::penalty_stall_window},
    {"anderson_memory", &Settings::anderson_memory},
    {"penalty_metric_anderson", &Settings::penalty_metric_anderson},
    {"ruiz_sweeps", &Settings::ruiz_sweeps},
    {"rejection_limit", &Settings::rejection_limit},
    {"check_interval", &Settings::check_interval},
    {"stop_check_interval", &Settings::stop_check_interval},
    {"short_row_spmv", &Settings::short_row_spmv},
    {"fuse_short_row_dual", &Settings::fuse_short_row_dual},
    {"selective_tuning", &Settings::selective_tuning},
    {"center_tolerance_floor", &Settings::center_tolerance_floor},
    {"original_coordinate_stop", &Settings::original_coordinate_stop},
    {"repair_slack_multipliers", &Settings::repair_slack_multipliers},
    {"certified_proximal_shift", &Settings::certified_proximal_shift},
    {"original_equality_audit", &Settings::original_equality_audit},
    {"equality_dual_polish_steps", &Settings::equality_dual_polish_steps},
    {"eliminate_fixed_variables", &Settings::eliminate_fixed_variables},
    {"scale_initial_penalty_by_rows", &Settings::scale_initial_penalty_by_rows},
    {"lanczos_steps", &Settings::lanczos_steps}};
std::string trim(const std::string& s) {
    auto left = s.find_first_not_of(" \t\r\n");
    return left == std::string::npos ? "" : s.substr(left, s.find_last_not_of(" \t\r\n") - left + 1);
}
const char* acceptance_name(pdnqp::EqualityAcceptance acceptance) {
    using A = pdnqp::EqualityAcceptance;
    switch (acceptance) {
    case A::original_point: return "original_point";
    case A::polished_multipliers: return "polished_multipliers";
    case A::face_start: return "face_start";
    case A::face_polish: return "face_polish";
    case A::dual_projection: return "dual_projection";
    case A::multiplier_fit: return "multiplier_fit";
    case A::feasibility_polish: return "feasibility_polish";
    case A::restoration_refit: return "restoration_refit";
    case A::joint_polish: return "joint_polish";
    case A::slack_repair: return "slack_repair";
    default: return "none";
    }
}
struct Inputs {
    Settings settings;
    std::set<std::string> assigned;
    std::vector<std::string> headers;
};

std::string replay_header(const Settings& s, const std::string& model) {
    std::ostringstream out;
    out << "# pdnqp-resolved-v1 sha256=" << pdnqp::model_sha256(model) << std::setprecision(17)
        << " abs_tol=" << s.abs_tol << " rel_tol=" << s.rel_tol;
    return out.str();
}

void set(Inputs& input, const std::string& line) {
    auto& s = input.settings;
    auto pos = line.find('=');
    if (pos == std::string::npos)
        throw std::runtime_error("expected name=value: " + line);
    auto key = trim(line.substr(0, pos)), val = trim(line.substr(pos + 1));
    for (const auto& field : pdnqp::policy_fields) {
        if (key != field.name)
            continue;
        if (val != "manual" && val != "auto")
            throw std::runtime_error(key + " expects manual or auto");
        s.*field.member = val == "auto" ? Policy::automatic : Policy::manual;
        return;
    }
    std::size_t used = 0;
    if (auto p = real_options.find(key); p != real_options.end())
        s.*(p->second.member) = std::stod(val, &used);
    else if (auto p = int_options.find(key); p != int_options.end())
        s.*(p->second.member) = std::stoi(val, &used);
    else
        throw std::runtime_error("unknown parameter: " + key);
    if (used != val.size())
        throw std::runtime_error("invalid value for " + key);
    input.assigned.insert(key);
}
void print_settings(const Settings& s, bool expanded) {
    if (!expanded)
        for (const auto& field : pdnqp::policy_fields)
            std::cout << field.name << '=' << (s.*field.member == Policy::automatic ? "auto" : "manual") << '\n';
    std::cout << std::setprecision(17);
    for (const auto& [key, field] : real_options)
        if (expanded || !field.expert)
            std::cout << key << '=' << s.*(field.member) << '\n';
    for (const auto& [key, field] : int_options)
        if (expanded || !field.expert)
            std::cout << key << '=' << s.*(field.member) << '\n';
}
void config(Inputs& input, const std::string& path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("cannot open settings file: " + path);
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.rfind("# pdnqp-resolved", 0) == 0)
            input.headers.push_back(line);
        auto setting = trim(line.substr(0, line.find('#')));
        if (!setting.empty())
            set(input, setting);
    }
    if (f.bad())
        throw std::runtime_error("cannot read settings file: " + path);
}
void number(std::ostream& out, double x) {
    if (std::isfinite(x))
        out << x;
    else
        out << "null";
}
void array(std::ostream& out, const pdnqp::Vector& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i)
            out << ',';
        number(out, values[i]);
    }
    out << ']';
}
} // namespace
int main(int argc, char** argv) {
    try {
        Inputs input;
        auto& settings = input.settings;
        if (argc == 2 && (std::string(argv[1]) == "--defaults" || std::string(argv[1]) == "--expert-defaults")) {
            print_settings(settings, std::string(argv[1]) == "--expert-defaults");
            return 0;
        }
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "pdnqp-solve MODEL [--backend cpu|cuda] [--config FILE] [--set name=value] "
                         "[--solution FILE] [--trace FILE] [--warm-context]\n"
                         "pdnqp-solve --defaults | --expert-defaults\n"
                         "Use --defaults to list policies and limits. Each policy accepts manual (default) or auto.\n"
                         "Use --expert-defaults for a portable numeric baseline.\n"
                         "Add --effective-settings to pin resolved values to this model and tolerances without solving.\n";
            return argc < 2 ? 2 : 0;
        }
#ifdef PDNQP_HAS_CUDA
        auto backend = pdnqp::Backend::cuda;
#else
        auto backend = pdnqp::Backend::cpu;
#endif
        std::string solution, trace;
        bool warm_context = false, effective = false;
        for (int i = 2; i < argc; ++i) {
            std::string option = argv[i];
            if (option == "--effective-settings") {
                effective = true;
                continue;
            }
            if (option == "--warm-context") {
                warm_context = true;
                continue;
            }
            if (++i >= argc)
                throw std::runtime_error("missing value for " + option);
            std::string value = argv[i];
            if (option == "--config")
                config(input, value);
            else if (option == "--set")
                set(input, value);
            else if (option == "--solution")
                solution = value;
            else if (option == "--trace")
                trace = value;
            else if (option == "--backend" && value == "cpu")
                backend = pdnqp::Backend::cpu;
            else if (option == "--backend" && value == "cuda")
                backend = pdnqp::Backend::cuda;
            else
                throw std::runtime_error("invalid option: " + option + " " + value);
        }
        if (!trace.empty() && !settings.outer_trace_interval)
            settings.outer_trace_interval = 32;
        if (!trace.empty() && trace == solution)
            throw std::runtime_error("trace and solution need separate files");
        pdnqp::validate_policies(settings, input.assigned);
        std::string header;
        if (effective || !input.headers.empty()) {
            header = replay_header(settings, argv[1]);
            for (const auto& pin : input.headers)
                if (pin != header)
                    throw std::runtime_error("resolved configuration does not match the model SHA-256 or final "
                                             "tolerances. Regenerate it with --effective-settings");
        }
        auto p = pdnqp::read_problem(argv[1]);
        if (effective) {
            auto resolved = settings.resolved(p);
            std::cout << header << '\n';
            print_settings(resolved, true);
            return 0;
        }
        if (warm_context) {
            if (backend != pdnqp::Backend::cuda)
                throw std::runtime_error("--warm-context requires the CUDA backend");
#ifdef PDNQP_HAS_CUDA
            // CUDA 12 initializes the primary context here, before solve() starts its clock.
            if (auto error = cudaSetDevice(0); error != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(error));
#else
            throw std::runtime_error("--warm-context requires a CUDA build");
#endif
        }
        auto r = pdnqp::solve(p, settings, backend);
        if (!trace.empty()) {
            std::ofstream file(trace);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << std::setprecision(17)
                 << "update,passes,seconds,primal_ratio,dual_ratio,complementarity_ratio,multiplier_inf,"
                    "multiplier_step_inf,sigma_mean,sigma_max,sigma_min,penalty_updates,boosted_rows,fit_attempts,fit_sweeps,"
                    "inner_abs,inner_rel,ratio18,center_moved,anderson_applied,penalties_changed,equilibrations,"
                    "accepted_this_update,rejected_this_update,restarts_this_update,primal_weight_exit,step_factor_exit,"
                    "fit_ratio_at_attempt,fit_success,slack_clears,slack_reactivations,audit_transposes,"
                    "boosted_this_update,decreased_this_update,cleared_this_update,balance_hold,tightened,growth_hold\n";
            for (const auto& t : r.outer_trace)
                file << t.update << ',' << t.passes << ',' << t.seconds << ',' << t.primal_ratio << ','
                     << t.dual_ratio << ',' << t.complementarity_ratio << ',' << t.multiplier_inf << ','
                     << t.multiplier_step_inf << ',' << t.sigma_mean << ',' << t.sigma_max << ',' << t.sigma_min
                     << ',' << t.penalty_updates << ',' << t.boosted_rows << ',' << t.fit_attempts << ','
                     << t.fit_sweeps << ',' << t.inner_abs << ',' << t.inner_rel << ',' << t.ratio18 << ','
                     << t.center_moved << ',' << t.anderson_applied << ',' << t.penalties_changed << ','
                     << t.equilibrations << ',' << t.accepted_this_update << ',' << t.rejected_this_update << ','
                     << t.restarts_this_update << ',' << t.primal_weight_exit << ',' << t.step_factor_exit << ','
                     << t.fit_ratio_at_attempt << ',' << t.fit_success << ',' << t.slack_clears << ','
                     << t.slack_reactivations << ',' << t.audit_transposes << ',' << t.boosted_this_update
                     << ',' << t.decreased_this_update << ',' << t.cleared_this_update << ',' << t.balance_hold
                     << ',' << t.tightened << ',' << t.growth_hold << '\n';
        }
        if (!solution.empty()) {
            std::ofstream file(solution);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << std::setprecision(17) << "{\"x\":";
            array(file, r.x);
            file << ",\"lambda\":";
            array(file, r.lambda);
            file << ",\"certificate\":";
            array(file, r.certificate);
            file << "}\n";
        }
        std::cout << std::setprecision(17) << "{\"status\":\"" << name(r.status) << "\",\"backend\":\""
                  << (backend == pdnqp::Backend::cpu ? "cpu" : "cuda") << "\",\"seconds\":" << r.seconds
                  << ",\"outer_calls\":" << r.outer_calls << ",\"inner_iterations\":" << r.inner_iterations
                  << ",\"completed_outer_updates\":" << r.completed_outer_updates
                  << ",\"inner_continuations\":" << r.inner_continuations
                  << ",\"rejected_steps\":" << r.rejected_steps << ",\"kkt_passes\":" << r.kkt_passes
                  << ",\"inner_tolerance_updates\":" << r.inner_tolerance_updates
                  << ",\"adaptive_penalty_start_used\":" << (r.adaptive_penalty_start_used ? "true" : "false")
                  << ",\"adaptive_penalty_updates\":" << r.adaptive_penalty_updates
                  << ",\"adaptive_row_increases\":" << r.adaptive_row_increases
                  << ",\"penalty_updates\":" << r.penalty_updates
                  << ",\"equilibrations\":" << r.equilibrations
                  << ",\"audit_transposes\":" << r.audit_transposes
                  << ",\"slack_clears\":" << r.slack_clears
                  << ",\"slack_reactivations\":" << r.slack_reactivations
                  << ",\"balanced_skips\":" << r.balanced_skips
                  << ",\"feasibility_attempts\":" << r.feasibility_attempts
                  << ",\"feasibility_sweeps\":" << r.feasibility_sweeps
                  << ",\"fit_sweep_attempts\":" << r.fit_sweep_attempts
                  << ",\"inner_restarts\":" << r.inner_restarts
                  << ",\"center_moves\":" << r.center_moves
                  << ",\"anderson_steps\":" << r.anderson_steps
                  << ",\"inner_checks\":" << r.inner_checks
                  << ",\"inner_batches\":" << r.inner_batches
                  << ",\"anderson_resets\":" << r.anderson_resets
                  << ",\"slack_clear_checks\":" << r.slack_clear_checks
                  << ",\"penalty_decreases\":" << r.penalty_decreases
                  << ",\"restoration_refits\":" << r.restoration_refits
                  << ",\"growth_holds\":" << r.growth_holds
                  << ",\"restoration_fit_sweeps\":" << r.restoration_fit_sweeps
                  << ",\"joint_polish_attempts\":" << r.joint_polish_attempts
                  << ",\"joint_polish_iterations\":" << r.joint_polish_iterations
                  << ",\"polish_attempts\":" << r.polish_attempts
                  << ",\"polish_passes\":" << r.polish_passes
                  << ",\"host_audit_seconds\":" << r.host_audit_seconds
                  << ",\"host_fit_seconds\":" << r.host_fit_seconds
                  << ",\"host_restore_seconds\":" << r.host_restore_seconds
                  << ",\"host_joint_seconds\":" << r.host_joint_seconds
                  << ",\"host_correction_seconds\":" << (r.host_audit_seconds + r.host_fit_seconds +
                                                          r.host_restore_seconds + r.host_joint_seconds)
                  << ",\"boosted_rows\":" << r.boosted_rows
                  << ",\"multiplier_fit_attempts\":" << r.multiplier_fit_attempts
                  << ",\"multiplier_fit_sweeps\":" << r.multiplier_fit_sweeps
                  << ",\"equality_audits\":" << r.equality_audits
                  << ",\"dual_polish_iterations\":" << r.dual_polish_iterations
                  << ",\"equality_face_attempts\":" << r.equality_face_attempts
                  << ",\"dual_projection_sweeps\":" << r.dual_projection_sweeps
                  << ",\"slack_multiplier_repair_attempts\":" << r.slack_multiplier_repair_attempts
                  << ",\"slack_multipliers_repaired\":" << (r.slack_multipliers_repaired ? "true" : "false")
                  << ",\"equality_acceptance\":\"" << acceptance_name(r.equality_acceptance) << '"'
                  << ",\"objective\":";
        number(std::cout, r.objective);
        std::cout << ",\"gamma\":";
        number(std::cout, r.gamma);
        std::cout << ",\"primal\":";
        number(std::cout, r.residuals.primal);
        std::cout << ",\"stationarity\":";
        number(std::cout, r.residuals.stationarity);
        std::cout << ",\"primal_scale\":";
        number(std::cout, r.residuals.primal_scale);
        std::cout << ",\"dual_scale\":";
        number(std::cout, r.residuals.dual_scale);
        std::cout << "}\n";
        return 0; // Valid solver outcomes are carried in the machine-readable status.
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
