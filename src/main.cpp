#include "pdnqp/solver.hpp"
#include "model_digest.hpp"
#include "metrics.hpp"
#include "policies.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef PDNQP_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {
using pdnqp::Policy;
using pdnqp::Settings;
namespace options = pdnqp::options;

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
    case A::product_face: return "product_face";
    case A::linear_restoration: return "linear_restoration";
    case A::curvature_refit: return "curvature_refit";
    case A::reduced_face: return "reduced_face";
    case A::quadratic_refinement: return "quadratic_refinement";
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
    if (pos == std::string::npos) throw std::runtime_error("expected name=value: " + line);
    auto key = trim(line.substr(0, pos)), val = trim(line.substr(pos + 1));
    for (const auto& field : pdnqp::policy_fields) {
        if (key != field.name) continue;
        if (val != "manual" && val != "auto") throw std::runtime_error(key + " expects manual or auto");
        s.*field.member = val == "auto" ? Policy::automatic : Policy::manual;
        return;
    }
    auto assign = [&](const auto& fields, auto parse) {
        for (const auto& f : fields) {
            if (key != f.name) continue;
            std::size_t used = 0;
            s.*f.member = parse(val, &used);
            if (used != val.size()) throw std::runtime_error("invalid value for " + key);
            return true;
        }
        return false;
    };
    if (!assign(options::reals, [](auto& v, auto n) { return std::stod(v, n); }) &&
        !assign(options::integers, [](auto& v, auto n) { return std::stoi(v, n); }))
        throw std::runtime_error("unknown parameter: " + key);
    input.assigned.insert(key);
}
void print_settings(const Settings& s, bool expanded) {
    if (!expanded)
        for (const auto& field : pdnqp::policy_fields)
            std::cout << field.name << '=' << (s.*field.member == Policy::automatic ? "auto" : "manual")
                      << '\n';
    std::cout << std::setprecision(17);
    auto print = [&](const auto& fields) {
        for (const auto& f : fields)
            if (expanded || !f.expert) std::cout << f.name << '=' << s.*f.member << '\n';
    };
    print(options::reals);
    print(options::integers);
}
void config(Inputs& input, const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open settings file: " + path);
    std::string line;
    while (std::getline(f, line)) {
        line = trim(line);
        if (line.rfind("# pdnqp-resolved", 0) == 0) input.headers.push_back(line);
        auto setting = trim(line.substr(0, line.find('#')));
        if (!setting.empty()) set(input, setting);
    }
    if (f.bad()) throw std::runtime_error("cannot read settings file: " + path);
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
        if (i) out << ',';
        number(out, values[i]);
    }
    out << ']';
}

std::ofstream output_file(const std::string& path) {
    std::ofstream file(path);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << std::setprecision(17);
    return file;
}

// Emit the column label and value from the same member. The null row
// writes the header even when the trace has no samples.
void write_trace(std::ostream& out, const std::vector<pdnqp::OuterSample>& samples) {
    auto row = [&](const pdnqp::OuterSample* sample) {
        const char* sep = "";
        auto emit = [&](const char* label, auto field) {
            out << sep;
            if (sample)
                out << sample->*field;
            else
                out << label;
            sep = ",";
        };
#define COLUMN(key) emit(#key, &pdnqp::OuterSample::key)
        // clang-format off
        COLUMN(update); COLUMN(passes); COLUMN(seconds); COLUMN(primal_ratio); COLUMN(dual_ratio);
        COLUMN(complementarity_ratio); COLUMN(multiplier_inf); COLUMN(multiplier_step_inf);
        COLUMN(sigma_mean); COLUMN(sigma_max); COLUMN(sigma_min); COLUMN(penalty_updates);
        COLUMN(boosted_rows); COLUMN(fit_attempts); COLUMN(fit_sweeps); COLUMN(inner_abs);
        COLUMN(inner_rel); COLUMN(ratio18); COLUMN(center_moved); COLUMN(anderson_applied);
        COLUMN(penalties_changed); COLUMN(equilibrations); COLUMN(accepted_this_update);
        COLUMN(rejected_this_update); COLUMN(restarts_this_update); COLUMN(primal_weight_exit);
        COLUMN(step_factor_exit); COLUMN(fit_ratio_at_attempt); COLUMN(fit_success); COLUMN(slack_clears);
        COLUMN(slack_reactivations); COLUMN(audit_transposes); COLUMN(boosted_this_update);
        COLUMN(decreased_this_update); COLUMN(cleared_this_update); COLUMN(balance_hold); COLUMN(tightened);
        COLUMN(growth_hold);
        // clang-format on
#undef COLUMN
        out << '\n';
    };
    row(nullptr);
    for (const auto& sample : samples) row(&sample);
}

void report(const pdnqp::Result& r, pdnqp::Backend backend, const std::string& trace,
            const std::string& solution) {
    if (!trace.empty()) {
        auto file = output_file(trace);
        write_trace(file, r.outer_trace);
    }
    if (!solution.empty()) {
        auto file = output_file(solution);
        file << "{\"x\":";
        array(file, r.x);
        file << ",\"lambda\":";
        array(file, r.lambda);
        file << ",\"certificate\":";
        array(file, r.certificate);
        file << "}\n";
    }

    using namespace pdnqp::metrics;
    auto& out = std::cout;
    auto emit = [&](const auto& fields) {
        for (const auto& f : fields) out << ",\"" << f.name << "\":" << r.*f.member;
    };
    auto real = [&](const char* key, double value) {
        out << ",\"" << key << "\":";
        number(out, value);
    };
    out << std::setprecision(17) << "{\"status\":\"" << name(r.status) << "\",\"backend\":\""
        << (backend == pdnqp::Backend::cpu ? "cpu" : "cuda") << "\",\"seconds\":" << r.seconds;
    emit(iterations);
    out << std::boolalpha << ",\"adaptive_penalty_start_used\":" << r.adaptive_penalty_start_used;
    emit(updates);
    emit(timers);
    real("host_correction_seconds",
         r.host_audit_seconds + r.host_fit_seconds + r.host_restore_seconds + r.host_joint_seconds);
    emit(corrections);
    out << ",\"slack_multipliers_repaired\":" << r.slack_multipliers_repaired << ",\"equality_acceptance\":\""
        << acceptance_name(r.equality_acceptance) << '"';
    real("objective", r.objective);
    real("gamma", r.gamma);
    real("primal", r.residuals.primal);
    real("stationarity", r.residuals.stationarity);
    real("primal_scale", r.residuals.primal_scale);
    real("dual_scale", r.residuals.dual_scale);
    out << "}\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        Inputs input;
        auto& settings = input.settings;
        const std::string_view first = argc > 1 ? argv[1] : "";
        if (argc == 2 && (first == "--defaults" || first == "--expert-defaults")) {
            print_settings(settings, first == "--expert-defaults");
            return 0;
        }
        if (argc < 2 || first == "--help") {
            std::cout << "pdnqp-solve MODEL [--backend cpu|cuda] [--config FILE] [--set name=value] "
                         "[--solution FILE] [--trace FILE] [--warm-context]\n"
                         "pdnqp-solve --defaults | --expert-defaults\n"
                         "Use --defaults to list policies and limits. Each policy accepts manual (default) "
                         "or auto.\n"
                         "Use --expert-defaults for a portable numeric baseline.\n"
                         "Add --effective-settings to pin resolved values to this model and tolerances "
                         "without solving.\n";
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
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("missing value for " + option);
                return argv[i];
            };
            if (option == "--effective-settings")
                effective = true;
            else if (option == "--warm-context")
                warm_context = true;
            else if (option == "--config")
                config(input, value());
            else if (option == "--set")
                set(input, value());
            else if (option == "--solution")
                solution = value();
            else if (option == "--trace")
                trace = value();
            else if (option == "--backend") {
                const auto name = value();
                if (name != "cpu" && name != "cuda") throw std::runtime_error("invalid backend: " + name);
                backend = name == "cuda" ? pdnqp::Backend::cuda : pdnqp::Backend::cpu;
            } else
                throw std::runtime_error("invalid option: " + option);
        }
        if (!trace.empty() && !settings.outer_trace_interval) settings.outer_trace_interval = 32;
        if (!trace.empty() && trace == solution)
            throw std::runtime_error("trace and solution need separate files");
        pdnqp::validate_policies(settings, input.assigned);
        std::string header;
        if (effective || !input.headers.empty()) {
            header = replay_header(settings, argv[1]);
            for (const auto& pin : input.headers)
                if (pin != header)
                    throw std::runtime_error(
                        "resolved configuration does not match the model SHA-256 or final "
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
        report(r, backend, trace, solution);
        return 0; // Valid solver outcomes are carried in the machine-readable status.
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
