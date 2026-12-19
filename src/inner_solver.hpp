#pragma once
#include "execution.hpp"
#include "scaling.hpp"
#include "budget.hpp"

namespace pdnqp {
// An inner iterate and its three sparse products share the same lifetime.
// Averaging these products alongside w and y avoids repeating sparse multiplies.
struct Point {
    double *w, *y, *Hw, *Bw, *Bty;
};
struct InnerData {
    // w = [x | s_I | r_E | r_I]. residual is the first r index, size is |w|.
    int n, m, eq, residual, size;
    Csr H, B, Bt;
    const double *base_H, *base_B, *base_Bt;
    double *column, *row, *lower, *upper, *cost, *rhs, *primal_mass, *dual_mass;
    int* scaling_unsafe = nullptr;
};
struct TrialControl {
    double weight, step_factor, average_weight;
    std::int64_t accepted, rejected, epoch;
    int consecutive_rejections, accept, failed;
};
enum class CheckAction { keep_iterating, finish, restart, error };
struct CheckControl {
    double baseline, previous_ratio, abs_tol, rel_tol;
    CheckAction action;
    int best; // 0 for the current point, 1 for the running average.
};
struct CheckMetrics {
    Maxima<4> initial;
    Maxima<8> candidates;
};
enum class InnerStatus { converged, continued, time, passes, error };

template <class Backend> class InnerSolver {
  public:
    InnerSolver(Arena<Backend>&, const Problem&, double shift, const Settings&);
    void equilibrate(const double* sigma);
    void start(const double* x, const double* ax, const double* center, const double* lambda,
               const double* sigma, const double* c, const double* b, const double* lower,
               const double* upper, double shift, bool same_scaling = false);
    // Only convergence exposes committed points. A continuation may have
    // one accepted candidate pending until the next primal step or check.
    InnerStatus advance(double abs_tol, double rel_tol, Budget&);
    void extract(double* x);
    void trial();
    void check_points(bool allow_restart);
    void restart(Point);
    void set_point(Point from, Point to);
    template <bool write, bool safe = true> void scale_rows(const double* sigma);
    template <bool safe> void write_and_mass(const double* sigma, bool weighted_mass, bool fuse_mass);
    template <bool write> void scale_rows_device(const double* sigma);
    void write_and_mass_device(const double* sigma, bool weighted_mass, bool fuse_mass);
    template <class F> void for_scaling_rows(F operation, bool parallel = true, int count = -1);
    Backend& device;
    Settings settings;
    InnerData data{};
    const int* long_rows = nullptr;
    int long_row_count = 0;
    Point current{}, averaged{}, candidate{};
    double *reference_w, *reference_y, *warm_dual;
    TrialControl* control;
    TrialControl host_control{}; // Accepted/rejected counts at the last batch boundary.
    std::int64_t restarts = 0, checks = 0, batches = 0;
    CheckControl* check;
    double last_abs_tol = -1, last_rel_tol = -1;
    CheckMetrics* metrics;
    Sums<2>*energy, *movement;
    Graph trial_graph, check_graph, stop_graph, restart_graph[2];
};
} // namespace pdnqp
