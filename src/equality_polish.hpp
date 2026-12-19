#pragma once
#include "pdnqp/solver.hpp"

namespace pdnqp {
struct Budget;
struct CachedProducts {
    const Vector* ax = nullptr;
    const Vector* qx = nullptr;
    const Vector* atl = nullptr;
};

// Try the next fit on substantial progress or after an increasing delay.
// The wait runs on completed outer updates, never inner continuations.
class MultiplierProgress {
  public:
    bool due(std::int64_t update, double ratio, double limit = 16) {
        if (!(ratio >= 0 && ratio <= limit) || (update < next && ratio > threshold)) return false;
        threshold = ratio > 1 ? 1 + (ratio - 1) / 2 : -1;
        next = update + delay;
        if (delay < 1073741824) delay *= 2;
        return true;
    }

  private:
    std::int64_t next = 0, delay = 16;
    double threshold = 16;
};

class EqualityStall {
  public:
    bool due(const Residuals&, const Settings&);

  private:
    double reference = infinity;
    int without_progress = 0, attempts = 0;
};

// The periodic face checks back off exponentially. Between them, try a short
// projection when the remaining stationarity gap halves at a feasible point.
class ProjectionProgress {
  public:
    bool due(const Residuals& r, const Settings& s) {
        const double target = s.target(r.dual_scale);
        if (!remaining || !(r.stationarity > target && r.stationarity <= next_ratio * target)) return false;
        next_ratio = 0.5 * (1 + r.stationarity / target);
        --remaining;
        return true;
    }

  private:
    double next_ratio = 3;
    int remaining = 4;
};

// Inspect one original, unscaled iterate. Only commit a multiplier vector that
// satisfies the full KKT test before the shared time and work limits.
EqualityAcceptance audit_equality_point(const Problem&, const Vector& x, Vector& lambda, const Settings&,
                                        Budget&, std::int64_t& iterations);

// Fit multipliers to an original-coordinate candidate. Only commit a point
// that satisfies the full original KKT test within the shared budget.
bool fit_equality_face_multipliers(const Problem&, const Vector& x, Vector& lambda, const Settings&, Budget&,
                                   std::int64_t& iterations, Residuals& checked);
bool try_equality_face_start(const Problem&, const Settings&, Budget&, std::int64_t& iterations,
                             Start& accepted, Residuals& checked);
bool project_equality_multipliers(const Problem&, const Vector& x, Vector& lambda, const Settings&, Budget&,
                                  std::int64_t& sweeps, Residuals& checked);
// Project at fixed x on the full problem, constraining inequality signs and slack.
bool fit_active_multipliers(const Problem&, const Vector& x, Vector& lambda, const Settings&, Budget&,
                            std::int64_t& sweeps, Residuals& checked, Result* shared = nullptr,
                            const CachedProducts* cached = nullptr);
bool restore_equalities(const Problem&, Start& trial, const Settings&, Budget&, std::int64_t& sweeps,
                        Residuals& checked, Result* stats = nullptr);
} // namespace pdnqp
