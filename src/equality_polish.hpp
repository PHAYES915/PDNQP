#pragma once
#include "pdnqp/solver.hpp"

namespace pdnqp {
struct Budget;

class EqualityStall {
  public:
    bool due(const Residuals&, const Settings&);

  private:
    double reference = infinity;
    int without_progress = 0, attempts = 0;
};

// Inspect one original, unscaled iterate. Only commit a multiplier vector that
// satisfies the full KKT test before the shared time and work limits.
EqualityAcceptance audit_equality_point(const Problem&, const Vector& x, Vector& lambda,
                                        const Settings&, Budget&, std::int64_t& iterations);

// Fit multipliers to an original-coordinate candidate. Only commit a point
// that satisfies the full original KKT test within the shared budget.
bool fit_equality_face_multipliers(const Problem&, const Vector& x, Vector& lambda, const Settings&,
                                   Budget&, std::int64_t& iterations, Residuals& checked);
bool try_equality_face_start(const Problem&, const Settings&, Budget&, std::int64_t& iterations,
                             Start& accepted, Residuals& checked);
bool project_equality_multipliers(const Problem&, const Vector& x, Vector& lambda, const Settings&,
                                  Budget&, std::int64_t& sweeps, Residuals& checked);
} // namespace pdnqp
