#pragma once
#include "pdnqp/solver.hpp"
namespace pdnqp {
struct ScaledProblem {
    Problem problem;
    Vector column, row;
    double objective_scale, inverse_gamma;
};
ScaledProblem scale_problem(const Problem&, const Vector& x0, const Settings&);
SparseMatrix inner_hessian(const Problem&, double inverse_gamma);
SparseMatrix inner_constraints(const Problem&);
} // namespace pdnqp
