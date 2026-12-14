#pragma once
#include "pdnqp/solver.hpp"
#include <chrono>
#include <optional>

namespace pdnqp {
using Clock = std::chrono::steady_clock;
struct Budget {
    Clock::time_point start;
    double seconds, pass_limit;
    std::int64_t passes = 0, accepted = 0, rejected = 0;
    // Only the immutable full problem of this solve is eligible for reuse.
    const Problem* full = nullptr;
    std::optional<SparseMatrix> audit_at{};
    std::int64_t transposes = 0;
    const Problem* cached_model = nullptr;
    const SparseMatrix& audit_transpose(const Problem& p) {
        if (!audit_at || full != &p || cached_model != &p) {
            audit_at = p.A.transpose();
            cached_model = &p;
            ++transposes;
        }
        return *audit_at;
    }
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
    bool expired() const { return seconds != infinity && elapsed() >= seconds; }
    bool available(int count = 1) const { return passes + count <= pass_limit && !expired(); }

    // Spend one pass while retaining room for any required verification.
    bool take_pass(int reserve = 0) {
        if (!available(1 + reserve)) return false;
        ++passes;
        return true;
    }
};
} // namespace pdnqp
