#include "inner_solver.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
void check_equilibration_graph(pdnqp::Arena<pdnqp::Cuda>& memory, bool warp, bool column_mass) {
    // Exercise both the per-thread and per-warp Ruiz kernels. Capture with
    // one set of penalties, then compare replays with uncaptured sweeps.
    constexpr int n = 129;
    std::vector<pdnqp::Entry> rows, q;
    for (int j = 0; j < n; ++j) {
        rows.push_back({0, j, 1.0 / (j + 1)});
        if (j) {
            rows.push_back({j, 0, j * 0.1});
            q.push_back({1, j, 0.001 * j});
            if (j != 1)
                q.push_back({j, 1, 0.001 * j});
        }
    }
    pdnqp::Problem p{pdnqp::SparseMatrix::from_entries(n, n, std::move(q)),
                     pdnqp::SparseMatrix::from_entries(n, n, std::move(rows)),
                     pdnqp::Vector(n), pdnqp::Vector(n), pdnqp::Vector(n, -2), pdnqp::Vector(n, 2), 1};
    pdnqp::Settings settings;
    settings.warp_mass = warp;
    settings.scaled_primal_mass = column_mass;
    pdnqp::InnerSolver<pdnqp::Cuda> inner(memory, p, 1, settings);
    pdnqp::Cpu cpu;
    pdnqp::Arena<pdnqp::Cpu> host(cpu);
    pdnqp::InnerSolver<pdnqp::Cpu> reference(host, p, 1, settings);
    auto& device = memory.device;
    auto sigma = memory.put(pdnqp::Vector(n, 1));
    inner.equilibrate(sigma);
    auto replay = device.capture([&] { inner.equilibrate(sigma); });
    const auto& a = inner.data;
    auto read_masses = [&] {
        pdnqp::Vector masses(a.size + a.m);
        device.download(masses.data(), a.primal_mass, a.size * sizeof(double));
        device.download(masses.data() + a.size, a.dual_mass, a.m * sizeof(double));
        return masses;
    };
    auto previous = read_masses();
    for (auto values : {pdnqp::Vector{0.01, 10}, pdnqp::Vector{16, 0.25}}) {
        values.resize(n, values[1]);
        device.upload(sigma, values.data(), values.size() * sizeof(double));
        replay();
        auto observed = read_masses();
        inner.equilibrate(sigma);
        if (observed == previous || observed != read_masses())
            throw std::runtime_error("captured Ruiz sweeps did not use the updated row penalties");
        reference.equilibrate(values.data());
        for (int i = 0; i < a.size + a.m; ++i) {
            double expected = i < a.size ? reference.data.primal_mass[i] : reference.data.dual_mass[i - a.size];
            if (!(std::abs(observed[i] - expected) <= 1e-11 * std::max(1.0, expected)))
                throw std::runtime_error("wide CUDA mass differs from serial reference");
        }
        previous = std::move(observed);
    }
}

void check_extreme_equilibration_graph(pdnqp::Arena<pdnqp::Cuda>& memory) {
    auto ext = pdnqp::Problem{
        pdnqp::SparseMatrix::from_entries(2, 2, {{0, 1, 1e200}, {1, 0, 1e200}}),
        pdnqp::SparseMatrix::from_entries(2, 2, {{0, 0, 1e-300}, {1, 1, 1e300}}),
        {0, 0}, {0, 0}, {-1, -1}, {1, 1}, 1};
    pdnqp::InnerSolver<pdnqp::Cuda> inner(memory, ext, 1.0, pdnqp::Settings{});
    auto& device = memory.device;
    auto sigma = memory.put(pdnqp::Vector(2, 1.0));
    const auto& a = inner.data;
    auto verify = [&] {
        pdnqp::Vector pm(a.size), dm(a.m);
        device.download(pm.data(), a.primal_mass, pm.size() * sizeof(double));
        device.download(dm.data(), a.dual_mass, dm.size() * sizeof(double));
        int h_nnz = 0;
        std::vector<int> h_off(a.size + 1);
        device.download(h_off.data(), a.H.offsets, h_off.size() * sizeof(int));
        h_nnz = h_off.back();
        std::vector<int> h_idx(h_nnz);
        pdnqp::Vector h_val(h_nnz);
        device.download(h_idx.data(), a.H.indices, h_idx.size() * sizeof(int));
        device.download(h_val.data(), a.H.values, h_val.size() * sizeof(double));
        double h01 = 0, h10 = 0;
        for (int i = 0; i < a.size; ++i) {
            if (!std::isfinite(pm[i]) || !(pm[i] > 0))
                throw std::runtime_error("CUDA extreme equilibrate produced invalid primal mass");
            for (int k = h_off[i]; k < h_off[i + 1]; ++k) {
                if (!std::isfinite(h_val[k]))
                    throw std::runtime_error("CUDA extreme equilibrate produced nonfinite H entry");
                if (i == 0 && h_idx[k] == 1) h01 = h_val[k];
                if (i == 1 && h_idx[k] == 0) h10 = h_val[k];
            }
        }
        if (h01 != h10 || !std::isfinite(h01) || h01 == 0)
            throw std::runtime_error("CUDA extreme equilibrate broke H symmetry");
        for (int i = 0; i < a.m; ++i)
            if (!std::isfinite(dm[i]) || !(dm[i] > 0))
                throw std::runtime_error("CUDA extreme equilibrate produced invalid dual mass");
    };
    inner.equilibrate(sigma);
    verify();
    auto replay = device.capture([&] { inner.equilibrate(sigma); });
    replay();
    verify();
    // Flip sigma to safe values and verify graph replay resets scaling_unsafe cleanly.
    const pdnqp::Vector safe_sig{2.0, 0.5};
    device.upload(sigma, safe_sig.data(), safe_sig.size() * sizeof(double));
    replay();
    verify();
}

// Exercise both reduction stages, including more partials than threads
// and a grid-stride loop. A replay must consume fresh data exactly once.
void check_fused_reduction(pdnqp::Arena<pdnqp::Cuda>& memory) {
    using namespace pdnqp;
    auto& device = memory.device;
    auto baseline = memory.make<Sums<2>>(), fused = memory.make<Sums<2>>();
    auto count = memory.put(std::vector<int>{0});
    for (int n : {1, 256, 257, 65537, 270001}) {
        auto terms = [=] __device__(int i) {
            return Sums<2>{{1.0 / (i + 1.0), double(*count + i)}};
        };
        auto finish = [=] __device__(int) {
            if (fused->v[0] == baseline->v[0] && fused->v[1] == baseline->v[1]) ++*count;
        };
        auto replay = device.capture([&] {
            device.reduce(n, baseline, terms);
            device.reduce_then(n, fused, terms, finish);
        });
        int expected = read_scalar(device, count);
        for (int j = 0; j < 32; ++j) replay();
        if (read_scalar(device, count) != expected + 32)
            throw std::runtime_error("fused reduction or its graph replay differs from the reference");
    }
}

void check_failed_batch(pdnqp::Arena<pdnqp::Cuda>& memory) {
    using namespace pdnqp;
    Problem p{SparseMatrix::from_entries(1, 1, {}), SparseMatrix::from_entries(0, 1, {}),
              {-1}, {}, {-5}, {5}, 0};
    InnerSolver<Cuda> inner(memory, p, 1, Settings{});
    auto zero = memory.put(Vector{0}), cost = memory.put(p.c);
    inner.equilibrate(nullptr);
    inner.start(zero, nullptr, zero, nullptr, nullptr, cost, nullptr, memory.put(p.lower), memory.put(p.upper), 1);
    auto state = inner.control;
    inner.host_control.accepted = 10;
    memory.device.each(1, [=] __device__(int) { state->accepted = 10; });
    const auto graph = inner.trial_graph;
    int launches = 0;
    inner.trial_graph = [&] {
        if (++launches == 3)
            memory.device.each(1, [=] __device__(int) { state->failed = 1; });
        graph();
    };
    Budget budget{Clock::now(), infinity, 7};
    if (inner.advance(1e-8, 1e-8, budget) != InnerStatus::error || budget.passes != 7 ||
        launches != 7 || inner.batches != 1 || inner.checks)
        throw std::runtime_error("failed CUDA batch must charge all launches with a single control download");
}

void check_product(pdnqp::Arena<pdnqp::Cuda>& memory, int row_width) {
    // Include an empty row and a singleton in both the custom and library paths.
    std::vector<pdnqp::Entry> entries{{2, 0, -3}};
    pdnqp::Vector x(row_width);
    for (int j = 0; j < row_width; ++j) {
        entries.push_back({0, j, double(j + 1)});
        x[j] = j % 2 ? -0.25 : 0.5;
    }
    auto host = pdnqp::SparseMatrix::from_entries(3, row_width, std::move(entries));
    auto matrix = memory.matrix(host, true, true);
    if (matrix.short_rows != (row_width == 8))
        throw std::runtime_error("wrong CSR path for row-width boundary");
    auto input = memory.put(x);
    auto output = memory.make(host.rows);
    auto dual = memory.make(host.rows);
    pdnqp::Vector observed(host.rows);
    auto& device = memory.device;
    device.multiply(matrix, input, output); // Initialize any cuSPARSE preprocessing before capture.
    const auto product = device.capture([&] { device.multiply(matrix, input, output); });
    auto update = [=] __device__(int row, double value) { dual[row] = 3.0 - 0.25 * value; };
    const auto dual_step = device.capture([&] {
        if (matrix.short_rows)
            device.multiply_short_rows(matrix, input, output, update);
        else {
            device.multiply(matrix, input, output);
            device.each(host.rows, [=] __device__(int row) { update(row, output[row]); });
        }
    });
    auto verify = [&] {
        pdnqp::fill(device, host.rows, output, pdnqp::infinity);
        product();
        device.download(observed.data(), output, observed.size() * sizeof(double));
        auto expected = host.multiply(x);
        if (observed != expected)
            throw std::runtime_error("captured CSR product differs from reference");
        dual_step();
        device.download(observed.data(), output, observed.size() * sizeof(double));
        if (observed != expected)
            throw std::runtime_error("fused CSR product differs from reference");
        device.download(observed.data(), dual, observed.size() * sizeof(double));
        for (int row = 0; row < host.rows; ++row)
            if (observed[row] != 3.0 - 0.25 * expected[row])
                throw std::runtime_error("captured dual update differs from reference");
    };
    verify();
    std::fill(host.values.begin(), host.values.end(), 2.0);
    pdnqp::fill(device, int(host.values.size()), matrix.values, 2.0);
    verify();
}
} // namespace

int main() {
    try {
        pdnqp::Cuda device;
        pdnqp::Arena<pdnqp::Cuda> memory(device);
        check_product(memory, 8);
        check_product(memory, 9);
        check_equilibration_graph(memory, false, false);
        check_equilibration_graph(memory, true, false);
        check_equilibration_graph(memory, true, true);
        check_extreme_equilibration_graph(memory);
        check_fused_reduction(memory);
        check_failed_batch(memory);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
