#include "inner_solver.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
void check_equilibration_graph(pdnqp::Arena<pdnqp::Cuda>& memory) {
    // Exercise both the per-thread and per-warp Ruiz kernels. Capture with
    // one set of penalties, then compare replays with uncaptured sweeps.
    constexpr int n = 129;
    std::vector<pdnqp::Entry> rows{{1, 0, 1}};
    for (int j = 0; j < n; ++j)
        rows.push_back({0, j, 1});
    pdnqp::Problem p{pdnqp::SparseMatrix::from_entries(n, n, {}),
                     pdnqp::SparseMatrix::from_entries(2, n, std::move(rows)),
                     pdnqp::Vector(n), {1, 0}, pdnqp::Vector(n, -2), pdnqp::Vector(n, 2), 1};
    pdnqp::InnerSolver<pdnqp::Cuda> inner(memory, p, 1, pdnqp::Settings{});
    auto& device = memory.device;
    auto sigma = memory.put(pdnqp::Vector{1, 1});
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
        device.upload(sigma, values.data(), values.size() * sizeof(double));
        replay();
        auto observed = read_masses();
        inner.equilibrate(sigma);
        if (observed == previous || observed != read_masses())
            throw std::runtime_error("captured Ruiz sweeps did not use the updated row penalties");
        previous = std::move(observed);
    }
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
        check_equilibration_graph(memory);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
