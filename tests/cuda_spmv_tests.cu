#include "execution.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {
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
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
