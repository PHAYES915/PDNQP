#pragma once
#include "pdnqp/solver.hpp"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#ifdef PDNQP_OPENMP
#include <omp.h>
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda/atomic>
#define PD_HD __host__ __device__
#else
#define PD_HD
#endif

namespace pdnqp {
PD_HD inline double absolute(double x) {
    return fabs(x);
}
PD_HD inline double maximum(double a, double b) {
    return (a < b || b != b) ? b : a;
}
PD_HD inline double minimum(double a, double b) {
    return (a > b || b != b) ? b : a;
}
PD_HD inline bool finite(double x) {
    return x >= -DBL_MAX && x <= DBL_MAX;
}
PD_HD inline double clip(double x, double lower, double upper) {
    const double clamped = x < lower ? lower : x;
    return clamped > upper ? upper : clamped;
}
PD_HD inline double square(double x) {
    return x * x;
}

// A and its transpose must use exactly the same scaling. Keep the usual
// product order and split off powers of two only for extreme factors.
PD_HD inline double scaled_entry(double value, double left, double right, double cost = 1) {
    const double factor = (left * right) * cost;
    if (finite(factor) && factor >= DBL_MIN) return value * factor;
    if (!finite(value) || !finite(left) || !finite(right) || !finite(cost)) return value * factor;
    int a, b, c, d;
    const double pair = frexp(left, &a) * frexp(right, &b);
    const double product = frexp(value, &c) * (pair * frexp(cost, &d));
    return ldexp(product, a + b + c + d);
}

template <int N, bool IsMax> struct Statistics {
    double v[N];
    PD_HD inline void merge(const Statistics& other) {
        for (int i = 0; i < N; ++i) {
            if constexpr (IsMax)
                v[i] = maximum(v[i], other.v[i]);
            else
                v[i] += other.v[i];
        }
    }
    static constexpr int width = N;
};
template <int N> using Maxima = Statistics<N, true>;
template <int N> using Sums = Statistics<N, false>;

struct Csr {
    int rows;
    bool short_rows;
    const int *offsets, *indices;
    double* values;
    void* plan = nullptr; // cuSPARSE descriptors and persistent SpMV workspace.

    // CPU, short-row CUDA and fused dual updates must accumulate in CSR order.
    PD_HD double dot(int i, const double* x) const {
#ifdef __CUDA_ARCH__
        double sum = 0;
        for (int k = offsets[i]; k < offsets[i + 1]; ++k) sum += values[k] * x[indices[k]];
        return sum;
#else
        const int* __restrict__ off = offsets;
        const int* __restrict__ idx = indices;
        const double* __restrict__ val = values;
        const double* __restrict__ xp = x;
        const int begin = off[i], end = off[i + 1];
        double sum = 0;
        for (int k = begin; k < end; ++k) sum += val[k] * xp[idx[k]];
        return sum;
#endif
    }
};
using Graph = std::function<void()>;

struct Cpu {
#ifdef PDNQP_OPENMP
    // Small passes spend more time synchronizing the team than doing row work.
    static bool parallel(int n) { return n >= 16384 && omp_get_max_threads() > 1; }

    // Share scratch across call sites of the same result type on this host
    // thread. Workers write disjoint indices and never access the TLS directly.
    template <class R> static R* scratch(int n) {
        static thread_local std::vector<R> terms;
        if (terms.size() < std::size_t(n)) terms.resize(n);
        return terms.data();
    }
#endif
    void* allocate(std::size_t bytes) { return ::operator new(bytes); }
    void release(void* p) { ::operator delete(p); }
    void upload(void* to, const void* from, std::size_t bytes) {
        if (bytes) std::memcpy(to, from, bytes);
    }
    void download(void* to, const void* from, std::size_t bytes) { upload(to, from, bytes); }
    void attach(Csr&, const SparseMatrix&, bool, bool) {}
    template <class F> void each_range(int begin, int end, F f) {
        const int size = end - begin;
        if (size <= 0) return;
#ifdef PDNQP_OPENMP
        if (parallel(size)) {
#pragma omp parallel for schedule(static) firstprivate(f)
            for (int i = begin; i < end; ++i) f(i);
            return;
        }
#endif
        for (int i = begin; i < end; ++i) f(i);
    }
    template <class F> void each(int size, F f) { each_range(0, size, f); }
    template <class R, class F> void reduce_range(int begin, int end, R& value, F f) {
        const int n = end - begin;
        if (n <= 0) return;
#ifdef PDNQP_OPENMP
        // Compute independent terms concurrently. Merge in exactly the serial
        // order so rounding and accept/reject decisions do not depend on team size.
        if (parallel(n)) {
            constexpr int block = 65536;
            R* terms = scratch<R>(std::min(n, block));
            for (int start = begin; start < end;) {
                const int count = std::min(end - start, block);
                each(count, [=](int j) { terms[j] = f(start + j); });
                for (int j = 0; j < count; ++j) value.merge(terms[j]);
                start += count;
            }
            return;
        }
#endif
        for (int i = begin; i < end; ++i) value.merge(f(i));
    }
    template <class R, class F> void reduce(int n, R* result, F f) {
        R value{};
        reduce_range(0, n, value, f);
        *result = value;
    }
    void multiply(Csr matrix, const double* x, double* y) {
#ifdef PDNQP_OPENMP
        each(matrix.rows, [=](int i) { y[i] = matrix.dot(i, x); });
#else
        for (int i = 0; i < matrix.rows; ++i) y[i] = matrix.dot(i, x);
#endif
    }
    // Exercise the fused CSR arithmetic in CPU diagnostics, even on one thread.
    bool row_products(const Csr&) const { return true; }
    template <class R, class F, class Finish> void reduce_then(int n, R* result, F f, Finish finish) {
        reduce(n, result, f);
        finish(0);
    }
    Graph capture(Graph sequence) { return sequence; }
};

#ifdef __CUDACC__
namespace gpu {
constexpr int threads = 256, max_blocks = 1024;
constexpr int max_reduction_width = 12;
void check(cudaError_t code);
template <class F> __global__ void map_kernel(int n, F f) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) f(int(i));
}
template <class F> __global__ void map_warps(int n, F f) {
    int lane = threadIdx.x % 32;
    for (long long i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < n;
         i += gridDim.x * (blockDim.x / 32))
        f(int(i), lane);
}
template <class R> __device__ R warp_reduce(R value) {
    for (int step = 16; step; step /= 2) {
        R other;
        for (int j = 0; j < R::width; ++j) other.v[j] = __shfl_down_sync(0xffffffffu, value.v[j], step);
        value.merge(other);
    }
    return value;
}
// Thread zero receives the block result. Both paths use exactly this tree.
template <class R> __device__ R block_reduce(R value) {
    __shared__ R warps[threads / 32];
    value = warp_reduce(value);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < threads / 32 ? warps[threadIdx.x] : R{};
        value = warp_reduce(value);
    }
    return value;
}
template <class R, class F> __device__ R reduce_rows(int n, F f) {
    R value{};
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        value.merge(f(int(i)));
    return block_reduce(value);
}
template <class R, class F> __global__ void reduce_kernel(int n, R* output, F f) {
    const auto value = reduce_rows<R>(n, f);
    if (threadIdx.x == 0) output[blockIdx.x] = value;
}

// Publish one partial per block. The acquire/release chain makes all earlier
// partials visible to the last block, which repeats the ordinary second pass
// in block-index order. No block waits for a block that has yet to run.
template <class R, class F, class Finish>
__global__ void reduce_then_kernel(int n, R* partial, R* output, unsigned* retired, F f, Finish finish) {
    __shared__ bool last;
    R value = reduce_rows<R>(n, f);
    if (gridDim.x > 1) {
        if (threadIdx.x == 0) {
            partial[blockIdx.x] = value;
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*retired);
            last = counter.fetch_add(1u, cuda::memory_order_acq_rel) == gridDim.x - 1;
            if (last) counter.store(0u, cuda::memory_order_relaxed);
        }
        __syncthreads();
        if (!last) return;
        value = R{};
        for (unsigned i = threadIdx.x; i < gridDim.x; i += blockDim.x) value.merge(partial[i]);
        value = block_reduce(value);
    }
    if (threadIdx.x == 0) {
        *output = value;
        finish(0);
    }
}
inline int blocks(int n) {
    return std::max(1, std::min(max_blocks, int((std::int64_t(n) + threads - 1) / threads)));
}
} // namespace gpu

class Cuda {
  public:
    Cuda();
    ~Cuda();
    Cuda(const Cuda&) = delete;
    void* allocate(std::size_t);
    void release(void*);
    void upload(void*, const void*, std::size_t);
    void download(void*, const void*, std::size_t);
    void attach(Csr&, const SparseMatrix&, bool preprocess, bool allow_short_rows);
    void multiply(Csr, const double*, double*);
    template <class Consume> void multiply_short_rows(Csr a, const double* x, double* y, Consume consume) {
        each(a.rows, [=] __device__(int row) {
            const double sum = a.dot(row, x);
            y[row] = sum;
            consume(row, sum);
        });
    }
    Graph capture(Graph);
    template <class F> void each(int n, F f) {
        if (n == 1)
            gpu::map_kernel<<<1, 1, 0, stream>>>(n, f);
        else if (n > 1)
            gpu::map_kernel<<<gpu::blocks(n), gpu::threads, 0, stream>>>(n, f);
    }
    template <class F> void each_warp(int n, F f) {
        constexpr int warps_per_block = gpu::threads / 32;
        if (n > 0) {
            int blocks = std::min(gpu::max_blocks, (n - 1) / warps_per_block + 1);
            gpu::map_warps<<<blocks, gpu::threads, 0, stream>>>(n, f);
        }
    }
    bool row_products(const Csr& a) const { return a.short_rows || !a.plan; }
    template <class R, class F, class Finish> void reduce_then(int n, R* result, F f, Finish finish) {
        static_assert(R::width <= gpu::max_reduction_width);
        gpu::reduce_then_kernel<<<gpu::blocks(n), gpu::threads, 0, stream>>>(n, static_cast<R*>(scratch),
                                                                             result, retired, f, finish);
    }
    template <class R, class F> void reduce(int n, R* result, F f) {
        static_assert(R::width <= gpu::max_reduction_width);
        int blocks = gpu::blocks(n);
        auto partial = static_cast<R*>(scratch);
        gpu::reduce_kernel<<<blocks, gpu::threads, 0, stream>>>(n, blocks == 1 ? result : partial, f);
        if (blocks > 1)
            gpu::reduce_kernel<<<1, gpu::threads, 0, stream>>>(blocks, result,
                                                               [=] __device__(int i) { return partial[i]; });
    }

  private:
    struct Plans;
    std::unique_ptr<Plans> plans;
    cudaStream_t stream{};
    void* scratch{};
    unsigned* retired{}; // One counter per stream. Graph replays are ordered on this stream.
};
#endif

// A serial row has one contributor. Only long CUDA rows span a whole warp.
template <int N> PD_HD Sums<N> row_sum(int stride, Sums<N> partial) {
#ifdef __CUDA_ARCH__
    if (stride == 32) return gpu::warp_reduce(partial);
#else
    (void)stride;
#endif
    return partial;
}

// Addresses stay fixed for the lifetime of a solve, including graph replays.
template <class B> class Arena {
  public:
    explicit Arena(B& device) : device(device) {}
    ~Arena() {
        for (auto p : allocations) device.release(p);
    }
    Arena(const Arena&) = delete;
    template <class T = double> T* make(std::size_t count = 1) {
        void* p = device.allocate(std::max<std::size_t>(1, count) * sizeof(T));
        try {
            allocations.push_back(p);
        } catch (...) {
            device.release(p);
            throw;
        }
        return static_cast<T*>(p);
    }
    template <class T> T* put(const std::vector<T>& v) {
        T* p = make<T>(v.size());
        device.upload(p, v.data(), v.size() * sizeof(T));
        return p;
    }
    Csr matrix(const SparseMatrix& m, bool preprocess = false, bool allow_short_rows = false) {
        Csr csr{m.rows, false, put(m.offsets), put(m.indices), put(m.values)};
        device.attach(csr, m, preprocess, allow_short_rows);
        return csr;
    }
    B& device;

  private:
    std::vector<void*> allocations;
};
template <class B, class T> T read_scalar(B& d, const T* location) {
    T value;
    d.download(&value, location, sizeof(T));
    return value;
}
template <class B> void copy(B& d, int n, const double* source, double* dest) {
    d.each(n, [=] PD_HD(int i) { dest[i] = source[i]; });
}
template <class B> void fill(B& d, int n, double* dest, double value) {
    d.each(n, [=] PD_HD(int i) { dest[i] = value; });
}
} // namespace pdnqp
