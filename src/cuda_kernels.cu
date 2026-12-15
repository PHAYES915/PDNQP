#include "execution.hpp"
#include <cusparse.h>
#include <stdexcept>

namespace pdnqp {
void gpu::check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
namespace {
constexpr int short_row_limit = 8;

bool has_only_short_rows(const SparseMatrix& matrix) {
    for (int row = 0; row < matrix.rows; ++row)
        if (matrix.offsets[row + 1] - matrix.offsets[row] > short_row_limit) return false;
    return true;
}

void sparse_check(cusparseStatus_t code) {
    if (code != CUSPARSE_STATUS_SUCCESS) throw std::runtime_error(cusparseGetErrorString(code));
}
struct SpmvPlan {
    cusparseSpMatDescr_t matrix{};
    cusparseDnVecDescr_t input{}, output{};
    void* workspace{};
    bool preprocess_pending = false;
    ~SpmvPlan() {
        if (workspace) cudaFree(workspace);
        if (input) cusparseDestroyDnVec(input);
        if (output) cusparseDestroyDnVec(output);
        if (matrix) cusparseDestroySpMat(matrix);
    }
};
struct Captured {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    ~Captured() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
    }
};
} // namespace
struct Cuda::Plans {
    cusparseHandle_t handle{};
    std::vector<std::unique_ptr<SpmvPlan>> matrices;
    ~Plans() {
        matrices.clear();
        if (handle) cusparseDestroy(handle);
    }
};
Cuda::Cuda() : plans(std::make_unique<Plans>()) {
    gpu::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
        sparse_check(cusparseCreate(&plans->handle));
        sparse_check(cusparseSetStream(plans->handle, stream));
        constexpr auto bytes = gpu::max_blocks * gpu::max_reduction_width * sizeof(double);
        scratch = allocate(bytes + sizeof(unsigned));
        retired = reinterpret_cast<unsigned*>(static_cast<char*>(scratch) + bytes);
        gpu::check(cudaMemsetAsync(retired, 0, sizeof(unsigned), stream));
    } catch (...) {
        release(scratch);
        cudaStreamDestroy(stream);
        throw;
    }
}
Cuda::~Cuda() {
    cudaStreamSynchronize(stream);
    plans.reset();
    release(scratch);
    cudaStreamDestroy(stream);
}
void* Cuda::allocate(std::size_t bytes) {
    void* p;
    gpu::check(cudaMalloc(&p, bytes));
    return p;
}
void Cuda::release(void* p) {
    if (p) cudaFree(p);
}
void Cuda::upload(void* dst, const void* src, std::size_t bytes) {
    if (!bytes) return;
    gpu::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    gpu::check(cudaStreamSynchronize(stream)); // Source may be a temporary host vector.
}
void Cuda::download(void* dst, const void* src, std::size_t bytes) {
    if (!bytes) return;
    gpu::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    gpu::check(cudaStreamSynchronize(stream));
}
void Cuda::attach(Csr& a, const SparseMatrix& matrix, bool preprocess, bool allow_short_rows) {
    const int nnz = int(matrix.values.size());
    if (!nnz) return;
    if (allow_short_rows && has_only_short_rows(matrix)) {
        a.short_rows = true;
        return;
    }
    auto p = std::make_unique<SpmvPlan>();
    sparse_check(cusparseCreateCsr(&p->matrix, a.rows, matrix.columns, nnz, const_cast<int*>(a.offsets),
                                   const_cast<int*>(a.indices), a.values, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    // The workspace query needs valid descriptors. Each SpMV binds its actual
    // dense vectors before launch. The CSR descriptor and storage stay fixed.
    sparse_check(cusparseCreateDnVec(&p->input, matrix.columns, a.values, CUDA_R_64F));
    sparse_check(cusparseCreateDnVec(&p->output, a.rows, a.values, CUDA_R_64F));
    const double one = 1, zero = 0;
    std::size_t bytes = 0;
    sparse_check(cusparseSpMV_bufferSize(plans->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, p->matrix,
                                         p->input, &zero, p->output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2,
                                         &bytes));
    if (bytes) p->workspace = allocate(bytes);
    p->preprocess_pending = preprocess && bytes != 0;
    a.plan = p.get();
    plans->matrices.push_back(std::move(p));
}
void Cuda::multiply(Csr a, const double* x, double* y) {
    if (a.short_rows) {
        // Section 3.4. One thread accumulates each short row in CSR order.
        // Read the live values so captured products see later penalty updates.
        multiply_short_rows(a, x, y, [] __device__(int, double) {});
        return;
    }
    if (!a.plan) {
        fill(*this, a.rows, y, 0);
        return;
    }
    auto& p = *static_cast<SpmvPlan*>(a.plan);
    sparse_check(cusparseDnVecSetValues(p.input, const_cast<double*>(x)));
    sparse_check(cusparseDnVecSetValues(p.output, y));
    const double one = 1, zero = 0;
#if CUDART_VERSION >= 12040
    if (p.preprocess_pending) {
        // The first inner products run before graph capture. Later penalty
        // updates change values in place and preserve the preprocessed indices.
        auto status =
            cusparseSpMV_preprocess(plans->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, p.matrix, p.input,
                                    &zero, p.output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, p.workspace);
        if (status != CUSPARSE_STATUS_NOT_SUPPORTED) sparse_check(status);
        p.preprocess_pending = false;
    }
#endif
    sparse_check(cusparseSpMV(plans->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, p.matrix, p.input, &zero,
                              p.output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, p.workspace));
}
Graph Cuda::capture(Graph sequence) {
    // Section 3.4. The trial graph includes three sparse products, (31),
    // the device acceptance decision, and the conditional current/mean updates.
    auto capture = std::make_shared<Captured>();
    gpu::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        sequence();
    } catch (...) {
        cudaStreamEndCapture(stream, &capture->graph);
        throw;
    }
    gpu::check(cudaStreamEndCapture(stream, &capture->graph));
    gpu::check(cudaGraphInstantiate(&capture->executable, capture->graph, 0));
    return [this, capture] {
        gpu::check(cudaGraphLaunch(capture->executable, stream));
    };
}
} // namespace pdnqp
