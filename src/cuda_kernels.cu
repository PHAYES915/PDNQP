#include "execution.hpp"
#include <cusparse.h>
#include <stdexcept>

namespace pdnqp {
void gpu::check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(code));
}
namespace {
void sparse_check(cusparseStatus_t code) {
    if (code != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(cusparseGetErrorString(code));
}
struct SpmvPlan {
    cusparseSpMatDescr_t matrix{};
    cusparseDnVecDescr_t input{}, output{};
    void* workspace{};
    ~SpmvPlan() {
        if (workspace)
            cudaFree(workspace);
        if (input)
            cusparseDestroyDnVec(input);
        if (output)
            cusparseDestroyDnVec(output);
        if (matrix)
            cusparseDestroySpMat(matrix);
    }
};
struct Captured {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    ~Captured() {
        if (executable)
            cudaGraphExecDestroy(executable);
        if (graph)
            cudaGraphDestroy(graph);
    }
};
} // namespace
struct Cuda::Plans {
    cusparseHandle_t handle{};
    std::vector<std::unique_ptr<SpmvPlan>> matrices;
    ~Plans() {
        matrices.clear();
        if (handle)
            cusparseDestroy(handle);
    }
};
Cuda::Cuda() : plans(std::make_unique<Plans>()) {
    gpu::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
        sparse_check(cusparseCreate(&plans->handle));
        sparse_check(cusparseSetStream(plans->handle, stream));
        scratch = allocate(gpu::max_blocks * 8 * sizeof(double));
    } catch (...) {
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
    if (p)
        cudaFree(p);
}
void Cuda::upload(void* dst, const void* src, std::size_t bytes) {
    if (!bytes)
        return;
    gpu::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
    gpu::check(cudaStreamSynchronize(stream)); // Source may be a temporary host vector.
}
void Cuda::download(void* dst, const void* src, std::size_t bytes) {
    if (!bytes)
        return;
    gpu::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    gpu::check(cudaStreamSynchronize(stream));
}
void Cuda::attach(Csr& a) {
    int nnz = read_scalar(*this, a.offsets + a.rows);
    if (!nnz)
        return;
    auto p = std::make_unique<SpmvPlan>();
    sparse_check(cusparseCreateCsr(&p->matrix, a.rows, a.columns, nnz, const_cast<int*>(a.offsets),
                                   const_cast<int*>(a.indices), a.values, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    // The workspace query needs valid descriptors. Each SpMV binds its actual
    // dense vectors before launch. The CSR descriptor and storage stay fixed.
    sparse_check(cusparseCreateDnVec(&p->input, a.columns, a.values, CUDA_R_64F));
    sparse_check(cusparseCreateDnVec(&p->output, a.rows, a.values, CUDA_R_64F));
    const double one = 1, zero = 0;
    std::size_t bytes = 0;
    sparse_check(cusparseSpMV_bufferSize(plans->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, p->matrix,
                                         p->input, &zero, p->output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2,
                                         &bytes));
    if (bytes)
        p->workspace = allocate(bytes);
    a.plan = p.get();
    plans->matrices.push_back(std::move(p));
}
void Cuda::multiply(Csr a, const double* x, double* y) {
    if (!a.plan) {
        fill(*this, a.rows, y, 0);
        return;
    }
    auto& p = *static_cast<SpmvPlan*>(a.plan);
    sparse_check(cusparseDnVecSetValues(p.input, const_cast<double*>(x)));
    sparse_check(cusparseDnVecSetValues(p.output, y));
    const double one = 1, zero = 0;
    sparse_check(cusparseSpMV(plans->handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, p.matrix, p.input, &zero,
                              p.output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, p.workspace));
}
Graph Cuda::capture(Graph sequence) {
    // Section 3.4. The trial graph includes three cuSPARSE products, (31),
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
