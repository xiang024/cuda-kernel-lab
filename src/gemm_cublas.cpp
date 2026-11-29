#include "gemm.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda_lab {
namespace {
void check_cublas(cublasStatus_t status, const char* expression) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(expression) + ": " + cublasGetStatusString(status));
}
#define CUBLAS_CHECK(expression) check_cublas((expression), #expression)
}  // namespace

CublasGemm::CublasGemm(cudaStream_t stream) {
    CUBLAS_CHECK(cublasCreate(&handle_));
    try {
        CUBLAS_CHECK(cublasSetStream(handle_, stream));
        CUBLAS_CHECK(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
        CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
    } catch (...) {
        const auto status = cublasDestroy(handle_);
        if (status != CUBLAS_STATUS_SUCCESS)
            std::fprintf(stderr, "cublasDestroy during construction: %s\n", cublasGetStatusString(status));
        handle_ = nullptr;
        throw;
    }
}

CublasGemm::~CublasGemm() noexcept {
    if (handle_) {
        const auto status = cublasDestroy(handle_);
        if (status != CUBLAS_STATUS_SUCCESS)
            std::fprintf(stderr, "cublasDestroy: %s\n", cublasGetStatusString(status));
    }
}

void CublasGemm::close() {
    if (handle_) {
        CUBLAS_CHECK(cublasDestroy(handle_));
        handle_ = nullptr;
    }
}

int CublasGemm::version() const {
    if (!handle_) throw std::logic_error("cuBLAS handle is closed");
    int version = 0;
    CUBLAS_CHECK(cublasGetVersion(handle_, &version));
    return version;
}

void CublasGemm::operator()(const float* a, const float* b, float* c, GemmShape shape) {
    shape.validate();
    if (!handle_) throw std::logic_error("cuBLAS handle is closed");
    if (!a || !b || !c) throw std::invalid_argument("Null GEMM pointer");
    const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (shape.m > limit || shape.n > limit || shape.k > limit)
        throw std::invalid_argument("GEMM dimensions exceed the cuBLAS int interface");
    const int m = static_cast<int>(shape.m), n = static_cast<int>(shape.n), k = static_cast<int>(shape.k);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major C = A*B is column-major C^T = B^T*A^T in the same memory.
    // Swap operands and M/N; no explicit transposes or data copies are required.
    CUBLAS_CHECK(cublasGemmEx(handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k,
                            &alpha, b, CUDA_R_32F, n, a, CUDA_R_32F, k,
                            &beta, c, CUDA_R_32F, n,
                            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
}
}  // namespace cuda_lab
