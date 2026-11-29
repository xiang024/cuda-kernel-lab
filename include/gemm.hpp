#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>

namespace cuda_lab {

// Row-major contiguous FP32 matrices: A[M,K], B[K,N], C[M,N].
// Dimensions must be positive; matrix element and byte counts must fit size_t.
struct GemmShape {
    std::size_t m, n, k;
    void validate() const;
    std::size_t a_elements() const;
    std::size_t b_elements() const;
    std::size_t c_elements() const;
};

// Non-null pointers must address adequately sized, non-overlapping arrays.
// CPU multiplication/accumulation is double, rounded once to FP32 on output.
void gemm_cpu(const float* a, const float* b, float* c, GemmShape shape);

// Device pointers; asynchronous on stream. Caller synchronizes before reading
// results or releasing inputs. Uses 16x16 blocks; rejects unsupported grid sizes.
void gemm_naive(const float* a, const float* b, float* c, GemmShape shape,
                cudaStream_t stream = nullptr);

// A persistent handle bound to one stream. Not safe for concurrent host use.
// The caller owns the stream and must keep it alive until this object is closed.
class CublasGemm {
public:
    explicit CublasGemm(cudaStream_t stream = nullptr);
    ~CublasGemm() noexcept;
    CublasGemm(const CublasGemm&) = delete;
    CublasGemm& operator=(const CublasGemm&) = delete;
    void operator()(const float* a, const float* b, float* c, GemmShape shape);
    int version() const;
    void close();

private:
    cublasHandle_t handle_ = nullptr;
};

}  // namespace cuda_lab
