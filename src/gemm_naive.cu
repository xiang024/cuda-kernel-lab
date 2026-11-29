#include "gemm.hpp"
#include "cuda_utils.cuh"

#include <stdexcept>

namespace cuda_lab {
namespace {
__global__ void gemm_naive_kernel(const float* a, const float* b, float* c,
                                 std::size_t m, std::size_t n, std::size_t k) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (std::size_t inner = 0; inner < k; ++inner)
            sum = fmaf(a[row * k + inner], b[inner * n + col], sum);
        c[row * n + col] = sum;
    }
}
}  // namespace

void gemm_naive(const float* a, const float* b, float* c, GemmShape shape,
                cudaStream_t stream) {
    shape.validate();
    if (!a || !b || !c) throw std::invalid_argument("Null GEMM pointer");
    const auto grid_x = (shape.n - 1) / 16 + 1;
    const auto grid_y = (shape.m - 1) / 16 + 1;
    // CUDA grid limits for supported architectures; fail before narrowing casts.
    if (grid_x > 2147483647u || grid_y > 65535u)
        throw std::invalid_argument("GEMM shape exceeds the naive 2D grid limits");
    gemm_naive_kernel<<<dim3(static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y)),
                        dim3(16, 16), 0, stream>>>(a, b, c, shape.m, shape.n, shape.k);
    CUDA_CHECK(cudaGetLastError());
}
}  // namespace cuda_lab
