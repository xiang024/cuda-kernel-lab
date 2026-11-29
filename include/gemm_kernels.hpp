#pragma once

#include "gemm.hpp"
#include <string>
#include <vector>

namespace cuda_lab {
using GemmLaunch = void (*)(const float*, const float*, float*, GemmShape, cudaStream_t);
struct GemmKernel {
    const char* name;
    const char* stage;
    GemmLaunch launch;
    int block_x, block_y, tile_m, tile_n, tile_k, thread_m, thread_n;
    bool shared, vectorized;
};

const std::vector<GemmKernel>& gemm_kernels();
const GemmKernel& find_gemm_kernel(const std::string& name);
// Vector loads require aligned input pointers and aligned row strides.
bool gemm_vector_eligible(const float* a, const float* b, GemmShape shape);
}  // namespace cuda_lab
