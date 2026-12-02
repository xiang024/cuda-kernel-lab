#include "reduction.hpp"
#include "cuda_utils.cuh"

#include <cstdint>
#include <stdexcept>

namespace cuda_lab::reduction {
namespace {

constexpr unsigned kWarpSize = 32;

__device__ __forceinline__ unsigned prefix_mask(unsigned lanes) {
    return lanes == kWarpSize ? 0xffffffffu : (1u << lanes) - 1u;
}

__device__ __forceinline__ float shuffle_sum(float value, unsigned mask, unsigned values) {
    const unsigned lane = threadIdx.x % kWarpSize;
    for (unsigned offset = kWarpSize / 2; offset; offset /= 2) {
        const unsigned partner = lane + offset;
        const unsigned source = partner < values ? partner : lane;
        const float other = __shfl_sync(mask, value, source, kWarpSize);
        if (partner < values) value += other;
    }
    return value;
}

// Reused for both stages: each block writes exactly one independently owned sum.
// Keeping this helper local preserves the historical single-block kernel source.
__global__ void sum_grid(const float* input, float* partials, std::size_t count) {
    __shared__ float warp_sums[kWarpSize];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % kWarpSize;
    const unsigned warp = tid / kWarpSize;
    const unsigned remaining = blockDim.x - warp * kWarpSize;
    const unsigned lanes = remaining < kWarpSize ? remaining : kWarpSize;
    const unsigned warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float partial = 0.0f;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
         i < count; i += stride)
        partial += input[i];
    partial = shuffle_sum(partial, prefix_mask(lanes), lanes);
    if (lane == 0) warp_sums[warp] = partial;
    __syncthreads();
    if (warp == 0) {
        float total = lane < warps ? warp_sums[lane] : 0.0f;
        total = shuffle_sum(total, prefix_mask(lanes), warps);
        if (lane == 0) partials[blockIdx.x] = total;
    }
}

bool overlap(const float* a, std::size_t a_count, const float* b, std::size_t b_count) {
    if (!a_count || !b_count) return false;
    const auto left = reinterpret_cast<std::uintptr_t>(a);
    const auto right = reinterpret_cast<std::uintptr_t>(b);
    return left <= right ? right - left < a_count * sizeof(float)
                         : left - right < b_count * sizeof(float);
}

}  // namespace

void sum_two_stage(const float* input, float* output, std::size_t count,
                   float* workspace, std::size_t workspace_count,
                   unsigned threads_per_block, cudaStream_t stream) {
    const unsigned blocks = two_stage_blocks(count, threads_per_block);
    if (!output || (count && !input) || (blocks && (!workspace || workspace_count < blocks)))
        throw std::invalid_argument("Invalid reduction pointer or insufficient workspace");
    if (reinterpret_cast<std::uintptr_t>(output) % alignof(float) ||
        (count && reinterpret_cast<std::uintptr_t>(input) % alignof(float)) ||
        (blocks && reinterpret_cast<std::uintptr_t>(workspace) % alignof(float)) ||
        overlap(input, count, output, 1) || overlap(input, count, workspace, blocks) ||
        overlap(workspace, blocks, output, 1))
        throw std::invalid_argument("Reduction requires aligned, pairwise disjoint storage");
    int device = 0, max_threads = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerBlock, device));
    if (threads_per_block > static_cast<unsigned>(max_threads))
        throw std::invalid_argument("Reduction block size exceeds device limit");
    if (!count) {
        CUDA_CHECK(cudaMemsetAsync(output, 0, sizeof(float), stream));
        return;
    }
    sum_grid<<<blocks, threads_per_block, 0, stream>>>(input, workspace, count);
    CUDA_CHECK(cudaGetLastError());
    // Same-stream ordering supplies the inter-kernel dependency; no host wait.
    sum_grid<<<1, threads_per_block, 0, stream>>>(workspace, output, blocks);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_lab::reduction
