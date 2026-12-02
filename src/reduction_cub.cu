#include "reduction_cub.hpp"
#include "cuda_utils.cuh"

#include <cub/device/device_reduce.cuh>
#include <cub/version.cuh>
#include <cuda/std/functional>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace cuda_lab::reduction {
namespace {

// Match the accumulator deduction used by the installed CUB DispatchReduce.
// A future incompatible CCCL revision must fail to build, not silently widen.
using CubAccumulator = cuda::std::__accumulator_t<cuda::std::plus<>, float, float>;
static_assert(std::is_same_v<CubAccumulator, float>, "CUB FP32 sum must accumulate in float");

cudaError_t invoke(void* temp, std::size_t& bytes, const float* input, float* output,
                   std::size_t count, cudaStream_t stream) {
    if (count <= static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return cub::DeviceReduce::Sum(temp, bytes, input, output, static_cast<int>(count), stream);
    return cub::DeviceReduce::Sum(temp, bytes, input, output, static_cast<std::int64_t>(count), stream);
}

bool overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    if (!a_bytes || !b_bytes) return false;
    const auto left = reinterpret_cast<std::uintptr_t>(a);
    const auto right = reinterpret_cast<std::uintptr_t>(b);
    return left <= right ? right - left < a_bytes : left - right < b_bytes;
}

}  // namespace

int cub_version() noexcept { return CUB_VERSION; }

CubSumPlan::CubSumPlan(const float* input, float* output, std::size_t count,
                       cudaStream_t stream)
    : input_(input), output_(output), count_(count), stream_(stream) {
    if (!output || (count && !input) ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Invalid CUB reduction pointer or count");
    if (reinterpret_cast<std::uintptr_t>(output) % alignof(float) ||
        (count && reinterpret_cast<std::uintptr_t>(input) % alignof(float)) ||
        overlap(input, count * sizeof(float), output, sizeof(float)))
        throw std::invalid_argument("CUB input/output must be aligned and disjoint");
    CUDA_CHECK(cudaGetDevice(&device_));
    if (count) {
        CUDA_CHECK(invoke(nullptr, bytes_, input_, output_, count_, stream_));
        // A non-null buffer distinguishes execution from a CUB storage query.
        if (!bytes_) bytes_ = 1;
    }
}

void CubSumPlan::run(void* workspace, std::size_t capacity_bytes) const {
    if (bytes_ && (!workspace || capacity_bytes < bytes_))
        throw std::invalid_argument("Insufficient CUB workspace capacity");
    if (bytes_ && (reinterpret_cast<std::uintptr_t>(workspace) % 256 ||
        overlap(workspace, bytes_, input_, count_ * sizeof(float)) ||
        overlap(workspace, bytes_, output_, sizeof(float))))
        throw std::invalid_argument("CUB workspace must be aligned and disjoint");
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device != device_)
        throw std::invalid_argument("CUB plan must run on its query device");
    if (!count_) {
        CUDA_CHECK(cudaMemsetAsync(output_, 0, sizeof(float), stream_));
        return;
    }
    auto bytes = bytes_;
    CUDA_CHECK(invoke(workspace, bytes, input_, output_, count_, stream_));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_lab::reduction
