#pragma once

#include "reduction.hpp"

namespace cuda_lab::reduction {

// Version compiled into the wrapper, using CUB's MMMmmmpp encoding.
int cub_version() noexcept;

// Non-owning plan for fixed pointers/count/stream/device. Construction performs
// the CUB workspace query only; it launches no reduction. Allocate workspace
// separately and keep it and the data alive through stream completion.
class CubSumPlan {
public:
    CubSumPlan(const float* input, float* output, std::size_t count,
               cudaStream_t stream = nullptr);
    CubSumPlan(const CubSumPlan&) = delete;
    CubSumPlan& operator=(const CubSumPlan&) = delete;
    std::size_t workspace_bytes() const noexcept { return bytes_; }

    // Asynchronous overwrite, no allocation, explicit storage query or host
    // synchronization here. CUB's own dispatch work is part of the call. Required
    // workspace must be 256-byte aligned and disjoint from input/output. Unused
    // capacity is ignored. Do not share workspace between concurrent operations.
    // Empty input uses a zeroing operation and needs no workspace.
    void run(void* workspace, std::size_t capacity_bytes) const;

private:
    const float* input_;
    float* output_;
    std::size_t count_, bytes_ = 0;
    cudaStream_t stream_;
    int device_ = 0;
};

}  // namespace cuda_lab::reduction
