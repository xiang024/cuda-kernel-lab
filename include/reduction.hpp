#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace cuda_lab::reduction {

struct Reference {
    double sum;
    double absolute_sum;
    std::size_t count;
};

// Independent sequential FP64 oracle. Rejects nonfinite inputs.
Reference reference_fp64(const float* input, std::size_t count);

struct Comparison {
    bool passed;
    double absolute_error;
    double relative_error;
    double absolute_bound;
    bool bitwise_equal_to_rounded_reference;
};

// A forward-error bound for this baseline's addition graph, not a fitted epsilon.
// Rejects unsupported error-model domains rather than accepting a vacuous bound.
Comparison compare_baseline(float result, const Reference& reference,
                            unsigned threads_per_block = 256);
// Uses ceil(count/threads) + ceil(log2(threads)) addition depth and gradual
// underflow; no atomic FTZ allowance is needed for the shared-memory variant.
Comparison compare_shared_tree(float result, const Reference& reference,
                               unsigned threads_per_block = 256);
// Two shuffle trees have the same maximum addition depth as the shared tree.
Comparison compare_warp_shuffle(float result, const Reference& reference,
                                unsigned threads_per_block = 256);
Comparison compare_two_stage(float result, const Reference& reference,
                             unsigned threads_per_block = 256);
// CUB acceptance target: the compared two-stage graph's bound, NOT a proof of
// CUB's implementation-specific forward error. The thread count controls this
// accuracy target only; CUB chooses its own launch geometry.
Comparison compare_cub(float result, const Reference& reference,
                       unsigned accuracy_target_threads = 256);

// Pure host geometry query: min(ceil(count/(8*threads)),4096), zero for empty.
// Rejects invalid block sizes and unrepresentable FP32 byte counts.
unsigned two_stage_blocks(std::size_t count, unsigned threads_per_block = 256);

// Asynchronous overwrite: output[0] = sum(input[0:count]); empty sum is +0.
// One block, strided FP32 partial sums, one atomicAdd per active thread.
// Device pointers must be valid, float-aligned and non-overlapping. Input may be
// null only for count == 0. Caller owns buffers and synchronizes the given stream
// before reading results or freeing storage. Atomic ordering is nondeterministic.
void sum_baseline(const float* input, float* output, std::size_t count,
                  unsigned threads_per_block = 256, cudaStream_t stream = nullptr);

// Same asynchronous overwrite contract. One block with a barrier-synchronized
// shared-memory tree, including non-power-of-two block sizes. Thread zero writes
// the nonempty result directly; only an empty reduction needs an output memset.
void sum_shared_tree(const float* input, float* output, std::size_t count,
                     unsigned threads_per_block = 256, cudaStream_t stream = nullptr);

// Same contract: register shuffles within warps, one shared scalar per warp,
// one block barrier, then a final shuffle in warp zero. Supports partial warps.
void sum_warp_shuffle(const float* input, float* output, std::size_t count,
                      unsigned threads_per_block = 256, cudaStream_t stream = nullptr);

// Caller provides at least two_stage_blocks(count,threads) FP32 workspace
// elements. Input, output and the used workspace must be pairwise disjoint.
// No allocation or synchronization: two kernels on the supplied stream for
// nonempty input, even if the first grid has one block. Workspace may be null
// for count==0; keep it alive until stream completion and do not share it across
// concurrent operations. All first-stage partials and output are overwritten.
void sum_two_stage(const float* input, float* output, std::size_t count,
                   float* workspace, std::size_t workspace_count,
                   unsigned threads_per_block = 256, cudaStream_t stream = nullptr);

}  // namespace cuda_lab::reduction
