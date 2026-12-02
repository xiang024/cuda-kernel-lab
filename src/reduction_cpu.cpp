#include "reduction.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cuda_lab::reduction {

unsigned two_stage_blocks(std::size_t count, unsigned threads_per_block) {
    if (!threads_per_block || threads_per_block > 1024 ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::invalid_argument("Invalid two-stage reduction count or block size");
    const std::size_t tile = static_cast<std::size_t>(threads_per_block) * 8;
    const auto needed = count / tile + (count % tile != 0);
    return static_cast<unsigned>(std::min(needed, std::size_t{4096}));
}

Reference reference_fp64(const float* input, std::size_t count) {
    if (!input && count != 0)
        throw std::invalid_argument("Null reduction reference input");
    Reference reference{0.0, 0.0, count};
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(input[i]))
            throw std::invalid_argument("Reduction reference requires finite inputs");
        const double value = static_cast<double>(input[i]);
        reference.sum += value;
        reference.absolute_sum += std::abs(value);
    }
    return reference;
}

namespace {

Comparison compare_graph(float result, const Reference& reference,
                         unsigned threads_per_block, bool shared_tree,
                         unsigned first_stage_blocks = 0) {
    if (!threads_per_block || threads_per_block > 1024 ||
        !std::isfinite(reference.sum) || !std::isfinite(reference.absolute_sum) ||
        reference.absolute_sum < 0 || std::abs(reference.sum) > reference.absolute_sum ||
        (reference.count == 0 && (reference.sum != 0 || reference.absolute_sum != 0)))
        throw std::invalid_argument("Invalid reduction reference or block size");

    const auto n = reference.count;
    const auto active = std::min(n, static_cast<std::size_t>(threads_per_block));
    const auto local_depth = n / threads_per_block + (n % threads_per_block != 0);
    unsigned tree_depth = 0;
    for (unsigned width = threads_per_block; width > 1; width = (width + 1) / 2)
        ++tree_depth;
    long double depth = static_cast<long double>(local_depth) +
        (shared_tree ? (n ? tree_depth : 0) : active);
    long double local_additions = static_cast<long double>(n);
    if (first_stage_blocks) {
        const auto grid_threads = static_cast<std::size_t>(first_stage_blocks) * threads_per_block;
        const auto first_depth = n / grid_threads + (n % grid_threads != 0);
        const auto second_depth = first_stage_blocks / threads_per_block +
                                  (first_stage_blocks % threads_per_block != 0);
        depth = static_cast<long double>(first_depth) + second_depth + 2 * tree_depth;
        // The original final-tree term below contributes another T-1 merges.
        local_additions += static_cast<long double>(first_stage_blocks) *
                           (threads_per_block - 1) + first_stage_blocks;
    }
    constexpr long double u32 = 0x1p-24L, u64 = 0x1p-53L;
    const long double cpu_depth = static_cast<long double>(n);
    // Avoid a vacuous error bound and possible FP32 intermediate overflow.
    if (depth * u32 >= 1 || cpu_depth * u64 >= 0.5L)
        throw std::domain_error("Reduction error bound cannot certify this length");
    const long double g32 = depth * u32 / (1 - depth * u32);
    const long double g64 = cpu_depth * u64 / (1 - cpu_depth * u64);
    const long double absolute_sum = reference.absolute_sum / (1 - g64);
    if (absolute_sum > std::numeric_limits<float>::max() / 2.0L)
        throw std::domain_error("Reduction reference exceeds certified FP32 range");

    // Global FP32 atomics flush subnormal operands/results. Each atomic has
    // at most three such flushes plus rounding; four min-normal units cover it.
    // Local/shared-tree additions use gradual underflow (--ftz=false).
    // The tree adds T-1 operations; it has no global atomic FTZ term.
    const long double underflow =
        (local_additions * std::numeric_limits<float>::denorm_min() +
         (shared_tree ? 0.0L : 4.0L * active * std::numeric_limits<float>::min()) +
         (shared_tree && n ? static_cast<long double>(threads_per_block - 1) *
             std::numeric_limits<float>::denorm_min() : 0.0L)) / (1 - depth * u32);
    if ((1 + g32) * absolute_sum + underflow > std::numeric_limits<float>::max())
        throw std::domain_error("Reduction model cannot exclude intermediate overflow");
    const double bound = std::nextafter(
        static_cast<double>((g32 + g64) * absolute_sum + underflow),
        std::numeric_limits<double>::infinity());
    const double error = std::isfinite(result)
        ? std::abs(static_cast<double>(result) - reference.sum)
        : std::numeric_limits<double>::infinity();
    const double relative = reference.sum != 0 ? error / std::abs(reference.sum)
        : (error == 0 ? 0 : std::numeric_limits<double>::infinity());
    const float rounded = static_cast<float>(reference.sum);
    std::uint32_t actual_bits = 0, reference_bits = 0;
    std::memcpy(&actual_bits, &result, sizeof(result));
    std::memcpy(&reference_bits, &rounded, sizeof(rounded));
    return {std::isfinite(result) && error <= bound, error, relative, bound,
            std::isfinite(result) && actual_bits == reference_bits};
}

}  // namespace

Comparison compare_baseline(float result, const Reference& reference,
                            unsigned threads_per_block) {
    return compare_graph(result, reference, threads_per_block, false);
}

Comparison compare_shared_tree(float result, const Reference& reference,
                               unsigned threads_per_block) {
    return compare_graph(result, reference, threads_per_block, true);
}

Comparison compare_warp_shuffle(float result, const Reference& reference,
                                unsigned threads_per_block) {
    // ceil(log2(min(T,32))) + ceil(log2(ceil(T/32))) == ceil(log2(T)).
    // The dependency graph feeding lane zero has T-1 merging additions.
    return compare_graph(result, reference, threads_per_block, true);
}

Comparison compare_two_stage(float result, const Reference& reference,
                             unsigned threads_per_block) {
    return compare_graph(result, reference, threads_per_block, true,
                         two_stage_blocks(reference.count, threads_per_block));
}

Comparison compare_cub(float result, const Reference& reference,
                       unsigned accuracy_target_threads) {
    // This is a declared comparison accuracy budget, not a CUB graph theorem.
    // It is fixed before measurements and identical to the compared custom
    // two-stage implementation's criterion. Never refit it to CUB outputs.
    return compare_two_stage(result, reference, accuracy_target_threads);
}

}  // namespace cuda_lab::reduction
