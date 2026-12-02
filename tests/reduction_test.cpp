#include "reduction.hpp"
#include "reduction_cub.hpp"
#include "gpu_resources.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Launcher = void (*)(const float*, float*, std::size_t, unsigned, cudaStream_t);
using Comparator = cuda_lab::reduction::Comparison (*)(
    float, const cuda_lab::reduction::Reference&, unsigned);

struct Implementation {
    std::string name;
    Launcher launch;
    Comparator compare;
};

Implementation implementation(const std::string& name) {
    using namespace cuda_lab::reduction;
    if (name == "atomic_block") return {name, sum_baseline, compare_baseline};
    if (name == "shared_tree") return {name, sum_shared_tree, compare_shared_tree};
    if (name == "warp_shuffle") return {name, sum_warp_shuffle, compare_warp_shuffle};
    if (name == "two_stage") return {name, nullptr, compare_two_stage};
    if (name == "cub") return {name, nullptr, compare_cub};
    throw std::invalid_argument("Unknown reduction variant: " + name);
}

// 64 floats preserve cudaMalloc's 256-byte alignment at the payload pointer.
class GuardedBuffer {
public:
    explicit GuardedBuffer(std::size_t count) : count_(count), storage_(count + 128) {}
    float* data() const { return storage_.data() + 64; }
    void reset(cudaStream_t stream) {
        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0xa5,
                                  (count_ + 128) * sizeof(float), stream));
        if (count_)
            CUDA_CHECK(cudaMemsetAsync(data(), 0xff, count_ * sizeof(float), stream));
    }
    void check(cudaStream_t stream) const {
        std::vector<std::uint32_t> guards(128);
        CUDA_CHECK(cudaMemcpyAsync(guards.data(), storage_.data(), 64 * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(guards.data() + 64, data() + count_,
                                   64 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!std::all_of(guards.begin(), guards.end(),
                         [](std::uint32_t word) { return word == 0xa5a5a5a5u; }))
            throw std::runtime_error("Reduction guard region changed");
    }
    void release() { storage_.release(); }
private:
    std::size_t count_;
    cuda_lab::DeviceBuffer<float> storage_;
};

// CUB temporary storage is opaque bytes, not a float-partial array. Only its
// guards and final output are inspected; padding need not be initialized by CUB.
class GuardedBytes {
public:
    explicit GuardedBytes(std::size_t bytes) : bytes_(bytes), storage_(allocation_size(bytes)) {}
    unsigned char* data() const { return storage_.data() + 256; }
    void reset(cudaStream_t stream) {
        CUDA_CHECK(cudaMemsetAsync(storage_.data(), 0xa5, bytes_ + 512, stream));
        if (bytes_) CUDA_CHECK(cudaMemsetAsync(data(), 0xff, bytes_, stream));
    }
    void check(cudaStream_t stream) const {
        std::vector<unsigned char> guards(512);
        CUDA_CHECK(cudaMemcpyAsync(guards.data(), storage_.data(), 256, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(guards.data() + 256, data() + bytes_, 256, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!std::all_of(guards.begin(), guards.end(), [](unsigned char v) { return v == 0xa5; }))
            throw std::runtime_error("CUB workspace guard changed");
    }
    void release() { storage_.release(); }
private:
    static std::size_t allocation_size(std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - 512)
            throw std::invalid_argument("Guarded byte allocation overflow");
        return bytes + 512;
    }
    std::size_t bytes_;
    cuda_lab::DeviceBuffer<unsigned char> storage_;
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void run_case(std::size_t count, unsigned threads, unsigned pattern,
              cudaStream_t stream, std::size_t& bitwise_matches,
              const Implementation& variant) {
    std::vector<float> input(count);
    std::mt19937 random(2026);
    for (std::size_t i = 0; i < count; ++i) {
        if (pattern == 0)
            input[i] = static_cast<float>(static_cast<int>(random() % 16385) - 8192) / 8192.0f;
        else if (pattern == 1)
            input[i] = 1.0f;
        else if (pattern == 2)
            input[i] = i % 2 ? -1.0f : 1.0f;
        else if (pattern == 3)
            input[i] = std::numeric_limits<float>::denorm_min();
        else if (pattern == 4)
            input[i] = static_cast<float>((static_cast<double>(random()) + 0.5) * 0x1p-31 - 1.0);
        else if (pattern == 5)
            input[i] = -1.0f;
        else if (pattern == 6)
            input[i] = (i == count - 1) ? 1.0f : 0.0f;
        else
            input[i] = 0.0f;
    }
    const auto reference = cuda_lab::reduction::reference_fp64(input.data(), count);
    const unsigned blocks = variant.name == "two_stage"
        ? cuda_lab::reduction::two_stage_blocks(count, threads) : 0;
    GuardedBuffer device_input(count), output(1), workspace(blocks);
    device_input.reset(stream);
    output.reset(stream);  // Invalid output sentinel before the overwrite operation.
    workspace.reset(stream);
    if (count)
        CUDA_CHECK(cudaMemcpyAsync(device_input.data(), input.data(), count * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    std::unique_ptr<cuda_lab::reduction::CubSumPlan> cub_plan;
    std::unique_ptr<GuardedBytes> cub_workspace;
    if (variant.name == "cub") {
        cub_plan = std::make_unique<cuda_lab::reduction::CubSumPlan>(
            count ? device_input.data() : nullptr, output.data(), count, stream);
        cub_workspace = std::make_unique<GuardedBytes>(cub_plan->workspace_bytes());
        cub_workspace->reset(stream);
    }
    const auto launch = [&] {
        if (variant.name == "cub")
            cub_plan->run(cub_plan->workspace_bytes() ? cub_workspace->data() : nullptr,
                          cub_plan->workspace_bytes());
        else if (variant.name == "two_stage")
            cuda_lab::reduction::sum_two_stage(count ? device_input.data() : nullptr,
                output.data(), count, blocks ? workspace.data() : nullptr, blocks, threads, stream);
        else
            variant.launch(count ? device_input.data() : nullptr, output.data(), count, threads, stream);
    };
    const auto compare = variant.compare;
    launch();
    float result = std::numeric_limits<float>::quiet_NaN();
    CUDA_CHECK(cudaMemcpyAsync(&result, output.data(), sizeof(result),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto comparison = compare(result, reference, threads);
    require(comparison.passed, "Reduction failed the declared FP32 acceptance criterion");
    if (cub_workspace) cub_workspace->check(stream);
    if (blocks) {
        std::vector<float> partials(blocks);
        CUDA_CHECK(cudaMemcpyAsync(partials.data(), workspace.data(), blocks * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::all_of(partials.begin(), partials.end(),
                            [](float value) { return std::isfinite(value); }),
                "First-stage workspace retains a sentinel or nonfinite value");
        if (pattern == 1 || pattern == 5 || pattern == 6 || pattern == 7) {
            std::vector<double> expected(blocks, 0.0);
            for (std::size_t i = 0; i < count; ++i)
                expected[(i / threads) % blocks] += input[i];
            for (unsigned block = 0; block < blocks; ++block)
                require(partials[block] == static_cast<float>(expected[block]),
                        "First-stage structured partial sum mismatch");
        }
        workspace.check(stream);  // Check before the next sentinel reset.
    }
    // These fixtures are exactly summable at the tested sizes. This catches
    // missing contributions even when a worst-case forward bound is broad.
    if (pattern == 1 || pattern == 2 || pattern >= 5)
        require(result == static_cast<float>(reference.sum), "Exact structured sum mismatch");
    if (variant.name != "atomic_block" && pattern == 3)
        require(result == static_cast<float>(reference.sum), "Non-atomic reduction flushed subnormal inputs");
    if (count == 0) require(result == 0, "Empty reduction must return zero");
    bitwise_matches += comparison.bitwise_equal_to_rounded_reference;
    std::cout << "variant=" << variant.name
              << " n=" << count << " threads=" << (variant.name == "cub" ? "auto" : std::to_string(threads))
              << " accuracy_target_threads=" << threads << " pattern=" << pattern
              << " first_stage_blocks=" << (variant.name == "cub" ? "library" :
                  std::to_string(variant.name == "two_stage" ? blocks : (count ? 1 : 0)))
              << " abs_error=" << comparison.absolute_error
              << " rel_error=" << comparison.relative_error
              << " bound=" << comparison.absolute_bound
              << " rounded_reference_bits_equal="
              << comparison.bitwise_equal_to_rounded_reference << '\n';

    // Reuse an already nonzero output without re-poisoning: a second call must
    // overwrite it. Zero inputs make stale sums and omitted resets observable.
    if (count) {
        CUDA_CHECK(cudaMemsetAsync(device_input.data(), 0, count * sizeof(float), stream));
        // Re-poison workspace, not output, before reuse: every partial must be
        // overwritten again, while the scalar result must replace stale data.
        if (blocks) workspace.reset(stream);
        if (cub_workspace) cub_workspace->reset(stream);
        launch();
        CUDA_CHECK(cudaMemcpyAsync(&result, output.data(), sizeof(result),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(result == 0, "Repeated reduction retained stale output");
        if (blocks) {
            std::vector<float> partials(blocks);
            CUDA_CHECK(cudaMemcpyAsync(partials.data(), workspace.data(), blocks * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            require(std::all_of(partials.begin(), partials.end(),
                                [](float value) { return value == 0.0f; }),
                    "Repeated reduction retained stale first-stage partials");
        }
    }
    device_input.check(stream);
    output.check(stream);
    workspace.check(stream);
    if (cub_workspace) cub_workspace->check(stream);
    device_input.release();
    output.release();
    workspace.release();
    if (cub_workspace) cub_workspace->release();
}

void check_cub_contract(cudaStream_t stream) {
    using namespace cuda_lab::reduction;
    cuda_lab::DeviceBuffer<float> input(1025), output(1);
    CubSumPlan plan(input.data(), output.data(), 1025, stream);
    const auto bytes = plan.workspace_bytes();
    GuardedBytes scratch(bytes);
    auto reject = [&](void* temp, std::size_t capacity) {
        bool rejected = false;
        try { plan.run(temp, capacity); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Invalid CUB workspace contract accepted");
    };
    reject(nullptr, bytes);
    reject(scratch.data(), bytes - 1);
    reject(scratch.data() + 1, bytes);
    reject(input.data(), bytes);
    reject(output.data(), bytes);
    for (bool null_output : {false, true}) {
        bool rejected = false;
        try { CubSumPlan bad(input.data(), null_output ? nullptr : input.data(), 1025, stream); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Invalid CUB input/output accepted");
    }
    input.release();
    output.release();
    scratch.release();
}

void check_workspace_contract(cudaStream_t stream) {
    using namespace cuda_lab::reduction;
    cuda_lab::DeviceBuffer<float> input(1025), output(1);
    const unsigned blocks = two_stage_blocks(1025, 33);
    cuda_lab::DeviceBuffer<float> scratch(blocks);
    auto reject = [&](const float* in, float* out, float* work, std::size_t capacity,
                      unsigned threads) {
        bool rejected = false;
        try { sum_two_stage(in, out, 1025, work, capacity, threads, stream); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Invalid two-stage workspace contract accepted");
    };
    reject(input.data(), output.data(), nullptr, blocks, 33);
    reject(input.data(), output.data(), scratch.data(), blocks - 1, 33);
    reject(input.data(), input.data(), scratch.data(), blocks, 33);
    reject(input.data(), output.data(), input.data(), blocks, 33);
    reject(input.data(), output.data(), output.data(), blocks, 33);
    reject(input.data(), output.data(), reinterpret_cast<float*>(
        reinterpret_cast<char*>(scratch.data()) + 1), blocks, 33);
    reject(input.data(), output.data(), scratch.data(), blocks, 0);
    reject(input.data(), output.data(), scratch.data(), blocks, 1025);
    input.release();
    output.release();
    scratch.release();
}

void check_rejection(const Implementation& variant) {
    using namespace cuda_lab::reduction;
    const float input[] = {1, 2, 3, 4};
    const auto reference = reference_fp64(input, 4);
    const auto compare = variant.compare;
    require(!compare(9, reference, 256).passed, "Missing input contribution accepted");
    require(!compare(20, reference, 256).passed, "Stale accumulated sum accepted");
    require(!compare(std::numeric_limits<float>::quiet_NaN(), reference, 256).passed,
            "NaN output accepted");
    require(!compare(std::numeric_limits<float>::infinity(), reference, 256).passed,
            "Inf output accepted");
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        bool rejected = false;
        try { (void)reference_fp64(&invalid, 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Nonfinite CPU reference input accepted");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string variant = "all";
        if (argc == 3 && std::string(argv[1]) == "--variant") variant = argv[2];
        else if (argc != 1)
            throw std::invalid_argument("Usage: reduction_test [--variant atomic_block|shared_tree|warp_shuffle|two_stage|cub|all]");
        if (variant != "all") (void)implementation(variant);
        cuda_lab::CudaStream stream;
        std::size_t cases = 0, bitwise_matches = 0;
        for (const std::string name : {"atomic_block", "shared_tree", "warp_shuffle", "two_stage", "cub"}) {
            if (variant != "all" && variant != name) continue;
            const auto selected = implementation(name);
            check_rejection(selected);
            if (name == "two_stage") check_workspace_contract(stream.get());
            if (name == "cub") check_cub_contract(stream.get());
            for (auto count : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                               std::size_t{31}, std::size_t{32}, std::size_t{33},
                               std::size_t{255}, std::size_t{256}, std::size_t{257},
                               std::size_t{1009}, std::size_t{1000003}, std::size_t{4194305}}) {
                for (unsigned threads : {1u, 127u, 256u}) {
                    run_case(count, threads, 0, stream.get(), bitwise_matches, selected);
                    ++cases;
                }
            }
            for (unsigned pattern : {1u, 2u, 3u}) {
                run_case(1009, 255, pattern, stream.get(), bitwise_matches, selected);
                ++cases;
            }
            for (unsigned threads : {3u, 32u, 63u, 128u, 255u, 257u, 512u, 1024u}) {
                for (unsigned pattern : {1u, 4u, 5u, 6u, 7u}) {
                    run_case(1009, threads, pattern, stream.get(), bitwise_matches, selected);
                    ++cases;
                }
                run_case(3, threads, 6, stream.get(), bitwise_matches, selected);
                ++cases;
            }
            run_case(1000003, 256, 4, stream.get(), bitwise_matches, selected);
            ++cases;
            // Partial-warps and both sides of warp boundaries, using the same
            // fixtures for all variants so comparisons do not mask tail bugs.
            for (unsigned threads : {2u, 15u, 16u, 17u, 31u, 33u, 64u, 65u,
                                     95u, 96u, 97u, 1023u}) {
                run_case(threads + 1, threads, 4, stream.get(), bitwise_matches, selected);
                run_case(threads, threads, 6, stream.get(), bitwise_matches, selected);
                run_case(3, threads, 6, stream.get(), bitwise_matches, selected);
                cases += 3;
            }
            if (name == "two_stage") {
                for (unsigned threads : {1u, 3u, 33u, 127u, 256u, 1024u}) {
                    for (int delta : {-1, 0, 1}) {
                        const std::size_t n = static_cast<std::size_t>(8 * static_cast<int>(threads) + delta);
                        for (unsigned pattern : {4u, 6u}) {
                            run_case(n, threads, pattern, stream.get(), bitwise_matches, selected);
                            ++cases;
                        }
                    }
                }
                for (std::size_t n : {32767u, 32768u, 32769u}) {
                    for (unsigned pattern : {4u, 6u}) {
                        run_case(n, 1, pattern, stream.get(), bitwise_matches, selected);
                        ++cases;
                    }
                }
            }
        }
        stream.close();
        std::cout << "PASS: " << cases << " numerical comparisons; " << bitwise_matches
                  << " matched the once-rounded FP64 reference bits.\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
