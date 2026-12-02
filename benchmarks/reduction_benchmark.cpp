#include "reduction.hpp"
#include "reduction_cub.hpp"
#include "gpu_resources.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    unsigned warmup = 10, iterations = 50, threads = 256, seed = 2026;
    std::vector<std::size_t> sizes{256, 4096, 65536, 1000003, 4194305, 16777216};
    std::filesystem::path csv, samples;
    std::vector<std::string> variants{"atomic_block"};
};

using Launcher = void (*)(const float*, float*, std::size_t, unsigned, cudaStream_t);
using Comparator = cuda_lab::reduction::Comparison (*)(
    float, const cuda_lab::reduction::Reference&, unsigned);

struct Measurement {
    std::string name;
    Launcher launch;
    Comparator compare;
    const char* scope;
    std::vector<double> times;
    double max_absolute = 0, max_relative = 0, bound = 0;
    unsigned bitwise_matches = 0;
    bool passed = true;
    bool accuracy_target_passed = true;
};

Measurement implementation(const std::string& name) {
    using namespace cuda_lab::reduction;
    if (name == "atomic_block")
        return {name, sum_baseline, compare_baseline, "reset_plus_reduction", {}};
    if (name == "shared_tree")
        return {name, sum_shared_tree, compare_shared_tree, "direct_overwrite_reduction", {}};
    if (name == "warp_shuffle")
        return {name, sum_warp_shuffle, compare_warp_shuffle, "direct_overwrite_reduction", {}};
    if (name == "two_stage")
        return {name, nullptr, compare_two_stage, "two_kernel_stages", {}};
    if (name == "cub")
        return {name, nullptr, compare_cub, "cub_device_reduce_sum", {}};
    throw std::invalid_argument("Unknown reduction variant: " + name);
}

std::uint64_t number(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Expected a nonnegative integer: " + value);
    return std::stoull(value);
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "reduction_benchmark --csv FILE --samples FILE [--warmup 10] "
                         "[--iterations 50] [--threads 256] [--seed 2026] "
                         "[--variants atomic_block,shared_tree,warp_shuffle,two_stage,cub] "
                         "[--sizes 256,4096,65536,1000003,4194305,16777216]\n";
            std::exit(0);
        }
        if (++i == argc) throw std::invalid_argument("Missing value for " + key);
        const std::string value = argv[i];
        if (key == "--csv") options.csv = value;
        else if (key == "--samples") options.samples = value;
        else if (key == "--variants") {
            options.variants.clear();
            if (value.empty() || value.back() == ',')
                throw std::invalid_argument("Empty variant entry");
            std::stringstream list(value);
            std::string name;
            while (std::getline(list, name, ',')) {
                (void)implementation(name);
                if (std::find(options.variants.begin(), options.variants.end(), name) != options.variants.end())
                    throw std::invalid_argument("Duplicate variant");
                options.variants.push_back(name);
            }
        }
        else if (key == "--sizes") {
            options.sizes.clear();
            if (value.empty() || value.back() == ',')
                throw std::invalid_argument("Empty size entry");
            std::stringstream list(value);
            std::string item;
            while (std::getline(list, item, ',')) {
                const auto n = number(item);
                if (!n || n > std::numeric_limits<std::size_t>::max() / sizeof(float))
                    throw std::invalid_argument("Sizes must be positive with representable byte counts");
                if (std::find(options.sizes.begin(), options.sizes.end(), n) != options.sizes.end())
                    throw std::invalid_argument("Duplicate size");
                options.sizes.push_back(static_cast<std::size_t>(n));
            }
        } else {
            const auto n = number(value);
            if (n > std::numeric_limits<unsigned>::max())
                throw std::invalid_argument("Option exceeds unsigned range");
            if (key == "--warmup") options.warmup = static_cast<unsigned>(n);
            else if (key == "--iterations") options.iterations = static_cast<unsigned>(n);
            else if (key == "--threads") options.threads = static_cast<unsigned>(n);
            else if (key == "--seed") options.seed = static_cast<unsigned>(n);
            else throw std::invalid_argument("Unknown option: " + key);
        }
    }
    if (options.warmup < 10 || options.iterations < 30 ||
        !options.threads || options.threads > 1024 || options.csv.empty() || options.samples.empty())
        throw std::invalid_argument("Require warmup >= 10, iterations >= 30, threads 1..1024, --csv and --samples");
    if (std::filesystem::absolute(options.csv).lexically_normal() ==
        std::filesystem::absolute(options.samples).lexically_normal() ||
        std::filesystem::exists(options.csv) || std::filesystem::exists(options.samples))
        throw std::invalid_argument("Select two distinct, new output files; existing files are preserved");
    return options;
}

// Linear interpolation at (N-1)*p; the same convention is used for Q1/Q3.
double quantile(const std::vector<double>& sorted, double p) {
    const double position = (sorted.size() - 1) * p;
    const auto lo = static_cast<std::size_t>(position);
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (position - lo);
}

void run(const Options& options) {
    std::ofstream summary(options.csv), raw(options.samples);
    summary.exceptions(std::ios::badbit | std::ios::failbit);
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    summary << std::setprecision(17);
    raw << std::setprecision(17);
    summary << "variant,n,threads,seed,warmup,iterations,timing_scope,median_ms,q1_ms,q3_ms,"
               "iqr_ms,min_ms,max_ms,effective_input_gbps,speedup_vs_baseline,max_absolute_error,"
               "max_relative_error,absolute_bound,bitwise_matches,correctness,first_stage_blocks,workspace_bytes,"
               "cub_performance_pct,validation_method,accuracy_target_threads,common_accuracy_target_status\n";
    raw << "variant,n,threads,seed,iteration,measurement_order,operation_ms,result,reference_fp64,absolute_error,"
           "relative_error,absolute_bound,bitwise_equal_to_rounded_reference,correctness,"
           "validation_method,accuracy_target_threads,common_accuracy_target_status\n";

    int device = 0, runtime = 0, driver = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp property{};
    CUDA_CHECK(cudaGetDeviceProperties(&property, device));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    if (options.threads > static_cast<unsigned>(property.maxThreadsPerBlock))
        throw std::invalid_argument("Block size exceeds device limit");
    std::cout << "GPU: " << property.name << ", device=" << device
              << ", cc=" << property.major << '.' << property.minor
              << ", runtime=" << runtime << ", driver_api=" << driver
              << "\nBuild: " << CUDA_LAB_BUILD_TYPE << ", NVCC=" << CUDA_LAB_NVCC_VERSION
              << ", host=" << CUDA_LAB_HOST_VERSION << ", arch=" << CUDA_LAB_ARCHITECTURES
              << "\nCUB version encoding=" << cuda_lab::reduction::cub_version()
              << "; float input/output/accumulator; geometry chosen by library.\n"
              << "\nTiming: complete overwrite-sum operation; resident input. Atomic includes reset; non-atomic variants write directly.\n"
                 "Variant order alternates forward/reverse; with 3+ variants rotate the starting point every 2 iterations.\n"
                 "Effective GB/s is n*sizeof(float)/median time, not measured DRAM traffic.\n";
    cuda_lab::CudaStream stream;
    cuda_lab::CudaEvent start, stop;
    for (const auto n : options.sizes) {
        std::vector<float> input(n);
        std::mt19937 random(options.seed);
        // Avoid the previous validation fixture's coarse 1/8192 lattice.
        for (auto& value : input)
            value = static_cast<float>((static_cast<double>(random()) + 0.5) * 0x1p-31 - 1.0);
        const auto reference = cuda_lab::reduction::reference_fp64(input.data(), n);
        std::vector<Measurement> measurements;
        for (const auto& name : options.variants) {
            measurements.push_back(implementation(name));
            // Check each addition graph's error-model domain before timing.
            (void)measurements.back().compare(0, reference, options.threads);
        }
        cuda_lab::DeviceBuffer<float> device_input(n), output(1);
        const bool uses_workspace = std::find(options.variants.begin(), options.variants.end(),
                                               "two_stage") != options.variants.end();
        const unsigned blocks = uses_workspace ? cuda_lab::reduction::two_stage_blocks(n, options.threads) : 0;
        std::unique_ptr<cuda_lab::DeviceBuffer<float>> workspace;
        if (uses_workspace) workspace = std::make_unique<cuda_lab::DeviceBuffer<float>>(blocks);
        std::unique_ptr<cuda_lab::reduction::CubSumPlan> cub_plan;
        std::unique_ptr<cuda_lab::DeviceBuffer<unsigned char>> cub_workspace;
        if (std::find(options.variants.begin(), options.variants.end(), "cub") != options.variants.end()) {
            cub_plan = std::make_unique<cuda_lab::reduction::CubSumPlan>(
                device_input.data(), output.data(), n, stream.get());
            cub_workspace = std::make_unique<cuda_lab::DeviceBuffer<unsigned char>>(cub_plan->workspace_bytes());
        }
        CUDA_CHECK(cudaMemcpyAsync(device_input.data(), input.data(), n * sizeof(float),
                                   cudaMemcpyHostToDevice, stream.get()));
        auto launch = [&](const Measurement& measurement) {
            if (measurement.name == "cub")
                cub_plan->run(cub_workspace->data(), cub_plan->workspace_bytes());
            else if (measurement.name == "two_stage")
                cuda_lab::reduction::sum_two_stage(device_input.data(), output.data(), n,
                    workspace->data(), blocks, options.threads, stream.get());
            else
                measurement.launch(device_input.data(), output.data(), n, options.threads, stream.get());
        };
        auto poison = [&](const Measurement& measurement) {
            CUDA_CHECK(cudaMemsetAsync(output.data(), 0xff, sizeof(float), stream.get()));
            if (measurement.name == "two_stage")
                CUDA_CHECK(cudaMemsetAsync(workspace->data(), 0xff, blocks * sizeof(float), stream.get()));
            if (measurement.name == "cub")
                CUDA_CHECK(cudaMemsetAsync(cub_workspace->data(), 0xff, cub_plan->workspace_bytes(), stream.get()));
        };
        auto verify = [&](const Measurement& measurement, float& result) {
            CUDA_CHECK(cudaMemcpyAsync(&result, output.data(), sizeof(result),
                                       cudaMemcpyDeviceToHost, stream.get()));
            CUDA_CHECK(cudaStreamSynchronize(stream.get()));
            return measurement.compare(result, reference, options.threads);
        };
        float result = 0;
        for (const auto& measurement : measurements) {
            poison(measurement);
            launch(measurement);
            if (!verify(measurement, result).passed)
                throw std::runtime_error("Pre-timing correctness failure: " + measurement.name +
                                         ", n=" + std::to_string(n));
            for (unsigned i = 0; i < options.warmup; ++i) launch(measurement);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.get()));

        for (unsigned i = 0; i < options.iterations; ++i) {
            for (std::size_t position = 0; position < measurements.size(); ++position) {
                const auto rotation = measurements.size() > 2 ? (i / 2) % measurements.size() : 0;
                const auto direction = i % 2 ? measurements.size() - 1 - position : position;
                const auto index = (rotation + direction) % measurements.size();
                auto& measurement = measurements[index];
                // Sentinel and validation transfers are outside the timed interval.
                poison(measurement);
                CUDA_CHECK(cudaEventRecord(start.get(), stream.get()));
                launch(measurement);
                CUDA_CHECK(cudaEventRecord(stop.get(), stream.get()));
                CUDA_CHECK(cudaEventSynchronize(stop.get()));
                float ms = 0;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
                if (!(ms > 0) || !std::isfinite(ms))
                    throw std::runtime_error("Invalid CUDA event duration");
                const auto comparison = verify(measurement, result);
                const bool accuracy_target = cuda_lab::reduction::compare_cub(
                    result, reference, options.threads).passed;
                raw << measurement.name << ',' << n << ','
                    << (measurement.name == "cub" ? "auto" : std::to_string(options.threads)) << ',' << options.seed << ','
                    << i << ',' << i * measurements.size() + position << ',' << ms << ','
                    << result << ',' << reference.sum << ','
                    << comparison.absolute_error << ',' << comparison.relative_error << ','
                    << comparison.absolute_bound << ',' << comparison.bitwise_equal_to_rounded_reference
                    << ',' << (comparison.passed ? "PASS" : "FAIL") << ','
                    << (measurement.name == "cub" ? "two_stage_accuracy_target" : "graph_forward_bound") << ',';
                raw << options.threads << ',' << (accuracy_target ? "PASS" : "FAIL") << '\n';
                measurement.times.push_back(ms);
                measurement.passed = measurement.passed && comparison.passed;
                measurement.accuracy_target_passed = measurement.accuracy_target_passed && accuracy_target;
                measurement.max_absolute = std::max(measurement.max_absolute, comparison.absolute_error);
                measurement.max_relative = std::max(measurement.max_relative, comparison.relative_error);
                measurement.bound = comparison.absolute_bound;
                measurement.bitwise_matches += comparison.bitwise_equal_to_rounded_reference;
            }
        }
        double baseline_median = 0, cub_median = 0;
        bool cub_accuracy_target_passed = false;
        for (auto& measurement : measurements) {
            std::sort(measurement.times.begin(), measurement.times.end());
            if (measurement.name == "atomic_block") baseline_median = quantile(measurement.times, 0.5);
            if (measurement.name == "cub") {
                cub_median = quantile(measurement.times, 0.5);
                cub_accuracy_target_passed = measurement.accuracy_target_passed && measurement.passed;
            }
        }
        bool all_passed = true;
        for (const auto& measurement : measurements) {
            const auto& times = measurement.times;
            const double median = quantile(times, 0.5), q1 = quantile(times, 0.25), q3 = quantile(times, 0.75);
            const double gbps = static_cast<double>(n) * sizeof(float) / (median * 1.0e6);
            summary << measurement.name << ',' << n << ','
                    << (measurement.name == "cub" ? "auto" : std::to_string(options.threads)) << ',' << options.seed << ','
                    << options.warmup << ',' << options.iterations << ',' << measurement.scope << ','
                    << median << ',' << q1 << ',' << q3 << ',' << q3 - q1 << ','
                    << times.front() << ',' << times.back() << ',' << gbps << ',';
            if (baseline_median > 0) summary << baseline_median / median;
            summary << ',' << measurement.max_absolute << ',' << measurement.max_relative << ','
                    << measurement.bound << ',' << measurement.bitwise_matches
                    << ',' << (measurement.passed ? "PASS" : "FAIL") << ',';
            if (measurement.name != "cub") summary << (measurement.name == "two_stage" ? blocks : 1);
            summary << ',' << (measurement.name == "cub" ? cub_plan->workspace_bytes() :
                               (measurement.name == "two_stage" ? blocks * sizeof(float) : 0)) << ',';
            if (cub_median > 0 && cub_accuracy_target_passed && measurement.accuracy_target_passed && measurement.passed)
                summary << 100.0 * cub_median / median;
            summary << ',' << (measurement.name == "cub" ? "two_stage_accuracy_target" : "graph_forward_bound") << ',';
            summary << options.threads << ',' << (measurement.accuracy_target_passed ? "PASS" : "FAIL") << '\n';
            raw.flush();
            summary.flush();
            std::cout << std::setprecision(7) << "variant=" << measurement.name
                      << " n=" << n << " median_ms=" << median
                      << " IQR_ms=" << q3 - q1 << " min_ms=" << times.front()
                      << " max_ms=" << times.back() << " effective_input_GB/s=" << gbps
                      << " correctness=" << (measurement.passed ? "PASS" : "FAIL") << std::endl;
            all_passed = all_passed && measurement.passed;
        }
        if (!all_passed) throw std::runtime_error("Timed output failed validation; retain failed session");
        device_input.release();
        output.release();
        if (workspace) workspace->release();
        if (cub_workspace) cub_workspace->release();
    }
    start.close();
    stop.close();
    stream.close();
}

}  // namespace

int main(int argc, char** argv) {
    try { run(parse(argc, argv)); }
    catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
