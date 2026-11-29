# cuda-kernel-lab
High-performance CUDA kernels, GPU optimization and memory-efficient attention on NVIDIA Blackwell.

An independent HPC learning project focused on numerical correctness, modular
CUDA C++ kernels, progressive optimization, and reproducible performance analysis.
Phases 0 and 1 are implemented: environment validation, vector addition smoke
tests, and an FP32 GEMM foundation with CPU, naive CUDA, and cuBLAS implementations.
The roadmap and development rules are in [AGENTS.md](AGENTS.md).

## Requirements

- CMake 3.24 or newer, a C++17 host compiler, and a CUDA C++17 compiler.
- A CUDA toolkit supporting the selected GPU (CUDA 13.0 on this machine),
  including cuBLAS headers and libraries.
- An accessible NVIDIA GPU and compatible driver for runtime tests.
- Compute Sanitizer for memory validation.

The default CUDA architecture is `120` for the RTX 5070 Ti Laptop GPU.
CMake verifies that the cuBLAS header and a library symbol compile and link;
the smoke test itself uses the CUDA runtime and does not perform cuBLAS operations.

## Build and validate

Run from the repository root. These commands use the locally verified toolkit
path and also work when its `bin` directory is absent from `PATH`.

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
./build/cuda_smoke_test
ctest --test-dir build --output-on-failure
/usr/local/cuda-13.0/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 \
  ./build/cuda_smoke_test
```

Override the architecture at configuration time with
`-DCMAKE_CUDA_ARCHITECTURES=120-real`, for example, or select another architecture
supported by both the toolkit and the target GPU. `120` emits native `sm_120`
code and `compute_120` PTX; `120-real` requests native code only.
Both C++ and CUDA use the C++17 standard with extensions disabled.

GPU execution requires device access. In the development sandbox, compilation
worked but GPU execution failed; the smoke test, CTest, and memcheck passed
when executed outside that sandbox with permission.

## Smoke test

`tests/cuda_smoke_test.cu` computes `c[i] = a[i] + b[i]` on the GPU and compares
every element with a CPU reference. It uses 256 threads per block and guards
the last partial block with `index < count`. Lengths `1`, `255`, `256`, `257`,
and `1000003` cover a minimal input, a full block, and partial blocks.

Inputs use `std::mt19937` with seed `2026` and bounded binary fractions. Their
sums are exactly representable in FP32, so verification requires zero error
and rejects non-finite outputs. This checks FP32 addition and indexing; it is
not a broad numerical accuracy study.

Host vectors and device buffers own their memory. All CUDA API operations,
launch errors, asynchronous execution errors, and normal-path frees are checked.
Exception cleanup also attempts to release allocations and reports free errors.

No performance measurements are reported in Phase 0. Future GPU benchmarks will
use CUDA events and report kernel time separately from transfer time, as
implemented by the Phase 1 benchmark below.
See [docs/environment.md](docs/environment.md) for verified hardware, tools,
actual validation results, limitations, and implementation decisions.

## GEMM foundation (Phase 1)

The public interface is in `include/gemm.hpp`. All matrices are contiguous
row-major FP32, with positive, validated dimensions. The CPU reference multiplies
and accumulates in FP64, then rounds each output to FP32. The naive CUDA kernel
uses 16x16 blocks and FP32 fused multiply-add. The persistent cuBLAS wrapper
uses `CUBLAS_COMPUTE_32F_PEDANTIC` with pedantic math mode to exclude TF32.
Both GPU entry points are asynchronous and support a caller-owned stream.

```bash
./build/gemm_test
ctest --test-dir build --output-on-failure
/usr/local/cuda-13.0/bin/compute-sanitizer \
  --tool memcheck --leak-check full --error-exitcode 1 ./build/gemm_test

# Default suite: square sizes 256,512,1024,2048,4096 and M=257,N=509,K=131.
# This overwrites the selected CSV; use another filename to keep the saved run.
./build/gemm_benchmark --warmup 5 --iterations 20 \
  --csv results/gemm/my_baseline.csv

# Custom rectangular case:
./build/gemm_benchmark --m 127 --n 129 --k 131 \
  --warmup 5 --iterations 20 --csv results/gemm/my_rectangular.csv
./build/gemm_benchmark --help
```

CTest includes the original smoke test and GEMM correctness tests. Benchmark
timings use CUDA events, exclude allocation/transfers/reference work, and report
median, interquartile range (IQR), and GFLOPS. Both implementations receive the
same deterministic inputs. Large benchmarks use 128 independent CPU output
samples and a complete GPU-to-GPU comparison; their CPU error metrics describe
the sampled entries, not a full CPU matrix reference.

See [docs/gemm_baseline.md](docs/gemm_baseline.md) for the mathematics, tolerance
policy, exact measured results, environment conditions, and limitations.
The actual saved run is [results/gemm/phase1_baseline.csv](results/gemm/phase1_baseline.csv).
No Phase 2 optimizations are implemented.
