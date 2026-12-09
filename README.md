# cuda-kernel-lab

A C++17 / CUDA C++17 kernel library implementing progressive FP32 **GEMM** and **parallel reduction** optimizations on NVIDIA Blackwell (`sm_120`), paired with full-output FP64 numerical validation, fault-injection tests, and reproducible benchmarks against cuBLAS and CUB.

## Highlights

- **FP32 GEMM (19 selectable kernels)**: Progresses from naive and strided/coalesced access controls through shared-memory tiling, 1D/2D register tiling, `float4` vectorized loads with scalar fallback, shared-memory transpose + padding, warp tiling, and software double buffering.
  - **4096³ single-session sweep**: `bank128_k32` (`128×128×32`, `8×8` thread tile) reached **8.485 TFLOPS** (**9.03×** over naive, **81.92%** of cuBLAS FP32 Pedantic).
  - **5-session independent replication**: Median **7.98×** over naive and **72.18%** of cuBLAS FP32 Pedantic (range **63.19%–93.87%** across laptop thermal/clock variation).
- **FP32 Parallel Reduction (4 custom kernels + CUB)**: Progresses from single-block atomic reduction through non-power-of-two shared-memory tree, mask-safe warp shuffle (`__shfl_sync`), and grid-stride two-stage reduction with caller-owned workspace.
  - **~1 GiB inputs (268M elements, 3 sessions)**: `two_stage` reached **98.84%–99.05%** median throughput of `cub::DeviceReduce::Sum` (observed envelope **97.71%–99.17%**).
- **Rigorous Numerical Verification**:
  - Full-output FP64 references with per-element deterministic FP32 rounding bounds ($\gamma_k = \frac{2ku}{1 - 2ku}$ and $\sum |a_{ip} b_{pj}|$), plus a `1e-4` relative Frobenius check.
  - NaN output sentinels, 256-byte alignment-preserving guard canaries, **29 fault-injection regressions**, and zero findings across Compute Sanitizer (`memcheck`, `initcheck`, `racecheck`, `synccheck`).

## Hardware & Toolchain

| Component | Configuration |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU (`sm_120`, Blackwell) |
| CUDA / Compilers | CUDA 13.0 (`nvcc 13.0.88`), GCC 11.4, C++17 / CUDA C++17 |
| Libraries | cuBLAS (`CUBLAS_COMPUTE_32F_PEDANTIC`, TF32 disabled), CUB 3.0.1 |
| OS | Ubuntu 22.04.5 LTS, NVIDIA Driver 580.126.09 |

## Performance Summary

### FP32 GEMM

Best custom configuration per shape from the 19-variant sweep (10 warm-ups, 30 timed CUDA-event iterations per kernel; cuBLAS uses strict FP32 Pedantic math):

| M × N × K | Best Variant | Median (ms) | IQR (ms) | TFLOPS | vs. Naive | vs. cuBLAS FP32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 × 256 × 256 | `shared16` | 0.0186 | 0.0015 | 1.800 | 1.22× | 74.16% |
| 512 × 512 × 512 | `bank64` | 0.0495 | 0.0003 | 5.428 | 2.96× | 58.36% |
| 1024 × 1024 × 1024 | `vector64` | 0.2021 | 0.0080 | 10.626 | 6.86× | 73.01% |
| 2048 × 2048 × 2048 | `bank128` | 1.7941 | 0.1849 | 9.576 | 7.55× | 59.63% |
| 4096 × 4096 × 4096 | `bank128_k32` | 16.1973 | 1.1231 | 8.485 | 9.03× | 81.92% |
| 257 × 509 × 131 | `reg1d64` | 0.0122 | 0.0010 | 2.811 | 1.83× | 91.86% |
| 512 × 1024 × 256 | `bank64` | 0.0296 | 0.0009 | 9.074 | 5.15× | 110.44% |
| 1000 × 769 × 513 | `reg2d64` | 0.1087 | 0.0001 | 7.258 | 4.93× | 72.37% |

> Because laptop GPU clocks vary under sustained load, an independent 5-session replication (`audit/`) re-evaluated `bank128_k32` at 4096³ across consecutive and interleaved schedules, finding a median **72.18%** (consecutive) and **66.42%** (interleaved) of cuBLAS FP32 Pedantic. Full details are in [docs/gemm.md](docs/gemm.md).

![GEMM throughput relative to cuBLAS FP32 Pedantic](results/gemm/phase2/session_final/charts/cublas_percentage.svg)

### FP32 Parallel Reduction

Three independent sessions comparing `two_stage` against `cub::DeviceReduce::Sum` (10 warm-ups, 50 timed iterations per length):

| Input Size (elements) | Approx. Footprint | Ratio Median (vs. CUB) | Observed Range |
| ---: | ---: | ---: | ---: |
| 16,777,216 ± 1 | ~64 MiB | 96.18% – 102.44% | 94.69% – 107.54% |
| 67,108,864 ± 1 | ~256 MiB | 97.58% – 98.51% | 96.85% – 98.69% |
| 268,435,456 ± 1 | ~1 GiB | 98.84% – 99.05% | 97.71% – 99.17% |

![Two-stage reduction throughput relative to CUB](results/reduction/analysis/phase3_5_large_three_sessions/cub_ratio.svg)

## Build & Run

Requirements: CMake 3.24+, C++17 host compiler, CUDA Toolkit (with cuBLAS and CUB), and an NVIDIA GPU.

```bash
# Configure and build (override CMAKE_CUDA_ARCHITECTURES for non-sm_120 GPUs)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --parallel

# Run all unit and regression tests (GEMM + Reduction)
ctest --test-dir build --output-on-failure
```

### Benchmarking & Validation

```bash
# List all 19 GEMM kernels and benchmark a specific variant
./build/gemm_benchmark --list-kernels
./build/gemm_benchmark --kernels bank128_k32 --m 4096 --n 4096 --k 4096 \
  --warmup 10 --iterations 30 --csv build/gemm_4096.csv

# Full GEMM validation suite (CTest, 29 fault-injection tests, sanitizers, 4096^3 check)
python3 scripts/validate_phase2.py --sanitizers --large \
  --output results/gemm/local_validation

# Reduction benchmark (all 5 variants, or a targeted two-stage vs. CUB run)
python3 scripts/run_reduction.py --variants two_stage,cub
python3 scripts/validate_reduction.py
```

## Repository Structure

```text
include/      Public C++17/CUDA headers, RAII stream/event/buffer wrappers, validation APIs
src/          CPU FP64 oracles, 19 CUDA GEMM variants, 4 reduction kernels, cuBLAS/CUB wrappers
tests/        Correctness suites, guard/alignment tests, and 29 fault-injection regressions
benchmarks/   CUDA-event benchmark drivers for GEMM and reduction
scripts/      Reproducible benchmark, telemetry, chart export, and sanitizer runners
audit/        Standalone multi-session GEMM replication harness
results/      Canonical CSV summaries, compiler resource usage, validation logs, and SVG charts
docs/         Technical documentation:
              - docs/gemm.md        GEMM optimization stages, resource usage, and replication analysis
              - docs/reduction.md   Reduction kernel design and CUB throughput comparisons
              - docs/validation.md  FP64 error-bound derivation, guard canaries, and sanitizer coverage
```

## Roadmap

- [x] **GEMM**: 19 progressive FP32 variants, cuBLAS FP32 Pedantic baseline, full-output validation & multi-session audit
- [x] **Reduction**: 4 progressive FP32 kernels, CUB comparison, full sanitizer coverage
- [ ] **Profiling & Roofline**: Nsight Compute (`ncu`) hardware-counter analysis (SM/DRAM throughput, bank conflicts, warp stalls)
- [ ] **Online Softmax**: Numerically stable row-wise & fused online softmax benchmarked against PyTorch/cuDNN
- [ ] **Tensor Core / Mixed Precision**: FP16/BF16 GEMM (`wmma`/`mma.sync`) and memory-efficient attention
