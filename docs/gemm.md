# FP32 CUDA GEMM: Design, Optimization & Benchmarks

This module implements row-major single-precision matrix multiplication ($C = A \times B$, $\alpha = 1, \beta = 0$) across **19 selectable CUDA kernels** plus a persistent cuBLAS baseline (`CUBLAS_COMPUTE_32F_PEDANTIC`, TF32 disabled).

All launchers are asynchronous on a caller-supplied `cudaStream_t`, validate grid limits before narrowing, handle arbitrary non-divisible dimensions cleanly, and keep all `__syncthreads()` barriers block-uniform.

## 1. Optimization Progression

| Stage | Variants | Tile `(BM×BN×BK)` | Thread Tile | Key Mechanism |
| --- | --- | --- | --- | --- |
| Baseline | `naive` | `16×16×—` | `1×1` | 1 output per thread, direct global memory loads |
| Access control | `strided`, `coalesced` | `8×32×—` | `1×1` | Identical 256-thread tile; isolates coalesced vs. strided warp mapping |
| Shared tiling | `shared16`, `shared32` | `16×16×16`, `32×32×32` | `1×1` | Cooperative tile load into shared memory + 2 barriers per K-tile |
| 1D register tiling | `reg1d32`, `reg1d64` | `64×32×8`, `64×64×8` | `8×1` | Reuses each loaded B value across 8 output rows in registers |
| 2D register tiling | `reg2d64`, `reg2d128` | `64×64×16`, `128×128×16` | `8×4`, `8×8` | Outer-product accumulation in `TM×TN` FP32 register accumulators |
| Vectorized loads | `vector64`, `vector128` | `64×64×16`, `128×128×16` | `8×4`, `8×8` | 128-bit `float4` global loads with automatic scalar fallback |
| Shared layout | `bank64`, `bank128` | `64×64×16`, `128×128×16` | `8×4`, `8×8` | Transposes `A` tile in shared memory to `[BK][BM+1]` with +1 padding |
| Warp tiling | `warp64`, `warp128` | `64×128×16`, `128×128×16` | `8×4`, `16×4` | Explicit `WM×WN` per-warp output regions (`4×8` lane grid) |
| Software prefetch | `double128` | `128×128×16` | `16×4` | Double-buffered shared memory (`2×` buffers) with register prefetch |
| Tile tuning | `bank128_k8`, `bank128_k32`, `bank64x128` | `128×128×{8,32}`, `64×128×16` | `8×8`, `4×8` | Sweeps `BK` depth and rectangular block shape on the `bank` layout |
| Library baseline | `cublas` | — | — | `cublasGemmEx` (`C^T = B^T A^T`), `CUBLAS_COMPUTE_32F_PEDANTIC` |

### Key Implementation Details

- **Row-major to cuBLAS without copies**: Since row-major $C = AB$ is identical in memory to column-major $C^T = B^T A^T$, `CublasGemm` calls `cublasGemmEx` with swapped operands `(B, A)` and dimensions `(N, M, K)`, zero copies and zero transposes.
- **Safe `float4` fallback**: Vectorized kernels dispatch the `float4` path only when `A` and `B` are 16-byte aligned and `K % 4 == 0 && N % 4 == 0`; otherwise they transparently dispatch the scalar instantiation with identical tiling and report `scalar_fallback` in benchmark CSVs.
- **Shared memory layout (`bank*`)**: Transposing `A` during the cooperative load into `sa[BK][BM + 1]` makes the output-row dimension contiguous for register fragment loads and shifts stride-32 bank alignments.

## 2. Static Compiler Resource Usage (`sm_120`, NVCC 13.0)

Extracted via `cuobjdump --dump-resource-usage` (saved in [compiler_resources.txt](../results/gemm/phase2/compiler_resources.txt)):

| Kernel | Threads / Block | Registers / Thread | Shared Memory (B) | Local / Stack Spill |
| --- | ---: | ---: | ---: | ---: |
| `naive` | 256 | 38 | 0 | 0 |
| `shared16` / `shared32` | 256 / 1024 | 40 / 38 | 3,072 / 9,216 | 0 |
| `reg1d64` | 512 | 56 | 5,120 | 0 |
| `reg2d64` / `bank64` | 128 | 80 / 72 | 9,216 / 9,280 | 0 |
| `reg2d128` / `bank128` | 256 | 123 / 108 | 17,408 / 17,472 | 0 |
| `warp128` | 256 | 94 | 17,472 | 0 |
| `double128` | 256 | 115 | 33,920 | 0 |
| `bank128_k32` | 256 | 128 | 33,920 | 0 |

Notice that zero kernels spill registers to local memory (`STACK:0`, `LOCAL:0`). `bank128_k32` doubles the K-tile depth relative to `bank128` (`BK=32` vs. `16`), halving the number of outer-loop `__syncthreads()` barriers at the cost of higher register (128) and shared-memory (33.9 KB) footprint.

## 3. Benchmark Results (RTX 5070 Ti Laptop GPU)

All timings use CUDA events on a non-default stream (10 warm-ups, 30 timed iterations; allocation, transfers, and FP64 verification are outside the timed interval). Raw data is stored in [all_variants.csv](../results/gemm/phase2/session_final/all_variants.csv).

### 4096 × 4096 × 4096 Progression

| Kernel | Median (ms) | IQR (ms) | TFLOPS | Speedup vs. Naive | vs. cuBLAS FP32 | Path |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `strided` | 281.627 | 7.843 | 0.488 | 0.52× | 4.71% | scalar |
| `naive` | 146.306 | 3.170 | 0.939 | 1.00× | 9.07% | scalar |
| `coalesced` | 157.547 | 6.525 | 0.872 | 0.93× | 8.42% | scalar |
| `shared16` | 107.971 | 1.511 | 1.273 | 1.36× | 12.29% | scalar |
| `shared32` | 90.006 | 3.016 | 1.527 | 1.63× | 14.74% | scalar |
| `reg1d32` | 42.716 | 1.879 | 3.218 | 3.43× | 31.06% | scalar |
| `reg1d64` | 37.018 | 1.643 | 3.713 | 3.95× | 35.84% | scalar |
| `reg2d64` | 26.962 | 3.315 | 5.097 | 5.43× | 49.21% | scalar |
| `reg2d128` | 19.244 | 0.544 | 7.142 | 7.60× | 68.95% | scalar |
| `vector128` | 18.066 | 0.564 | 7.607 | 8.10× | 73.45% | float4 |
| `bank128` | 18.134 | 0.592 | 7.579 | 8.07× | 73.17% | float4 |
| `warp128` | 23.177 | 0.751 | 5.930 | 6.31× | 57.25% | float4 |
| `double128` | 19.654 | 6.504 | 6.993 | 7.44× | 67.51% | float4 |
| `bank128_k8` | 18.181 | 0.872 | 7.560 | 8.05× | 72.98% | float4 |
| **`bank128_k32`** | **16.197** | **1.123** | **8.485** | **9.03×** | **81.92%** | float4 |
| `cublas` (FP32 Pedantic) | 13.269 | 0.621 | 10.358 | 11.03× | 100.00% | library |

![Square GEMM throughput scaling](../results/gemm/phase2/session_final/charts/square_throughput.svg)

![4096x4096x4096 latency and IQR across all variants](../results/gemm/phase2/session_final/charts/latency_4096.svg)

### Takeaways from Slower Variants

- **`double128` vs. `bank128_k32`**: `double128` uses register-staged software prefetch rather than hardware `cp.async`, and doubles shared memory to 33.9 KB while using the slower `warp128` fragment mapping (`16×4` per lane). In contrast, `bank128_k32` spends the same 33.9 KB shared-memory budget on a deeper `BK=32` K-tile with an `8×8` square register tile, yielding higher arithmetic intensity per barrier and better throughput.
- **Small and rectangular shapes**: At `256³` and `512³`, `128×128` blocks under-utilize the GPU's SMs (`4` or `16` blocks total), so smaller `64×64` tiles (`bank64`, `vector64`) or `shared16` outperform `bank128_k32`.

## 4. Multi-Session Replication & Variance Analysis

To test whether the single-session 81.92% cuBLAS ratio at 4096³ was sensitive to execution order, alignment, or laptop thermal/clock scaling, a standalone benchmark harness (`audit/`) re-ran `bank128_k32`, `naive`, and multiple cuBLAS math modes across **5 independent fresh-process sessions** per schedule:

| Replication Cohort (5 sessions each) | Median vs. cuBLAS FP32 | Observed Range | Schedule & Conditions |
| --- | ---: | ---: | --- |
| Consecutive replay | **72.18%** | 63.19% – 93.87% | 256-byte aligned; consecutive warm-up + 30 timed runs per mode |
| Interleaved (256-byte aligned) | **66.42%** | 63.87% – 68.73% | 256-byte aligned; per-round interleaving and output poisoning |
| Interleaved (16-byte guard prefix) | 72.04% | 69.33% – 72.38% | Diagnostic cohort showing alignment sensitivity of guard prefix |

![Multi-session replication cohort comparison](../results/gemm/phase2_audit/comparison/cohort_ratios.svg)

Key observations:
- The initial 81.92% ratio is attainable (2 of 5 consecutive sessions reached 87.44% and 93.87%), but **72.18%** is the more representative median under uncontrolled laptop power/clock scaling.
- Explicit **TF32** (`CUBLAS_COMPUTE_32F_FAST_TF32`) was measured separately and fails FP32 numerical tolerance criteria, confirming that `CUBLAS_COMPUTE_32F_PEDANTIC` is the proper same-precision baseline.

## 5. Current Limitations & Next Steps

- **Hardware counters**: Nsight Compute (`ncu`) counter access returned `ERR_NVGPUCTRPERM` under default non-admin driver permissions, so bank-conflict rates, achieved occupancy, and warp stall breakdowns have not yet been measured directly. Enabling counter access and adding a Roofline + `ncu` breakdown is the next planned milestone.
- **Store vectorization & async copy**: Output writes to `C` are currently scalar, and double buffering does not yet use `cp.async` or Tensor Core instructions (`wmma`/`mma.sync`).
