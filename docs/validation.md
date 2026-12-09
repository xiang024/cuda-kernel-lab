# Numerical Validation & Memory-Safety Methodology

Both GEMM and reduction are validated against independent **FP64 references** using deterministic IEEE-754 forward-error bounds rather than arbitrary ad-hoc tolerances.

## 1. FP32 GEMM Forward-Error Model

For each output element $C_{ij} = \sum_{p=0}^{K-1} A_{ip} B_{pj}$, let the FP64 reference dot product be $\hat{R}_{ij}$ and the FP64 absolute product sum be $\hat{S}_{ij} = \sum_{p=0}^{K-1} |A_{ip} B_{pj}|$. Using standard deterministic rounding analysis ($\gamma_n = \frac{nu}{1 - nu}$, Higham & Mary 2019):

$$u_{32} = 2^{-24}, \quad u_{64} = 2^{-53}$$
$$q_{32} = 2K u_{32}, \quad q_{64} = 2K u_{64}, \quad \gamma_{32} = \frac{q_{32}}{1 - q_{32}}, \quad \gamma_{64} = \frac{q_{64}}{1 - q_{64}}$$
$$S_{\text{upper}} = \frac{\hat{S}_{ij}}{1 - \gamma_{64}}, \quad B_{ij} = (\gamma_{32} + \gamma_{64}) S_{\text{upper}} + \frac{2K \cdot \text{denorm\_min}_{32}}{1 - q_{32}}$$

Every single element of the output matrix must satisfy:

$$|C^{\text{fp32}}_{ij} - \hat{R}_{ij}| \le B_{ij}$$

In addition, the whole matrix must satisfy a relative Frobenius norm threshold $\min(10^{-4}, \|B\|_F / \|\hat{R}\|_F)$. Crucially, **the Frobenius norm never overrides a per-element failure**.

### Why Full-Output Elementwise Bounds Matter

An earlier prototype validator used 128 sampled CPU entries plus a broad GPU-to-GPU bound. Constructing an analytic matrix ($A = B = 1/64$, $K = 4096 \Rightarrow C_{ij} = 1$) and corrupting a single unsampled entry to `1.1` showed that the relative Frobenius error ($9.77 \times 10^{-5}$) still passed `< 1e-4` while the single-entry error slipped past sampling.

The current validator (`fp32_forward_v2_full`, [gemm_validation.cpp](../src/gemm_validation.cpp)) eliminates that gap:
- **Ordinary tests**: Compute the full $M \times N$ FP64 reference and $\hat{S}_{ij}$ on CPU (`-ffp-contract=off`).
- **Large matrices (e.g., 4096³)**: Compute all $16.7\text{M}$ FP64 reference entries and $\hat{S}_{ij}$ using an unoptimized, validation-only FP64 device oracle ([gemm_reference.cu](../src/gemm_reference.cu)), cross-checked at 128 points (including corners) against an independent CPU FP64 computation.
- **No mutual self-validation**: GPU-to-GPU cross-checks require both outputs to independently pass the FP64 reference, and report `bitwise_mismatches` separately from numerical equality (distinguishing `+0.0f` vs. `-0.0f`).

## 2. Reduction Error Budgets

The reduction validator ([reduction_cpu.cpp](../src/reduction_cpu.cpp)) accumulates the full input in FP64 (`-ffp-contract=off`) alongside $\sum |x_i|$ and derives graph-depth-dependent FP32 forward bounds (accounting for serial vs. tree summation depth and underflow). In addition, a common application-level accuracy target is enforced when comparing custom kernels against CUB.

## 3. Sentinels, Guard Canaries & Alignment

To catch missing writes, stale results from prior runs, and out-of-bounds stores without disturbing vectorization alignment:

- **NaN output poisoning**: Output buffers are filled with `0xff` bytes (NaN) before each correctness launch.
- **256-byte guard regions** (`GuardedDeviceBuffer` in [gemm_test_utils.cuh](../include/gemm_test_utils.cuh)): Reserves 64 floats (256 bytes) before and after each buffer filled with exact `0xa5a5a5a5` bit canaries, preserving `cudaMalloc`'s 256-byte alignment.
- **Explicit misalignment tests**: Dedicated tests offset pointers by `+1` float to verify the `scalar_fallback` path and guard integrity.

## 4. Fault-Injection & Sanitizer Coverage

### GEMM Verification Summary ([logs](../results/gemm/phase2_finalization/validation_v2/))

| Suite | Result |
| --- | --- |
| CTest (`cuda_smoke_test`, `gemm_test`, `gemm_optimized_test`, `gemm_validation_regression`) | **4 / 4 PASS** |
| All 19 CUDA kernels vs. full FP64 CPU reference | **399 / 399 comparisons PASS** |
| Fault-injection regressions (local error, NaN/Inf, stale output, missing store, guard overwrite, signed zero) | **29 / 29 PASS** |
| Untimed 4096³ full-output check (all 20 implementations, 16,777,216 FP64 entries) | **20 / 20 PASS** (0 bitwise mismatches vs. cuBLAS Pedantic; max abs err `4.04e-4`, rel Frobenius `1.15e-6`) |
| Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`) | **0 errors, 0 leaks, 0 race hazards** |

### Reduction Verification Summary ([summary.json](../results/reduction/validation/20261202T193959_202945Z/summary.json))

| Suite | Result |
| --- | --- |
| CTest (5 registered variant suites) | **5 / 5 PASS** |
| Direct numerical suite across all 5 variants | **677 / 677 comparisons PASS** (573 bitwise matches to rounded FP64) |
| Compute Sanitizer (`memcheck`, `initcheck`, `racecheck`, `synccheck` × 5 variants) | **20 / 20 runs PASS** (0 errors, 0 leaks, 0 race warnings) |
