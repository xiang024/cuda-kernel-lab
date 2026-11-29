# Final measured resume summary

- Built a CUDA C++17 FP32 GEMM library with 19 selectable configurations,
  including coalescing controls, shared/register tiling, float4 loads,
  shared-memory layout experiments, warp tiling, and software double buffering.
- Measured a median 7.98x speedup over naive CUDA and median 72.18% of cuBLAS
  FP32 pedantic throughput across five independent continuous-run 4096-cubed
  audit sessions; the observed ratio range was 63.19%-93.87%.
- Hardened full-output numerical validation using FP64 references, input-dependent
  FP32 rounding bounds, alignment-preserving guards and 29 fault-injection
  regressions; passed four CTest entries and memcheck/racecheck/synccheck.

The original single-session result was 9.03x naive and 81.92% of cuBLAS pedantic
(8.485 TFLOPS). Keep it qualified as that experiment. Do not claim stable 80%+
performance. The 16-byte-prefix interleaved diagnostic cohort measured 72.04%
(69.33%-72.38%); the corrected 256-byte interleaved cohort measured 66.42%
(63.87%-68.73%). Timing policy and laptop conditions matter.

Strict FP32, default library math and explicit TF32 controls are separate audit
comparisons. TF32 accuracy failures are retained; TF32 is not the same-precision
resume denominator. Nsight hardware counters remain inaccessible, so no measured
bank-conflict rate, achieved occupancy or warp-stall analysis is claimed.

The new 4096 correctness-only check used all FP64 device-reference entries plus
128 CPU oracle checks; ordinary correctness tests use full independent FP64 CPU
references. Historical CPU-sampled metrics are not retroactively full references.
Finalization ran no new performance benchmarks.

Evidence: [audit](phase2_performance_audit.md), [validation v2](validation_v2.md),
[original timing tables](gemm_optimization_results.md).
