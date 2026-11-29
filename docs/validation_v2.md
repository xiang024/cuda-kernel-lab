# Phase 2 finalization: full-output validation v2

Method identifier: `fp32_forward_v2_full`. This finalization changes validation
and documentation, not optimized GEMM kernels or their performance tuning.
No performance benchmark was run. Historical Phase 1, Phase 2 and audit results
remain byte-for-byte unchanged and keep their original verification scopes.

## Confirmed defect and the revised acceptance rule

The old validator could accept a local finite error outside its CPU sample mask:
the audit's exact case A=B=1/64, K=4096 has C=1 everywhere, but changing one
unsampled entry to 1.1 passed both the sampled CPU check and the overly broad
GPU cross-check. A small whole-matrix norm error did not justify that local error.

V2 requires a complete M*N reference with one FP64 value and one absolute product
sum per output. Partial/mismatched references throw instead of producing PASS.
There is no output-acceptance index mask. Every output is checked elementwise,
including all NaN/Inf sentinels; a failed entry cannot be rescued by the Frobenius
norm. Both arrays in a GPU-to-GPU comparison must independently pass the full
FP64 reference, so two matching wrong arrays cannot certify one another.

## Deterministic FP32 rounding model

For each output, let `S = sum_p |A_ip * B_pj|`. Denote the computed FP64
magnitude sum by S_hat and the FP64 reference dot product by R_hat. Define:

```text
u32 = 2^-24, u64 = 2^-53
q32 = 2*K*u32, q64 = 2*K*u64
g32 = q32/(1-q32), g64 = q64/(1-q64)
S_upper = S_hat/(1-g64)
B_ij = (g32+g64)*S_upper + 2*K*denorm_min_fp32/(1-q32)
```

Require `abs(C_fp32_ij - R_hat_ij) <= B_ij` for **every** element. The 2*K count
conservatively covers separately rounded products and additions; FP32 FMA uses
fewer rounding steps. Each finite FP32 operand and its product are exactly
representable in FP64; reference summation error is still included through g64.
The positive magnitude sum's FP64 error is accounted for in S_upper. A gradual-
underflow allowance is included rather than a fitted absolute floor. Bound
arithmetic uses long double and rounds outward on conversion to double.

The model uses the standard `gamma_n = n*u/(1-n*u)` deterministic error analysis;
see [Higham and Mary, rounding error analysis](https://epubs.siam.org/doi/10.1137/18M1226312).
The FMA rounding distinction is described in
[NVIDIA's floating-point guide](https://docs.nvidia.com/cuda/floating-point/index.html).
The assumptions are finite inputs, round-to-nearest arithmetic, no unexpected
reduced precision, and gradual underflow. Invalid magnitude sums and K with
2*K*u32 >= 1 are rejected. Non-finite outputs are rejected, including overflow.

No empirical safety factor is chosen from passing results. In the analytic
K=4096, S=1 fault fixture, the bound is approximately 4.8852e-4, so the 0.1
corruption is rejected. The old GPU bound was approximately 8.001954.

Relative Frobenius error remains an additional metric. Its acceptance threshold
is `min(1e-4, ||B||_F/||R_hat||_F)`. The existing 100 ppm quality requirement is
preserved, not relaxed. A zero reference norm requires zero output norm error.
This additional accuracy requirement can reject mathematically allowable
roundoff for highly ill-conditioned/scaled data; it is not a universal promise
that arbitrary FP32 inputs will meet 100 ppm accuracy.

## Independent references and complete coverage

Ordinary correctness tests use a complete independent FP64 CPU i,p,j oracle.
It retains all reference outputs in FP64, unlike v1's FP32-rounded CPU outputs.
The original public `gemm_cpu` implementation remains unchanged and is tested
with hand-computed examples as well.

For future large benchmarks and the untimed 4096 correctness check, a separate,
simple FP64 device oracle computes **all** reference values and magnitude sums.
It is validation-only, unoptimized, unselectable as a performance variant, and
outside every event interval. Its output buffers are poisoned and fully scanned.
An independent FP64 CPU calculation checks 128 oracle entries, including corners.
Tests also compare the complete device oracle with the complete CPU oracle for
aligned and irregular small cases. The CPU spots check the oracle; they are not
an acceptance mask for FP32 outputs. All M*N FP32 outputs are still compared.

This avoids requiring a cubic CPU GEMM for each large benchmark, at the cost of
two full M*N FP64 host arrays and an untimed FP64 device computation. It is not
an exhaustive CPU reference for the large cases, nor a formal proof that the
device oracle is correct at every untested dimension.

## Sentinels, stale outputs and alignment-preserving guards

GEMM correctness launches start with NaN-filled output regions. Missing writes
and no-op launches leave invalid values; stale finite values from prior inputs
are checked against a freshly constructed reference. No old successful output
is accepted as evidence that a new invocation completed.

`GuardedDeviceBuffer` reserves 64 floats (256 bytes) before the data and 64 after
it. Exact 0xa5a5a5a5 canary bits are checked, including NaN overwrites that an
`isnan`-only guard could miss. Normal pointers retain cudaMalloc's 256-byte
alignment. An extra one-float offset is used only by explicit misalignment
fallback tests. Input and output guards are checked. Guards are not reset between
repeated output poisonings, so an earlier guard overwrite cannot be hidden.

Future benchmark v2 clears outputs before warm-up/timed launches **outside**
start/stop events, and validates the final timed output against the complete
reference. The full reference computation also occurs outside timing. Clearing,
FP64 validation and guards can affect cache/thermal conditions; v2 timings must
not be presented as an identical replay of v1. No such timings were collected
during finalization. The correctness protocol does not externally verify every
intermediate timed result; the final timed result and each dedicated correctness
invocation are checked.

## Numerical equality versus bitwise identity

Historical full-output comparisons checked numerical tolerances. Where their
max absolute difference was zero, the evidence establishes numerical equality,
not bytewise equality: +0 and -0 have zero numeric difference but different bits.
Historical CSVs do not contain an output-bit mismatch count. The audit's SASS
identity check compared kernel instructions, not matrix output bits.

V2 GPU cross-checks separately expose `bitwise_comparison=true` and
`bitwise_mismatches`. Zero mismatches establishes bitwise identity for those
actual arrays; it is not a requirement that differently ordered correct GEMMs
must produce the same bits. Non-finites remain failures even if NaN payloads
match. Pure FP64-reference comparisons do not claim a bitwise FP32 comparison.

## Regression tests and actual revalidation

`gemm_validation_regression` passed 29 checks, including:

- A formerly unsampled 0.1 error whose Frobenius norm alone still passes.
- Multiple localized errors, NaN, +Inf, -Inf, and partial references/outputs.
- Finite stale outputs from prior inputs, a no-op following a valid result,
  and a GPU fixture deliberately omitting one store.
- Invalid bounds, independent FP64 multiplication and accumulation examples,
  and acceptance of an ordinary one-ULP difference within the derived budget.
- Exact prefix/suffix guard corruption detection, preserved alignment, and
  signed-zero tests separating numeric equality from bitwise equality.
- Complete CPU/device FP64 oracle agreement on aligned and irregular cases.

The local-error fixture uses 1024 squared outputs with analytic K=4096 truth,
so one 0.1 error has relative Frobenius error about 9.7656e-5. It is rejected
elementwise even though that norm is below 1e-4. The original 4096 fault case
remains reproducible in the separately archived legacy probe.

Actual Release validation:

| Check | Result |
| --- | --- |
| CTest | 4/4 passed |
| Phase 1 GEMM | 13 cases / 26 comparisons passed |
| All 19 CUDA configurations | 399 complete FP64 CPU comparisons passed |
| Validation regressions | 29 passed |
| Untimed 4096 correctness | 20 implementations passed, all 16777216 entries referenced |
| memcheck: smoke, Phase 1, optimized, regressions | 0 errors, 0 bytes leaked |
| racecheck: Phase 1, optimized, regressions | 0 hazards, 0 errors, 0 warnings |
| synccheck: Phase 1, optimized, regressions | 0 errors |

The new 4096 check explicitly recorded zero bitwise mismatches between every
CUDA implementation and the pedantic output. Its complete FP64-reference
maximum absolute error was 4.036004e-4 and relative Frobenius error 1.146655e-6;
these are full-reference metrics, not the older sampled/FP32-rounded metrics.
No actual kernel error was exposed, and no optimized kernel was changed.
The large check was outside sanitizer instrumentation; sanitizer runs exercised
aligned, tail, shared-memory, misaligned/fallback and reference-oracle paths in
the ordinary suites. No new performance scores were generated.

Logs are in [validation_v2](../results/gemm/phase2_finalization/validation_v2/).
Legacy snapshots in `audit/legacy_validation/` are linked only into
`original_validator_probe`, not production validation. Old result/log/CSV files
are preserved; their original PASS labels are not retroactively strengthened.

## Reproduction and result provenance

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/gemm_validation_regression --cpu-only
python3 scripts/validate_phase2.py --sanitizers --large \
  --output results/gemm/phase2_finalization/my_validation_v2
```

Choose a fresh output directory; the runner refuses to overwrite existing logs.
`gemm_large_validation` is correctness-only and uses no timing events or GFLOPS
reporting. Future benchmark CSVs add validation method, CPU coverage, full
element counts, element failures, bitwise mismatches and initialization policy.
Analysis derives tables/charts into a fresh output directory, never rewriting
the original canonical experimental tables automatically.

## Final performance wording and limits

The original 4096 experiment recorded 9.03x naive speedup and 81.92% of cuBLAS
FP32 pedantic. Five independent continuous sessions measured median speedup
7.98x and median paired ratio 72.18%, observed range 63.19%-93.87%. The initial
16-byte-prefix interleaved cohort measured 72.04% (69.33%-72.38%); corrected
256-byte interleaving measured 66.42% (63.87%-68.73%). All remain in the
[audit report](phase2_performance_audit.md), including unsuccessful attempts.
Stable 80% cuBLAS performance is not established.

Strict FP32/pedantic, standard non-FAST FP32, default library math and explicit
TF32 are distinct audit modes. TF32 accuracy failures remain recorded. Hardware
counters remain inaccessible: there are no measured bank-conflict, achieved
occupancy or warp-stall metrics. Compiler resource counts are not such counters.

Rounding bounds are conservative, especially for cancellation or large K. Errors
inside the legitimate numerical budget can pass; no tolerance-based validator
can distinguish every bit perturbation from permitted roundoff. Passing v2 is
not a proof of exact arithmetic, exhaustive CPU coverage for large cases, or
correctness of all untested dimensions/data scales. Phase 3 has not started.
