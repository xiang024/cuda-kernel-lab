# Independent Phase 2 performance audit

> This audit describes the pre-hardening validator and preserved timing cohorts. The confirmed production weakness is now addressed by [validation v2](validation_v2.md). The old-validator probe uses an archived v1 implementation; none of the audit numbers below was overwritten or reclassified.

Audit date: 2026-11-29 (Europe/Paris). The original CUDA kernels, baseline wrapper,
benchmark framework, numerical validation and all pre-existing result files were
left unchanged. Every run's before/after SHA-256 manifest confirms this.

## Verdict

The original 81.92% observation is **attainable but not a reproducible typical
performance level**. In the closest independent replay of the original consecutive
measurement policy, 2/5 sessions exceeded it (87.44% and 93.87%), but the paired
ratio median was **72.18%**, range **63.19%-93.87%**. Naive speedup median was
**7.98x**, range **7.12x-9.00x**. A second, alignment-matched interleaved policy
measured a median **66.42%** (63.87%-68.73%).

No missing outputs, truncated K, wrong alpha/beta, stream timing bug, or unintended
reduced precision was found in the original bank128_k32 path. The original
81.92% and 9.03x arithmetic matches its recorded raw samples. This audit neither
establishes fabrication nor supports an unqualified stable 80%+ performance claim.
The ratio is sensitive to measurement policy, ordering and uncontrolled laptop
conditions; no single causal mechanism is inferred from the available evidence.

## Source audit

| Check | Finding |
| --- | --- |
| Output coverage | BM=BN=128, TM=TN=8, 256 threads. `rt=tid/16` covers 16 row groups; `rt*8+i` covers rows 0..127. `ct=tid%16`, `ct+16*j` covers columns 0..127 uniquely. Each block writes 16384 outputs. A 32x32 grid writes all 4096 squared outputs. |
| Full K | BK=32; 128 outer iterations times 32 inner FMA steps covers K=4096 exactly. Cooperative vector loads cover every A/B tile chunk; guarded scalar loads cover irregular shapes. |
| No skipped elements | Bounds tests occur only on loads/stores; all threads reach the two per-tile barriers. All valid output indices are covered bijectively. |
| Operation | Both paths implement row-major C=A*B, alpha=1, beta=0. The custom store replaces C rather than accumulating old C. |
| Identical inputs | The original benchmark transfers one A/B pair shared by every implementation. The audit uses fresh A/B per session, shared across modes, records fingerprints and verifies device input buffers remain unchanged. |
| Precision | Custom arithmetic is FP32 `fmaf`; float4 changes transport width, not precision. Original cuBLAS explicitly requests FP32 pedantic compute and math. |
| cuBLAS layout | Column-major C^T=B^T*A^T uses dimensions (N,M,K), no transpose operations, B first, leading dimensions (N,K,N). These are valid for square and rectangular inputs. |
| cuBLAS scalars/algorithm | Host alpha=1, beta=0, `CUBLAS_GEMM_DEFAULT`, persistent stream-bound handle. No handle construction/destruction occurs inside timing. |
| Event stream | Start event, kernel/library call, and stop event all use the same non-default stream. Original cuBLAS is bound to it. |
| Completion | Original warm-up stream synchronization and stop-event synchronization complete launches before timing queries/validation. Copies and subsequent stream synchronization complete validation transfers. |
| Timing exclusions | Allocation, H2D/D2H, CPU reference and handle/event creation are outside the original measured interval. No unit/FLOP-count conversion error was found. |
| NaN/Inf | The original validators explicitly reject non-finites; the independent corruption probe confirmed rejection. |
| Stale/local incorrect values | The original checks are insufficient to guarantee rejection: wide full-array entry bounds plus CPU sampling can accept local errors; timed iterations reuse a previously correct output without re-poisoning. |

The audit executable is separately compiled from the unchanged original CUDA
sources with equivalent Release, sm_120, line-info and C++17 settings. Comparing
encoded SASS instruction words against `build/gemm_benchmark` found identical
streams for naive (368 words) and the aligned bank128_k32 kernel (5744 words).
Evidence: [binary_identity.json](../results/gemm/phase2_audit/run_04/binary_identity.json)
and the accompanying SASS dumps. No kernel edits were made to influence speed.

## Demonstrated original validation weakness

The separate `original_validator_probe` constructs an analytic case
A=B=1/64 at 4096 cubed, so every correct C element is exactly 1. It changes one
unsampled output entry to 1.1 and passes that deliberately corrupted array to
the original validation functions:

- Original sampled CPU check: PASS (the changed entry is not sampled).
- Original complete GPU comparison: PASS, max absolute error 0.1, norm error
  2.441407e-5; the original entry bound is approximately 8.001954.
- NaN and Inf corruption: correctly rejected.

This is a synthetic fault-injection test, not a claim that the real kernel
produced 1.1. It shows the old PASS result alone is weaker evidence than an
elementwise accuracy check with a tighter independent budget. Likewise, a
no-op timed launch could retain the correct precheck output in the original
reuse scheme; no such no-op behavior was found in the actual kernel source.

Full log: [old_validator_probe.log](../results/gemm/phase2_audit/run_04/old_validator_probe.log).

## Independent benchmark and precision modes

`audit/audit_benchmark.cpp` implements its own CUDA event loop, resource owners,
deterministic input generator, FP64 i,p,j reference, elementwise error metrics,
and cuBLAS wrapper. It does not call the existing timing implementation,
`gemm_cpu`, `gemm_validation`, or original cuBLAS wrapper. The original shape
methods and CUDA launchers are the shared system under test.

| Mode | Explicit configuration |
| --- | --- |
| naive | Original naive FP32 launcher |
| bank128_k32 | Original registered 128x128x32, 8x8-per-thread FP32 launcher |
| cuBLAS pedantic | `CUBLAS_PEDANTIC_MATH` + `CUBLAS_COMPUTE_32F_PEDANTIC`, GemmEx |
| standard FP32, no TF32 | `CUBLAS_DEFAULT_MATH` + explicit `CUBLAS_COMPUTE_32F`, no FAST compute option, GemmEx |
| cuBLAS default | Fresh handle with untouched default math mode, `cublasSgemm` |
| TF32 diagnostic | `CUBLAS_TF32_TENSOR_OP_MATH` + `CUBLAS_COMPUTE_32F_FAST_TF32`, GemmEx |

Math modes were queried, and handle streams checked. The observed math enums
were 2 (pedantic), 0 (standard/default), and 3 (TF32). No process-wide
`NVIDIA_TF32_OVERRIDE` was set: an override of 0 would suppress the requested
TF32 diagnostic as well. Standard FP32 uses the explicit full-precision compute
type rather than a FAST conversion mode. NVIDIA documents the compute types
and override in the [CUDA 13.0 cuBLAS reference](https://docs.nvidia.com/cuda/archive/13.0.1/cublas/index.html#cublascomputetype-t).
Mode names describe requested API behavior, not a hardware-counter measurement
of the internally selected instruction family.

All use alpha=1, beta=0, the same A/B, and the same stream. Each has a separate
guarded output buffer. Outputs are poisoned with NaNs before correctness executions. The interleaved
cohorts additionally poison before every timed start event; the consecutive
cohort poisons before each warm-up block and then reuses resident outputs,
matching the original timing policy. Poisoning is outside event intervals. The final timed output is validated before a subsequent launch can
replace it, then a second fresh poisoned execution is also validated.

FP32 elementwise criteria are fixed at `2e-3+2e-5*abs(reference)`, with relative
Frobenius cap 1e-4. TF32 has a separately fixed diagnostic entry budget
`2e-2+2e-3*abs(reference)` and norm cap 2e-3. All non-finites fail. These audit
criteria are independent of, and do not modify, the project tolerances.
FP32 criteria are also reported for TF32 so reduced precision cannot be silently
described as an equivalent FP32 result. No threshold was loosened after failures.

Small dimensions (1,1,1), (2,3,4), (67,71,37), (129,132,35), (193,257,131)
use complete independent FP64 CPU references. The timed non-aligned rectangle
(513,769,257) also uses a complete independent CPU reference. The 1024/2048/4096
square cases use 256 independent CPU output samples, together with complete
GPU-to-pedantic comparisons of every output. Large matrices are therefore not
exhaustively CPU-referenced.

## All attempts and audit controls

There were **15 complete fresh-process sessions**, plus **5 initially aborted
attempts**. Nothing was discarded to select favorable sessions.

- `run_01`: five processes stopped before 4096 timing because the initial audit
  control flow treated the TF32 diagnostic entry-budget failure as fatal.
  Sessions retained 0,18,12,6,0 smaller-shape timing rows (36 total). Their exact
  logs and failed checks remain in the run directory. Only that control-flow
  policy changed: TF32 failures now remain FAIL while FP32 measurements proceed.
  No numerical threshold was loosened.
- `run_02`: five complete interleaved sessions. A 16-byte prefix guard preserved
  legal float4 alignment but shifted pointers away from the original 256-byte
  allocation alignment. This was an audit-harness performance confound, so the
  cohort is reported separately rather than used as the final matched replay.
- `run_03`: five complete interleaved sessions after increasing prefix guards
  to 256 bytes and asserting 256-byte alignment. All original kernels and audit
  tolerances remained unchanged. The alignment correction did not restore 80%.
- `run_04`: five complete 256-byte-aligned, consecutive-measurement sessions.
  Each mode gets ten back-to-back warm-up launches and a stream synchronization,
  followed by thirty event-timed resident-output launches. Block order varies
  between fresh processes. This is the closest independent replay of the old
  timing/cache-reuse policy, and it also prevents rejecting the old result merely
  because a stricter poisoned/interleaved harness changes cache conditions.

All complete sessions test 4096,1024,2048 square and (513,769,257). Shape order
rotates and input seeds change by process. Each mode uses identical A/B within
its session, and copied-back inputs remain unchanged. Each run records all raw
samples, median/IQR/min/max, precision, errors, seed/fingerprints, execution
order, device versions and telemetry. Warm-ups and timed counts are 10 and 30.
The advisory GPU lock prevents project-script overlap. No GPU settings,
profiling permissions, packages or drivers were changed.


## Stratified cohort comparison

| Cohort | Condition | Median ratio | Range | Sessions reaching original 81.92% |
| --- | --- | ---: | ---: | ---: |
| run_02 | 16-byte prefix; interleaved poisoning (alignment diagnostic) | 72.04% | 69.33-72.38% | 0/5 |
| run_03 | 256-byte alignment; interleaved poisoning | 66.42% | 63.87-68.73% | 0/5 |
| run_04 | 256-byte alignment; consecutive resident-output timing | 72.18% | 63.19-93.87% | 2/5 |

All 15 completed sessions pooled have a descriptive median 69.33%
and range 63.19%-93.87%. Pooling different conditions is not an
estimate of one homogeneous workload; the stratified results above are primary.
The initial aborted attempts have no 4096 latency and are not assigned invented
ratios. Their partial smaller-shape timings remain available under run_01.

![All audit cohorts](../results/gemm/phase2_audit/comparison/cohort_ratios.svg)

## Closest original-policy replication: run_04

The table includes bank IQR and its individual sample range; full min/max/IQR
for every mode and shape are in the linked complete tables.

| Session | Naive median ms | Bank median ms | Bank IQR ms | Bank min-max ms | Pedantic median ms | Bank/pedantic | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 145.939842 | 18.292463 | 0.873729 | 17.030497-19.278175 | 13.204144 | 72.18% | 7.978x |
| 2 | 143.496437 | 18.775072 | 3.967175 | 15.118656-27.406977 | 12.465968 | 66.40% | 7.643x |
| 3 | 144.333908 | 16.708496 | 0.649216 | 15.824032-18.834335 | 14.610128 | 87.44% | 8.638x |
| 4 | 143.403328 | 15.928944 | 1.467137 | 14.796128-19.763329 | 14.952672 | 93.87% | 9.003x |
| 5 | 141.499245 | 19.878495 | 5.715087 | 15.177632-24.933697 | 12.560400 | 63.19% | 7.118x |

Ratios are computed per session as `100*pedantic_median_ms/bank_median_ms`, then
summarized. A ratio of aggregate medians is not substituted for paired ratios.

| Mode, 4096 cubed | Median of session medians ms | Range of session medians ms | Bank/mode performance median (range) |
| --- | ---: | ---: | ---: |
| naive | 143.496437 | 141.499245-145.939842 | N/A |
| bank128_k32 | 18.292463 | 15.928944-19.878495 | N/A |
| cublas_pedantic | 13.204144 | 12.465968-14.952672 | 72.18% (63.19-93.87%) |
| cublas_fp32_no_tf32 | 12.098368 | 11.496032-12.535584 | 65.96% (57.83-75.95%) |
| cublas_default | 13.889344 | 12.123600-15.614000 | 81.27% (69.87-85.36%) |
| cublas_tf32 | 6.808720 | 6.371824-8.377936 | 37.22% (33.94-50.14%) |

The standard FP32 baseline did not support an 80%+ bank ratio in any of the five
consecutive sessions; its paired ratio median was 65.96% (57.83%-75.95%). The
pedantic and default library times themselves varied by measurement block/order.
The highest relative figures partly coincide with slower pedantic observations;
they must not be treated as a size/device-independent property of the kernel.
TF32 is a different-precision denominator and is not an equivalent FP32 claim.

| M x N x K | Bank median ms | Pedantic median ms | Paired ratio median (range) |
| --- | ---: | ---: | ---: |
| 1024 x 1024 x 1024 | 0.230112 | 0.164672 | 71.91% (50.20-74.43%) |
| 2048 x 2048 x 2048 | 1.714784 | 1.540944 | 91.07% (80.91-143.17%) |
| 513 x 769 x 257 | 0.038688 | 0.025536 | 65.91% (62.86-72.41%) |

Full readable tables: [run_04](../results/gemm/phase2_audit/run_04/complete_results.md),
[run_03](../results/gemm/phase2_audit/run_03/complete_results.md), and
[run_02](../results/gemm/phase2_audit/run_02/complete_results.md).
Each completed cohort contains 120 measured rows and 3600 raw timed samples.

## Correctness, retained failures and memory checking

Each completed cohort has 100 PASS rows for its five FP32 implementations across
four shapes and five sessions. All five 4096 runs in each cohort matched the
entire pedantic output for naive and bank128_k32 (16,777,216 output elements,
max absolute GPU difference zero). Independent CPU samples for these 4096 FP32
outputs had maximum absolute error 1.321760e-4 and relative norm error 1.197167e-6.
This is actual output evidence, not a guarantee inferred only from loose bounds.

TF32 was supported and faster, but failed FP32 accuracy criteria. In each cohort
its five 4096 rows also failed the separately fixed TF32 pointwise criterion
(max differences approximately 0.02934-0.03152, relative norm about 2.61e-4).
Its norm alone was below the TF32-specific cap. Those FAIL records remain in
all reports; they do not imply a defective cuBLAS TF32 implementation, only that
its reduced-precision errors exceed the audit's entry budget. TF32 passed that
separate mode budget for the other 15 timed rows in each cohort.

Each complete cohort retains 510 full GPU comparison records across validation
phases. Poisoned prechecks, final timed-output checks and fresh poisoned
postchecks all scan the full output, including non-finite detection and guard
checks. In the consecutive schedule the raw phase label `last_timed_poisoned`
refers to the initially poisoned buffer; it does not mean per-iteration poisoning.
No per-mode failure was promoted to PASS. Process exit 0 denotes completion of
the primary FP32 audit, not universal TF32 accuracy success.

All recorded independent preflight memcheck attempts returned 0 errors and
0 leaked bytes. These cover the preflight dimensions, not the full large timed
workload. The original Phase 2 sanitizer records remain untouched.

## Recorded conditions and limitations

The following ranges are from run_04's continuous approximately 0.5-second
NVIDIA-SMI sampling. Raw records, including driver, P-state and utilization,
are retained for every cohort.

| Session | Temperature C | Power W | Graphics MHz | Memory MHz | Observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 58-67 | 32.26-70.79 | 1215-1552 | 405-14001 | 23 |
| 2 | 58-66 | 22.25-70.56 | 1552-2010 | 14001-14001 | 23 |
| 3 | 59-67 | 24.43-70.55 | 1320-1785 | 9001-14001 | 23 |
| 4 | 60-68 | 20.46-70.76 | 1320-1837 | 14001-14001 | 23 |
| 5 | 60-70 | 22.59-71.32 | 1357-1897 | 14001-14001 | 23 |

These ranges include host/CPU work and idle gaps, not per-kernel averages. Power
limit was N/A. No thermal throttling, cache, bandwidth or occupancy cause is
established by these snapshots, and no performance counters were collected.
The sessions are separate processes/contexts with five-second gaps, not IID
cold/thermally equilibrated trials on a locked-clock device.

The original experiment's fixed seeded permutation is reset for every shape,
and each mode is measured in a long block. A best configuration was selected
from the same tuning suite. Those choices leave time/order/frequency bias. Its
NaN/Inf rejection works, but local finite-corruption and stale-output protections
are weaker than required for an adversarial correctness audit.

The independent interleaved harness deliberately perturbs the workload through
per-iteration clearing and distinct output buffers. Clearing is outside event
intervals but can affect cache state. The initial 16-byte guard offset was an
additional confound, explicitly isolated in run_02. Run_03 corrected alignment;
run_04 added the original-style reuse policy. Comparing these observational
cohorts does not prove that any single change caused the entire ratio difference.

The original bank median 16.197 ms lies within run_04's session-median range
15.929-19.878 ms. Two fresh consecutive sessions exceeded the original ratio;
thus the old number cannot be dismissed as impossible. The broad spread, and
lower interleaved ratios, make a stable/reliable 80%+ claim unsupported.

## Reproduction and accurate wording

```bash
cmake -S audit -B build-audit -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build-audit --parallel
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_interleaved
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_interleaved
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_consecutive --blocked
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_consecutive
```

Choose new output directories. No old data is overwritten. Original README and
resume claims were not rewritten during this audit.

Recommended qualification: "The initial 4096-cubed experiment reached 81.92%
of cuBLAS FP32 pedantic. Five independently timed consecutive-run replications
had a median 72.18% (63.19%-93.87%), with two exceeding the initial ratio;
interleaved poisoned-output trials measured a median 66.42%." Treat 81.92% as
an observed condition-specific result, not guaranteed or typical performance.
