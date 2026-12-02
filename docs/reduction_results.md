# FP32 reduction: recorded CUB comparisons

The two post-consolidation entry-point acceptance sessions are documented
[separately](reduction_validation.md#consolidated-runner-acceptance). Their
2100 timed outputs passed the recorded criteria, but they are not pooled into
the historical performance cohorts or charts below.

This report analyzes user-run measurements. Offline analysis performed no new
GPU work, build, sanitizer run or tuning. All kernels and original sessions
are preserved. The final user-run archive
`results/reduction/validation/20261202T193959_202945Z/` now supplies the separate
standalone evidence: 677 direct numerical comparisons, CTest 5/5 and 20 named
zero-error sanitizer runs, with 22/22 checks passed and unchanged artifacts.
See the [final review](reduction_validation.md#final-reviewed-evidence). Benchmark acceptance alone
was not used to establish this validation status.

## Cohorts and verified settings

The initial five-variant session is
`results/reduction/phase3_5/20261202T184932_971063Z/`. The large-input cohort
consists of three separately launched two-variant sessions in that same parent:

1. `20261202T190326_377168Z`
2. `20261202T190816_264326Z`
3. `20261202T190902_013669Z`

The three large sessions share executable/source/header hashes, seed 2026,
256 custom threads, 10 warm-ups, 50 samples per variant per length, and the same
nine lengths. Recorded device/tool versions and full-input FP64 references
also agree. Each has 900 timed outputs; **all 2700 recorded outputs pass both
their primary criterion and common accuracy target**. Offline recomputation
matches medians, quartiles, IQR, min/max, maximum absolute errors, effective
input bandwidth and percentages. No samples were filtered.

Compiled logs report RTX 5070 Ti Laptop GPU, cc 12.0, sm_120, Release, NVCC
13.0.88, GCC 11.4.0 and CUB 3.0.1. Input/output/accumulation are FP32. The
independent FP64 oracle and the distinction between CUB's acceptance target
and a proven CUB graph bound are explained in [the CUB method](reduction.md#cub-fp32-library-baseline).
Maximum recorded absolute error across the large cohort is 0.0003990922 for
two-stage and 0.0007653031 for CUB. These do not imply universally better
accuracy or bitwise equality of the two implementations.

## Initial five-variant session (retained separately)

| Elements | Two-stage median ms | CUB median ms | CUB throughput percentage |
| ---: | ---: | ---: | ---: |
| 256 | 0.008112 | 0.007120 | 87.77% |
| 4096 | 0.009696 | 0.007424 | 76.57% |
| 65536 | 0.009760 | 0.010560 | 108.20% |
| 1000003 | 0.010112 | 0.009792 | 96.84% |
| 4194305 | 0.018432 | 0.013280 | 72.05% |
| 16777216 | 0.108544 | 0.096992 | 89.36% |

All 30 rows passed the recorded criteria. The last two-stage row was 203.826x
its same-session atomic baseline, which is intentionally under-parallelized.
That speedup is not relative to CUB. Retain the slower cases as well.

Do not pool this cohort with the later two-way experiment: the interleaved
implementation set and timing order differ, including long single-block calls
in the five-way run. At the common 16777216-element length, the original cohort
reported 89.36%, versus 95.87%-104.27% in the later cohort. A unique causal
explanation is not established; no lower-ratio session is discarded.

## Large cohort: median of session-specific ratios

For each fixed length/session, compute
`r = 100 * median_CUB_ms / median_two_stage_ms`. The table gives the median and
observed min/max of three **r values**, not pooled timings, a median of
iteration-wise ratios, a confidence interval, or a range across input lengths.

| Elements | Session 1 | Session 2 | Session 3 | Ratio median | Observed range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16777215 | 107.54% | 97.88% | 94.69% | 97.88% | 94.69%-107.54% |
| 16777216 | 104.27% | 95.87% | 96.18% | 96.18% | 95.87%-104.27% |
| 16777217 | 105.55% | 101.88% | 102.44% | 102.44% | 101.88%-105.55% |
| 67108863 | 98.39% | 98.69% | 98.24% | 98.39% | 98.24%-98.69% |
| 67108864 | 97.92% | 96.85% | 97.58% | 97.58% | 96.85%-97.92% |
| 67108865 | 98.53% | 98.41% | 98.51% | 98.51% | 98.41%-98.53% |
| 268435455 | 97.71% | 98.84% | 99.01% | 98.84% | 97.71%-99.01% |
| 268435456 | 98.97% | 99.03% | 99.17% | 99.03% | 98.97%-99.17% |
| 268435457 | 99.05% | 99.05% | 98.93% | 99.05% | 98.93%-99.05% |

![Throughput ratios](../results/reduction/analysis/phase3_5_large_three_sessions/cub_ratio.svg)

On the approximately 1-GiB lengths, per-length medians are 98.84%-99.05%, with
an observed envelope of 97.71%-99.17% across all nine length/session pairs.
This supports near-CUB performance on these recorded cases, not a universal
or stable 99% guarantee. The approximately 64-MiB cases vary more. Even the
length whose three point estimates exceed 100% has substantial within-session
dispersion; these observations do not establish stable superiority to CUB.

## Absolute times, device observations and limits

For exactly 67108864 elements, two-stage session medians were 0.527344,
0.442368 and 0.477184 ms; for exactly 268435456 they were 2.250752, 2.221040
and 2.648592 ms. Relative closeness therefore does not imply stable absolute
latency. Per-session IQRs are recorded separately. The following chart uses
the median and min/max of session medians, not within-session IQR.

![Operation latency](../results/reduction/analysis/phase3_5_large_three_sessions/operation_latency.svg)

Coarse nvidia-smi samples over entire sessions, including idle/CPU work:

| Session | Telemetry rows | Temperature C | Power W | Graphics MHz | Memory MHz |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 49-53 | 12.09-42.22 | 307-1702 | 9001-14001 |
| 2 | 16 | 48-53 | 10.87-42.26 | 180-1710 | 810-9001 |
| 3 | 16 | 50-53 | 11.76-37.67 | 240-1815 | 810-9001 |

These are sampled ranges, not per-kernel frequencies, peak power or proof of
throttling. No particular length difference can be uniquely attributed to
these observations. No cache-hit, bank-conflict, occupancy, controller-bandwidth
or warp-stall metrics were measured. Effective input GB/s is calculated from
input bytes and operation time; cached/resident inputs may contribute and it
is not hardware-counter DRAM bandwidth. Events may include submission gaps
and dispatch effects; allocation, explicit storage queries, transfers,
sentinels and verification are outside timing.

Only one deterministic random seed/distribution and three separately launched
processes are represented; statistical independence is not established. No
clock/power adjustment or new tuning was performed. Full validation evidence
is now available separately in the [completed archive](reduction_validation.md)
and [final review](reduction_validation.md#final-reviewed-evidence). This updates the current declared
validation status without changing any performance sample or cohort claim.

## Offline reproduction

The script reads archived files, checks provenance/coverage/statistics, and
generates new CSV and Matplotlib plots. It executes no CUDA work and installs
nothing. Choose a new output directory; existing directories are refused.

```bash
python3 scripts/summarize_reduction_cub.py \
  --sessions results/reduction/phase3_5/20261202T190326_377168Z \
             results/reduction/phase3_5/20261202T190816_264326Z \
             results/reduction/phase3_5/20261202T190902_013669Z \
  --output results/reduction/analysis/phase3_5_large_three_sessions_repeat
```

The generated `results/reduction/analysis/phase3_5_large_three_sessions/`
publishes `aggregate.csv`, `session_comparison.csv`, `provenance.json` and SVG
versions of both figures. Duplicate PNG exports remain local and can be
regenerated by the script. Provenance includes exact input-file hashes and the
analysis-script hash. Aggregate latency medians are calculated independently;
their quotient need not equal `ratio_median_pct`, the median of paired session
ratios. Keep both cohorts and every original result. No further favorable-run
search, kernel optimization or later-phase development is part of this report.

## Earlier progression records

The original atomic foundation's user-supplied terminal record passed 42 cases,
with 41 rounded-reference bit matches; its subnormal case passed the documented
absolute FTZ allowance but not bitwise equality. Three baseline-only sessions
remain under `results/reduction/phase3_1/`. They are not retrospectively
relabeled as final-suite validation.

### Shared tree (historical Phase 3.2)

Session `results/reduction/phase3_2/20261202T173654_918197Z/` has
`session_complete=true`, exit code 0 and unchanged source/binary hashes.
All 12 summary rows passed their numerical checks. Values below are medians
over 50 timed samples after 10 warm-ups, with 256 threads and seed 2026.

| Elements | Atomic operation ms | Shared operation ms | Shared speedup |
| ---: | ---: | ---: | ---: |
| 256 | 0.007216 | 0.006256 | 1.153453x |
| 4096 | 0.009456 | 0.008384 | 1.127863x |
| 65536 | 0.040560 | 0.039456 | 1.027981x |
| 1000003 | 0.523504 | 0.522800 | 1.001347x |
| 4194305 | 2.174432 | 2.179648 | 0.997607x |
| 16777216 | 21.749743 | 21.804224 | 0.997501x |

Retain the ties/slight slowdowns. The operation includes a reset for the atomic
baseline and none for the shared tree; the small-input gain cannot be assigned
entirely to the merge algorithm. Large-input median differences are small
relative to the recorded IQRs and do not establish clear superiority. This is
one session, not a stability claim. The actual raw samples/telemetry stay in
the original session directory.

### Warp shuffle (historical Phase 3.3)

Source: `results/reduction/phase3_3/20261202T175836_923647Z/summary.csv`. These are same-session operation medians under their recorded criteria, not CUB ratios.

| Elements | Atomic ms | Variant ms | Speedup / atomic |
| ---: | ---: | ---: | ---: |
| 256 | 0.007200 | 0.005888 | 1.223x |
| 4096 | 0.009440 | 0.008336 | 1.132x |
| 65536 | 0.040320 | 0.039104 | 1.031x |
| 1000003 | 0.520000 | 0.520448 | 0.999x |
| 4194305 | 2.181056 | 2.181456 | 1.000x |
| 16777216 | 21.787936 | 21.890449 | 0.995x |

### Multi-block two-stage (historical Phase 3.4)

Source: `results/reduction/phase3_4/20261202T182139_296600Z/summary.csv`. These are same-session operation medians under their recorded criteria, not CUB ratios.

| Elements | Atomic ms | Variant ms | Speedup / atomic |
| ---: | ---: | ---: | ---: |
| 256 | 0.006368 | 0.008656 | 0.736x |
| 4096 | 0.008144 | 0.008928 | 0.912x |
| 65536 | 0.040032 | 0.009232 | 4.336x |
| 1000003 | 0.520912 | 0.008160 | 63.837x |
| 4194305 | 2.186352 | 0.018432 | 118.617x |
| 16777216 | 22.237057 | 0.118784 | 187.206x |

The single-block merge variants offer little large-input benefit in these
records. The two-stage variant is slower for small inputs where two launches
cost more. Retain these outcomes, the separate later CUB cohorts, and all raw
logs; no automatic dispatch or favorable-session selection was added.
