# FP32 Parallel Reduction: Design & CUB Comparison

This module computes a full-array single-precision sum (`output[0] = sum(input[0:n])`) across **4 selectable custom CUDA kernels** and a **CUB** library baseline (`cub::DeviceReduce::Sum`). All reduction sources compile with `--ftz=false` and no fast-math flags.

## 1. Implementation Progression

| Variant | Source | Strategy |
| --- | --- | --- |
| `atomic_block` | `src/reduction_baseline.cu` | Single block (256 threads), grid-local strided accumulation + `atomicAdd` (includes stream output memset) |
| `shared_tree` | `src/reduction_shared.cu` | Single block, dynamic shared-memory binary tree supporting arbitrary non-power-of-two block sizes |
| `warp_shuffle` | `src/reduction_warp.cu` | Single block, register-level `__shfl_sync` warp reduction + 32-float warp-leader exchange |
| `two_stage` | `src/reduction_two_stage.cu` | Multi-block grid-stride Stage 1 writing to caller-owned workspace + single-block Stage 2 on the same stream |
| `cub` | `src/reduction_cub.cu` | `cub::DeviceReduce::Sum` (CUB 3.0.1) with explicit workspace query and caller-owned workspace |

### Key Design Decisions

- **Non-power-of-two shared tree (`shared_tree`)**: At each step with `active` values remaining, `next = (active + 1) / 2` and threads `t < active - next` fold `partials[t + next]` into `partials[t]`. Every thread reaches every `__syncthreads()` barrier, preserving all odd elements cleanly.
- **Mask-safe warp shuffle (`warp_shuffle` & `two_stage`)**:
  - Builds the exact participating lane mask from block geometry (`lanes == 32 ? 0xffffffffu : (1u << lanes) - 1u`), avoiding undefined shift-by-32 behavior and avoiding `__activemask()` after divergent loops.
  - Uses indexed `__shfl_sync` with `source = (partner < values) ? partner : lane` so inactive partner slots are never read, and only valid pairs enter the addition.
- **Two-stage synchronization without host waits (`two_stage`)**: Stage 1 dispatches a bounded grid (`two_stage_blocks(count, threads)`) using a grid-stride loop into disjoint caller-owned workspace; Stage 2 launches a single block on the **same CUDA stream**, relying on CUDA stream ordering with zero host synchronization or global atomics.
- **API contracts**: All launchers reject null/misaligned/overlapping buffers, verify device thread limits, handle `count == 0` via `cudaMemsetAsync`, and allocate zero memory inside the launch path.

## 2. Performance Results (RTX 5070 Ti Laptop GPU)

All timings use CUDA events around the complete operation (including both stages for `two_stage`, output reset for `atomic_block`, and CUB's internal dispatch), excluding allocation, transfers, and validation.

### Five-Variant Sweep (64 B – 64 MiB)

Single-block variants (`atomic_block`, `shared_tree`, `warp_shuffle`) intentionally serve as under-parallelized baselines on large arrays. At `16,777,216` elements (64 MiB), `two_stage` is **203.8×** faster than `atomic_block`.

| Elements | `two_stage` Median (ms) | `cub` Median (ms) | `two_stage` vs. CUB |
| ---: | ---: | ---: | ---: |
| 256 | 0.00811 | 0.00712 | 87.77% |
| 4,096 | 0.00970 | 0.00742 | 76.57% |
| 65,536 | 0.00976 | 0.01056 | 108.20% |
| 1,000,003 | 0.01011 | 0.00979 | 96.84% |
| 4,194,305 | 0.01843 | 0.01328 | 72.05% |
| 16,777,216 | 0.10854 | 0.09699 | 89.36% |

### Large-Input Comparison: `two_stage` vs. CUB (3 Independent Sessions)

Each session ran 10 warm-ups and 50 timed iterations per length across aligned and ±1 unaligned sizes (2,700 total timed outputs; 100% passed numerical validation). Ratios are computed per session as `100 × median_CUB_ms / median_two_stage_ms`. Raw summaries are in [aggregate.csv](../results/reduction/analysis/phase3_5_large_three_sessions/aggregate.csv).

| Elements | Session 1 | Session 2 | Session 3 | Ratio Median | Observed Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,777,215 | 107.54% | 97.88% | 94.69% | **97.88%** | 94.69% – 107.54% |
| 16,777,216 | 104.27% | 95.87% | 96.18% | **96.18%** | 95.87% – 104.27% |
| 16,777,217 | 105.55% | 101.88% | 102.44% | **102.44%** | 101.88% – 105.55% |
| 67,108,863 | 98.39% | 98.69% | 98.24% | **98.39%** | 98.24% – 98.69% |
| 67,108,864 | 97.92% | 96.85% | 97.58% | **97.58%** | 96.85% – 97.92% |
| 67,108,865 | 98.53% | 98.41% | 98.51% | **98.51%** | 98.41% – 98.53% |
| 268,435,455 | 97.71% | 98.84% | 99.01% | **98.84%** | 97.71% – 99.01% |
| 268,435,456 | 98.97% | 99.03% | 99.17% | **99.03%** | 98.97% – 99.17% |
| 268,435,457 | 99.05% | 99.05% | 98.93% | **99.05%** | 98.93% – 99.05% |

![Two-stage vs CUB throughput ratio across 64 MiB to 1 GiB](../results/reduction/analysis/phase3_5_large_three_sessions/cub_ratio.svg)

![Operation latency across 64 MiB to 1 GiB](../results/reduction/analysis/phase3_5_large_three_sessions/operation_latency.svg)

### Observations & Potential Optimizations

- At **~1 GiB** (268M elements), the problem is heavily memory-bandwidth-bound and `two_stage` achieves **98.84%–99.05%** of CUB throughput using simple scalar `float` loads.
- At intermediate sizes (`4M` elements), `two_stage` trails CUB (~72%), likely due to two kernel launches vs. CUB's single-pass / tuned grid sizing and vectorized loads. Adding `float4` vectorized grid-stride loads and single-pass / adaptive grid sizing are natural future optimizations.

## 3. Usage

```bash
# Run all 5 reduction variants
python3 scripts/run_reduction.py

# Compare only two_stage and CUB across large sizes
python3 scripts/run_reduction.py --variants two_stage,cub

# Run full correctness suite + Compute Sanitizer checks
python3 scripts/validate_reduction.py
```
