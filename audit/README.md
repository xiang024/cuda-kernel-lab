# Independent Phase 2 performance audit

This target reuses only the original kernel implementations/shape helpers.
Its timing loop, random input generation, FP64 reference, elementwise validator,
resource owners, and cuBLAS mode wrappers are independent of the project benchmark.
`original_validator_probe` is a separate diagnostic of the old validator; its
results are never used as correctness evidence for the independent benchmark.

```bash
cmake -S audit -B build-audit -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.0
cmake --build build-audit --parallel

# Requires GPU access; choose a new output directory. No existing data is overwritten.
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_run
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_run

# Additional independently timed replay of the original consecutive-run policy:
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_blocked_run --blocked
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_blocked_run
```

The runner serializes against other project GPU scripts, records continuous
telemetry, and starts at least five fresh processes with distinct deterministic
seeds. Each process measures 4096 cubed, 1024 cubed, 2048 cubed, and
513x769x257, with ten warm-up rounds and thirty timed rounds for all six modes.
Both shape order and per-round implementation order change across sessions.

FP32 checks use an independent elementwise bound `2e-3 + 2e-5*abs(reference)`
and a relative Frobenius cap of 1e-4. TF32 diagnostics keep distinct fixed bounds
`2e-2 + 2e-3*abs(reference)` and norm cap 2e-3. The FP32 criteria are still
reported for TF32. The output is poisoned before every timing start event.
Each implementation has its own output allocation, whose final timed output
and a fresh post-timing execution are fully compared outside the event interval.

TF32 validation failures are retained as FAIL rows, but do not prevent the
FP32 audit from completing. Exit 0 means the process completed and the five
FP32 modes passed; it does not turn a TF32 FAIL into PASS. Input buffers are
copied back and checked unchanged after all executions. Unexpected FP32
correctness, guard, CUDA, and cuBLAS errors remain fatal.

The alignment-matched canonical attempt is `results/gemm/phase2_audit/run_03/`.
`run_02/` retains five complete diagnostic sessions whose 16-byte prefix guards
preserved float4 validity but changed original 256-byte allocation alignment.
The audit buffer guards were increased to 256 bytes for run_03, without changing
the original kernels or any tolerance. This removes that alignment confound;
the timing/poisoning/interleaving policy is otherwise identical.
`run_04/` adds five alignment-matched consecutive-measurement sessions: ten
back-to-back warm-up launches, synchronization, then thirty individually event-
timed resident-output launches per mode. Implementation block order changes
across sessions. This is the closest independent replay of the original timing
policy; it omits per-iteration poisoning but retains complete fresh poisoned
correctness checks and post-timing output comparisons. In that schedule the raw
`last_timed_poisoned` phase label refers to the initially poisoned buffer, not
to reinitialization before every timed iteration; the results' `schedule` field
distinguishes it unambiguously.
`run_01/` preserves five initial attempts aborted before 4096 timing because
the original audit control flow treated TF32 diagnostic accuracy failure as
fatal. Only that control-flow policy changed; no numerical threshold or project
kernel changed. All partial results and manifests are retained.

See [the audit report](../docs/phase2_performance_audit.md). No scripts install
packages, alter clocks/permissions, modify original sources/results, or commit.
