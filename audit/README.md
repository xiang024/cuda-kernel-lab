# Independent GEMM Replication Harness

Standalone benchmark executable for verifying `bank128_k32` and `naive` throughput against cuBLAS across multiple independent fresh-process sessions, schedules, and math modes (FP32 Pedantic, standard FP32, default SGEMM, and TF32).

It reuses only the kernel implementations and `GemmShape` from `../src/`, with an independent timing loop, FP64 reference check, guard buffers, and cuBLAS wrappers.

## Build & Run

```bash
cmake -S audit -B build-audit -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-audit --parallel

# Interleaved schedule (5 fresh processes, randomized kernel/shape order)
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_interleaved_run
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_interleaved_run

# Consecutive schedule (back-to-back warmup + 30 timed runs per mode)
python3 audit/run_audit.py --output results/gemm/phase2_audit/my_consecutive_run --blocked
python3 audit/analyze_audit.py --run results/gemm/phase2_audit/my_consecutive_run
```

Each session benchmarks `4096³`, `2048³`, `1024³`, and `513×769×257` with 10 warm-ups and 30 timed iterations, verifies full outputs against FP64 references, checks 256-byte guard canaries, and logs GPU telemetry.

See [docs/gemm.md](../docs/gemm.md) for the recorded 5-session replication summary.
