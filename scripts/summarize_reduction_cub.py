#!/usr/bin/env python3
"""Aggregate recorded two_stage vs. CUB reduction sessions and export comparison charts."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, p):
    ordered = sorted(values)
    x = (len(ordered) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (x - lo)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(actual, expected, message):
    require(math.isclose(float(actual), expected, rel_tol=1e-11, abs_tol=1e-12), message)


def telemetry(path):
    result = {}
    with path.open() as stream:
        data = list(csv.DictReader(stream, skipinitialspace=True))
    for key in ("temperature.gpu", "power.draw [W]", "clocks.current.graphics [MHz]",
                "clocks.current.memory [MHz]"):
        values = []
        for row in data:
            try:
                value = float(row[key].split()[0])
                if math.isfinite(value):
                    values.append(value)
            except (KeyError, ValueError, IndexError):
                pass
        result[key] = {"samples": len(values), "min": min(values) if values else None,
                       "max": max(values) if values else None}
    result["uuids"] = sorted({row.get("uuid", "") for row in data})
    return result


def load_session(path):
    metadata = json.loads((path / "environment.json").read_text())
    require(metadata.get("session_complete") is True and metadata.get("benchmark_exit_code") == 0
            and metadata.get("artifacts_unchanged") is True, f"Incomplete session: {path}")
    require(metadata["binary_sha256_before"] == metadata["binary_sha256_after"] and
            metadata["source_sha256_before"] == metadata["source_sha256_after"],
            f"Changed artifacts: {path}")
    settings = metadata["settings"]
    require(settings["variants"] == "two_stage,cub", "Only the explicit two-variant cohort is supported")
    sizes = [int(n) for n in settings["sizes"].split(",")]
    require(len(sizes) == len(set(sizes)), "Duplicate lengths")
    summaries, samples = rows(path / "summary.csv"), rows(path / "samples.csv")
    expected = {(variant, n) for variant in ("two_stage", "cub") for n in sizes}
    require(len(summaries) == len(expected) and
            {(r["variant"], int(r["n"])) for r in summaries} == expected, "Summary coverage mismatch")
    require(len(samples) == len(expected) * settings["iterations"], "Sample count mismatch")
    require(all(r["correctness"] == r["common_accuracy_target_status"] == "PASS"
                for r in summaries + samples), "Nonpassing row retained: do not aggregate as a passing cohort")
    indexed = {(r["variant"], int(r["n"])): r for r in summaries}
    references = {}
    for key, summary in indexed.items():
        group = [r for r in samples if (r["variant"], int(r["n"])) == key]
        require(len(group) == settings["iterations"] and
                {int(r["iteration"]) for r in group} == set(range(settings["iterations"])),
                f"Iteration coverage mismatch: {path.name}, {key}")
        times = [float(r["operation_ms"]) for r in group]
        require(all(math.isfinite(t) and t > 0 for t in times), "Invalid recorded timing")
        for field, value in (("median_ms", quantile(times, .5)), ("q1_ms", quantile(times, .25)),
                             ("q3_ms", quantile(times, .75)),
                             ("iqr_ms", quantile(times, .75) - quantile(times, .25)),
                             ("min_ms", min(times)), ("max_ms", max(times)),
                             ("max_absolute_error", max(float(r["absolute_error"]) for r in group))):
            near(summary[field], value, f"Summary mismatch: {path.name}, {key}, {field}")
        near(summary["effective_input_gbps"], key[1] * 4 / (quantile(times, .5) * 1e6), "Bandwidth mismatch")
        for row in group:
            result, ref = float(row["result"]), float(row["reference_fp64"])
            require(math.isfinite(result) and math.isfinite(ref), "Nonfinite recorded output/reference")
            near(row["absolute_error"], abs(result - ref), "Recorded error mismatch")
            require(float(row["absolute_error"]) <= float(row["absolute_bound"]), "Recorded tolerance failure")
            previous = references.setdefault(key[1], ref)
            require(previous == ref, "Reference differs between implementations/samples")
    for n in sizes:
        ratio = 100 * float(indexed["cub", n]["median_ms"]) / float(indexed["two_stage", n]["median_ms"])
        near(indexed["two_stage", n]["cub_performance_pct"], ratio, "CUB ratio mismatch")
    return metadata, indexed, references, len(samples)


def write_csv(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", required=True, help="Session directories relative to repository root")
    parser.add_argument("--output", required=True, help="New analysis directory; existing directories are refused")
    args = parser.parse_args()
    paths = [(ROOT / path).resolve() for path in args.sessions]
    require(len(paths) >= 2 and len(set(paths)) == len(paths), "Supply at least two distinct sessions")
    loaded = [load_session(path) for path in paths]
    first = loaded[0][0]
    for metadata, _, references, _ in loaded:
        require(all(metadata["settings"][key] == first["settings"][key]
                    for key in ("sizes", "variants", "threads", "seed", "warmup", "iterations")),
                "Session settings differ")
        for key in ("binary_sha256_before", "source_sha256_before", "cub_header_sha256",
                    "cuda_visible_devices", "timing_scope", "measurement_order", "cub_validation", "cub_precision"):
            require(metadata.get(key) == first.get(key), f"Session provenance differs: {key}")
        require(references == loaded[0][2], "Cross-session references differ")
        def versions(item):
            return {tuple(tool["command"]): (tool.get("exit_code"), tool.get("stdout"))
                    for tool in item["tools"] if tool["command"][0] == "nvidia-smi"
                    or tool["command"][-1] == "--version"}
        require(versions(metadata) == versions(first), "Recorded hardware/tool versions differ")
    per_session, aggregate, provenance = [], [], []
    for path, (metadata, indexed, _, count) in zip(paths, loaded):
        provenance.append({"session": str(path.relative_to(ROOT)), "timed_samples": count,
                           "started_utc": metadata["started_utc"], "finished_utc": metadata["finished_utc"],
                           "input_sha256": {name: digest(path / name) for name in (
                               "summary.csv", "samples.csv", "environment.json", "telemetry.csv", "benchmark.log")},
                           "telemetry": telemetry(path / "telemetry.csv")})
        for n in sorted(loaded[0][2]):
            a, b = indexed["two_stage", n], indexed["cub", n]
            per_session.append({"session": path.name, "n": n,
                "two_stage_median_ms": float(a["median_ms"]), "two_stage_iqr_ms": float(a["iqr_ms"]),
                "cub_median_ms": float(b["median_ms"]), "cub_iqr_ms": float(b["iqr_ms"]),
                "cub_performance_pct": 100 * float(b["median_ms"]) / float(a["median_ms"]),
                "two_stage_max_absolute_error": float(a["max_absolute_error"]),
                "cub_max_absolute_error": float(b["max_absolute_error"])})
    for n in sorted(loaded[0][2]):
        group = [r for r in per_session if r["n"] == n]
        ratios = [r["cub_performance_pct"] for r in group]
        record = {"n": n, "sessions": len(paths), "ratio_median_pct": statistics.median(ratios),
                  "ratio_min_pct": min(ratios), "ratio_max_pct": max(ratios)}
        for variant in ("two_stage", "cub"):
            medians = [r[f"{variant}_median_ms"] for r in group]
            record.update({f"{variant}_session_median_ms": statistics.median(medians),
                           f"{variant}_session_min_ms": min(medians), f"{variant}_session_max_ms": max(medians)})
        aggregate.append(record)
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "session_comparison.csv", per_session)
    write_csv(output / "aggregate.csv", aggregate)
    (output / "provenance.json").write_text(json.dumps({
        "method": "Median/range of per-session CUB-median/custom-median ratios; no pooling, filtering or confidence intervals",
        "script_sha256": digest(Path(__file__)), "binary_sha256": first["binary_sha256_before"],
        "recorded_outputs_pass": True, "total_timed_samples": sum(item[3] for item in loaded),
        "gpu_work_executed_by_analysis": False, "inputs": provenance}, indent=2) + "\n")

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/cuda-kernel-lab-mpl")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = list(range(len(aggregate)))
    labels = [str(r["n"]) for r in aggregate]
    fig, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    for i, path in enumerate(paths):
        points = [r for r in per_session if r["session"] == path.name]
        axis.scatter([j + (i - (len(paths) - 1) / 2) * .13 for j in x],
                     [r["cub_performance_pct"] for r in points], label=f"Session {i+1}", zorder=3)
    medians = [r["ratio_median_pct"] for r in aggregate]
    axis.errorbar(x, medians, yerr=[[m-r["ratio_min_pct"] for m,r in zip(medians,aggregate)],
                   [r["ratio_max_pct"]-m for m,r in zip(medians,aggregate)]],
                  fmt="kD", markersize=4, capsize=4, label="Median and session min-max", zorder=2)
    axis.axhline(100, color="gray", linestyle="--", label="CUB = 100%")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set(xlabel="FP32 elements", ylabel="Custom throughput / CUB throughput (%)",
             title=f"Two-stage FP32 sum versus CUB: {len(paths)}-session observations\nRatios of session-median operation latencies; ranges are not confidence intervals")
    axis.legend(ncol=3, fontsize=8)
    axis.grid(axis="y", alpha=.25)
    for suffix in ("svg", "png"):
        fig.savefig(output / f"cub_ratio.{suffix}", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(12, 5), layout="constrained")
    for variant, offset in (("two_stage", -.1), ("cub", .1)):
        medians = [r[f"{variant}_session_median_ms"] for r in aggregate]
        axis.errorbar([j+offset for j in x], medians,
            yerr=[[m-r[f"{variant}_session_min_ms"] for m,r in zip(medians,aggregate)],
                  [r[f"{variant}_session_max_ms"]-m for m,r in zip(medians,aggregate)]],
            fmt="o", capsize=4, label=variant)
    axis.set_yscale("log")
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set(xlabel="FP32 elements", ylabel="Operation latency (ms; log scale)",
             title=f"Session-median operation latency: median and min-max across {len(paths)} sessions\nAllocations/transfers excluded; submission gaps may be included")
    axis.legend()
    axis.grid(axis="y", alpha=.25)
    for suffix in ("svg", "png"):
        fig.savefig(output / f"operation_latency.{suffix}", dpi=160)
    plt.close(fig)
    for record in aggregate:
        print(f"n={record['n']} ratio median={record['ratio_median_pct']:.2f}% "
              f"range={record['ratio_min_pct']:.2f}%-{record['ratio_max_pct']:.2f}%")
    print(f"Offline analysis saved to {output}")


if __name__ == "__main__":
    main()
