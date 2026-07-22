#!/usr/bin/env python3
"""Content-sensitive DFlash A/B on fixed code and systems prompts."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


CODE_PROMPTS = [
    "Write a Python LRU cache with O(1) get and put. Include tests and explain the invariants.",
    "Implement a bounded asyncio worker pool in Python with cancellation, exception propagation, and graceful shutdown.",
    "Optimize a CUDA reduction kernel. Explain coalescing, warp reductions, register pressure, and occupancy tradeoffs.",
    "Implement a lock-free SPSC ring buffer in C++20 and explain every atomic memory ordering you chose.",
    "Write a JSONL benchmark aggregator that rejects malformed rows and reports median, p95, TTFT, and output throughput.",
    "Debug this Python symptom: an async queue occasionally loses the final item during shutdown. Give a minimal reproduction and fix.",
    "Design a resumable model-download command that verifies every file against a remote manifest and handles partial XET downloads.",
    "Implement a radix tree prefix cache with block-aligned eviction and explain its concurrency model.",
]

SYSTEMS_PROMPTS = [
    "Explain speculative decoding to an inference engineer, including draft acceptance, verification, TTFT, ITL, and batching.",
    "Compare TP=4 with two TP=2 replicas for a MoE model on four PCIe RTX 3090 cards without NVLink.",
    "Describe how to diagnose intermittent inference stalls using server counters, GPU telemetry, and request traces.",
    "Explain why FP8 KV cache can help on Ampere even though RTX 3090 has no native FP8 tensor cores.",
    "Propose a fair benchmark for prefix caching that separates cold prompts from deliberate warm-prefix reuse.",
    "Explain how context depth can change speculative acceptance even when target-only decode stays nearly flat.",
    "Review a serving result that claims peak throughput but omits p99 TTFT. State what can and cannot be concluded.",
    "Design a failure-safe overnight benchmark that restores the original model server after every exit path.",
]


def load_metrics(path: str):
    spec = importlib.util.spec_from_file_location("bench_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--metrics-script", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    output = Path(args.out) / args.phase / "content-results.json"
    if output.exists():
        print(json.dumps({"phase": args.phase, "content_status": "cached"}))
        return

    metrics = load_metrics(args.metrics_script)
    metrics.request_json(f"{args.base_url}/v1/models", timeout=30)
    rows = []

    def save() -> None:
        output.with_suffix(".partial.json").write_text(
            json.dumps({"phase": args.phase, "rows": rows, "summary": metrics.summarize(rows)}, indent=2) + "\n"
        )

    # Discarded warmup.
    metrics.run_single(
        args.base_url, "laguna", "content-warmup", "/v1/chat/completions",
        {"messages": [{"role": "user", "content": CODE_PROMPTS[0]}],
         "max_tokens": 64, "temperature": 0.0, "ignore_eos": True},
        {"suite": "warmup", "phase": args.phase},
    )

    for workload, prompts in (("code", CODE_PROMPTS), ("systems", SYSTEMS_PROMPTS)):
        for index, prompt in enumerate(prompts):
            rows.append(metrics.run_single(
                args.base_url, "laguna", f"{workload}-single-512", "/v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}],
                 "max_tokens": 512, "temperature": 0.0, "ignore_eos": True},
                {"suite": "content-single", "phase": args.phase,
                 "workload": workload, "index": index},
            ))
            save()

    for workload, prompts in (("code", CODE_PROMPTS), ("systems", SYSTEMS_PROMPTS)):
        for concurrency in (1, 4, 8, 16):
            bodies = []
            for index in range(concurrency):
                prompt = prompts[index % len(prompts)] + f"\nbenchmark case id: {workload}-{concurrency}-{index}"
                bodies.append({
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "temperature": 0.0,
                    "ignore_eos": True,
                })
            rows.append(metrics.run_concurrent(
                args.base_url, "laguna", f"{workload}-concurrency-{concurrency}",
                "/v1/chat/completions", bodies,
                {"suite": "content-concurrency", "phase": args.phase,
                 "workload": workload, "concurrency": concurrency},
            ))
            save()

    output.write_text(json.dumps({
        "schema_version": 1,
        "phase": args.phase,
        "workloads": {"code": CODE_PROMPTS, "systems": SYSTEMS_PROMPTS},
        "rows": rows,
        "summary": metrics.summarize(rows),
    }, indent=2) + "\n")
    output.with_suffix(".partial.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
