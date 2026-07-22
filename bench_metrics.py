#!/usr/bin/env python3
"""Reproducible vLLM DFlash benchmark with prefill, decode and acceptance metrics."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
import statistics
import time
import urllib.request
from pathlib import Path


METRICS = (
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_prefill_kv_computed_tokens_sum",
)

CODE_PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put. Explain the invariants and include tests.",
    "Implement a bounded async worker pool in Python. Handle cancellation, exceptions, and graceful shutdown.",
    "Optimize a CUDA reduction kernel conceptually. Explain memory coalescing, warp reductions, and occupancy tradeoffs.",
    "Design a lock-free ring buffer API in C++ and explain which memory orderings are required for SPSC operation.",
    "Write a robust JSONL benchmark aggregator that computes median, p95, throughput, and rejects malformed rows.",
]

NARRATIVE_PROMPTS = [
    "Explain speculative decoding to an experienced systems engineer, including acceptance, verification, TTFT, and ITL.",
    "Compare tensor parallelism and data parallelism for serving a dense 27B model on PCIe-connected GPUs.",
    "Describe how a local inference server should be monitored during a long-running production workload.",
    "Write a detailed account of debugging an intermittent GPU inference slowdown without assuming the root cause.",
    "Explain why quantization format, kernel implementation, and hardware generation must be benchmarked separately.",
]


def request_json(url, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def scrape_metrics(base_url):
    text = urllib.request.urlopen(f"{base_url}/metrics", timeout=10).read().decode()
    values = {name: 0.0 for name in METRICS}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        match = re.match(r"^(vllm:[^{ ]+)(?:\{[^}]*\})? ([0-9.eE+-]+)$", line)
        if match and match.group(1) in values:
            values[match.group(1)] += float(match.group(2))
    return values


def delta_metrics(before, after):
    return {key: after.get(key, 0.0) - before.get(key, 0.0) for key in METRICS}


def stream_request(base_url, endpoint, payload):
    payload = dict(payload)
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"{base_url}{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_content_at = None
    usage = None
    finish_reason = None
    fragments = []
    with urllib.request.urlopen(req, timeout=900) as response:
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                if endpoint.endswith("chat/completions"):
                    delta = choice.get("delta") or {}
                    fragment = (
                        delta.get("content")
                        or delta.get("reasoning")
                        or delta.get("reasoning_content")
                        or ""
                    )
                else:
                    fragment = choice.get("text") or ""
                if fragment:
                    if first_content_at is None:
                        first_content_at = time.perf_counter()
                    fragments.append(fragment)
    ended = time.perf_counter()
    return {
        "client_elapsed_s": ended - started,
        "client_ttft_s": None if first_content_at is None else first_content_at - started,
        "usage": usage,
        "finish_reason": finish_reason,
        "text": "".join(fragments),
    }


def enrich_result(label, params, response, metric_delta):
    usage = response.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or round(metric_delta["vllm:prompt_tokens_total"]))
    completion_tokens = int(
        usage.get("completion_tokens") or round(metric_delta["vllm:generation_tokens_total"])
    )
    elapsed = response["client_elapsed_s"]
    client_ttft = response["client_ttft_s"]
    decode_window = None if client_ttft is None else max(elapsed - client_ttft, 0.0)
    drafts = metric_delta["vllm:spec_decode_num_drafts_total"]
    draft_tokens = metric_delta["vllm:spec_decode_num_draft_tokens_total"]
    accepted = metric_delta["vllm:spec_decode_num_accepted_tokens_total"]
    prefill_s = metric_delta["vllm:request_prefill_time_seconds_sum"]
    prefill_tokens = metric_delta["vllm:request_prefill_kv_computed_tokens_sum"]
    server_ttft_count = metric_delta["vllm:time_to_first_token_seconds_count"]
    server_itl_count = metric_delta["vllm:inter_token_latency_seconds_count"]
    result = {
        "label": label,
        "params": params,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "client_elapsed_s": elapsed,
        "client_ttft_s": client_ttft,
        "wall_output_tok_s": completion_tokens / elapsed if elapsed else None,
        "decode_tok_s_after_first": (
            max(completion_tokens - 1, 0) / decode_window if decode_window else None
        ),
        "server_ttft_s": (
            metric_delta["vllm:time_to_first_token_seconds_sum"] / server_ttft_count
            if server_ttft_count
            else None
        ),
        "server_mean_itl_s": (
            metric_delta["vllm:inter_token_latency_seconds_sum"] / server_itl_count
            if server_itl_count
            else None
        ),
        "server_e2e_s": (
            metric_delta["vllm:e2e_request_latency_seconds_sum"]
            / metric_delta["vllm:e2e_request_latency_seconds_count"]
            if metric_delta["vllm:e2e_request_latency_seconds_count"]
            else None
        ),
        "server_prefill_s": prefill_s,
        "server_prefill_tokens": prefill_tokens,
        "server_prefill_tok_s": prefill_tokens / prefill_s if prefill_s else None,
        "draft_rounds": drafts,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted,
        "draft_acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "accepted_tokens_per_round": accepted / drafts if drafts else None,
        "tokens_per_round_with_bonus": accepted / drafts + 1 if drafts else None,
        "finish_reason": response.get("finish_reason"),
        "output_sha256": hashlib.sha256(response.get("text", "").encode()).hexdigest(),
        "output_preview": response.get("text", "")[:160],
        "metric_delta": metric_delta,
    }
    return result


def run_single(base_url, model, label, endpoint, body, params):
    before = scrape_metrics(base_url)
    response = stream_request(base_url, endpoint, {"model": model, **body})
    after = scrape_metrics(base_url)
    return enrich_result(label, params, response, delta_metrics(before, after))


def run_concurrent(base_url, model, label, endpoint, bodies, params):
    before = scrape_metrics(base_url)
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        responses = list(
            pool.map(
                lambda body: stream_request(base_url, endpoint, {"model": model, **body}),
                bodies,
            )
        )
    batch_elapsed = time.perf_counter() - started
    after = scrape_metrics(base_url)
    metric_delta = delta_metrics(before, after)
    completion_tokens = sum((item.get("usage") or {}).get("completion_tokens", 0) for item in responses)
    prompt_tokens = sum((item.get("usage") or {}).get("prompt_tokens", 0) for item in responses)
    drafts = metric_delta["vllm:spec_decode_num_drafts_total"]
    draft_tokens = metric_delta["vllm:spec_decode_num_draft_tokens_total"]
    accepted = metric_delta["vllm:spec_decode_num_accepted_tokens_total"]
    return {
        "label": label,
        "params": params,
        "requests": len(responses),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "batch_elapsed_s": batch_elapsed,
        "aggregate_output_tok_s": completion_tokens / batch_elapsed,
        "request_ttft_s": [item["client_ttft_s"] for item in responses],
        "request_elapsed_s": [item["client_elapsed_s"] for item in responses],
        "draft_rounds": drafts,
        "draft_acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "accepted_tokens_per_round": accepted / drafts if drafts else None,
        "tokens_per_round_with_bonus": accepted / drafts + 1 if drafts else None,
        "metric_delta": metric_delta,
    }


def make_token_pool(base_url, model):
    paragraphs = []
    for index in range(9000):
        paragraphs.append(
            f"Record {index}: service node {index % 37} processed batch {index % 113}. "
            f"The scheduler observed latency {17 + index % 89} milliseconds, cache pressure "
            f"{index % 97} percent, and sequence identifier {index * 7919 % 1000003}. "
            "Operators compared prefill throughput, decode latency, memory use, and correctness.\n"
        )
    tokenized = request_json(
        f"{base_url}/tokenize",
        {"model": model, "prompt": "".join(paragraphs)},
        timeout=300,
    )
    return tokenized["tokens"]


def exact_prompt(token_pool, suffix_tokens, length):
    if len(suffix_tokens) >= length:
        return suffix_tokens[-length:]
    return token_pool[: length - len(suffix_tokens)] + suffix_tokens


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["label"], []).append(row)
    summary = {}
    for label, items in grouped.items():
        fields = {}
        for key in (
            "wall_output_tok_s",
            "decode_tok_s_after_first",
            "client_ttft_s",
            "server_ttft_s",
            "server_mean_itl_s",
            "server_prefill_tok_s",
            "draft_acceptance_rate",
            "accepted_tokens_per_round",
            "tokens_per_round_with_bonus",
            "aggregate_output_tok_s",
        ):
            values = [item.get(key) for item in items if item.get(key) is not None]
            if values:
                fields[key] = {
                    "mean": statistics.fmean(values),
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                    "n": len(values),
                }
        summary[label] = fields
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18100")
    parser.add_argument("--model", default="bench")
    parser.add_argument("--version-label", required=True)
    parser.add_argument("--gsm-jsonl", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    health_started = time.time()
    request_json(f"{args.base_url}/v1/models", timeout=20)
    version = request_json(f"{args.base_url}/version", timeout=20)
    token_pool = make_token_pool(args.base_url, args.model)
    suffix = request_json(
        f"{args.base_url}/tokenize",
        {
            "model": args.model,
            "prompt": "\nUsing only the preceding records, explain the performance bottlenecks and provide concrete recommendations.",
        },
    )["tokens"]

    rows = []

    def add(row):
        rows.append(row)
        Path(args.output + ".partial").write_text(
            json.dumps(
                {
                    "version_label": args.version_label,
                    "server_version": version,
                    "rows": rows,
                    "summary": summarize(rows),
                },
                indent=2,
            )
        )

    # Warm CUDA graphs and sampling kernels; excluded from summaries.
    for index in range(3):
        run_single(
            args.base_url,
            args.model,
            f"warmup-{index}",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": CODE_PROMPTS[index]}],
                "max_tokens": 128,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            {"suite": "warmup"},
        )

    # Exact reproduction workload from the historical 177.6 tok/s result.
    gsm_prompts = []
    for line in Path(args.gsm_jsonl).read_text().splitlines():
        if line.strip():
            gsm_prompts.append(json.loads(line)["prompt"])
    for index, prompt in enumerate(gsm_prompts):
        add(
            run_single(
                args.base_url,
                args.model,
                "gsm8k-20-temperature-1",
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 512,
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                    "seed": 1000 + index,
                },
                {"suite": "historical-reproduction", "index": index},
            )
        )

    # Content-sensitive fixed-output decode.
    for workload, prompts in (("code", CODE_PROMPTS), ("narrative", NARRATIVE_PROMPTS)):
        for index, prompt in enumerate(prompts):
            add(
                run_single(
                    args.base_url,
                    args.model,
                    f"workload-{workload}-greedy-512",
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 512,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                    {"suite": "workload", "workload": workload, "index": index},
                )
            )

    # Server-side prefill timing, three repetitions per exact token length.
    for prompt_len in (512, 2048, 8192, 16384, 32768, 49152, 61440):
        prompt_ids = exact_prompt(token_pool, suffix, prompt_len)
        for repeat in range(3):
            add(
                run_single(
                    args.base_url,
                    args.model,
                    f"prefill-{prompt_len}",
                    "/v1/completions",
                    {
                        "prompt": prompt_ids,
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                    {"suite": "prefill", "prompt_len": prompt_len, "repeat": repeat},
                )
            )

    # Decode degradation as context grows.
    for prompt_len in (512, 8192, 32768, 61440):
        prompt_ids = exact_prompt(token_pool, suffix, prompt_len)
        for repeat in range(2):
            add(
                run_single(
                    args.base_url,
                    args.model,
                    f"context-{prompt_len}-decode-512",
                    "/v1/completions",
                    {
                        "prompt": prompt_ids,
                        "max_tokens": 512,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                    {"suite": "context-decode", "prompt_len": prompt_len, "repeat": repeat},
                )
            )

    # Output-length sweep at short context.
    short_prompt = exact_prompt(token_pool, suffix, 512)
    for output_len in (128, 512, 1024):
        for repeat in range(2):
            add(
                run_single(
                    args.base_url,
                    args.model,
                    f"output-{output_len}-at-context-512",
                    "/v1/completions",
                    {
                        "prompt": short_prompt,
                        "max_tokens": output_len,
                        "temperature": 0.0,
                        "ignore_eos": True,
                    },
                    {"suite": "output-length", "output_len": output_len, "repeat": repeat},
                )
            )

    # Sampling parity at the same short prompt.
    for temperature in (0.0, 1.0):
        for repeat in range(3):
            add(
                run_single(
                    args.base_url,
                    args.model,
                    f"sampling-temperature-{temperature}",
                    "/v1/completions",
                    {
                        "prompt": short_prompt,
                        "max_tokens": 512,
                        "temperature": temperature,
                        "top_p": 0.95,
                        "seed": 2000 + repeat,
                        "ignore_eos": True,
                    },
                    {"suite": "sampling", "temperature": temperature, "repeat": repeat},
                )
            )

    # Serving throughput at controlled concurrency.
    concurrent_prompt = exact_prompt(token_pool, suffix, 1024)
    for concurrency in (1, 2, 4):
        bodies = [
            {
                "prompt": concurrent_prompt,
                "max_tokens": 512,
                "temperature": 0.0,
                "ignore_eos": True,
            }
            for _ in range(concurrency)
        ]
        add(
            run_concurrent(
                args.base_url,
                args.model,
                f"concurrency-{concurrency}-prompt-1024-output-512",
                "/v1/completions",
                bodies,
                {"suite": "concurrency", "concurrency": concurrency},
            )
        )

    output = {
        "schema_version": 1,
        "version_label": args.version_label,
        "server_version": version,
        "base_url": args.base_url,
        "started_unix": health_started,
        "config": {
            "target": "/mnt/ssd/models/QuantTrio-Qwen3.6-27B-AWQ",
            "draft": "/mnt/ssd/models/qwen3.6-27b-dflash",
            "tensor_parallel_size": 2,
            "num_speculative_tokens": 15,
            "max_model_len": 65536,
            "gpu_memory_utilization": 0.90,
            "attention_backend": "flash_attn",
            "custom_all_reduce": False,
            "generation_config": "vllm",
        },
        "rows": rows,
        "summary": summarize(rows),
    }
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
