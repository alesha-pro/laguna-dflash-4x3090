# Methodology

## Compared servers

All three arms use the same Laguna S 2.1 INT4 target, vLLM 0.25.0, CUDA
12.8, TP=4, explicit `--kv-cache-dtype fp8`, prefix caching, 64 max sequences, CUDA graphs through
batch 64, the Poolside reasoning and tool parsers, and the same 220 W limit
on each RTX 3090.

- `target`: speculative decoding disabled.
- `dflash-k7`: quantization-matched Laguna DFlash draft with 7 proposed tokens.
- `dflash-k15`: the same draft with 15 proposed tokens.

The target arm keeps the requested 262,144-token context at
`gpu-memory-utilization=0.95`. Its final explicit-FP8 restart exposed 452,826
KV tokens, or 1.73 full-length sequences. DFlash was also tested at 262,144.
On four 24 GB cards, the smallest KV allocation that still admitted 262,144
tokens was `gpu-memory-utilization=0.8805`, with 262,677 KV tokens. Separate
K7 and K15 servers both passed health checks and completed short C1, C2 and
C4, then failed at C8 with runtime CUDA OOM on all TP workers. These attempts,
their nonzero benchmark exit codes and OOM traces are retained under
`full262-explicit/`.

The complete DFlash speed matrix therefore uses the largest practical profile
that leaves runtime headroom: 131,456 max model length with
`gpu-memory-utilization=0.85` for K7. K15 needed sequential 242 MiB and 20 MiB
transient allocations at C48 and a 306 MiB fragmented allocation at C64, so
its stable profile uses 0.833. K15 C64 is isolated on a 32,768-token,
0.815-utilization profile so allocator headroom, context limit and launch argv
remain visible in the row instead of silently weakening the main server. Both
still cover the 128K prefix control and the 131,072-token depth point. Results
never mix the 262K boundary profile with the 131K speed profile.

Each DFlash arm starts from a new server process. This clears the prefix cache
and makes its random-token workload byte-identical to the target arm without
reusing the target KV tree.

The first captured target process exposed `kv_cache_dtype=auto` in its engine
config. Those measurements are retained under `controls/target-kv-auto-initial`
but excluded from the canonical comparison. The target matrix was repeated
from an empty result directory with explicit FP8 KV, matching both DFlash arms.

## Synthetic serving matrix

- 512 input, 256 output: concurrency 1, 2, 4, 8, 12, 16, 24, 32, 48, 64.
- 4,096 input, 256 output: concurrency 1, 4, 8, 16, 32, 64.
- Target depth at concurrency 1: 16K, 32K, 64K, 128K, 192K, and 261,760
  input tokens, with 256 output tokens. DFlash speed-profile depth stops at
  131,072 input tokens.
- Output-length control at 512 input: 64 and 1,024 output tokens.
- Prefix-cache control: deliberate cold and repeated warm requests at 32K and
  128K, with cache-counter deltas attached to every row.

`vllm bench serve` uses `request-rate=inf`, `ignore-eos`, fixed input and output
lengths, and the same seed per label in all three arms. Reported metrics include
request and token throughput, TTFT/TPOT/ITL/E2E p50/p90/p99, target-side
prefill, DFlash acceptance, accepted tokens per verification round, and prefix
cache hits.

## Content-sensitive control

Random tokens are useful for exact lengths but can misstate speculative-token
acceptance. A second suite therefore runs eight fixed coding prompts and eight
fixed inference-systems prompts. It records 512-token single-request responses
and 256-token batches at concurrency 1, 4, 8, and 16. Full output hashes and
previews remain in each phase's `content-results.json`.

## Hardware telemetry and validity gates

`nvidia-smi` samples all four GPUs once per second throughout every phase:
VRAM, utilization, power, power limit, temperature, clocks, and active throttle
reasons. The report excludes failed rows and any successful-looking row with
zero output throughput. DFlash weights must match the official LFS SHA256 and
open through `safetensors.safe_open` before the target process is replaced.

The maximum-context chat request uses 261,760 raw input tokens. A 261,888-token
attempt was retained as a failed raw control because the chat template plus
completion exceeds the 262,144 server limit.
