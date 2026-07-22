# DFlash at 262K on 4x RTX 3090

The target-only server is stable at `gpu-memory-utilization=0.95`. Its final
explicit-FP8 restart exposed 452,826 KV tokens and 1.73 full 262,144-token
sequences. The initially observed 437,409 / 1.67 process reported KV dtype
`auto` and is retained only as a configuration control.

The quantization-matched 2.08 GiB DFlash draft adds late allocations that
vLLM's KV profiler does not reserve for. Startup attempts at 0.95, 0.93, 0.90
and 0.89 failed while allocating FlashInfer workspaces or warming the
rejection sampler. Earlier tuning at 0.882 could start but did not leave
reliable runtime headroom.

The canonical boundary control used explicit FP8 KV, max context 262,144 and
`gpu-memory-utilization=0.8805`. Both K7 and K15 passed health checks with
262,677 KV tokens, only 533 tokens above the configured maximum and exactly
1.00 full-length sequence of capacity.

Separate K7 and K15 profiles both completed:

- 512 input / 256 output at concurrency 1.
- 512 input / 256 output at concurrency 2.
- 512 input / 256 output at concurrency 4.

Both failed at 512 input / 256 output, concurrency 8. The API was healthy
before load, lower-concurrency cells returned complete JSON, and failure
happened during live inference. OOM traces from all TP workers and nonzero
benchmark exit codes are retained under `full262-explicit/`.

Conclusion: exposing a nominal 262K maximum with DFlash is possible, but that
profile is not a usable `max-num-seqs=64` server on four 24 GB RTX 3090s. The
complete speed matrix therefore uses max context 131,456, with utilization
0.85 for K7 and 0.833 for K15. The failed 262K boundary runs are kept separate
instead of being mixed into the speed comparison.
