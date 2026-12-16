# Inference speed upgrade plan

Written 2026-12-17 against `0015a6e`, ROCm 10.2.0, `Qwen4-35B-A3B-UD-Q5_K_XL`, `--ctx 131072`,
on the 2-GPU setup from the README. Every number below was measured on this machine with the
built-in profiler and `rocprofv3` kernel traces; the "expected gain" columns are estimates
derived from those traces, not measurements of finished code.

## 1. Summary

The engine is limited by kernel latency, by kernel-launch overhead, and (in prefill) by the
7800 XT's PCIe Gen3 x4 link. It is not limited by compute or VRAM bandwidth:

- The two big dense GEMVs (QKVZ projection and the LM head) already stream weights at
  480-600 GB/s.
- The rest of a decode step is spread over about 1,000 small kernels, many of which run at
  50-250 GB/s or are pure launch overhead.
- In prefill, 31% of each chunk is spent moving AllReduce payloads over a link that delivers
  2.1 GB/s.

No hardware change is needed for any tier.

| Metric (UD-Q5_K_XL) | Today | After Tier 0 | After Tiers 0-1 | After Tiers 0-2 |
|---|---:|---:|---:|---:|
| Decode, B=1 | 86 tok/s | ~90 tok/s | ~120 tok/s | ~120 tok/s |
| MTP decode, coding text | 148-154 tok/s | ~160-165 tok/s | ~200-210 tok/s | ~200-210 tok/s |
| MTP decode, prose | 106-115 tok/s | ~125 tok/s | ~135 tok/s | ~135 tok/s |
| Prefill | 2160 tok/s | ~2600 tok/s | ~2600 tok/s | ~3700 tok/s |

The "After Tier 0" column is what this branch targets; later columns are estimates. Tier 0
moves decode by about 0.7 ms per step and prefill by about 40 ms per 512-token chunk.

## 2. How to reproduce the measurements

```sh
# Per-stage decode profile (non-graph step with HIP events) at a short and a 37K position
./build/qwen4-35b-hip MODEL --bench-pos 8 --gen 64
./build/qwen4-35b-hip MODEL --bench-pos 37000 --gen 64

# Prefill chunk profile
./build/qwen4-35b-hip MODEL --bench-pp 512

# Per-kernel trace. The tracer adds ~3.5 us after every kernel, so use untraced runs for
# totals and traces for kernel durations and rankings.
~/rocm-10/install/bin/rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
    ./build/qwen4-35b-hip MODEL --bench-pos 8 --gen 2
python3 bench/analyze_trace.py decode OUT/k_kernel_trace.csv

~/rocm-10/install/bin/rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
    ./build/qwen4-35b-hip MODEL --chat --no-think --prompt "..." --gen 48 --temp 0.6
python3 bench/analyze_trace.py mtp OUT/k_kernel_trace.csv

~/rocm-10/install/bin/rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
    ./build/qwen4-35b-hip MODEL --bench-pp 512
python3 bench/analyze_trace.py prefill OUT/k_kernel_trace.csv
```

`tg` drifts by several tok/s between loads, so compare `verify_steps_s` from
`bench/compare_speed.py`, not raw `tg`.

## 3. Baseline

| Path | Result |
|---|---|
| Decode, B=1, short context | 11.63 ms/tok (86.0 tok/s) |
| Decode, B=1, at 37K | 13.03 ms/tok (76.8 tok/s) |
| MTP=2 chat, temp 0.6, coding prompt | 148-154 tok/s |
| MTP=2 chat, temp 0.6, prose prompt | 106-115 tok/s |
| Prefill, 512-token chunk | 237 ms (2160 tok/s) |
| Prefill, 128-token chunk | 81 ms (1578 tok/s) |
| `Custom-Q6Q4`, decode / prefill | 10.66 ms/tok (+8.6%) / 2010 tok/s (-7%) |

UD-Q5_K_XL keeps attention, hyper-connection and LM-head weights at Q8_0. Those matrices are
read at close to memory bandwidth, so only a smaller quant would speed them up further.

## 4. Where the time goes

### 4.1 Decode step (B=1)

GPU 0 (RX 7800 XT) is the critical path. One step is 1,077 kernels; GPU 0 is busy for
9.9 ms and idle for 1.7 ms between kernels (about 1.6 us per kernel in a HIP graph).

| Stage | ms | Share |
|---|---:|---:|
| MoE: gate/up 1.09, shared-expert down 0.76, routed down 0.38, router GEMV 0.37, top-8 0.37, shared gate/up 0.33 | 3.29 | 28% |
| Hyper-connection mix x81: RMSNorm 0.59, down-projection 0.53, up-projection 0.51, gate-mean 0.17, SiLU 0.16, zero 0.15 | 2.10 | 18% |
| Linear attention x30: QKVZ GEMV 1.06, out-projection 0.42, GDN state 0.29, conv 0.08, quantize 0.06 | 1.91 | 16% |
| Launch gaps (~1.6 us x 1,077) | 1.69 | 15% |
| Full attention x10 (index projection 0.24, QKV 0.21, output 0.12, rest 0.28) | 0.85 | 7% |
| AllReduce x80 (8.1 us each) | 0.65 | 6% |
| LM head (346 MB at ~600 GB/s) | 0.57 | 5% |
| argmax + top-k: two single-block scans of the logits | 0.43 | 4% |
| PLE bf16 GEMV and misc | 0.14 | 1% |

Examples of latency-bound kernels (GPU 0, per call): shared-expert down 18.9 us for 1.1 MB
(56 GB/s); MoE gate/up 27 us for 5.8 MB (215 GB/s); index projection 23.5 us for 2.6 MB
(111 GB/s); hyper-connection RMSNorm 8.5 us with 4 blocks.

### 4.2 MTP cycle (depth 2, about 18 ms)

| Phase | ms | Notes |
|---|---:|---|
| Draft 1 | ~1.5 | LM head 0.60, top-k 0.16, argmax 0.15, the rest is blk.40 |
| Draft 2 | ~1.7 | waits for GPU 1 |
| Verify (B=3) | ~14-15 | inferred from untraced cycle time minus traced phase times |
| Catch-up | 0.6 | |

- The B=3 verify is about 2.9 ms slower than a B=1 step, and GPU 1 becomes the slower card
  (11.0 ms of work vs 10.5 ms on GPU 0).
- Each extra draft level costs 3.4-3.9 ms per cycle.
- Host-side gaps between phases are only a few microseconds, so removing host syncs is not
  worth pursuing.

Kernels that scale badly from B=1 to B=3 (us per call):

| Kernel | GPU 0 | GPU 1 |
|---|---|---|
| MoE gate/up | 27.2 -> 40.2 | 25.7 -> 46.9 |
| MoE down | 9.6 -> 15.3 | 13.1 -> 27.4 |
| GDN state (tokens processed sequentially) | 9.6 -> 18.8 | 8.6 -> 18.2 |
| Hyper-connection down (split-K) | 7.4 -> 7.0 | 9.6 -> 11.3 |

MTP depth sweep (temp 0.6, 400 generated tokens, 2 runs each):

| Depth | Coding tok/s | Coding acceptance | Prose tok/s | Prose acceptance |
|---|---|---|---|---|
| 1 | 131 / 131 | 96% / 96% | 112 / 115 | 64% / 69% |
| 2 | 148 / 154 | 88% / 89% | 115 / 106 | 51% / 44% |
| 3 | 159 / 153 | 84% / 81% | 103 / 100 | 39% / 37% |

Depth 3 is best on code and worst on prose. No fixed depth wins on both.

### 4.3 Prefill (512-token chunk, 247 ms traced)

| Stage (GPU 0) | ms | Share |
|---|---:|---:|
| AllReduce: pack 37.8 + barrier 1.2 + unpack 35.3 | 74.3 | 31% |
| Dense WMMA GEMMs: QKVZ 12.3, hyper-connection down 11.2 (80 blocks), shared expert 10.3, hyper-connection up 4.9, attention 2.6 | 41.2 | 17% |
| MoE WMMA gate/up 17.3 + down 10.3 | 27.6 | 12% |
| `k_qsa_score_blocks`: 4.19M blocks launched, nearly all exit immediately | 21.5 | 9% |
| GDN prefill scan 20.6 + sequential conv 9.9 | 30.5 | 13% |
| Router GEMV (one block per 4 experts x token) | 11.9 | 5% |
| Hyper-connection RMSNorm 5.3 + gate-mean 2.3 | 7.6 | 3% |
| Flash attention 3.1, bf16 GEMM 3.8, gaps 10.4, other | 21.6 | 9% |

AllReduce moves 1 MB each way per call (Q8-packed 512 x 2048) in 128-byte pieces per block.
GPU 0's link delivers 2.1 GB/s; GPU 1 finishes its side in a fraction of the time and then
waits 55.7 ms per chunk in `k_ar_barrier`.

## 5. Plan

### Tier 0: small, low-risk changes

All Tier 0 kernels are written to be bit-exact with the ones they replace, and each has an
equivalence check in `--test-wtile`.

| # | Change | Where | Expected gain | Status |
|---|---|---|---|---|
| 0.1 | Launch `k_qsa_score_blocks` only over pools that exist at the current position; add a grid-stride loop so the static decode graph stays correct | `k_qsa_score_blocks`, `launch_qsa_score_top512`, `Engine::run_layer` | -21 ms per prefill chunk | planned |
| 0.2 | Router GEMM for batch > 4: keep 4 expert rows in registers and loop over a token tile | new `k_moe_router_gemv_tiled` | -10 ms per chunk | planned |
| 0.3 | SSM conv for batch > 4: one thread per (channel, token); the conv window reads earlier tokens directly | new `k_ssm_pre_gdn_parallel` | -8 ms per chunk | planned |
| 0.4 | `k_hc_gate_mean_q8_1`: 8 warps per block instead of 1 | kernel and launch | -1 ms per chunk on GPU 0, -8 ms on GPU 1 | planned |
| 0.5 | Replace `k_argmax_f32` + `k_topk_filter_f32` with one fused block-per-row kernel using float4 loads | `k_argmax_topk_fused` | -0.3 ms per verify step, -0.3 ms per draft | planned |
| 0.6 | Router top-8 for batch <= 4: one warp instead of an 8-warp block with 16 barriers | new `k_moe_router_softmax_top8_warp` | -0.25 ms per step | planned |
| 0.7 | Enqueue GPU 1's step before GPU 0's, because GPU 0's first kernel waits for GPU 1's embedding broadcast | `Engine::forward_batch`, MTP draft loop | -20-40 us per step | planned |
| 0.8 | Adaptive MTP depth: choose the depth with the best expected tokens per ms from smoothed per-position acceptance; `--mtp-fixed` restores a fixed depth | `Engine::generate` | best of depth 1 and 3 per task: up to +5% coding, +9% prose vs fixed depth 2 | planned |

### Tier 1: decode kernels (no numerics change)

| Change | Expected gain |
|---|---|
| Fold the shared expert into the routed-expert kernels as a ninth expert, or at least fix `k_wtile_shexp_down_gated_add_f16` (56 GB/s) | -1.0 ms per step |
| Split-K and deeper prefetch in the MoE gate/up kernel | -0.5 ms at B=1, -1.1 ms at B=3 |
| Fix B=2..4 scaling of the GEMV kernels and rebalance the split for the verify batch | about -2 to -3 ms per verify step |
| Fuse the hyper-connection mix from 6 kernels to 4 (32-block RMSNorm, no `k_zero_f32`, SiLU folded into the up-projection) | -0.95 ms per step |
| Vectorise the bf16 index-projection GEMV | -0.17 ms per step |
| Make the SSM-head, vocab and shared-expert split tunable from the CLI, then re-sweep at B=3 | balance |

### Tier 2: prefill structure

| Change | Expected gain |
|---|---|
| AllReduce: contiguous >= 2 KB transfers per block, then pipeline the write and read phases on two streams | -35 ms per chunk |
| Chunked GDN prefill with an in-kernel triangular solve (avoids the rocBLAS `trsm` hazard on HIP device 1) | -12 ms per chunk |
| Split-K WMMA for the skinny hyper-connection down-projection (80 blocks today) | -5.5 ms per chunk |
| Overlap AllReduce with compute by micro-batching | -15 to -40 ms per chunk, partly offset by MoE weight re-reads |
| Long-context decode: histogram select instead of 24 bisection passes in `k_qsa_select_top512`; GEMM-based indexer scoring | about -0.6 ms per step at 37K |

### Considered and not worth pursuing

- Host syncs between MTP phases: a few microseconds each.
- CPU PLE gather: 0.56 ms per prefill chunk.
- LM head and dense QKVZ GEMV: already at memory bandwidth.
- MoE prefill: already near its weight-bandwidth bound (about 370 GB/s).
- Moving a card to the CPU x16 slot: the 7800 XT does not run at Gen4 x16, and in tensor
  parallel both cards move the same AllReduce bytes anyway.

## 6. Acceptance criteria

- `--self-test` and `--test-wtile` pass on both GPUs. New kernels are checked bit-exact
  against the kernels they replace.
- For changes that should not alter numerics (everything in Tier 0), greedy output
  (`--chat --no-think --temp 0 --gen 300`) is byte-identical to the previous binary on the
  same prompts.
- `bench/compare_quality.py` passes.
- `bench/compare_speed.py --reps 5` shows the expected gain in `verify_steps_s` and prefill.
- Kernel log clean after the runs (`journalctl -k -b 0`).

## 7. Risks

- Bit-exactness of the Tier 0 kernels depends on the compiler contracting the same FMA
  pattern as in the original expressions. The equivalence tests catch a mismatch; if one
  shows up, the kernel stays correct but the greedy-identity check will fail, and the
  expression must be rewritten to match.
- The adaptive depth policy uses fixed per-phase cost constants measured on this machine.
  If the kernels get faster (Tier 1), re-measure them; a stale constant can only cost a few
  percent, never a regression below the slowest fixed depth.
- Everything here was measured at stock clocks. Keep it that way (see the 7800 XT SMU hang
  notes in the parent project).
