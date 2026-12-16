# Inference speed upgrade plan

Written 2026-12-17 against `0015a6e`, ROCm 10.2.0, `Qwen4-35B-A3B-UD-Q5_K_XL`, `--ctx 131072`,
on the 2-GPU setup from the README. Every number below was measured on this machine with the
built-in profiler and `rocprofv3` kernel traces. Tier 0 is implemented and its results are in
section 8; gains for Tiers 1 and 2 are estimates derived from the traces, not measurements.

## 1. Summary

The engine is limited by kernel latency, by kernel-launch overhead, and (in prefill) by the
7800 XT's PCIe Gen3 x4 link. It is not limited by compute or VRAM bandwidth:

- The two big dense GEMVs (QKVZ projection and the LM head) already stream weights at
  480-600 GB/s.
- The rest of a decode step is spread over about 1,000 small kernels, many of which are
  latency-bound or cost more to launch than to run.
- In prefill, 30% of each chunk was spent moving AllReduce payloads over a link that delivers
  2.1 GB/s.

No hardware change is needed for any tier.

| Metric (UD-Q5_K_XL) | Before | After Tier 0 (measured) | After Tiers 0-1 (est.) | After Tiers 0-2 (est.) |
|---|---:|---:|---:|---:|
| Decode, B=1 | 86 tok/s | 89 tok/s | ~120 tok/s | ~120 tok/s |
| MTP decode, coding text | 148-154 tok/s | 182-183 tok/s | ~210 tok/s | ~210 tok/s |
| MTP decode, prose | 106-115 tok/s | 118-121 tok/s | ~135 tok/s | ~135 tok/s |
| Prefill, 5.5K prompt (server) | 1948 tok/s | 2251 tok/s | ~2500 tok/s | ~3700 tok/s |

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

# End to end against a running server
python3 bench/compare_speed.py  --label build --reps 5
python3 bench/compare_quality.py --label build
```

`tg` drifts by several tok/s between loads, so compare `verify_steps_s` from
`bench/compare_speed.py`, not raw `tg`, and interleave before/after runs.

## 3. Baseline

| Path | Result |
|---|---|
| Decode, B=1, short context | 11.58 ms/tok (86 tok/s), mean of 4 interleaved runs |
| Decode, B=1, at 37K | 13.02 ms/tok (76.8 tok/s) |
| MTP=2 chat, temp 0.6, coding prompt | 148-157 tok/s |
| MTP=2 chat, temp 0.6, prose prompt | 106-116 tok/s |
| Prefill, 512-token chunk | 237 ms (2155 tok/s) |
| Prefill, 128-token chunk | 81 ms (1585 tok/s) |
| Server: pp 5.5K cold / short tg / pp 36.7K | 1948 / 119.8 / 1865 tok/s |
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
| argmax + top-k: two single-block scans of the logits | 0.30-0.43 | 4% |
| PLE bf16 GEMV and misc | 0.14 | 1% |

Examples of latency-bound kernels (GPU 0, per call): shared-expert down 18.9 us for 1.1 MB
(56 GB/s); MoE gate/up 27 us for 5.8 MB (215 GB/s); index projection 23.5 us for 2.6 MB
(111 GB/s).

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

MTP depth sweep before Tier 0 (temp 0.6, 400 generated tokens, 2 runs each):

| Depth | Coding tok/s | Coding acceptance | Prose tok/s | Prose acceptance |
|---|---|---|---|---|
| 1 | 131 / 131 | 96% / 96% | 112 / 115 | 64% / 69% |
| 2 | 148 / 154 | 88% / 89% | 115 / 106 | 51% / 44% |
| 3 | 159 / 153 | 84% / 81% | 103 / 100 | 39% / 37% |

Depth 3 is best on code and worst on prose. No fixed depth wins on both.

### 4.3 Prefill (512-token chunk, 247 ms traced)

| Stage (GPU 0) | ms | Share |
|---|---:|---:|
| AllReduce: pack 37.8 + barrier 1.1 + unpack 35.3 | 74.2 | 30% |
| Dense WMMA GEMMs: QKVZ 12.3, hyper-connection down 11.2 (80 blocks), shared expert 10.3, hyper-connection up 4.9, attention 2.6 | 41.0 | 17% |
| MoE WMMA gate/up 16.9 + down 10.1 + reduce 0.9 | 27.9 | 11% |
| `k_qsa_score_blocks`: 4.19M blocks launched, nearly all exit immediately | 21.4 | 9% |
| GDN prefill scan 20.5 + sequential conv 9.9 + norms 1.2 | 31.7 | 13% |
| Router GEMV (one block per 4 experts x token) 11.8 + top-8 0.9 | 12.7 | 5% |
| Hyper-connection RMSNorm 5.3 + gate-mean 2.3 | 7.6 | 3% |
| Flash attention 4.6, bf16 GEMM 3.9, broadcast wait 4.5, gaps 10.4, other 6.1 | 29.5 | 12% |

AllReduce moves 1 MB each way per call (Q8-packed 512 x 2048) in 128-byte pieces per block.
GPU 0's link delivers 2.1 GB/s; GPU 1 finishes its side in a fraction of the time and then
waits 55.7 ms per chunk in `k_ar_barrier`.

### 4.4 Two properties of the engine that shape the plan

**Per-kernel floor.** On the 7800 XT an almost empty kernel costs 1.7 us, and a kernel whose
grid is one to four blocks (`k_moe_router_softmax_top8`) costs 8.7 us whatever it does: a
single-wave rewrite of it, with 16 barriers removed, measured 8.3 us. Small kernels are bound
by a fixed per-launch cost, so rewriting them for less work does not help; they have to be
merged into a neighbouring launch or spread over more CUs.

**The engine is not bit-reproducible run to run.** The split-K GEMV behind the
hyper-connection down-projection sums its partials with float `atomicAdd`
(`wtile_gemm.hip`, `k_wtile_q8_gemv_splitk` and `k_wtile_gemv_splitk`), so the logits carry
about an ulp of noise and a greedy decode flips at near-ties: the same binary with the same
flags produced different text within its first twenty-odd tokens, and over 12 greedy tokens it
disagreed with itself on 29 of 99 prompts. Every other kernel avoids float atomics on purpose. This is why Tier 0
validates numerics with `bench/greedy_agreement.py` instead of byte comparison, and it is the
first item of Tier 1.

## 5. Plan

### Tier 0: small, low-risk changes

Implemented on `feat/tier0-speedup`. Every restructured kernel is bit-exact with the one it
replaces and has an equivalence check in `--test-wtile`; the acceptance gate is the greedy
agreement of section 6.

| # | Change | Where | Measured effect | Status |
|---|---|---|---|---|
| 0.1 | Launch `k_qsa_score_blocks` only over the pools that exist at the current position; grid-stride loop so the static decode graph stays correct | kernel, `launch_qsa_score_top512`, `Engine::run_layer` | 21.4 ms -> 0.19 ms per prefill chunk | done |
| 0.2 | Router GEMM for batch > 4: keep 4 expert rows in registers and walk a token tile | `k_moe_router_gemv_tiled` | 11.8 ms -> 5.8 ms per chunk | done |
| 0.3 | SSM conv for batch > 4: one thread per (channel, token); the conv window reads earlier tokens directly, the last block rewrites the state | `k_ssm_pre_gdn_parallel` | 9.9 ms -> 2.1 ms per chunk | done |
| 0.4 | `k_hc_gate_mean_q8_1` with 8 warps per block instead of 1 | kernel, launch | none on either GPU (2.27 -> 2.37 ms per chunk on GPU 0) | dropped |
| 0.5 | Replace the two single-block scans `k_argmax_f32` + `k_topk_filter_f32` by tiled passes: one block per 2048 logits, merged by the block that arrives last; the overflow path stops using the global counter once the list is full and reads float4 | both kernels, `LmReduceScratch` | 300-430 us -> 32 us per step (GPU 0) | done |
| 0.6 | Router top-8 for batch <= 4 in a single warp | `k_moe_router_softmax_top8_warp` | none: 8.7 -> 8.3 us, see 4.4 | dropped |
| 0.7 | Enqueue GPU 1's step before GPU 0's, because GPU 0's first kernel waits for GPU 1's embedding broadcast | `Engine::forward_batch`, MTP draft loop, catch-up | removes a 20-40 us wait per step; the profiler's 2.5 ms `bcast` stage was this wait plus enqueue time | done |
| 0.8 | Adaptive MTP depth: measure tokens per millisecond for each depth and use the best, probing the others every 8th cycle; `--mtp-fixed` restores a fixed depth | `MtpDepthPolicy` in `engine.cpp`, `--mtp-fixed` | see section 8.3; default maximum depth is now 3 | done |

Two things in Tier 0 did not go as first planned:

- The first version of 0.5 was one block per row. It ran on a single CU with one load in flight
  per thread and still took 85 us. The first tiled version used one global atomic per
  candidate and a scalar-loop bisection fallback, which cost 96 us whenever more than 256
  logits passed the threshold, as they do on a flat distribution.
- The first version of 0.8 modelled tokens per millisecond from per-position acceptance rates
  and hand-measured phase costs. Once it had settled on a shallow depth it never sampled a
  deeper one again, and its cost constants were stale as soon as 0.5 made drafts cheaper: on
  code it reached 139-154 tok/s against 182 for a fixed depth of 3.

### Tier 1: decode kernels

| Change | Expected gain |
|---|---|
| Sum the split-K partials in a fixed order (write, then reduce) so runs become reproducible; pair with the hyper-connection rework below | determinism, no speed change |
| Fold the shared expert into the routed-expert kernels as a ninth expert, or at least fix `k_wtile_shexp_down_gated_add_f16` (56 GB/s) | -1.0 ms per step |
| Split-K and deeper prefetch in the MoE gate/up kernel | -0.5 ms at B=1, -1.1 ms at B=3 |
| Fix B=2..4 scaling of the GEMV kernels and rebalance the split for the verify batch | about -2 to -3 ms per verify step |
| Fuse the hyper-connection mix from 6 kernels to 4: 32-block RMSNorm, no `k_zero_f32`, SiLU folded into the up-projection | -0.95 ms per step |
| Vectorise the bf16 index-projection GEMV | -0.17 ms per step |
| Merge the router GEMV and top-8 into one launch; rewriting either alone cannot get below the per-kernel floor | -0.06 ms per step |
| Make the SSM-head, vocab and shared-expert split tunable from the CLI, then re-sweep at B=3 | balance |

### Tier 2: prefill structure

| Change | Expected gain |
|---|---|
| AllReduce: contiguous >= 2 KB transfers per block, then pipeline the write and read phases on two streams | -35 ms per chunk |
| Chunked GDN prefill with an in-kernel triangular solve (avoids the rocBLAS `trsm` hazard on HIP device 1) | -12 ms per chunk |
| Split-K WMMA for the skinny hyper-connection down-projection (80 blocks today) | -5.5 ms per chunk |
| Overlap AllReduce with compute by micro-batching | -15 to -40 ms per chunk, partly offset by MoE weight re-reads |
| Long-context decode: histogram select instead of 24 bisection passes in `k_qsa_select_top512`; GEMM-based indexer scoring | about -0.6 ms per step at 37K |
| Make `cache_prompt` do something: the server ignores it, so a prompt that shares a prefix with an earlier request is served from a checkpoint and its answer depends on request history | behaviour, not speed |

### Considered and not worth pursuing

- Host syncs between MTP phases: a few microseconds each.
- CPU PLE gather: 0.56 ms per prefill chunk.
- LM head and dense QKVZ GEMV: already at memory bandwidth.
- MoE prefill: already near its weight-bandwidth bound (about 370 GB/s).
- Rewriting single-block kernels to do less work (0.4 and 0.6): bounded by the per-kernel floor.
- Moving a card to the CPU x16 slot: the 7800 XT does not run at Gen4 x16, and in tensor
  parallel both cards move the same AllReduce bytes anyway.

## 6. Acceptance criteria

- `--self-test` and `--test-wtile` pass on both GPUs. Every restructured kernel has a
  bit-exact check against the kernel it replaced, including the paths that only run on
  overflow, ties, unaligned rows and non-multiple-of-4 lengths.
- A change that passes a check must also be seen to fail one: break the kernel on purpose once
  and confirm the test catches it.
- Numerics end to end: `bench/greedy_agreement.py`. Collect the previous build's answers twice
  (their mismatch rate is the noise floor) and the new build's once; new against previous has
  to stay within the floor. Byte identity is not a usable gate (4.4).
- `bench/compare_quality.py` is unchanged: greedy 5/6, tool calling 2/2, coding 19/20. The 50K
  NIAH is 0/3 on both builds and flips between runs, so it is not evidence of anything here.
- `bench/compare_speed.py` shows the expected gain in `verify_steps_s` and prefill.
- Kernel log clean after the runs (`journalctl -k -b 0`).
- No change is kept without a measured gain.

## 7. Risks

- Bit-exactness of the restructured kernels depends on the compiler contracting the same FMA
  pattern as in the original expressions. The equivalence tests catch a mismatch; if one shows
  up, the kernel stays correct but the greedy-agreement rate rises, and the expression must be
  rewritten to match.
- The adaptive depth spends every 8th cycle probing another depth. On text where that depth is
  poor this costs a few percent; measured, adaptive max 3 is within noise of adaptive max 2 on
  prose and 10% ahead of it on code.
- The greedy-agreement floor depends on the prompt set. Compare against a fresh measurement of
  the previous build in the same session, not against the numbers in this file.
- Everything here was measured at stock clocks. Keep it that way (see the 7800 XT SMU hang
  notes in the parent project).

## 8. Tier 0 results

Baseline is the binary built from `0015a6e`; runs were interleaved in one session.

### 8.1 Micro-benchmarks (mean of 4 interleaved runs)

| Config | Before | After | Change |
|---|---:|---:|---:|
| Decode, B=1, short context | 11.58 ms/tok (86.3 tok/s) | 11.20 ms/tok (89.3 tok/s) | -0.38 ms, +3.4% |
| Decode, B=1, at 37K | 13.02 ms/tok | 12.63 ms/tok | +3.1% |
| Prefill, 512-token chunk | 237.3 ms (2157 tok/s) | 201.4 ms (2541 tok/s) | -15.1%, +17.8% |
| Prefill, 128-token chunk | 80.8 ms (1585 tok/s) | 72.2 ms (1773 tok/s) | +11.9% |

Decode gained less than the 0.7 ms first estimated for Tier 0: the top-8 kernel did not get
faster (0.6), so the saving is argmax + top-k alone.

### 8.2 Server benchmarks (`bench/compare_speed.py`, n=2, baseline `--mtp 2`, new default)

| Metric | Before | After | Change |
|---|---:|---:|---:|
| pp, 5.5K prompt, cold | 1948 tok/s | 2251 tok/s | +15.5% |
| Short tg (3 tasks) | 119.8 tok/s | 133.8 tok/s | +11.7% |
| Short verify steps/s | 56.9 | 60.7 | +6.6% |
| pp at 36.7K | 1865 tok/s | 2115 tok/s | +13.4% |
| tg at 36.7K | 110.8 tok/s | 112.6 tok/s | +1.6% |
| Prefix restore | 232 ms | 211 ms | -9% |

Quality (`bench/compare_quality.py`): greedy 5/6, tool calling 2/2, coding 19/20 on both, with
the same failing items.

### 8.3 MTP depth (temp 0.6, 400 generated tokens)

Fixed depths, tok/s, before -> after (2 runs each):

| Depth | Coding | Prose |
|---|---|---|
| 1 | 131 -> 137 / 136 | 112-115 -> 123 / 121 |
| 2 | 148-157 -> 167 / 172 | 106-116 -> 123 / 127 |
| 3 | 153-163 -> 182 / 184 | 100-105 -> 113 / 114 |

Adaptive policy with maximum depth 3 (5 runs): coding 183, 183, 183, 175, 184; prose 121, 118,
118, 123, 117; a prompt that starts as prose and turns into code 145, 144, 138, 142, 143
(fixed 3 on the same prompt: 142, 143, 143). Against the previous default (fixed 2) that is
+16-23% on code and +6-10% on prose.

Phase costs after Tier 0, measured from the fixed-depth runs: one draft step ~1.2 ms, a cycle
with one draft 14.1 ms, with two 16.4 ms, with three 19.4 ms.

### 8.4 Numerics

- `--test-wtile`: router GEMV, SSM conv (outputs and slot state), argmax, top-k and the indexer
  score grid are bit-exact against the reference kernels on gfx1101 and gfx1200. With the
  top-k threshold changed by 1.0 as a check, the test fails as it should.
- `bench/greedy_agreement.py`, 99 prompts: previous build against itself 0/99 different at
  1 token and 29/99 at 12 tokens; new against previous 1/99 and 33/99. The single differing
  prompt at 1 token is a long one on which both builds flip between `**` and `Tensor`
  between runs.
