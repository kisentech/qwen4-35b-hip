# qwen4-35b-hip

> [日本語版 README はこちら (README.ja.md)](README.ja.md)

A dedicated inference engine tailored to **Qwen4-35B-A3B** and my heterogeneous dual-GPU local LLM server.

> **Scope & Positioning**: This repository is a **research / reference implementation** demonstrating heterogeneous AMD RDNA3/4 tensor parallelism on a specific 2-GPU setup (`RX 7800 XT` + `RX 9060 XT`) and model architecture (`qwen4exp`: 40 layers, 256 experts, HC 4, PLE layer 1). The 2-GPU split (`SplitPlan` in `include/qwen4/config.hpp`) and model constants are hardcoded, so it will **not** run out-of-the-box on single-GPU systems or arbitrary hardware/model configurations.

---

## Architecture Overview (Why ~2× Faster)

- **RDNA3/4 Wave32 Native Weight Tiles (`include/qwen4/wtile.hpp`)**: Repacks GGUF `Q8_0` / `Q6_K` / `Q5_K` matrices into `16×32` tiles (`WTileQ8` / `WTileQ6` / `WTileQ5`) mapped directly to Wave32 lanes for 100% coalesced K-dimension streaming and minimal dequantization bit-twiddling.
- **Bandwidth-Imbalance-Aware Tensor Parallelism — BIA-TP (`include/qwen4/config.hpp`)**: Splits SSM heads (`10:6`), vocabulary rows (`158976:89344`), and expert FFN slices across both GPUs to match their memory bandwidth rather than alternating layer-by-layer.
- **Coherent Mapped Host-Memory AllReduce / Broadcast**: Exchanges activations between GPUs through `hipHostMallocMapped | hipHostMallocCoherent` buffers with lightweight sequence flags, avoiding PCIe P2P / RCCL overhead on mixed RDNA3/4 + PCIe Gen3 x4 hardware.
- **Static Dual-GPU HIP Graphs & 4-Slot MTP Rollback**: Captures decode, MTP draft, and catch-up paths into static dual-GPU HIP Graphs to eliminate host launch overhead, backed by a 4-slot state ring for speculative MTP verification and rollback.

---

## Hardware

- **CPU**: AMD Ryzen 5 3600
- **RAM**: DDR4 48 GB (3200 MT/s)
- **GPU**:
  - **GPU 1**: AMD Radeon RX 9060 XT (16 GiB, `gfx1200`, PCIe Gen4 x16)
  - **GPU 2**: AMD Radeon RX 7800 XT (16 GiB, `gfx1101`, PCIe Gen3 x4, junk/faulty card that does not work on Gen4 x16)

## Software

- **OS**: Gentoo Linux (Kernel 6.18.67)
- **ROCm**: ROCm **10.2.0**
- **llama.cpp (baseline)**: `e07f2c6c`

## Inference Speed (vs `llama.cpp`)

> **Comparison Premise**: `llama.cpp` is measured with `-sm layer` (pipeline/layer split where one GPU idles while the other computes) and `GGML_CUDA_DISABLE_GRAPHS=1` as the stable general-purpose baseline on this heterogeneous RDNA3/4 + PCIe Gen3 x4 machine. `qwen4-35b-hip` uses dedicated BIA-TP + static dual-GPU HIP Graphs. The ~2× decode speedup therefore reflects the end-to-end gain of a hardware-tailored TP + HIP Graph engine over a generic layer-split baseline under these constraints, rather than a kernel-only comparison under identical parallelism.

### Benchmark Tool

[Custom benchmark script](bench/compare_speed.py)

### Server Launch Flags

**qwen4-35b-hip**:
```sh
# UD-Q5_K_XL (100% VRAM resident)
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --ctx 131072 --mtp 2 --host 127.0.0.1 --port 8080

# UD-Q6_K_XL (host RAM MoE offload)
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --ctx 131072 --mtp 2 --host-moe-layers 4 --host 127.0.0.1 --port 8080
```

**llama.cpp CMake build flags**:
```sh
cmake -B build-hip10 -G "Unix Makefiles" -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DAMDGPU_TARGETS="gfx1200;gfx1101" -DGPU_TARGETS="gfx1200;gfx1101" \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include" \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16;bf16-bf16"
```

**llama-server**:
```sh
# UD-Q5_K_XL (100% VRAM resident)
HSA_ENABLE_SDMA=1 GPU_PINNED_MIN_XFER_SIZE=1048576 GGML_CUDA_DISABLE_GRAPHS=1 \
./llama.cpp/build-hip10/bin/llama-server \
  -m models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  -ngl 99 -sm layer -ts 1.05,1 -t 6 -c 131072 -ctk f16 -ctv f16 \
  --load-mode none -np 1 -ub 512 --cache-ram 8192 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0

# UD-Q6_K_XL (host RAM MoE offload)
HSA_ENABLE_SDMA=1 GPU_PINNED_MIN_XFER_SIZE=1048576 GGML_CUDA_DISABLE_GRAPHS=1 \
./llama.cpp/build-hip10/bin/llama-server \
  -m models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  -ngl 99 -sm layer -dev ROCm1,ROCm0 -ts 20,21 -t 6 -c 131072 -ctk f16 -ctv f16 \
  -ot 'blk\.(18|19|37|38|39)\.ffn_(up|down|gate)_exps=CPU' \
  --moe-cache-mib 1024 --moe-cache-cpu-share 0.9 \
  --load-mode none -np 1 -ub 512 --cache-ram 8192 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0
```

### Results (`n=5`, mean ± std)

| Quant | Engine | pp 5.5K (t/s) | pp 37K (t/s) | Short tg (t/s) | 37K tg (t/s) | Cache Restore (ms) | Peak VRAM (GiB) | Min Free VRAM (7800 / 9060) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UD-Q5_K_XL** | `llama.cpp` | 2026.9 ± 190.5 | 2031.2 ± 19.6 | 60.18 ± 0.57 | 53.38 ± 1.17 | 564.7 ± 3.2 | 31.71 | 192 / 9 MiB |
| **UD-Q5_K_XL** | **`qwen4-35b-hip` (`host=0`)** | 1963.0 ± 0.9 | 1868.2 ± 1.6 | **123.65 ± 1.82** (**2.05×**) | **110.46 ± 1.35** (**2.07×**) | **232.0 ± 0.5** (**2.43×**) | **31.03** | **294 / 599 MiB** |
| **UD-Q6_K_XL** | `llama.cpp` (5 RAM layers + MoE cache) | 1159.5 ± 70.5 | 1084.0 ± 1.9 | 58.65 ± 0.84 | 50.64 ± 0.60 | 690.7 ± 4.4 | 31.51 | 196 / 211 MiB |
| **UD-Q6_K_XL** | **`qwen4-35b-hip` (`host=4`)** | **1554.2 ± 1.1** (**1.34×**) | **1503.1 ± 5.6** (**1.39×**) | **88.00 ± 0.77** (**1.50×**) | **79.91 ± 1.07** (**1.58×**) | **296.5 ± 3.8** (**2.33×**) | **30.76** | **497 / 676 MiB** |

### Per-Task & Verify Steps/s Breakdown (`n=5`, mean ± std)

| Quant | Metric | `llama.cpp` | **`qwen4-35b-hip`** | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **UD-Q5_K_XL** | Short `vsteps/s` (`prose / coding / fiction`) | 28.02 ± 0.04 (`55.0 / 75.9 / 49.6`) | **56.67 ± 0.08** (`113.6 / 154.7 / 102.6`) | **2.02×** |
| **UD-Q5_K_XL** | 37K `vsteps/s` (`prose / coding / fiction`) | 24.40 ± 0.03 (`53.8 / 61.8 / 44.6`) | **52.52 ± 0.23** (`109.2 / 130.5 / 91.7`) | **2.15×** |
| **UD-Q5_K_XL** | Decode without MTP (`MTP=0`, `B=1`) | 38.5 – 40.0 tok/s | **89.59 tok/s** (`11.16 ms/tok`) | **2.27×** |
| **UD-Q6_K_XL** | Short `vsteps/s` (`prose / coding / fiction`) | 27.00 ± 0.16 (`54.2 / 72.4 / 49.4`) | **40.51 ± 0.02** (`82.3 / 108.8 / 72.9`) | **1.50×** |
| **UD-Q6_K_XL** | 37K `vsteps/s` (`prose / coding / fiction`) | 23.42 ± 0.19 (`51.3 / 57.6 / 43.0`) | **38.18 ± 0.07** (`75.7 / 93.1 / 71.0`) | **1.63×** |

---

## Build

Requires **ROCm** (`amdclang++` / `hip::host`) and **CMake ≥ 3.24**.

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DROCM_PATH="${ROCM_PATH:-/opt/rocm}" \
  -DCMAKE_HIP_ARCHITECTURES="gfx1101;gfx1200"
cmake --build build -j $(nproc)
```

---

## Usage

```sh
# 0. Run CPU self-test for WTileQ8 / WTileQ6 / WTileQ5 repack equivalence
./build/qwen4-35b-hip --self-test

# 1. Probe GPUs & inspect split GGUF
./build/qwen4-35b-hip --probe /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf

# 2. Single-shot CLI chat
./build/qwen4-35b-hip /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --chat --no-think --prompt "Explain quicksort in 3 lines." --gen 128 --temp 0

# 3. OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions, /v1/completions)
# Defaults to --host 127.0.0.1 (localhost only)
# UD-Q5_K_XL, 100% VRAM resident
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072 --mtp 2

# UD-Q6_K_XL, 131K context via 4-layer host RAM MoE offload
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072 --mtp 2 --host-moe-layers 4
# Optional: --api-key-file api.key
```

> **MTP Draft Depth**: `--mtp N` (default 3) is the *maximum* number of draft tokens per verify step. The engine measures tokens per millisecond for each depth and uses the fastest one, probing the other depths every 8th cycle: depth 3 pays off when drafts are almost always accepted (code), depth 1-2 on prose. `--mtp-fixed` restores a fixed depth (`--mtp 2 --mtp-fixed` is the behaviour of earlier versions). See [PLAN-SPEEDUP.md](PLAN-SPEEDUP.md) for the profile behind this and the measured numbers.

> **Server Security Note**: `src/server.cpp` is a minimal single-threaded sequential HTTP server without TLS and with permissive CORS (`Access-Control-Allow-Origin: *`), a 30 s client receive timeout, and a 64 MiB request body cap. Keep `--host 127.0.0.1` by default; only pass `--host 0.0.0.0` on a trusted LAN / VPN or behind a TLS-terminating reverse proxy, and pair it with `--api-key-file`.

### Reproducing the Benchmarks & Quality Checks

```sh
# WTile dequantization self-test (Q8_0 / Q6_K / Q5_K vs raw GGUF reference, CPU-only)
./build/qwen4-35b-hip --self-test

# Speed benchmark (works against both qwen4-35b-hip and llama-server)
python3 bench/compare_speed.py --label "qwen4-35b-hip v2" --reps 5 --base-url http://127.0.0.1:8080

# Quality benchmark (greedy, 50K NIAH, tool calling, 20 Python coding tasks in subprocess)
python3 bench/compare_quality.py --label "qwen4-35b-hip v2" --base-url http://127.0.0.1:8080

# Numerics check for a code change. The engine is not bit-reproducible run to run (float atomics
# in the split-K GEMV), so greedy answers are compared statistically: the previous build against
# itself gives the noise floor, previous against new has to stay within it.
python3 bench/greedy_agreement.py collect --out old_a.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py collect --out old_b.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py collect --out new_a.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py compare old_a.json old_b.json
python3 bench/greedy_agreement.py compare old_a.json new_a.json

# Per-kernel breakdown of a rocprofv3 trace (modes: decode, mtp, prefill)
rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- ./build/qwen4-35b-hip MODEL --bench-pos 8 --gen 2
python3 bench/analyze_trace.py decode OUT/k_kernel_trace.csv
```

> **Quality Verification Note**: `--self-test` verifies `WTileQ8` / `WTileQ6` / `WTileQ5` repacking against raw GGUF block dequantization, and `bench/compare_quality.py` checks end-to-end greedy outputs, 50K NIAH, tool calling, and 20 Python coding tasks (executed in a 5 s-timeout child subprocess, not a full OS sandbox). Full Perplexity (PPL) / logit-difference benchmarks against `llama.cpp` are not yet published here.

---

## License

[MIT License](LICENSE)
