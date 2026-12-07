# qwen4-35b-hip

> [English README is available here (README.md)](README.md)

**Qwen4-35B-A3B**と私のローカルLLMサーバに特化した推論エンジン。

---

## ハードウェア

- **CPU**: AMD Ryzen 5 3600
- **RAM**: DDR4 48 GB (3200 MT/s)
- **GPU**:
  - **1枚目**: AMD Radeon RX 9060 XT (16 GiB, `gfx1200`, PCIe Gen4 x16)
  - **2枚目**: AMD Radeon RX 7800 XT (16 GiB, `gfx1101`, PCIe Gen3 x4, ジャンク品、Gen4 x16で動作しない)
  
## ソフトウェア 

- **OS**: Gentoo Linux (Kernel 6.18.67)
- **ROCm**: ROCm **10.2.0**
- **llama.cpp（比較用）**: `e07f2c6c`

## 推論速度（llama.cppとの比較）

### ベンチマークツール

[独自ツール](bench/compare_speed.py) 

### サーバ起動フラグ

**qwen4-35b-hip**:
```sh
# UD-Q5_K_XL(全層VRAM常駐）
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --ctx 131072 --mtp 2 --host 0.0.0.0 --port 8080

# UD-Q6_K_XL（RAM MoEオフロード）
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --ctx 131072 --mtp 2 --host-moe-layers 4 --host 0.0.0.0 --port 8080
```
**llama.cpp CMakeビルド設定**:
```sh
cmake -B build-hip10 -G "Unix Makefiles" -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release \
  -DAMDGPU_TARGETS="gfx1200;gfx1101" -DGPU_TARGETS="gfx1200;gfx1101" \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include" \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON \
  -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16;bf16-bf16"
```
**llama-server**：
```sh
# UD-Q5_K_XL（全層VRAM 常駐）
HSA_ENABLE_SDMA=1 GPU_PINNED_MIN_XFER_SIZE=1048576 GGML_CUDA_DISABLE_GRAPHS=1 \
./llama.cpp/build-hip10/bin/llama-server \
  -m models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  -ngl 99 -sm layer -ts 1.05,1 -t 6 -c 131072 -ctk f16 -ctv f16 \
  --load-mode none -np 1 -ub 512 --cache-ram 8192 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0

# UD-Q6_K_XL（RAM MoEオフロード）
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


### 測定結果（`n=5`, 平均 ± 標準偏差）


| Quant | Engine | pp 5.5K (t/s) | pp 37K (t/s) | 短文 tg (t/s) | 37K tg (t/s) | キャッシュ復元 (ms) | Peak VRAM (GiB) | 最小空き VRAM (7800 / 9060) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UD-Q5_K_XL** | `llama.cpp` | 2026.9 ± 190.5 | 2031.2 ± 19.6 | 60.18 ± 0.57 | 53.38 ± 1.17 | 564.7 ± 3.2 | 31.71 | 192 / 9 MiB |
| **UD-Q5_K_XL** | **`qwen4-35b-hip` (`host=0`)** | 1963.0 ± 0.9 | 1868.2 ± 1.6 | **123.65 ± 1.82** (**2.05×**) | **110.46 ± 1.35** (**2.07×**) | **232.0 ± 0.5** (**2.43×**) | **31.03** | **294 / 599 MiB** |
| **UD-Q6_K_XL** | `llama.cpp` (5層RAM+MoEキャッシュ) | 1159.5 ± 70.5 | 1084.0 ± 1.9 | 58.65 ± 0.84 | 50.64 ± 0.60 | 690.7 ± 4.4 | 31.51 | 196 / 211 MiB |
| **UD-Q6_K_XL** | **`qwen4-35b-hip` (`host=4`)** | **1554.2 ± 1.1** (**1.34×**) | **1503.1 ± 5.6** (**1.39×**) | **88.00 ± 0.77** (**1.50×**) | **79.91 ± 1.07** (**1.58×**) | **296.5 ± 3.8** (**2.33×**) | **30.76** | **497 / 676 MiB** |

### タスク別・Verify ステップ速度の内訳（`n=5`, 平均 ± 標準偏差）

| Quant | 項目 | `llama.cpp` | **`qwen4-35b-hip`** | 速度比 |
| :--- | :--- | :---: | :---: | :---: |
| **UD-Q5_K_XL** | 短文 `vsteps/s`（`prose / coding / fiction`） | 28.02 ± 0.04 (`55.0 / 75.9 / 49.6`) | **56.67 ± 0.08** (`113.6 / 154.7 / 102.6`) | **2.02×** |
| **UD-Q5_K_XL** | 37K `vsteps/s`（`prose / coding / fiction`） | 24.40 ± 0.03 (`53.8 / 61.8 / 44.6`) | **52.52 ± 0.23** (`109.2 / 130.5 / 91.7`) | **2.15×** |
| **UD-Q5_K_XL** | MTP オフ デコード（`MTP=0`, `B=1`） | 38.5 – 40.0 tok/s | **89.59 tok/s** (`11.16 ms/tok`) | **2.27×** |
| **UD-Q6_K_XL** | 短文 `vsteps/s`（`prose / coding / fiction`） | 27.00 ± 0.16 (`54.2 / 72.4 / 49.4`) | **40.51 ± 0.02** (`82.3 / 108.8 / 72.9`) | **1.50×** |
| **UD-Q6_K_XL** | 37K `vsteps/s`（`prose / coding / fiction`） | 23.42 ± 0.19 (`51.3 / 57.6 / 43.0`) | **38.18 ± 0.07** (`75.7 / 93.1 / 71.0`) | **1.63×** |


---

## ビルド方法

**ROCm**（`amdclang++` / `hip::host`）および **CMake ≥ 3.24** が必要

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DROCM_PATH="${ROCM_PATH:-/opt/rocm}" \
  -DCMAKE_HIP_ARCHITECTURES="gfx1101;gfx1200"
cmake --build build -j $(nproc)
```

---

## 使い方

```sh
# 1. GPU プローブ & 分割 GGUF 確認
./build/qwen4-35b-hip --probe /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf

# 2. 単発 CLI チャット
./build/qwen4-35b-hip /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --chat --no-think --prompt "クイックソートを3行で説明してください。" --gen 128 --temp 0

# 3. OpenAI 互換 HTTP サーバー起動 (/health, /v1/models, /v1/chat/completions, /v1/completions)
# UD-Q5_K_XL, 全層 VRAM 常駐
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --host 0.0.0.0 --port 8080 --ctx 131072 --mtp 2

# UD-Q6_K_XL, 131K コンテキスト維持・4層ホスト RAM MoE オフロード
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --host 0.0.0.0 --port 8080 --ctx 131072 --mtp 2 --host-moe-layers 4
# 必要に応じて --api-key-file api.key を指定
```

### ベンチマークの再現

```sh
# 速度ベンチマーク（qwen4-35b-hip / llama-server 共通）
python3 bench/compare_speed.py --label "qwen4-35b-hip v2" --reps 5 --base-url http://127.0.0.1:8080

# 品質ベンチマーク（Greedy / 50K NIAH / Tool Call / Python コーディング20問）
python3 bench/compare_quality.py --label "qwen4-35b-hip v2" --base-url http://127.0.0.1:8080
```

---

## ライセンス

[MIT License](LICENSE)
