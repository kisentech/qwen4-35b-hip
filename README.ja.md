# qwen4-35b-hip

> [English README is available here (README.md)](README.md)

**Qwen4-35B-A3B** と異種デュアル GPU ローカル LLM サーバに特化した推論エンジン。

> **位置づけと制約**: 本リポジトリは、特定の異種 2 枚構成（`RX 7800 XT` + `RX 9060 XT`）と特定モデル（`qwen4exp`: 40 層・256 experts・HC 4・PLE layer 1）を対象とした**研究・参照実装**です。2 GPU 分割（`include/qwen4/config.hpp` の `SplitPlan`）およびモデル定数がハードコードされているため、単一 GPU や他のハードウェア・モデル構成ではそのまま動作しません。

---

## アーキテクチャ概要（なぜ約 2 倍速いのか）

- **RDNA3/4 Wave32 専用の 16×32 重みタイル再パック（`include/qwen4/wtile.hpp`）**: GGUF の `Q8_0` / `Q6_K` / `Q5_K` 重みを Wave32 レーン配置に合わせた `16×32` タイル（`WTileQ8` / `WTileQ6` / `WTileQ5`）へ再パックし、K 方向の完全コアレス読み込みと逆量子化オーバーヘッド削減を実現。
- **帯域比に応じた非対称テンソル並列 BIA-TP（`include/qwen4/config.hpp`）**: レイヤー分割で片方の GPU が待機するのを避け、SSM ヘッド（`10:6`）・語彙行（`158976:89344`）・Shared/Routed MoE Expert FFN を 2 枚の GPU の帯域比に応じて分割し並列実行。
- **全二重 SDMA AllReduce とコヒーレントホスト Broadcast**: AllReduce にはダブルバッファ全二重 SDMA（`hipMemcpyPeerAsync`）、Broadcast にはコヒーレントマップドホストメモリ（`hipHostMallocMapped | hipHostMallocCoherent`）を用い、異種 RDNA3/4 + PCIe Gen3 x4 環境でも PCIe P2P / RCCL に依存しない低遅延同期を実装。
- **静的デュアル GPU HIP Graph と 4 スロット MTP ロールバック**: デコード・MTP ドラフト・キャッチアップの各経路を静的デュアル GPU HIP Graph 化してホスト起動オーバーヘッドを削減し、4 スロットの状態リングで投機デコード（MTP）の検証・ロールバックを高速化。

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

> **比較の前提**: `llama.cpp` 側は、異種 RDNA3/4 + PCIe Gen3 x4 環境で安定動作する汎用ベースラインとして `-sm layer`（レイヤー分割＝片方 GPU が待機）および `GGML_CUDA_DISABLE_GRAPHS=1` で測定しています。一方、`qwen4-35b-hip` はこの制約に特化した非対称テンソル並列（BIA-TP）＋静的デュアル GPU HIP Graph を採用しています。約 2 倍の高速化は同一並列方式でのカーネル単体比較ではなく、「汎用レイヤー分割ベースラインに対し、専用エンジンで BIA-TP + HIP Graph を組むとここまで伸びる」というエンドツーエンドの実測値です。

### ベンチマークツール

[独自ツール](bench/compare_speed.py)

### サーバ起動フラグ

**qwen4-35b-hip**:
```sh
# UD-Q5_K_XL（全層 VRAM 常駐、動的 MTP 最大 3 がデフォルト）
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --ctx 131072 --host 127.0.0.1 --port 8080

# UD-Q6_K_XL（RAM MoE オフロード）
./build/qwen4-35b-hip --serve models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --ctx 131072 --mtp 2 --host-moe-layers 4 --host 127.0.0.1 --port 8080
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


### 測定結果（`qwen4-35b-hip` Tier 2: `n=2`, `llama.cpp` ベースライン: `n=5`, 平均 ± 標準偏差）


| Quant | Engine | pp 5.5K (t/s) | pp 37K (t/s) | 短文 tg (t/s) | 37K tg (t/s) | キャッシュ復元 (ms) | Peak VRAM (GiB) | 最小空き VRAM (7800 / 9060) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UD-Q5_K_XL** | `llama.cpp` | 2026.9 ± 190.5 | 2031.2 ± 19.6 | 60.18 ± 0.57 | 53.38 ± 1.17 | 564.7 ± 3.2 | 31.71 | 192 / 9 MiB |
| **UD-Q5_K_XL** | **`qwen4-35b-hip` (`host=0`)** | **2513.8 ± 4.1** (**1.24×**) | **2372.1 ± 3.8** (**1.17×**) | **137.41 ± 4.15** (**2.28×**) | **124.60 ± 3.58** (**2.33×**) | **193.2 ± 0.2** (**2.92×**) | **31.11** | **316 / 498 MiB** |
| **UD-Q6_K_XL** | `llama.cpp` (5層RAM+MoEキャッシュ) | 1159.5 ± 70.5 | 1084.0 ± 1.9 | 58.65 ± 0.84 | 50.64 ± 0.60 | 690.7 ± 4.4 | 31.51 | 196 / 211 MiB |
| **UD-Q6_K_XL** | **`qwen4-35b-hip` (`host=4`)** | **1884.6 ± 13.0** (**1.63×**) | **1794.2 ± 28.4** (**1.66×**) | **94.72 ± 0.16** (**1.61×**) | **89.03 ± 0.58** (**1.76×**) | **257.4 ± 0.4** (**2.68×**) | **30.84** | **517 / 573 MiB** |

> **UD-Q6_K_XL 全層 VRAM 常駐（`--host-moe-layers 0`, `--ctx 40960`, 最大 `73728`）**: `pp 5.5K = 2482.2 ± 7.4`、`pp 37K = 2353.8 ± 11.7`、`短文 tg = 133.03 ± 4.25`、`37K tg = 124.89 ± 1.39`、`キャッシュ復元 = 194.5 ± 2.3 ms`。

### タスク別・Verify ステップ速度の内訳（平均 ± 標準偏差）

| Quant | 項目 | `llama.cpp` | **`qwen4-35b-hip`** | 速度比 |
| :--- | :--- | :---: | :---: | :---: |
| **UD-Q5_K_XL** | 短文 `vsteps/s`（`prose / coding / fiction` tg） | 28.02 ± 0.04 (`55.0 / 75.9 / 49.6`) | **64.88 ± 0.98** (`123.4 / 173.8 / 115.0`) | **2.32×** |
| **UD-Q5_K_XL** | 37K `vsteps/s`（`prose / coding / fiction` tg） | 24.40 ± 0.03 (`53.8 / 61.8 / 44.6`) | **63.35 ± 4.63** (`113.9 / 144.4 / 115.6`) | **2.60×** |
| **UD-Q5_K_XL** | MTP オフ デコード（`MTP=0`, `B=1`） | 38.5 – 40.0 tok/s | **105.76 tok/s** (`9.46 ms/tok`) | **2.68×** |
| **UD-Q6_K_XL** | 短文 `vsteps/s`（`prose / coding / fiction` tg） | 27.00 ± 0.16 (`54.2 / 72.4 / 49.4`) | **48.69 ± 0.24** (`88.4 / 112.8 / 83.0`) | **1.80×** |
| **UD-Q6_K_XL** | 37K `vsteps/s`（`prose / coding / fiction` tg） | 23.42 ± 0.19 (`51.3 / 57.6 / 43.0`) | **49.55 ± 0.12** (`88.7 / 97.4 / 81.0`) | **2.12×** |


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
# 0. WTileQ8 / WTileQ6 / WTileQ5 再パック等価性の CPU セルフテスト
./build/qwen4-35b-hip --self-test

# 1. GPU プローブ & 分割 GGUF 確認
./build/qwen4-35b-hip --probe /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf

# 2. 単発 CLI チャット
./build/qwen4-35b-hip /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --chat --no-think --prompt "クイックソートを3行で説明してください。" --gen 128 --temp 0

# 3. OpenAI 互換 HTTP サーバー起動 (/health, /v1/models, /v1/chat/completions, /v1/completions)
# デフォルトは --host 127.0.0.1（ローカルホスト限定）
# UD-Q5_K_XL, 全層 VRAM 常駐（動的 MTP 最大 3 がデフォルト）
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072

# UD-Q6_K_XL, 131K コンテキスト維持・4層ホスト RAM MoE オフロード
# （オフロード無しの全層 VRAM 常駐は --host-moe-layers 0 かつ --ctx 65536〜73728）
./build/qwen4-35b-hip --serve /path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072 --mtp 2 --host-moe-layers 4
# 必要に応じて --api-key-file api.key を指定
```

> **MTP ドラフト深度**: `--mtp N`（デフォルト 3）は 1 回の verify ステップあたりのドラフトトークン数の*上限*です。デプスごとのトークン/ミリ秒を実測して最も速いデプスを使い、8 サイクルに 1 回は他のデプスを試して推定を更新します。ドラフトがほぼ常に受理されるコードではデプス 3 が有利、散文ではデプス 1-2 が有利になります。`--mtp-fixed` で固定深度に戻ります（`--mtp 2 --mtp-fixed` が以前のバージョンの挙動です）。

> **サーバ運用・セキュリティ上の注意**: `src/server.cpp` は TLS 非対応のシングルスレッド逐次処理 HTTP サーバです（`Access-Control-Allow-Origin: *`、受信タイムアウト 30 秒、リクエストボディ上限 64 MiB）。通常はデフォルトの `--host 127.0.0.1` のまま利用し、`--host 0.0.0.0` を指定する場合は信頼できる LAN / VPN または TLS 終端リバースプロキシ配下に限定し、`--api-key-file` と併用してください。

### ベンチマーク・品質検証の再現

```sh
# WTile 逆量子化セルフテスト（Q8_0 / Q6_K / Q5_K と生 GGUF 参照実装の比較、CPU のみで実行可）
./build/qwen4-35b-hip --self-test

# 速度ベンチマーク（qwen4-35b-hip / llama-server 共通）
python3 bench/compare_speed.py --label "qwen4-35b-hip v2" --reps 5 --base-url http://127.0.0.1:8080

# 品質ベンチマーク（Greedy / 50K NIAH / Tool Call / Python コーディング20問・サブプロセス実行）
python3 bench/compare_quality.py --label "qwen4-35b-hip v2" --base-url http://127.0.0.1:8080

# 数値変更の検証。Tier 1 での float atomicAdd 廃止により、このエンジンは実行ごとに決定論的です
# （greedy 自己一致 0/99 不一致）。old_a.json vs old_b.json で決定論を確認し、
# old_a.json vs new_a.json で出力変化の有無を評価します。
python3 bench/greedy_agreement.py collect --out old_a.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py collect --out old_b.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py collect --out new_a.json --base-url http://127.0.0.1:8080
python3 bench/greedy_agreement.py compare old_a.json old_b.json
python3 bench/greedy_agreement.py compare old_a.json new_a.json

# rocprofv3 トレースのカーネル別内訳（モード: decode, mtp, prefill）
rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- ./build/qwen4-35b-hip MODEL --bench-pos 8 --gen 2
python3 bench/analyze_trace.py decode OUT/k_kernel_trace.csv
```

> **品質検証についての補足**: `--self-test` で独自リパック（`WTileQ8` / `WTileQ6` / `WTileQ5`）の逆量子化精度を検証でき、`bench/compare_quality.py` でエンドツーエンドの応答品質を確認できます（コーディング 20 問は 5 秒タイムアウト付きの子サブプロセスで実行しますが、完全な OS サンドボックスではありません）。なお、`llama.cpp` との Perplexity（PPL）比較や logit 誤差の実測値は今後追記予定です。

---

## ライセンス

[MIT License](LICENSE)
