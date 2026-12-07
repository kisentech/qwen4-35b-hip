#!/usr/bin/env python3
"""Unified speed benchmark for OpenAI-compatible inference servers
(llama-server, qwen4-35b-hip, qwen27b-hip).

Measures under identical /v1/chat/completions requests:
  1. Cold ~8K prefill throughput (cache bypassed)
  2. Short real-task decode throughput & verify steps/s (technical-prose, coding, fiction)
  3. Long-context (~53K tokens) cold prefill, cached prefix restore TTFT, and depth decode
  4. 4 Hz peak VRAM usage and minimum VRAM headroom across the entire run

Usage:
  python3 bench/compare_speed.py --label "qwen4-35b-hip v2" --reps 5 \
    [--base-url http://127.0.0.1:8080] [--api-key-file api.key] [--save out.json]
"""
import argparse
import glob
import json
import os
import pathlib
import statistics
import threading
import time
import urllib.request

SHORT_TASKS = [
    ("technical-prose",
     "Explain how a copy-on-write filesystem snapshot works, and why it makes "
     "rollback cheap but fragmentation worse over time. Write flowing prose, not "
     "bullet points."),
    ("coding",
     "Write a Python class `RingBuffer` with a fixed capacity supporting append, "
     "pop_oldest, __len__ and __iter__, overwriting the oldest element when full. "
     "Include docstrings and three unit tests."),
    ("fiction",
     "Write the opening of a short story about a lighthouse keeper who discovers "
     "the light has been answering someone. Literary style, present tense."),
]

DEPTH_TASKS = [
    ("technical-prose",
     "Based on the documentation above, explain in flowing prose how to build and "
     "run the server with GPU offload and what the main pitfalls are. No bullet points."),
    ("coding",
     "Write a Python script that calls the /v1/chat/completions endpoint described "
     "above, streams the reply, and prints tokens per second at the end. Include "
     "docstrings and two unit tests."),
    ("fiction",
     "Write the opening of a short story about an engineer who realises the "
     "documentation above was written by the model it describes. Literary style, "
     "present tense."),
]


def make_synthetic_corpus(target_bytes: int) -> str:
    """Deterministic fallback corpus when no external prompt text file is supplied."""
    paragraphs = [
        "Section {i}: Server Architecture and GPU Offload Notes.\n"
        "The inference server exposes an OpenAI-compatible HTTP endpoint at /v1/chat/completions "
        "supporting streaming Server-Sent Events (SSE), tool calling, and prefix state caching. "
        "When configuring multi-GPU tensor parallelism across asymmetric PCIe topologies, balance "
        "memory-bandwidth-bound GEMV projections according to each GPU's measured VRAM bandwidth "
        "while keeping cross-device AllReduce payloads compact.\n",
        "Subsection {i}.1: Build Flags and Runtime Verification.\n"
        "Compile with Release optimizations enabled and target the exact gfx architectures installed "
        "in the host. After loading a quantized GGUF model, verify /health returns HTTP 200 and "
        "confirm peak VRAM headroom remains above 250 MiB under long-context prefill and speculative "
        "decoding workloads. Avoid mixing incompatible cache quantization formats with speculative "
        "draft caches unless explicitly benchmarked.\n",
        "Subsection {i}.2: Prefix Caching and Streaming Clients.\n"
        "Clients reusing a shared system prompt or repository context benefit from periodic recurrent "
        "state checkpoints paired with VRAM KV-cache reuse. To measure end-to-end throughput, record "
        "prompt_ms, prompt_per_second, predicted_per_second, and speculative draft acceptance counts "
        "from the response timings object.\n",
    ]
    chunks = []
    total = 0
    idx = 1
    while total < target_bytes:
        block = "\n".join(p.format(i=idx) for p in paragraphs) + "\n"
        chunks.append(block)
        total += len(block)
        idx += 1
    return "".join(chunks)[:target_bytes]


def load_text_or_synthetic(path_str: str, fallback_bytes: int) -> str:
    if path_str:
        p = pathlib.Path(path_str)
        if p.exists():
            return p.read_text()
    return make_synthetic_corpus(fallback_bytes)


def read_vram_mib():
    out = {}
    for p in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        used_p = pathlib.Path(p) / "mem_info_vram_used"
        tot_p = pathlib.Path(p) / "mem_info_vram_total"
        dev_p = pathlib.Path(p) / "device"
        if not used_p.exists():
            continue
        did = dev_p.read_text().strip()
        name = "RX7800XT" if did == "0x747e" else ("RX9060XT" if did == "0x7590" else did)
        used = int(used_p.read_text().strip()) // (1024 * 1024)
        tot = int(tot_p.read_text().strip()) // (1024 * 1024)
        out[name] = {"used_mib": used, "total_mib": tot, "free_mib": tot - used}
    return out


class VramMonitor:
    """4 Hz background VRAM sampler tracking peak used / min free MiB per GPU."""

    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.peak = {}

    def _sample(self):
        cur = read_vram_mib()
        for k, v in cur.items():
            if k not in self.peak:
                self.peak[k] = {
                    "peak_used_mib": v["used_mib"],
                    "min_free_mib": v["free_mib"],
                    "total_mib": v["total_mib"],
                }
            else:
                if v["used_mib"] > self.peak[k]["peak_used_mib"]:
                    self.peak[k]["peak_used_mib"] = v["used_mib"]
                if v["free_mib"] < self.peak[k]["min_free_mib"]:
                    self.peak[k]["min_free_mib"] = v["free_mib"]

    def start(self):
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample()
        return self.peak


def mean_std(vals, ndigits=2):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, ndigits), "std": round(s, ndigits), "n": len(vals)}


def fmt_ms(stat, ndigits=2):
    if stat is None:
        return "n/a"
    if stat["n"] <= 1:
        return f"{stat['mean']:.{ndigits}f}"
    return f"{stat['mean']:.{ndigits}f} ± {stat['std']:.{ndigits}f}"


def chat_req(base_url, api_key, content, max_tokens, cache_prompt=True, timeout=1800):
    body = json.dumps({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": cache_prompt,
        "stream": False,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    wall = time.time() - t0
    t = d.get("timings", {}) or {}
    tg = float(t.get("predicted_per_second") or 0.0)
    n = int(t.get("predicted_n") or 0)
    pn = int(t.get("prompt_n") or 0)
    cn = int(t.get("cache_n") or 0)
    pms = float(t.get("prompt_ms") or 0.0)
    pps = float(t.get("prompt_per_second") or 0.0)
    dn = t.get("draft_n")
    da = t.get("draft_n_accepted")
    acc = (da / dn) if (dn and da is not None and dn > 0) else None
    vsteps = (tg * (n - da) / n) if (da is not None and n > 0 and tg > 0) else None
    return {
        "wall_s": round(wall, 2),
        "prompt_n": pn,
        "cache_n": cn,
        "prompt_ms": round(pms, 1),
        "pp_tps": round(pps, 1),
        "pred_n": n,
        "tg_tps": round(tg, 2),
        "draft_n": dn,
        "draft_acc": da,
        "acceptance": round(acc, 3) if acc is not None else None,
        "verify_steps_s": round(vsteps, 2) if vsteps is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--prompt8k", default="", help="Optional ~8K-token prompt text file")
    ap.add_argument("--prompt-long", default="", help="Optional long-context text file")
    ap.add_argument("--depth-bytes", type=int, default=185000,
                    help="Prefix bytes for long-context benchmark (~53K tokens for technical docs)")
    ap.add_argument("--short-gen", type=int, default=512)
    ap.add_argument("--depth-gen", type=int, default=256)
    ap.add_argument("--reps", type=int, default=1, help="Number of full benchmark repetitions (default: 1)")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    api_key = args.api_key
    if not api_key and args.api_key_file:
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    print(f"=== {args.label} (reps={args.reps}) ===", flush=True)
    vram_start = read_vram_mib()
    if vram_start:
        print("VRAM (loaded):", {k: f"{v['used_mib']}/{v['total_mib']} MiB (free {v['free_mib']})" for k, v in vram_start.items()}, flush=True)

    p8k = load_text_or_synthetic(args.prompt8k, 28000)
    doc = load_text_or_synthetic(args.prompt_long, args.depth_bytes)[:args.depth_bytes]

    mon = VramMonitor(interval_s=0.25)
    mon.start()

    # Warmup
    _ = chat_req(args.base_url, api_key, "Warmup: say ok.", max_tokens=8, cache_prompt=False)

    rep_summaries = []
    all_pp8k = []
    all_short_by_task = {name: [] for name, _ in SHORT_TASKS}
    all_depth_by_task = {name: [] for name, _ in DEPTH_TASKS}

    pp8k_per_rep = 2 if args.reps == 1 else 1

    for rep in range(1, args.reps + 1):
        if args.reps > 1:
            print(f"--- Rep {rep}/{args.reps} ---", flush=True)

        # 1. Cold 8K prefill
        pp8k_runs = []
        for r in range(1, pp8k_per_rep + 1):
            res = chat_req(
                args.base_url, api_key,
                f"[Cold prefill rep #{rep} run #{r}]\n\n" + p8k,
                max_tokens=16, cache_prompt=False,
            )
            pp8k_runs.append(res)
            all_pp8k.append(res["pp_tps"])
            print(f"  pp8k #{rep}.{r}: prompt_n={res['prompt_n']} cache_n={res['cache_n']} pp={res['pp_tps']:.1f} tok/s ({res['prompt_ms']:.0f} ms)", flush=True)

        # 2. Short real-task decode
        short_runs = []
        for name, prompt in SHORT_TASKS:
            res = chat_req(args.base_url, api_key, prompt, max_tokens=args.short_gen, cache_prompt=False)
            res["task"] = name
            short_runs.append(res)
            all_short_by_task[name].append(res)
            print(f"  short {name:16s}: tg={res['tg_tps']:6.2f} tok/s  vsteps={res['verify_steps_s']}  acc={res['acceptance']}  n={res['pred_n']}", flush=True)

        # 3. Long-context depth (unique prefix per rep so task 0 is always cold, tasks 1..2 hit cache)
        rep_doc = f"[Depth benchmark rep #{rep}]\n\n" + doc if args.reps > 1 else doc
        depth_runs = []
        for name, instr in DEPTH_TASKS:
            res = chat_req(args.base_url, api_key, rep_doc + "\n\n" + instr, max_tokens=args.depth_gen, cache_prompt=True)
            res["task"] = name
            depth_runs.append(res)
            all_depth_by_task[name].append(res)
            print(f"  depth {name:16s}: pp_n={res['prompt_n']:6d} cache_n={res['cache_n']:6d} pp={res['pp_tps']:6.1f}  "
                  f"p_ms={res['prompt_ms']:7.0f}  tg={res['tg_tps']:6.2f}  vsteps={res['verify_steps_s']}  acc={res['acceptance']}", flush=True)

        pp8k_mean = statistics.mean(x["pp_tps"] for x in pp8k_runs)
        short_tg = statistics.mean(x["tg_tps"] for x in short_runs)
        short_vs_vals = [x["verify_steps_s"] for x in short_runs if x["verify_steps_s"] is not None]
        short_vs = statistics.mean(short_vs_vals) if short_vs_vals else None

        depth_cold = depth_runs[0]
        depth_cached = depth_runs[1:]
        depth_tg = statistics.mean(x["tg_tps"] for x in depth_runs)
        depth_vs_vals = [x["verify_steps_s"] for x in depth_runs if x["verify_steps_s"] is not None]
        depth_vs = statistics.mean(depth_vs_vals) if depth_vs_vals else None
        cache_restore_ms = statistics.mean(x["prompt_ms"] for x in depth_cached) if depth_cached else None

        rep_summaries.append({
            "rep": rep,
            "pp8k_tps": round(pp8k_mean, 1),
            "short_tg_tps": round(short_tg, 2),
            "short_vsteps_s": round(short_vs, 2) if short_vs is not None else None,
            "depth_tokens": depth_cold["prompt_n"] + depth_cold["cache_n"],
            "depth_pp_tps": depth_cold["pp_tps"],
            "depth_tg_tps": round(depth_tg, 2),
            "depth_vsteps_s": round(depth_vs, 2) if depth_vs is not None else None,
            "depth_cache_restore_ms": round(cache_restore_ms, 1) if cache_restore_ms is not None else None,
            "depth_cache_hits": [x["cache_n"] for x in depth_cached],
            "runs": {"pp8k": pp8k_runs, "short": short_runs, "depth": depth_runs},
        })

    vram_peak = mon.stop()
    vram_end = read_vram_mib()
    if vram_end:
        print("VRAM (after): ", {k: f"{v['used_mib']}/{v['total_mib']} MiB (free {v['free_mib']})" for k, v in vram_end.items()}, flush=True)
    if vram_peak:
        print("VRAM (4Hz pk):", {k: f"peak {v['peak_used_mib']}/{v['total_mib']} MiB (min free {v['min_free_mib']})" for k, v in vram_peak.items()}, flush=True)

    stats = {
        "pp8k_tps": mean_std([r["pp8k_tps"] for r in rep_summaries], 1),
        "short_tg_tps": mean_std([r["short_tg_tps"] for r in rep_summaries], 2),
        "short_vsteps_s": mean_std([r["short_vsteps_s"] for r in rep_summaries], 2),
        "depth_pp_tps": mean_std([r["depth_pp_tps"] for r in rep_summaries], 1),
        "depth_tg_tps": mean_std([r["depth_tg_tps"] for r in rep_summaries], 2),
        "depth_vsteps_s": mean_std([r["depth_vsteps_s"] for r in rep_summaries], 2),
        "depth_cache_restore_ms": mean_std([r["depth_cache_restore_ms"] for r in rep_summaries], 1),
        "short_by_task": {
            name: {
                "tg_tps": mean_std([x["tg_tps"] for x in runs], 2),
                "vsteps_s": mean_std([x["verify_steps_s"] for x in runs], 2),
                "acceptance": mean_std([x["acceptance"] for x in runs], 3),
            }
            for name, runs in all_short_by_task.items()
        },
        "depth_by_task": {
            name: {
                "tg_tps": mean_std([x["tg_tps"] for x in runs], 2),
                "vsteps_s": mean_std([x["verify_steps_s"] for x in runs], 2),
                "acceptance": mean_std([x["acceptance"] for x in runs], 3),
            }
            for name, runs in all_depth_by_task.items()
        },
    }

    summary = {
        "label": args.label,
        "reps": args.reps,
        "depth_tokens": rep_summaries[0]["depth_tokens"],
        "stats": stats,
        "vram_peak_4hz": vram_peak,
        "vram_after": vram_end,
        # Top-level means kept for backward compatibility
        "pp8k_tps": stats["pp8k_tps"]["mean"],
        "short_tg_tps": stats["short_tg_tps"]["mean"],
        "short_vsteps_s": stats["short_vsteps_s"]["mean"] if stats["short_vsteps_s"] else None,
        "depth_pp_tps": stats["depth_pp_tps"]["mean"],
        "depth_tg_tps": stats["depth_tg_tps"]["mean"],
        "depth_vsteps_s": stats["depth_vsteps_s"]["mean"] if stats["depth_vsteps_s"] else None,
        "depth_cache_restore_ms": stats["depth_cache_restore_ms"]["mean"] if stats["depth_cache_restore_ms"] else None,
        "rep_summaries": rep_summaries,
    }

    print(
        f"SUMMARY | {args.label} (n={args.reps}) | "
        f"pp8k={fmt_ms(stats['pp8k_tps'], 1)} | "
        f"short_tg={fmt_ms(stats['short_tg_tps'], 2)} (vs={fmt_ms(stats['short_vsteps_s'], 2)}) | "
        f"depth({summary['depth_tokens']}t) pp={fmt_ms(stats['depth_pp_tps'], 1)} "
        f"tg={fmt_ms(stats['depth_tg_tps'], 2)} (vs={fmt_ms(stats['depth_vsteps_s'], 2)}) "
        f"cache_ms={fmt_ms(stats['depth_cache_restore_ms'], 1)}",
        flush=True,
    )

    if args.save:
        pathlib.Path(args.save).write_text(json.dumps(summary, indent=2))
        print(f"Saved -> {args.save}", flush=True)


if __name__ == "__main__":
    main()
