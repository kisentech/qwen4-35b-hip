#!/usr/bin/env python3
"""Greedy agreement between runs of qwen4-35b-hip servers.

The engine is not bit-reproducible run to run: the split-K GEMV behind the hyper-connection
down-projection sums its partials with float atomics, so logits carry ~1 ulp of noise and a
greedy decode flips at near-ties. Byte-identical output is therefore not a usable correctness
gate. This measures the noise floor instead: collect the greedy answers of a server to a fixed
prompt list twice (the mismatch rate between the two passes is the floor), collect them from a
second server, and compare the mismatch rates.

  python3 bench/greedy_agreement.py collect --base-url http://127.0.0.1:8080 --out a.json
  python3 bench/greedy_agreement.py collect --base-url http://127.0.0.1:8080 --out b.json
  python3 bench/greedy_agreement.py compare a.json b.json            # same binary twice
  python3 bench/greedy_agreement.py compare a.json new.json          # other binary

A change that alters numerics shows up as a mismatch rate well above the floor.
"""

import argparse
import json
import pathlib
import random
import sys
import urllib.request

TOPICS = [
    "photosynthesis", "the Fourier transform", "quantum tunnelling", "inflation targeting",
    "the TCP three-way handshake", "plate tectonics", "the immune system", "garbage collection",
    "the Roman Republic", "superconductivity", "a hash table", "the Krebs cycle",
    "the Cambrian explosion", "compound interest", "DNS resolution", "entropy",
]
TASKS = [
    "reverses a linked list", "finds the longest palindromic substring", "validates an IPv4 address",
    "merges two sorted lists", "computes the n-th Fibonacci number", "parses a CSV line",
    "returns all permutations of a string", "detects a cycle in a graph", "folds a list",
    "implements binary search", "counts words in a text", "flattens nested lists",
]
OPENINGS = [
    "The lighthouse had been dark for thirty years when", "On the morning of the audit, Mara found",
    "Rain hammered the shuttle bay while", "The last library on the station kept its books",
    "Nobody remembered who had built the stairs down to", "Under a sky of static, the courier",
    "The kettle whistled twice, which meant", "By the time the ferry returned, the island",
]
PHRASES = [
    "The meeting starts at nine.", "Please close the door behind you.", "I would like a coffee with milk.",
    "Where is the train station?", "This invoice is overdue.", "She sings every morning.",
]


def build_prompts():
    """Deterministic prompt list: short prompts over several registers plus a few long ones."""
    rng = random.Random(20261217)
    p = []
    for topic in TOPICS:
        p.append(f"Explain {topic} in one sentence.")
        p.append(f"Explain {topic} to a ten-year-old, in exactly three sentences.")
    for task in TASKS:
        p.append(f"Write a Python function that {task}. Add a docstring.")
        p.append(f"Write a JavaScript one-liner that {task}.")
    for opening in OPENINGS:
        p.append(f"Continue the story in two sentences: {opening}")
    for phrase in PHRASES:
        p.append(f"Translate to French: {phrase}")
        p.append(f"Translate to Japanese: {phrase}")
    p += [
        "2 + 2 =", "17 * 23 =", "The capital of Australia is", "The chemical formula of table salt is",
        "def quicksort(arr):\n    ", "SELECT ", "#include <", "git ", "ls -",
        "Q: Is 91 a prime number? A:", "The following are the planets in order:",
        "Dear Sir or Madam,", "Subject: ", "Once upon a time", "In this essay I will",
        "1. First,\n2. Second,\n3.", "- [ ] buy", "TODO:", "ERROR:", "print(",
    ]
    rng.shuffle(p)
    # Long prompts: several paragraphs so the prefill takes more than one 512-token chunk.
    para = ("The engine keeps its weights in VRAM and splits every tensor across two GPUs. "
            "Each layer exchanges activations once after attention and once after the feed-forward "
            "block. The bandwidth of the slower card decides how the work is divided. ")
    for n_words in (650, 1100, 1600):
        words = (para * 200).split()
        p.append(f"Summarise the following {n_words}-word text in one word.\n\n" + " ".join(words[:n_words]))
    return p


def chat(base_url, api_key, content, max_tokens):
    body = json.dumps({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
        "stream": False,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or ""}


def cmd_collect(args):
    prompts = build_prompts()
    out = []
    for i, prompt in enumerate(prompts):
        res = chat(args.base_url, args.api_key, prompt, args.max_tokens)
        out.append({"prompt": prompt, "content": res["content"], "reasoning": res["reasoning"]})
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(prompts)}", flush=True)
    pathlib.Path(args.out).write_text(json.dumps({"max_tokens": args.max_tokens, "answers": out}, ensure_ascii=False))
    print(f"collected {len(out)} answers (max_tokens={args.max_tokens}) -> {args.out}")


def cmd_compare(args):
    a = json.loads(pathlib.Path(args.a).read_text())
    b = json.loads(pathlib.Path(args.b).read_text())
    ra, rb = a["answers"], b["answers"]
    if len(ra) != len(rb) or any(x["prompt"] != y["prompt"] for x, y in zip(ra, rb)):
        sys.exit("the two files do not hold the same prompt list")
    diff = [(x, y) for x, y in zip(ra, rb) if (x["content"], x["reasoning"]) != (y["content"], y["reasoning"])]
    rate = 100.0 * len(diff) / max(len(ra), 1)
    print(f"{args.a} vs {args.b}: {len(diff)}/{len(ra)} greedy answers differ ({rate:.1f}%), "
          f"max_tokens={a['max_tokens']}")
    for x, y in diff[: args.show]:
        print(f"  prompt: {x['prompt'][:70]!r}")
        print(f"    A: {x['content'][:60]!r}   B: {y['content'][:60]!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--base-url", default="http://127.0.0.1:8080")
    c.add_argument("--api-key", default="")
    c.add_argument("--out", required=True)
    c.add_argument("--max-tokens", type=int, default=1)
    c.set_defaults(func=cmd_collect)
    m = sub.add_parser("compare")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("--show", type=int, default=8)
    m.set_defaults(func=cmd_compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
