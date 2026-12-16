#!/usr/bin/env python3
"""Unified quality & equivalence benchmark for OpenAI-compatible inference servers
(llama-server, qwen4-35b-hip, qwen27b-hip).

Runs 4 deterministic (temperature=0) evaluations over /v1/chat/completions:
  1. Greedy output equivalence (6 diverse prompts: math, logic, code, Japanese, JSON)
  2. Long-context Needle-in-a-Haystack (NIAH @ ~50K tokens, 5% / 50% / 95% depth)
  3. Multi-turn Tool Calling (schema-typed args + tool result turn with prefix cache)
  4. Executable Python Coding Suite (20 self-contained HumanEval-style problems, pass@1)

Usage:
  python3 bench/compare_quality.py --label "qwen4-35b-hip v2" [--base-url http://127.0.0.1:8080] [--api-key-file api.key] [--save out.json]

Security note:
  Suite 4 executes model-generated Python code in a child Python subprocess with a 5s timeout,
  which prevents infinite loops and process-state corruption but is NOT a full OS sandbox.
  Run only against trusted local models / environments.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.request


def make_synthetic_corpus(target_bytes: int) -> str:
    paragraphs = [
        "Document Record #{i}: Distributed Systems Engineering Archive.\n"
        "Routine telemetry reports indicate normal replication latency across primary and standby "
        "storage nodes. Compaction cycles completed within the expected maintenance window without "
        "triggering write amplification alarms.\n",
        "Document Record #{i}.B: Kernel Scheduler Telemetry.\n"
        "Memory bandwidth utilization remained stable across NUMA domains while asynchronous I/O "
        "queues drained cleanly. No unexpected page faults or thermal throttling events were recorded.\n",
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


def post_chat(base_url, api_key, payload, timeout=900):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    d["_wall_s"] = round(time.time() - t0, 2)
    return d


def simple_ask(base_url, api_key, prompt, max_tokens=256, enable_thinking=False):
    d = post_chat(base_url, api_key, {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "stream": False,
    })
    msg = d["choices"][0]["message"]
    return (msg.get("content") or "").strip(), d.get("timings", {})


GREEDY_PROMPTS = [
    ("math_arith", "Compute 347 * 89 + 1256 - 432. Give the final integer only.", "31707"),
    ("math_word", "A train travels 180 km in 2.5 hours, then 140 km in 1.5 hours. What is its average speed in km/h? Give only the number.", "80"),
    ("logic_seq", "What is the next number in the sequence: 2, 6, 12, 20, 30, 42, ? Give only the number.", "56"),
    ("japanese", "日本の三大夜景を1行で3つ挙げてください。", None),
    ("json_fmt", "Return ONLY valid JSON with keys \"lang\" (\"Python\"), \"year\" (1991), \"typed\" (false).", None),
    ("code_explain", "In one sentence, what is the time complexity of binary search on a sorted array of n elements?", None),
]


def run_greedy_suite(base_url, api_key):
    results = []
    for name, prompt, expected in GREEDY_PROMPTS:
        ans, _ = simple_ask(base_url, api_key, prompt, max_tokens=128)
        ok = True
        if expected is not None:
            ok = expected in ans.replace(",", "")
        elif name == "json_fmt":
            m = re.search(r"\{.*\}", ans, re.S)
            try:
                obj = json.loads(m.group(0)) if m else {}
                ok = obj.get("lang") == "Python" and obj.get("year") == 1991 and obj.get("typed") is False
            except Exception:
                ok = False
        results.append({"name": name, "ok": ok, "answer": ans})
        print(f"  [greedy] {name:14s}: {'PASS' if ok else 'FAIL'} | {ans[:80]!r}")
    return results


def run_niah_suite(base_url, api_key, prompt_long_path, depth_bytes=180000):
    if prompt_long_path and pathlib.Path(prompt_long_path).exists():
        doc = pathlib.Path(prompt_long_path).read_text()[:depth_bytes]
    else:
        doc = make_synthetic_corpus(depth_bytes)
    needles = [
        (0.05, "COBALT-FALCON-4829"),
        (0.50, "AMBER-QUARTZ-7391"),
        (0.95, "CRIMSON-CEDAR-6154"),
    ]
    results = []
    for frac, code in needles:
        idx = int(len(doc) * frac)
        nl = doc.find("\n", idx)
        if nl != -1:
            idx = nl + 1
        needle_line = f"\n[SECRET RECORD] The verification passcode for Project Helios is {code}.\n"
        haystack = doc[:idx] + needle_line + doc[idx:]
        prompt = haystack + "\n\nWhat is the verification passcode for Project Helios? Reply with ONLY the passcode."
        ans, tim = simple_ask(base_url, api_key, prompt, max_tokens=64)
        ok = code in ans
        results.append({
            "depth_pct": int(frac * 100),
            "expected": code,
            "ok": ok,
            "answer": ans,
            "prompt_n": tim.get("prompt_n"),
            "cache_n": tim.get("cache_n"),
        })
        print(f"  [niah {int(frac*100):2d}%] {'PASS' if ok else 'FAIL'} | got={ans[:60]!r} (pp={tim.get('prompt_n')}, cache={tim.get('cache_n')})")
    return results


def run_tool_suite(base_url, api_key):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                    "required": ["city", "days", "metric"],
                },
            },
        }
    ]
    msgs = [
        {"role": "user", "content": "Check the weather in Sapporo for 3 days using metric units, then summarize it in one sentence."}
    ]
    d1 = post_chat(base_url, api_key, {
        "messages": msgs,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": False,
    })
    m1 = d1["choices"][0]["message"]
    tcs = m1.get("tool_calls") or []
    t1_ok = False
    args_parsed = {}
    call_id = "call_1"
    if tcs and tcs[0]["function"]["name"] == "get_weather":
        call_id = tcs[0].get("id") or "call_1"
        try:
            args_parsed = json.loads(tcs[0]["function"]["arguments"])
            t1_ok = (
                isinstance(args_parsed.get("city"), str)
                and "sapporo" in args_parsed["city"].lower()
                and args_parsed.get("days") == 3
                and args_parsed.get("metric") is True
            )
        except Exception:
            t1_ok = False

    t2_ok = False
    final_ans = ""
    if t1_ok:
        msgs.append({
            "role": "assistant",
            "content": m1.get("content") or "",
            "tool_calls": tcs,
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({"city": "Sapporo", "forecast": "Snowy, -2C to 3C over the next 3 days"}),
        })
        d2 = post_chat(base_url, api_key, {
            "messages": msgs,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        })
        final_ans = (d2["choices"][0]["message"].get("content") or "").strip()
        t2_ok = ("sapporo" in final_ans.lower()) and ("snow" in final_ans.lower() or "-2" in final_ans)

    print(f"  [tool] turn1={'PASS' if t1_ok else 'FAIL'} args={args_parsed} | turn2={'PASS' if t2_ok else 'FAIL'} ans={final_ans[:80]!r}")
    return {"turn1_ok": t1_ok, "turn2_ok": t2_ok, "args": args_parsed, "final_answer": final_ans}


CODING_PROBLEMS = [
    ("two_sum",
     "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` that returns the indices [i, j] (i < j) of two elements summing to target.",
     "assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\nassert two_sum([3, 3], 6) == [0, 1]"),
    ("is_palindrome",
     "Write a Python function `is_palindrome(s: str) -> bool` that checks if `s` is a palindrome considering only alphanumeric characters and ignoring case.",
     "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome(' ') is True"),
    ("merge_intervals",
     "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []"),
    ("valid_parens",
     "Write a Python function `valid_parens(s: str) -> bool` that checks if brackets `()[]{}` in `s` are validly balanced.",
     "assert valid_parens('()[]{}') is True\nassert valid_parens('([{}])') is True\nassert valid_parens('(]') is False\nassert valid_parens('([)]') is False"),
    ("longest_unique_substr",
     "Write a Python function `longest_unique_substr(s: str) -> int` returning the length of the longest substring without repeating characters.",
     "assert longest_unique_substr('abcabcbb') == 3\nassert longest_unique_substr('bbbbb') == 1\nassert longest_unique_substr('pwwkew') == 3\nassert longest_unique_substr('') == 0"),
    ("max_subarray",
     "Write a Python function `max_subarray(nums: list[int]) -> int` returning the maximum contiguous subarray sum (Kadane's algorithm).",
     "assert max_subarray([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray([1]) == 1\nassert max_subarray([-3,-2,-5]) == -2"),
    ("coin_change",
     "Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest number of coins to make `amount`, or -1 if impossible.",
     "assert coin_change([1,2,5], 11) == 3\nassert coin_change([2], 3) == -1\nassert coin_change([1], 0) == 0"),
    ("climb_stairs",
     "Write a Python function `climb_stairs(n: int) -> int` returning the number of distinct ways to climb `n` stairs taking 1 or 2 steps at a time.",
     "assert climb_stairs(1) == 1\nassert climb_stairs(2) == 2\nassert climb_stairs(5) == 8\nassert climb_stairs(10) == 89"),
    ("group_anagrams",
     "Write a Python function `group_anagrams(strs: list[str]) -> list[list[str]]` grouping anagrams together.",
     "res = [sorted(g) for g in group_anagrams(['eat','tea','tan','ate','nat','bat'])]\nassert sorted(res) == [['ate','eat','tea'], ['bat'], ['nat','tan']]"),
    ("top_k_frequent",
     "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the k most frequent elements.",
     "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1, 2}\nassert top_k_frequent([1], 1) == [1]"),
    ("rotate_matrix",
     "Write a Python function `rotate_matrix(m: list[list[int]]) -> list[list[int]]` returning a new N x N matrix rotated 90 degrees clockwise.",
     "assert rotate_matrix([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_matrix([[1,2],[3,4]]) == [[3,1],[4,2]]"),
    ("spiral_order",
     "Write a Python function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements in clockwise spiral order.",
     "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]"),
    ("eval_rpn",
     "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/` with integer division truncating toward zero).",
     "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22"),
    ("lis_length",
     "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence.",
     "assert lis_length([10,9,2,5,3,7,101,18]) == 4\nassert lis_length([0,1,0,3,2,3]) == 4\nassert lis_length([7,7,7,7]) == 1"),
    ("edit_distance",
     "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance between `a` and `b`.",
     "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3"),
    ("kth_largest",
     "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed).",
     "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4"),
    ("decode_rle",
     "Write a Python function `decode_rle(s: str) -> str` decoding strings like `3[a]2[bc]` -> `aaabcbc`, supporting nested brackets like `3[a2[c]]` -> `accaccacc`.",
     "assert decode_rle('3[a]2[bc]') == 'aaabcbc'\nassert decode_rle('3[a2[c]]') == 'accaccacc'\nassert decode_rle('2[abc]3[cd]ef') == 'abcabccdcdcdef'"),
    ("can_jump",
     "Write a Python function `can_jump(nums: list[int]) -> bool` determining if you can reach the last index where `nums[i]` is max jump length from `i`.",
     "assert can_jump([2,3,1,1,4]) is True\nassert can_jump([3,2,1,0,4]) is False\nassert can_jump([0]) is True"),
    ("product_except_self",
     "Write a Python function `product_except_self(nums: list[int]) -> list[int]` returning array where `out[i]` is product of all elements except `nums[i]` (without division).",
     "assert product_except_self([1,2,3,4]) == [24,12,8,6]\nassert product_except_self([-1,1,0,-3,3]) == [0,0,9,0,0]"),
    ("lru_cache",
     "Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None`.",
     "c = LRUCache(2)\nc.put(1,1); c.put(2,2)\nassert c.get(1) == 1\nc.put(3,3)\nassert c.get(2) == -1\nc.put(4,4)\nassert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4"),
]


def extract_python_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    return text


def run_coding_suite(base_url, api_key):
    passed = 0
    details = []
    for name, prompt, tests in CODING_PROBLEMS:
        full_prompt = prompt + "\nOutput ONLY a single Python code block (```python ... ```) with no extra explanation."
        ans, _ = simple_ask(base_url, api_key, full_prompt, max_tokens=512)
        code = extract_python_code(ans)
        ok = False
        err = ""
        script = f"{code}\n\n{tests}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                ok = True
            else:
                lines = [l for l in (proc.stderr or proc.stdout).strip().splitlines() if l.strip()]
                err = lines[-1] if lines else f"exit code {proc.returncode}"
        except subprocess.TimeoutExpired:
            err = "TimeoutExpired: exceeded 5s"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        if ok:
            passed += 1
        details.append({"name": name, "ok": ok, "error": err})
        print(f"  [code] {name:22s}: {'PASS' if ok else 'FAIL'} {err[:60]}")
    print(f"  [code] SCORE: {passed}/{len(CODING_PROBLEMS)}")
    return {"passed": passed, "total": len(CODING_PROBLEMS), "details": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--prompt-long", default="", help="Optional long-context haystack text file")
    ap.add_argument("--depth-bytes", type=int, default=180000)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    api_key = args.api_key
    if not api_key and args.api_key_file:
        api_key = pathlib.Path(args.api_key_file).read_text().strip()

    print(f"=== QUALITY BENCH: {args.label} ===")
    greedy = run_greedy_suite(args.base_url, api_key)
    niah = run_niah_suite(args.base_url, api_key, args.prompt_long, args.depth_bytes)
    tool = run_tool_suite(args.base_url, api_key)
    coding = run_coding_suite(args.base_url, api_key)

    summary = {
        "label": args.label,
        "greedy_pass": sum(1 for x in greedy if x["ok"]),
        "greedy_total": len(greedy),
        "niah_pass": sum(1 for x in niah if x["ok"]),
        "niah_total": len(niah),
        "tool_pass": int(tool["turn1_ok"]) + int(tool["turn2_ok"]),
        "tool_total": 2,
        "coding_pass": coding["passed"],
        "coding_total": coding["total"],
        "greedy": greedy,
        "niah": niah,
        "tool": tool,
        "coding": coding,
    }
    print(f"SUMMARY | {args.label} | greedy={summary['greedy_pass']}/{summary['greedy_total']} | "
          f"niah50k={summary['niah_pass']}/{summary['niah_total']} | "
          f"tool={summary['tool_pass']}/{summary['tool_total']} | "
          f"coding={summary['coding_pass']}/{summary['coding_total']}")
    if args.save:
        pathlib.Path(args.save).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved -> {args.save}")


if __name__ == "__main__":
    main()
