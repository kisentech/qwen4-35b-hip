#!/usr/bin/env python3
"""Summarize a rocprofv3 kernel trace of qwen4-35b-hip.

Collect a trace first (``-T`` keeps kernel names short in the trace file):

  # Decode: one trunk pass per step. --gen 2 keeps the trace small.
  rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
      ./build/qwen4-35b-hip MODEL --bench-pos 8 --gen 2
  python3 bench/analyze_trace.py decode OUT/k_kernel_trace.csv

  # MTP cycle: draft / verify / catch-up phases of the chat path.
  rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
      ./build/qwen4-35b-hip MODEL --chat --no-think --prompt "..." --gen 48 --temp 0.6
  python3 bench/analyze_trace.py mtp OUT/k_kernel_trace.csv

  # Prefill chunk.
  rocprofv3 --kernel-trace -T -d OUT -o k --output-format csv -- \
      ./build/qwen4-35b-hip MODEL --bench-pp 512
  python3 bench/analyze_trace.py prefill OUT/k_kernel_trace.csv

Notes:
  * The tracer adds roughly 3.5 us to the gap after every kernel, so step spans come out
    longer than in an untraced run. Kernel durations are reliable.
  * Timestamps in the trace are nanoseconds.
  * ``decode`` and ``prefill`` skip the final step by default because it is the
    event-profiled one (HIP events sit between its kernels).
"""

import argparse
import collections
import csv
import glob
import os

# First kernel of a forward step on each side of the embedding broadcast.
STEP_START = ("k_bcast_recv_to_hc_f16",   # receiver (batch <= 4)
              "k_bcast_send_f16",         # sender (batch <= 4)
              "k_bcast_send_f16_grid",    # sender (batch > 4)
              "k_bcast_wait")             # receiver (batch > 4)
STEP_END = ("k_topk_filter_f32",         # last kernel of a step (follows k_argmax_f32)
            "k_argmax_topk_fused")
ARGMAX = STEP_END


def short(name):
    name = name.split("<")[0].split("(")[0]
    return name.replace("qwen4::", "").replace("void ", "").strip('" ').strip()


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r.get("Kernel_Name"):
                continue
            r["_st"] = int(r["Start_Timestamp"])
            r["_en"] = int(r["End_Timestamp"])
            r["_name"] = short(r["Kernel_Name"])
            rows.append(r)
    rows.sort(key=lambda r: r["_st"])
    return rows


def agent_names(path):
    """Map 'Agent N' -> product name using the *_agent_info.csv written next to the trace."""
    names = {}
    d = os.path.dirname(os.path.abspath(path))
    for info in sorted(glob.glob(os.path.join(d, "*_agent_info.csv"))):
        try:
            with open(info) as f:
                for r in csv.DictReader(f):
                    if r.get("Agent_Type") == "GPU":
                        names["Agent " + r["Node_Id"]] = r.get("Product_Name") or "GPU"
        except OSError:
            pass
    return names


def print_kernel_table(agg, n, title):
    print(f"-- {title} (mean per step over {n} steps) --")
    print(f"{'kernel':40s} {'n':>4s} {'total_us':>9s} {'avg_us':>8s}")
    for name, a in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        print(f"{name:40s} {a[0] // n:4d} {a[1] / n / 1e3:9.1f} {a[1] / a[0] / 1e3:8.2f}")


def split_segments(rows):
    """Split a kernel stream at every step-start kernel."""
    starts = [i for i, r in enumerate(rows) if r["_name"] in STEP_START]
    return [rows[a:b] for a, b in zip(starts, starts[1:] + [len(rows)])]


def complete_steps(rows):
    """Steps that reached their argmax/top-k tail, cut right after it (the few copy kernels that
    follow belong to the next step's upload)."""
    steps = []
    for seg in split_segments(rows):
        last = max((i for i, r in enumerate(seg) if r["_name"] in STEP_END), default=-1)
        if last >= 0:
            steps.append(seg[:last + 1])
    return steps


def label(agent, names):
    return f"{agent} ({names.get(agent, 'GPU')})"


def mode_decode(agents, names, args):
    for agent, ars in sorted(agents.items()):
        steps = complete_steps(ars)
        if not steps:
            print(f"\n===== {label(agent, names)}: no complete decode steps found =====")
            continue
        use = steps[-(args.steps + 1):-1] if len(steps) > args.steps else steps
        n = len(use)
        agg = collections.OrderedDict()
        span = busy = gap_ar = gap_other = 0
        for s in use:
            span += s[-1]["_en"] - s[0]["_st"]
            prev_end = s[0]["_st"]
            for r in s:
                d = r["_en"] - r["_st"]
                busy += d
                a = agg.setdefault(r["_name"], [0, 0])
                a[0] += 1
                a[1] += d
                if r["_st"] > prev_end:
                    gap = r["_st"] - prev_end
                    if r["_name"].startswith(("k_ar_", "k_bcast")):
                        gap_ar += gap
                    else:
                        gap_other += gap
                prev_end = max(prev_end, r["_en"])
        nk = sum(a[0] for a in agg.values()) // n
        print(f"\n===== {label(agent, names)}: {len(steps)} complete steps, {nk} kernels/step =====")
        print(f"per step: span={span / n / 1e6:.3f} ms  busy={busy / n / 1e6:.3f} ms  "
              f"idle before AR/bcast={gap_ar / n / 1e6:.3f} ms  idle other={gap_other / n / 1e6:.3f} ms")
        print_kernel_table(agg, n, f"{agent} kernels")


def classify(seg):
    names = [r["_name"] for r in seg]
    # Only prefill chunks run the chunked GDN scan. (Do not test for "wmma": the MTP catch-up
    # uses the WMMA path for eh_proj whenever two or more tokens were accepted.)
    if "k_gdn_prefill_4part" in names:
        return "prefill"
    if "k_mtp_eh_prep_q8_1" in names:
        return "draft" if any(n in STEP_END for n in names) else "catchup"
    return "verify"


def mode_mtp(agents, names, args):
    for agent, ars in sorted(agents.items()):
        steps = [(classify(seg), seg) for seg in split_segments(ars)]
        steps = [(kind, seg) for kind, seg in steps if kind != "prefill"]
        if not steps:
            print(f"\n===== {label(agent, names)}: no decode-phase steps found =====")
            continue
        print(f"\n===== {label(agent, names)}: {len(steps)} decode-phase steps after prefill =====")
        print("sequence:", " ".join(k[0].upper() for k, _ in steps[:96]))
        agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])
        for i, (kind, seg) in enumerate(steps):
            st = seg[0]["_st"]
            en = max(r["_en"] for r in seg)
            busy = sum(r["_en"] - r["_st"] for r in seg)
            gap_after = steps[i + 1][1][0]["_st"] - en if i + 1 < len(steps) else 0
            a = agg[kind]
            a[0] += 1
            a[1] += en - st
            a[2] += busy
            a[3] += gap_after
        print(f"{'phase':9s} {'n':>3s} {'dur_ms':>8s} {'busy_ms':>8s} {'gap_after_ms':>12s}")
        for kind in ("draft", "verify", "catchup"):
            if kind in agg:
                a = agg[kind]
                print(f"{kind:9s} {a[0]:3d} {a[1] / a[0] / 1e6:8.3f} {a[2] / a[0] / 1e6:8.3f} {a[3] / a[0] / 1e6:12.3f}")
        if not args.kernels:
            continue
        for kind in ("draft", "catchup"):
            ss = [seg for k, seg in steps if k == kind]
            if not ss:
                continue
            aggk = collections.defaultdict(lambda: [0, 0])
            for seg in ss:
                for r in seg:
                    a = aggk[r["_name"]]
                    a[0] += 1
                    a[1] += r["_en"] - r["_st"]
            print()
            print_kernel_table(aggk, len(ss), f"{agent} {kind} kernels")


def mode_prefill(agents, names, args):
    res = {}
    for agent, ars in sorted(agents.items()):
        markers = {m for m in ("k_bcast_wait", "k_bcast_send_f16_grid") if any(r["_name"] == m for r in ars)}
        starts = [i for i, r in enumerate(ars) if r["_name"] in markers]
        if len(starts) < 2:
            print(f"\n===== {label(agent, names)}: no complete prefill chunks found =====")
            continue
        # The chunk before the last one is the clean timed one; the last carries HIP events.
        seg = ars[starts[-2]:starts[-1]]
        agg = collections.defaultdict(lambda: [0, 0])
        for r in seg:
            a = agg[r["_name"]]
            a[0] += 1
            a[1] += r["_en"] - r["_st"]
        span = seg[-1]["_en"] - seg[0]["_st"]
        busy = sum(v[1] for v in agg.values())
        print(f"\n===== {label(agent, names)}: chunk span={span / 1e6:.2f} ms  busy={busy / 1e6:.2f} ms  "
              f"gaps={(span - busy) / 1e6:.2f} ms  kernels={len(seg)} =====")
        res[agent] = {k: (v[1] / 1e3, v[0]) for k, v in agg.items()}
    if len(res) < 2:
        return
    a0, a1 = sorted(res)
    r0, r1 = res[a0], res[a1]
    keys = sorted(set(r0) | set(r1), key=lambda k: -(r0.get(k, (0, 0))[0] + r1.get(k, (0, 0))[0]))
    print(f"\n{'kernel (one prefill chunk)':44s} {a0 + ' us':>12s} {a1 + ' us':>12s} {'n':>4s}  {'avg0 us':>8s} {'avg1 us':>8s}")
    for k in keys:
        d0, n0 = r0.get(k, (0, 0))
        d1, n1 = r1.get(k, (0, 0))
        n = max(n0, n1)
        print(f"{k:44s} {d0:12.1f} {d1:12.1f} {n:4d}  {d0 / max(n, 1):8.1f} {d1 / max(n, 1):8.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("decode", "mtp", "prefill"))
    ap.add_argument("trace", help="path to *_kernel_trace.csv")
    ap.add_argument("--steps", type=int, default=3, help="decode: steady-state steps to average (default 3)")
    ap.add_argument("--kernels", action="store_true", help="mtp: per-kernel tables for draft and catch-up")
    args = ap.parse_args()

    agents = collections.defaultdict(list)
    for r in load(args.trace):
        agents[r["Agent_Id"]].append(r)
    names = agent_names(args.trace)
    {"decode": mode_decode, "mtp": mode_mtp, "prefill": mode_prefill}[args.mode](dict(agents), names, args)


if __name__ == "__main__":
    main()
