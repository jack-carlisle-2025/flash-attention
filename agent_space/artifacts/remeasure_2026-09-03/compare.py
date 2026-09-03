#!/usr/bin/env python
"""Compare the 2026-09-03 remeasurement against the numbers the blog post publishes.

Published data = blog/hd64_bwd_barriers/data/bench_sustained_run1.json (the 2026-09-01
run 1 that render_blog_tables.py reads).  Emits, per config, the published vs run1 vs
run2 baseline/default TFLOP/s and speed-up, plus the geomean of each arm.
"""
import json, math, os

D = os.path.dirname(os.path.abspath(__file__))
BLOG = "/workspace/flash-attention/blog/hd64_bwd_barriers/data"
ARMS = ("dealias", "warpsync", "both", "default")

def geo(v): return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")
def load(p): return json.load(open(p)) if os.path.exists(p) else None
def key(r):
    return (f"s{r['s']//1024}k b{r['b']} 32:{r['hkv']} "
            f"{'causal' if r['causal'] else 'dense '}{' det' if r['det'] else '    '} "
            f"{str(r['dtype']).split('.')[-1]}")

runs = {"published": load(os.path.join(BLOG, "bench_sustained_run1.json")),
        "run1": load(os.path.join(D, "bench_sustained_run1.json")),
        "run2": load(os.path.join(D, "bench_sustained_run2.json"))}
runs = {k: v for k, v in runs.items() if v}

print("=" * 100)
print("HDIM 64 SUSTAINED  (Tables 2/3/4)")
print("=" * 100)
print(f"  {'arm geomean vs baseline':32s} " + " ".join(f"{k:>12s}" for k in runs))
for a in ARMS:
    print(f"  {a:32s} " + " ".join(
        f"{geo([r['tflops'][a]/r['tflops']['baseline'] for r in v]):12.3f}" for v in runs.values()))
print()
print(f"  {'config':40s} " + " ".join(f"{k+'  base/def/x':>28s}" for k in runs))
for i, r0 in enumerate(runs["published"]):
    line = f"  {key(r0):40s} "
    for v in runs.values():
        r = v[i]
        b, d = r["tflops"]["baseline"], r["tflops"]["default"]
        line += f" {b:8.0f}{d:8.0f}{d/b:9.3f}   "
    print(line)

print()
print("=" * 100)
print("HDIM 128 BASELINE  (Table 1)")
print("=" * 100)
h = {k: load(os.path.join(D, f"bench_hd128_run{k[-1]}.json")) for k in ("run1", "run2")}
h = {k: v for k, v in h.items() if v}
print(f"  {'config':40s} " + " ".join(f"{k+'   ms / TFLOP/s':>26s}" for k in h))
for i in range(len(next(iter(h.values())))):
    r0 = next(iter(h.values()))[i]
    line = f"  {key(r0):40s} "
    for v in h.values():
        r = v[i]
        line += f" {r['ms']['baseline']:10.3f}{r['tflops']['baseline']:10.0f}      "
    print(line)
hd64 = {key(r): r["tflops"]["baseline"] for r in runs["run1"]} if "run1" in runs else {}
print("\n  sanity: hdim128 dense vs hdim64 dense baseline (must be > 1)")
for r in h.get("run1", []):
    k64 = key(r)
    if k64 in hd64:
        print(f"    {k64:40s} {r['tflops']['baseline']:8.0f} / {hd64[k64]:6.0f} = "
              f"{r['tflops']['baseline']/hd64[k64]:.2f}x")
