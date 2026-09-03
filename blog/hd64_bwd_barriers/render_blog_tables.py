"""Render the perf tables for blog_hd64_bwd.md from data/bench_sustained_run1.json.

Usage: python render_blog_tables.py > blog_tables.md
TFLOP/s as in bench_hd64_sustained.py: bwd = 2.5x the fwd attended-area FLOPs
(causal counts the attended half). Peak = B200 dense bf16/fp16 tensor-core peak.
"""
import json, sys
PEAK = 2250.0  # TFLOP/s, B200 dense (no sparsity), bf16/fp16

rows = json.load(open("data/bench_sustained_run1.json"))

def shape(r):
    return f"b{r['b']} s{r['s']//1024}k h32:{r['hkv']}"
def mode(r):
    m = "causal" if r["causal"] else "dense"
    return m + (", det" if r["det"] else "")
def dt(r):
    return r["dtype"].replace("torch.", "")
def pct(tf):
    return f"{100*tf/PEAK:.0f}%"

def is_mha(r): return r["hkv"] == 32 and not r["det"] and dt(r) == "bfloat16"

out = []
# ---- Table 1: hdim 128 baseline (SKELETON: no B200 hdim-128 data on this branch)
out.append("### Table 1 — hdim 128 backward, baseline (B200, bf16, 64k tokens/call)\n")
out.append("<!-- TODO: measure on B200. Run bench_hd64_sustained.py with D=128 (2-CTA kernel), "
           "same shapes as Table 2, baseline arm only. -->\n")
out.append(f"| shape | mode | TFLOP/s | % of {PEAK:.0f} peak |")
out.append("|---|---|--:|--:|")
for s, b in [(4, 16), (8, 8), (16, 4), (32, 2)]:
    for m in ("dense", "causal"):
        out.append(f"| b{b} s{s}k h32:32 | {m} | TODO | TODO |")
out.append("")

# ---- Table 2: hdim 64 baseline, same shapes
out.append("### Table 2 — hdim 64 backward, baseline (B200, bf16, 64k tokens/call)\n")
out.append(f"| shape | mode | TFLOP/s | % of {PEAK:.0f} peak |")
out.append("|---|---|--:|--:|")
for r in rows:
    if is_mha(r) and r["s"] >= 4096:
        tf = r["tflops"]["baseline"]
        out.append(f"| {shape(r)} | {mode(r)} | {tf:.0f} | {pct(tf)} |")
out.append("")

# ---- Table 3: hdim 64 before/after (shipped default), all measured shapes
out.append("### Table 3 — hdim 64 backward, before vs after (B200, 64k tokens/call, sustained load)\n")
out.append(f"| shape | mode | dtype | before, TFLOP/s | after, TFLOP/s | speed-up | after, % of peak |")
out.append("|---|---|---|--:|--:|--:|--:|")
for r in rows:
    b0, b1 = r["tflops"]["baseline"], r["tflops"]["default"]
    out.append(f"| {shape(r)} | {mode(r)} | {dt(r)} | {b0:.0f} | {b1:.0f} | {b1/b0:.3f}x | {pct(b1)} |")
out.append("")

# ---- Table 4: ablation on the headline MHA rows
out.append("### Table 4 — ablation of the two changes, hdim 64 MHA bf16 (speed-up vs baseline)\n")
out.append("| shape | mode | TMEM dealias only | per-warp signalling only | both (shipped) |")
out.append("|---|---|--:|--:|--:|")
for r in rows:
    if is_mha(r) and r["s"] >= 4096:
        t = r["tflops"]; b0 = t["baseline"]
        out.append(f"| {shape(r)} | {mode(r)} | {t['dealias']/b0:.3f}x | {t['warpsync']/b0:.3f}x | {t['both']/b0:.3f}x |")
out.append("")
sys.stdout.write("\n".join(out))
