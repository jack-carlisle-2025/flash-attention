#!/usr/bin/env python
"""Compare the remeasured runs against the numbers published in
agent_space/lecture_hd64_bwd_optimizations.md.

Emits, for every published table:
  * recorded (2026-08-21) vs run1 vs run2
  * the A/A null control -- `default` vs `both` on the cells where the policy
    resolves to `both`, i.e. identical codegen timed twice. This is the harness's
    noise floor and it bounds every sub-2% claim in sections 5, 6 and 8.3.
  * the policy-resolved column and the directly measured `default` arm side by side,
    which the published section 9.2 conflates.
"""
import json, math, os, sys

D = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(D, "..")

def geo(v): return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")
def load(p): return json.load(open(p)) if os.path.exists(p) else None

# ---------------------------------------------------------------- 2x2 ablation
def policy_arm(r):
    c = r["cfg"]
    return "warpsync" if (c["deterministic"] and c["causal"]) else "both"

def two_by_two(path, tag):
    d = load(path)
    if d is None:
        print(f"  {tag:10s} MISSING ({path})"); return None
    rows = d["rows"]
    sl = {"all": lambda r: True,
          "non-det": lambda r: not r["cfg"]["deterministic"],
          "det": lambda r: r["cfg"]["deterministic"]}
    out = {}
    for name, pred in sl.items():
        sel = [r for r in rows if pred(r)]
        cell = {}
        for arm in ("dealias", "warpsync", "both", "default"):
            v = [r["arms"][arm]["speedup"] for r in sel]
            cell[arm] = (geo(v), min(v))
        v = [r["arms"][policy_arm(r)]["speedup"] for r in sel]
        cell["policy"] = (geo(v), min(v))
        cell["n"] = len(sel)
        out[name] = cell
    # A/A null control: identical knobs, two independent timings
    same = [r for r in rows if policy_arm(r) == "both"]
    aa = [r["arms"]["default"]["speedup"] / r["arms"]["both"]["speedup"] for r in same]
    out["_aa"] = (geo(aa), min(aa), max(aa), len(aa))
    out["_excluded"] = sum(1 for r in rows for a in r["arms"].values() if not a.get("valid", True))
    out["_meta"] = {k: v for k, v in d.items() if k != "rows"}
    return out

# ------------------------------------------------------------------ sustained
def sustained(path, tag):
    rows = load(path)
    if rows is None:
        print(f"  {tag:10s} MISSING ({path})"); return None
    o = {a: geo([r["tflops"][a] / r["tflops"]["baseline"] for r in rows])
         for a in ("dealias", "warpsync", "both", "default")}
    o["_rows"] = {f"s{r['s']}_b{r['b']}_h32:{r['hkv']}_{'causal' if r['causal'] else 'dense'}"
                  f"{'_det' if r['det'] else ''}_{str(r['dtype']).split('.')[-1]}":
                  (r["tflops"]["baseline"], r["tflops"]["default"],
                   r["tflops"]["default"] / r["tflops"]["baseline"]) for r in rows}
    return o

# -------------------------------------------------------------- warpsync sweep
def sweep(path, tag):
    res = load(path)
    if res is None:
        print(f"  {tag:10s} MISSING ({path})"); return None
    o = {}
    for r in res:
        c = r["cfg"]
        key = f"hdim{c['d']} {'1-CTA' if c['force1cta'] else '2-CTA'} {'causal' if c['causal'] else 'dense'}"
        rr = r["t"]["ratios"]
        o[key] = (r["paired_median"], r["wins"], len(rr))
    return o

PUB_2x2 = {  # what section 9.2 publishes
    "all":     dict(dealias=1.005, warpsync=1.027, both=1.059, policy=1.057),
    "non-det": dict(dealias=1.010, warpsync=1.043, both=1.102, policy=1.102),
    "det":     dict(dealias=0.999, warpsync=1.011, both=1.017, policy=1.013),
}
PUB_SWEEP = {  # section 8.3, run1/run2 as published
    "hdim64 1-CTA dense":  (1.135, 1.131), "hdim64 1-CTA causal":  (1.021, 1.021),
    "hdim96 1-CTA dense":  (1.023, 1.021), "hdim96 1-CTA causal":  (1.042, 1.031),
    "hdim128 1-CTA dense": (0.995, 0.995), "hdim128 1-CTA causal": (1.012, 1.004),
    "hdim128 2-CTA dense": (0.987, 0.999), "hdim128 2-CTA causal": (1.015, 0.998),
    "hdim192 2-CTA dense": (1.008, 1.000), "hdim192 2-CTA causal": (1.013, 1.012),
}

print("=" * 78); print("2x2 ABLATION"); print("=" * 78)
runs = {"recorded": two_by_two(os.path.join(OLD, "bench_2x2_all_clean.json"), "recorded"),
        "run1": two_by_two(os.path.join(D, "bench_2x2_run1.json"), "run1"),
        "run2": two_by_two(os.path.join(D, "bench_2x2_run2.json"), "run2")}
for slice_ in ("all", "non-det", "det"):
    print(f"\n-- {slice_} --")
    print(f"  {'arm':10s} {'published':>10s} " + " ".join(f"{k:>10s}" for k in runs))
    for arm in ("dealias", "warpsync", "both", "policy", "default"):
        pub = PUB_2x2[slice_].get(arm)
        cells = " ".join(f"{r[slice_][arm][0]:10.3f}" if r else f"{'--':>10s}" for r in runs.values())
        print(f"  {arm:10s} {(f'{pub:.3f}' if pub else '(unpublished)'):>10s} {cells}")
    mins = " ".join(f"{r[slice_]['policy'][1]:10.3f}" if r else f"{'--':>10s}" for r in runs.values())
    print(f"  {'worst(pol)':10s} {'0.990' if slice_=='all' else '':>10s} {mins}")
print("\n-- A/A null control (default vs both, identical codegen) --")
for k, r in runs.items():
    if r: g, lo, hi, n = r["_aa"]; print(f"  {k:10s} n={n:3d}  geomean {g:.4f}  range [{lo:.3f}, {hi:.3f}]")
print("\n-- excluded arm-cells (bit-exactness gate) --")
for k, r in runs.items():
    if r: print(f"  {k:10s} {r['_excluded']}")

print("\n" + "=" * 78); print("SUSTAINED (sections 9.1 / 5)"); print("=" * 78)
sus = {"recorded": sustained(os.path.join(OLD, "bench_sustained_clean.json"), "recorded"),
       "run1": sustained(os.path.join(D, "bench_sustained_run1.json"), "run1"),
       "run2": sustained(os.path.join(D, "bench_sustained_run2.json"), "run2")}
print(f"  {'arm':10s} " + " ".join(f"{k:>10s}" for k in sus))
for arm in ("dealias", "warpsync", "both", "default"):
    print(f"  {arm:10s} " + " ".join(f"{s[arm]:10.3f}" if s else f"{'--':>10s}" for s in sus.values()))
print(f"\n  {'config':44s} " + " ".join(f"{k+' base/def/x':>26s}" for k in sus))
keys = list(sus["recorded"]["_rows"]) if sus["recorded"] else []
for kk in keys:
    line = f"  {kk:44s} "
    for s in sus.values():
        if s and kk in s["_rows"]:
            b, d_, x = s["_rows"][kk]; line += f" {b:7.0f}{d_:8.0f}{x:8.3f}   "
        else: line += f" {'--':>26s}"
    print(line)

print("\n" + "=" * 78); print("WARP_SYNC WIDENING (section 8.3)"); print("=" * 78)
sw = {"run1": sweep(os.path.join(D, "sweep_warpsync_run1.json"), "run1"),
      "run2": sweep(os.path.join(D, "sweep_warpsync_run2.json"), "run2"),
      "B-run1": sweep(os.path.join(D, "sweep_warpsync_2cta_run1.json"), "B-run1"),
      "B-run2": sweep(os.path.join(D, "sweep_warpsync_2cta_run2.json"), "B-run2")}
print(f"  {'shape':24s} {'published':>18s}   " + " ".join(f"{k:>16s}" for k in sw))
for shape, (p1, p2) in PUB_SWEEP.items():
    line = f"  {shape:24s} {p1:8.3f}/{p2:<9.3f}  "
    for s in sw.values():
        if s and shape in s:
            m, w, n = s[shape]; line += f" {m:8.3f} {w:3d}/{n:<3d}"
        else: line += f" {'--':>16s}"
    print(line)
