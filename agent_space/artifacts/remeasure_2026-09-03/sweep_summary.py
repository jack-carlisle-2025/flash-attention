#!/usr/bin/env python
"""Summarise the 124-config 2x2 sweep runs behind the blog's Results paragraph."""
import json, math, os, sys
def geo(v): return math.exp(sum(map(math.log, v)) / len(v))
def policy(r):
    # Shipped default since the 2026-09-03 remeasurement: both knobs on wherever the
    # shape is eligible. The deterministic-causal carve-out to "warpsync" is retired.
    return "both"
for run in sys.argv[1:]:
    if not os.path.exists(run): print(f"{run}: MISSING"); continue
    rows = json.load(open(run))["rows"]
    print(f"\n== {os.path.basename(run)}  (n={len(rows)}) ==")
    for name, pred in [("all", lambda r: True),
                       ("non-det", lambda r: not r["cfg"]["deterministic"]),
                       ("det", lambda r: r["cfg"]["deterministic"])]:
        sel = [r for r in rows if pred(r)]
        line = f"  {name:8s} n={len(sel):3d}  "
        for arm in ("dealias", "warpsync", "both"):
            v = [r["arms"][arm]["speedup"] for r in sel]
            line += f"{arm}={geo(v):.3f}(min {min(v):.3f})  "
        v = [r["arms"][policy(r)]["speedup"] for r in sel]
        line += f"policy={geo(v):.3f}(min {min(v):.3f})"
        print(line)
    dc = [r for r in rows if r["cfg"]["deterministic"] and r["cfg"]["causal"]]
    rat = [r["arms"]["both"]["speedup"] / r["arms"]["warpsync"]["speedup"] for r in dc]
    bo = [r["arms"]["both"]["speedup"] for r in dc]
    print(f"  det+causal (n={len(dc)}): both/warpsync geomean {geo(rat):.3f} "
          f"range [{min(rat):.3f}, {max(rat):.3f}]; both vs baseline "
          f"geomean {geo(bo):.3f} min {min(bo):.3f}")
    print("  excluded arm-cells:", sum(1 for r in rows for a in r["arms"].values()
                                       if not a.get("valid", True)))
