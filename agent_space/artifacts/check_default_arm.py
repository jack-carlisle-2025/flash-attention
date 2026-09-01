"""Does the kernel's own default pick the right arm? Compares `default` against the arm it
should coincide with (both for deterministic=False, warpsync for deterministic=True)."""
import json, math, sys
d = json.load(open(sys.argv[1])); R = d["rows"]
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
sp = lambda r, a: r["arms"][a]["speedup"]
arms = ("dealias", "warpsync", "warpsync_pair", "both", "default")
rows = []
for r in R:
    det = r["cfg"]["deterministic"]; target = "warpsync" if det else "both"
    rows.append((r["label"], det, sp(r, "default"), sp(r, target), sp(r, "default") / sp(r, target),
                 max(sp(r, a) for a in arms if a != "default")))
print("| slice | n | default | target arm | default/target geomean | default/target min..max | oracle |")
print("|---|--:|--:|--:|--:|--:|--:|")
for name, pred in (("all", lambda det: True), ("non-det (target=both)", lambda det: not det), ("det (target=warpsync)", lambda det: det)):
    rs = [x for x in rows if pred(x[1])]
    ratio = [x[4] for x in rs]
    print(f"| {name} | {len(rs)} | {gm([x[2] for x in rs]):.3f}x | {gm([x[3] for x in rs]):.3f}x | {gm(ratio):.3f} | {min(ratio):.3f}..{max(ratio):.3f} | {gm([x[5] for x in rs]):.3f}x |")
bad = [x for x in rows if abs(x[4] - 1) > 0.02]
print(f"\ncells where default differs from its target by >2%: {len(bad)}")
for x in sorted(bad, key=lambda x: x[4])[:15]:
    print(f"  {x[0]:46s} default={x[2]:.3f} target={x[3]:.3f} ratio={x[4]:.3f}")
print(f"\ncells < 0.99x: default {sum(1 for x in rows if x[2] < 0.99)}, both {sum(1 for r in R if sp(r,'both') < 0.99)}; "
      f"worst default {min(x[2] for x in rows):.3f}x, worst both {min(sp(r,'both') for r in R):.3f}x")
