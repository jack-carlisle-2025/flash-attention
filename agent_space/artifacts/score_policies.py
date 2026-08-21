"""Score default-selection rules against the per-cell oracle in a bench_hd64_2x2 results json."""
import json, math, sys
d = json.load(open(sys.argv[1])); R = d["rows"]
arms = [a for a in ("baseline","dealias","warpsync","warpsync_pair","both","both_qkfirst") if all(a in r["arms"] and r["arms"][a].get("speedup") for r in R)]
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
sp = lambda r, a: r["arms"][a]["speedup"]
orc = [max(sp(r, a) for a in arms) for r in R]
best = {a: sum(1 for r in R if max(arms, key=lambda x: sp(r, x)) == a) for a in arms}
print("arms:", arms); print("best-arm counts:", best); print(f"oracle geomean {gm(orc):.3f}x")
def det(r): return r["cfg"]["deterministic"]
rules = {
    "both everywhere": lambda r: "both",
    "det->warpsync else both (current policy, old order)": lambda r: "warpsync" if det(r) else "both",
}
if "both_qkfirst" in arms:
    rules.update({
        "both_qkfirst everywhere": lambda r: "both_qkfirst",
        "det->warpsync else both_qkfirst": lambda r: "warpsync" if det(r) else "both_qkfirst",
    })
print(f"\n| rule | all | non-det | det | worst cell | cells<0.99 | vs oracle |"); print("|---|--:|--:|--:|--:|--:|--:|")
for name, rule in rules.items():
    v = [sp(r, rule(r)) for r in R]; vn = [sp(r, rule(r)) for r in R if not det(r)]; vd = [sp(r, rule(r)) for r in R if det(r)]
    print(f"| {name} | {gm(v):.3f}x | {gm(vn):.3f}x | {gm(vd):.3f}x | {min(v):.3f}x | {sum(1 for x in v if x < 0.99)} | {gm([x/o for x,o in zip(v,orc)]):.3f} |")
if "both_qkfirst" in arms:
    print("\ndeterministic cells: both_qkfirst vs warpsync")
    worse = [(r["label"], sp(r,"both_qkfirst"), sp(r,"warpsync")) for r in R if det(r) and sp(r,"both_qkfirst") < sp(r,"warpsync") * 0.99]
    print(f"  both_qkfirst > warpsync in {sum(1 for r in R if det(r) and sp(r,'both_qkfirst') > sp(r,'warpsync'))}/{sum(1 for r in R if det(r))} det cells; worse by >1% in {len(worse)}:")
    for l, a, b in worse: print(f"    {l}: both_qkfirst={a:.3f} warpsync={b:.3f}")
