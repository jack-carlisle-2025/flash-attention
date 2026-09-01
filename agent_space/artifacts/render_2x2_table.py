"""Render a bench_hd64_2x2.py results json as markdown: TFLOP/s per arm + slice geomeans."""
import json, math, sys
d = json.load(open(sys.argv[1])); R = d["rows"]
arms = [a for a in ("baseline", "dealias", "warpsync", "warpsync_pair", "both", "both_qkfirst", "default") if any(a in r["arms"] for r in R)]
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
def key(r):
    c = r["cfg"]; return (c["deterministic"], c["varlen"], c["window"][0] is not None, c["dtype"], c["nheads_kv"], c["causal"], c["seqlen"])
print("| config | " + " | ".join(arms) + " | " + " | ".join(f"{a} x" for a in arms[1:]) + " |")
print("|---|" + "--:|" * (2 * len(arms) - 1))
excl = []
for r in sorted(R, key=key):
    a = r["arms"]; cells = []; sps = []
    valid = {n: a[n].get("tflops") for n in arms if a.get(n, {}).get("median_s")}
    best = max(valid.values()) if valid else None
    for n in arms:
        if n in valid:
            v = valid[n]; cells.append(f"**{v:.0f}**" if v == best else f"{v:.0f}")
        else:
            cells.append("EXCL"); excl.append((r["label"], n, a.get(n, {}).get("note", "")))
    for n in arms[1:]:
        sps.append(f"{a[n]['speedup']:.3f}x" if n in valid else "—")
    lab = r["label"] + (" †" if r["cfg"]["window"][0] is not None and r["cfg"]["causal"] else "")
    print(f"| {lab} | " + " | ".join(cells) + " | " + " | ".join(sps) + " |")
print("\n| slice | n | " + " | ".join(arms[1:]) + " |"); print("|---|--:|" + "--:|" * (len(arms) - 1))
slices = [("all", lambda c: True), ("non-det", lambda c: not c["deterministic"]), ("deterministic", lambda c: c["deterministic"]),
          ("non-det dense MHA/GQA/MQA", lambda c: not c["deterministic"] and not c["causal"] and c["window"][0] is None and not c["varlen"]),
          ("non-det causal", lambda c: not c["deterministic"] and c["causal"] and c["window"][0] is None and not c["varlen"]),
          ("non-det MHA 32:32 dense", lambda c: not c["deterministic"] and not c["causal"] and c["nheads_kv"] == 32 and c["window"][0] is None and not c["varlen"]),
          ("non-det MHA 32:32 causal", lambda c: not c["deterministic"] and c["causal"] and c["nheads_kv"] == 32 and c["window"][0] is None and not c["varlen"]),
          ("varlen", lambda c: c["varlen"]), ("local", lambda c: c["window"][0] is not None), ("fp16", lambda c: c["dtype"] == "fp16")]
for name, pred in slices:
    rs = [r for r in R if pred(r["cfg"])]
    if not rs: continue
    cells = []
    for n in arms[1:]:
        v = [r["arms"][n]["speedup"] for r in rs if r["arms"].get(n, {}).get("speedup")]
        cells.append(f"{gm(v):.3f}x" if v else "—")
    print(f"| {name} | {len(rs)} | " + " | ".join(cells) + " |")
if excl:
    print("\nExcluded cells:"); [print(f"- {l} / {n}: {note}") for l, n, note in excl]
print(f"\n({d['device']}, rounds={d['rounds']}, do_bench warmup={d['warmup']} rep={d['rep']} ms, elapsed {d['elapsed_s']/60:.1f} min)")
