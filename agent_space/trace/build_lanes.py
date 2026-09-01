"""Reduce raw iket traces to per-lane spans for the timeline view."""
import json, os, sys
import flash_attn.cute.trace as tr

# span name -> (start event, end event), per compute warp per iteration
CMP_SPANS = [
    ("wait S",   tr.CMP_ITER,           tr.CMP_SWAIT_END),
    ("load S",   tr.CMP_SWAIT_END,      tr.CMP_SOFTMAX_BEGIN),
    ("softmax",  tr.CMP_SOFTMAX_BEGIN,  tr.CMP_SOFTMAX_END),
    ("signal P", tr.CMP_SOFTMAX_END,    tr.CMP_P_COMMIT),
    ("wait dP",  tr.CMP_P_COMMIT,       tr.CMP_DPWAIT_END),
    ("dS",       tr.CMP_DS_BEGIN,       tr.CMP_DS_END),
]
MMA_SPANS = [
    ("wait Q",  tr.MMA_ITER,        tr.MMA_QWAIT_END),
    ("wait S",  tr.MMA_QWAIT_END,   tr.MMA_SWAIT_END),
    ("wait P",  tr.MMA_QK,          tr.MMA_PVWAIT_END),
    ("wait dS", tr.MMA_PV,          tr.MMA_DSWAIT_END),
]
# issue points on the MMA lane: (event, label, tile offset relative to trip j)
MMA_MARKS = [(tr.MMA_QK, "QK", 1), (tr.MMA_PV, "PV", 0),
             (tr.MMA_DSQ, "dSQ", 0), (tr.MMA_DSK, "dSK", 0), (tr.MMA_DOV, "dOV", 1)]


def lanes_for(doc, cta_i=0):
    cta = doc["ctas"][cta_i]
    ix = {(e["warp"], e["iter"], e["ev"]): e["t"] for e in cta["events"]}
    iters = cta["hdr"]["iters"]
    lanes = []

    spans, marks = [], []
    for j in range(iters):
        for name, a, b in MMA_SPANS:
            ta, tb = ix.get((tr.MMA_WARP, j, a)), ix.get((tr.MMA_WARP, j, b))
            if ta is not None and tb is not None and tb > ta:
                spans.append({"t0": ta, "t1": tb, "kind": name, "tile": j})
        for evid, label, off in MMA_MARKS:
            t = ix.get((tr.MMA_WARP, j, evid))
            if t is not None:
                marks.append({"t": t, "label": label, "tile": j + off})
    lanes.append({"name": "MMA (w12)", "role": "mma", "spans": spans, "marks": marks})

    for w in doc["compute_warps"]:
        spans = []
        for j in range(iters):
            for name, a, b in CMP_SPANS:
                ta, tb = ix.get((w, j, a)), ix.get((w, j, b))
                if ta is not None and tb is not None and tb > ta:
                    spans.append({"t0": ta, "t1": tb, "kind": name, "tile": j})
        lanes.append({"name": f"cmp w{w}", "role": "compute", "spans": spans, "marks": []})

    tmax = max(s["t1"] for L in lanes for s in L["spans"])
    return {"arm": doc["arm"], "knobs": doc["knobs"], "cfg": doc["cfg"],
            "hdr": cta["hdr"], "iters": iters, "tmax": tmax, "lanes": lanes}


if __name__ == "__main__":
    out = {}
    d = sys.argv[1] if len(sys.argv) > 1 else "agent_space/trace/out"
    for arm in ("baseline", "dealias", "warpsync", "both"):
        p = os.path.join(d, f"trace_{arm}.json")
        if os.path.exists(p):
            out[arm] = lanes_for(json.load(open(p)))
            L = out[arm]
            print(f"{arm:9s} tmax={L['tmax']:6d} cyc  lanes={len(L['lanes'])} "
                  f"spans={sum(len(x['spans']) for x in L['lanes'])} "
                  f"marks={sum(len(x['marks']) for x in L['lanes'])}")
    dst = os.path.join(d, "lanes.json")
    json.dump(out, open(dst, "w"))
    print("->", dst, os.path.getsize(dst), "bytes")
