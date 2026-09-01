"""Read iket traces and answer the overlap questions numerically.

Q1  Does QK_{t+1} issue while the compute warps are still in the softmax of
    tile t?  The MMA warp's trip j issues the QK for tile j+1 (the prologue
    issued QK_0), so we compare MMA_QK[j] against the softmax span of tile j.
Q2  Do the eight compute warps slip apart once the CTA-wide barriers are gone?
    Measured as the spread of CMP_SOFTMAX_END across the 8 warps of a CTA.
"""
import json, sys, statistics as st
import flash_attn.cute.trace as tr


def load(path):
    return json.load(open(path))


def index(cta):
    """(warp, iter, ev) -> t"""
    return {(e["warp"], e["iter"], e["ev"]): e["t"] for e in cta["events"]}


def report(doc):
    arm = doc["arm"]
    print(f"\n=== arm {arm}  knobs={doc['knobs']} ===")
    q1_rel, q1_inside, q1_n = [], 0, 0
    slip, sm_len, iter_len = [], [], []
    for cta in doc["ctas"]:
        ix = index(cta)
        iters = cta["hdr"]["iters"]
        cw = doc["compute_warps"]
        for j in range(iters - 1):  # mma trips
            qk = ix.get((doc["mma_warp"], j, tr.MMA_QK))
            if qk is None:
                continue
            begs = [ix.get((w, j, tr.CMP_SOFTMAX_BEGIN)) for w in cw]
            ends = [ix.get((w, j, tr.CMP_SOFTMAX_END)) for w in cw]
            begs = [x for x in begs if x is not None]
            ends = [x for x in ends if x is not None]
            if not begs or not ends:
                continue
            b0, e1 = min(begs), max(ends)
            q1_n += 1
            # 0.0 = QK issued exactly at softmax begin, 1.0 = exactly at softmax end,
            # >1 = after the softmax of tile j had finished everywhere.
            q1_rel.append((qk - b0) / max(e1 - b0, 1))
            if qk <= e1:
                q1_inside += 1
        for j in range(iters):
            ends = [ix.get((w, j, tr.CMP_SOFTMAX_END)) for w in cw]
            ends = [x for x in ends if x is not None]
            begs = [ix.get((w, j, tr.CMP_SOFTMAX_BEGIN)) for w in cw]
            begs = [x for x in begs if x is not None]
            if len(ends) == len(cw):
                slip.append(max(ends) - min(ends))
            if begs and ends:
                sm_len.append(max(ends) - min(begs))
            its = [ix.get((w, j, tr.CMP_ITER)) for w in cw]
            its = [x for x in its if x is not None]
            if len(its) == len(cw) and j + 1 < iters:
                nxt = [ix.get((w, j + 1, tr.CMP_ITER)) for w in cw]
                nxt = [x for x in nxt if x is not None]
                if len(nxt) == len(cw):
                    iter_len.append(st.median(nxt) - st.median(its))
    print(f"Q1 QK_(t+1) vs softmax_t   n={q1_n}")
    print(f"   issued at rel. position  median={st.median(q1_rel):+.2f} "
          f"(0=softmax begin, 1=softmax end)")
    print(f"   issued before softmax_t ended: {q1_inside}/{q1_n} "
          f"({100*q1_inside/max(q1_n,1):.0f}%)")
    print(f"Q2 compute-warp slip at softmax end: median={st.median(slip):.0f} cyc  "
          f"max={max(slip)} cyc   (n={len(slip)})")
    print(f"   softmax span (all 8 warps): median={st.median(sm_len):.0f} cyc")
    print(f"   per-tile trip length:       median={st.median(iter_len):.0f} cyc")
    return {"arm": arm, "q1_rel": st.median(q1_rel), "q1_inside_pct": 100*q1_inside/max(q1_n,1),
            "slip": st.median(slip), "trip": st.median(iter_len)}


if __name__ == "__main__":
    rows = [report(load(p)) for p in sys.argv[1:]]
    print("\n--- summary ---")
    print(f"{'arm':10s} {'QK rel pos':>11s} {'QK in softmax':>14s} {'warp slip':>10s} {'trip':>8s}")
    for r in rows:
        print(f"{r['arm']:10s} {r['q1_rel']:+11.2f} {r['q1_inside_pct']:13.0f}% "
              f"{r['slip']:9.0f}c {r['trip']:7.0f}c")
