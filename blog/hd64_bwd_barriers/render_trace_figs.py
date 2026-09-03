"""Measured main-loop timelines from the in-kernel ("iket") traces.

Usage: python render_trace_figs.py
  -> figures/trace_baseline.svg/.png   one tile of the baseline main loop
     figures/trace_both.svg/.png       same tile, shipped kernel (split_P_dS + warp_sync)
     figures/trace_dealias.svg/.png    same tile, split_P_dS alone
  and prints the per-arm aggregates quoted in the captions.

Inputs: data/trace/trace_<arm>.json, captured with the `trace=True` build of
FlashAttentionBackwardSm100 (b1 h1 s1024 d64 bf16, non-causal, 8 CTAs x 8 trips).
Every event is one clock64() sample stored by the warp itself, so within one CTA the
times are exact SM cycles; each traced site costs ~30-50 cycles.

Tile labelling.  MMA record j issues QK for tile j+1 at its top.  In the aliased
layout PV sits at the END of record j and consumes P_{j+1} (its wait is satisfied by
compute trip j+1's P commit); in the dealiased layout PV_j follows QK_{j+1} directly.
Compute trip t is tile t.  All three figures share one cycles-per-pixel scale.
"""
import json, os, statistics as st, subprocess

os.makedirs("figures", exist_ok=True)

# ---- event ids (flash_attn/cute/trace.py on the trace branch) ----------------------
MMA_ITER, MMA_QWAIT_END, MMA_SWAIT_END, MMA_QK, MMA_PVWAIT_END, MMA_PV = 0, 1, 2, 3, 4, 5
MMA_DSWAIT_END, MMA_DSQ, MMA_DSK, MMA_DOV = 6, 7, 8, 9
CMP_ITER, CMP_LSEWAIT_END, CMP_SWAIT_END, CMP_S_LOADED, CMP_S_RELEASED = 16, 17, 18, 19, 20
CMP_SOFTMAX_BEGIN, CMP_SOFTMAX_END, CMP_P_COMMIT, CMP_DPWAIT_END, CMP_DS_BEGIN, CMP_DS_END = 21, 22, 23, 24, 25, 26
CMP_ALIAS_P, CMP_ALIAS_DS0, CMP_ALIAS_DS1 = 27, 30, 31   # emitted just before each alias guard (recapture)

# Compute-wide barriers, as (event emitted by each warp just before it arrives, knob that
# removes the barrier).  A barrier opens when its last warp arrives, so its position is the
# max of that event over the eight warps.  Sites whose event is absent from a trace are skipped.
BARRIERS = [(CMP_S_LOADED, "warp_sync"),      # before the early S release (split_P_dS arms only)
            (CMP_ALIAS_P, "split_P_dS"),      # P-over-S alias guard, softmax stage 0
            (CMP_SOFTMAX_END, "warp_sync"),   # before the P commit
            (CMP_ALIAS_DS0, "split_P_dS"),    # dS-over-dP alias guard, stage 0
            (CMP_ALIAS_DS1, "split_P_dS"),    # dS-over-dP alias guard, stage 1
            (CMP_DS_END, "warp_sync")]        # before the dS commit

C = {"S": "#4C72B0", "dP": "#DD8452", "dV": "#55A868", "dK": "#8172B3", "dQ": "#DA8BC3", "bar": "#B00020",
     "sm": "#C9C9C9", "ds": "#B5AFA3", "ld": "#9DB7D5", "st": "#E39A9C", "idle": "#F2F2F2",
     "wsync": "#2E7D32", "qk": "#4C72B0", "ink": "#111111", "ink2": "#444444", "ink3": "#777777"}
F = 'font-family="Helvetica,Arial,sans-serif"'


def T(x, y, s, size=11, anchor="start", weight="normal", fill=C["ink"], extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{fill}" {extra}>{s}</text>')


def R(x, y, w, h, fill, stroke="#333", sw=0.6, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def blend(col, f=0.4):
    """col mixed toward white; used instead of `opacity`, which ImageMagick's SVG renderer ignores."""
    r, g, bb = int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)
    m = lambda c: int(255 - (255 - c) * f)
    return f"#{m(r):02X}{m(g):02X}{m(bb):02X}"


def L(x0, y0, x1, y1, stroke, sw=1.0, extra=""):
    return f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


# ---- data ---------------------------------------------------------------------------
def load(arm):
    return json.load(open(f"data/trace/trace_{arm}.json"))


def index(cta):
    return {(e["warp"], e["iter"], e["ev"]): e["t"] for e in cta["events"]}


def trip_period(ix, cw, j):
    cur = [ix.get((w, j, CMP_ITER)) for w in cw]
    nxt = [ix.get((w, j + 1, CMP_ITER)) for w in cw]
    if None in cur or None in nxt:
        return None
    return st.median(nxt) - st.median(cur)


def aggregates(doc):
    """Over every CTA and every trip with a complete record (not just the tile drawn)."""
    cw, mw = doc["compute_warps"], doc["mma_warp"]
    qpos, inside, n, slip, trip = [], 0, 0, [], []
    for cta in doc["ctas"]:
        ix, iters = index(cta), cta["hdr"]["iters"]
        for j in range(iters - 1):
            qk = ix.get((mw, j, MMA_QK))                      # QK for tile j+1
            begs = [ix.get((w, j, CMP_SOFTMAX_BEGIN)) for w in cw]
            ends = [ix.get((w, j, CMP_SOFTMAX_END)) for w in cw]
            if qk is None or None in begs or None in ends:
                continue
            b0, e1 = min(begs), max(ends)
            n += 1
            qpos.append((qk - b0) / max(e1 - b0, 1))
            inside += qk <= e1
            slip.append(max(ends) - min(ends))
            p = trip_period(ix, cw, j)
            if p is not None:
                trip.append(p)
    return {"qk_pos": st.median(qpos), "inside": f"{inside}/{n}",
            "slip": round(st.median(slip)), "trip": round(st.median(trip))}


def pick_tile(doc, agg):
    """The (CTA, trip) among the steady-state trips whose trip period and softmax-end slip
    are jointly closest to the arm's medians, so the drawn tile is a typical one."""
    cw, mw = doc["compute_warps"], doc["mma_warp"]
    best = None
    for i, cta in enumerate(doc["ctas"]):
        ix, iters = index(cta), cta["hdr"]["iters"]
        for j in range(2, iters - 2):
            p = trip_period(ix, cw, j)
            ends = [ix.get((w, j, CMP_SOFTMAX_END)) for w in cw]
            if p is None or None in ends or (mw, j, MMA_QK) not in ix:
                continue
            slip = max(ends) - min(ends)
            score = abs(p - agg["trip"]) / agg["trip"] + abs(slip - agg["slip"]) / max(agg["slip"], 50)
            if best is None or score < best[0]:
                best = (score, i, j)
    return best[1], best[2]


# ---- drawing ------------------------------------------------------------------------
X0, X1 = 90, 960             # plot area in px
CYC_MAX = 4300               # cycles across the plot area: identical for every figure
PX = (X1 - X0) / CYC_MAX
MMA_H, CW_H, GAP = 30, 14, 3

# compute-warp spans: (legend label, start event, end event, colour)
CW_SPANS = [("waiting", CMP_ITER, CMP_SWAIT_END, C["idle"]),
            ("softmax", CMP_SWAIT_END, CMP_SOFTMAX_END, C["sm"]),
            ("signal P", CMP_SOFTMAX_END, CMP_P_COMMIT, C["st"]),
            ("waiting", CMP_P_COMMIT, CMP_DPWAIT_END, C["idle"]),
            ("dS", CMP_DS_BEGIN, CMP_DS_END, C["ds"])]
LEGEND = [("softmax", C["sm"]), ("signal P", C["st"]), ("dS", C["ds"]), ("waiting", C["idle"])]


def sub(tile, TILE):
    d = tile - TILE
    return "" if d == 0 else (f"+{d}" if d > 0 else f"−{-d}")


def mma_marks(ix, mw, j, aliased, TILE):
    """(time, name, tile-suffix, colour) for the GEMMs issued in MMA record j."""
    pv_tile = j + 1 if aliased else j
    out = [(MMA_QK, "QK", j + 1, C["S"]), (MMA_PV, "PV", pv_tile, C["dV"]),
           (MMA_DSQ, "dK", j, C["dK"]), (MMA_DSK, "dQ", j, C["dQ"]), (MMA_DOV, "dP", j + 1, C["dP"])]
    return [(ix[(mw, j, ev)], name, "t" + sub(tile, TILE), col) for ev, name, tile, col in out if (mw, j, ev) in ix]


def render(arm, fname):
    doc = load(arm)
    cw, mw = doc["compute_warps"], doc["mma_warp"]
    aliased = not doc["knobs"]["split_P_dS"]
    ci, TILE = pick_tile(doc, aggregates(doc))
    ix = index(doc["ctas"][ci])
    t0 = min(ix[(w, TILE, CMP_ITER)] for w in cw)              # x = 0: tile t begins
    t_next = min(ix[(w, TILE + 1, CMP_ITER)] for w in cw)
    x = lambda t: X0 + (t - t0) * PX

    y_mma = 34
    y_cw0 = y_mma + MMA_H + 16
    y_bot = y_cw0 + 8 * (CW_H + GAP) - GAP
    y_axis = y_bot + 40
    H = y_axis + 40
    W = X1 + 20
    b = []

    # softmax_t band, behind everything
    begs = [ix[(w, TILE, CMP_SOFTMAX_BEGIN)] for w in cw]
    ends = [ix[(w, TILE, CMP_SOFTMAX_END)] for w in cw]
    b.append(R(x(min(begs)), y_mma - 6, (max(ends) - min(begs)) * PX, y_bot - y_mma + 12,
               blend(C["S"], 0.10), stroke="none"))

    # tile-length bracket
    yb = y_mma - 16
    b.append(L(x(t0), yb, x(t_next), yb, C["ink"], 1.0))
    for xx in (x(t0), x(t_next)):
        b.append(L(xx, yb - 4, xx, yb + 4, C["ink"], 1.0))
    b.append(T((x(t0) + x(t_next)) / 2, yb - 6, f"tile t: {t_next - t0:,} cycles", 11, anchor="middle",
               weight="bold"))

    # MMA lane: GEMM issue ticks only
    b.append(T(X0 - 8, y_mma + MMA_H / 2 + 4, "MMA", 11, anchor="end", weight="bold"))
    b.append(L(X0, y_mma + MMA_H / 2, X1, y_mma + MMA_H / 2, "#BBBBBB", 0.8))
    for j in (TILE - 1, TILE, TILE + 1):
        for t, name, tile, col in mma_marks(ix, mw, j, aliased, TILE):
            if t < t0 or t > t0 + CYC_MAX:
                continue
            b.append(L(x(t), y_mma + 2, x(t), y_mma + MMA_H - 2, col, 2.4))
            b.append(T(x(t) + 3, y_mma + 11, name, 10, fill=col, weight="bold"))
            b.append(T(x(t) + 3 + 7 * len(name), y_mma + 13, tile, 7.5, fill=col))

    # compute lanes: tile t only
    b.append(T(X0 - 8, y_cw0 + 4 * (CW_H + GAP) - 6, "compute", 11, anchor="end", weight="bold"))
    b.append(T(X0 - 8, y_cw0 + 4 * (CW_H + GAP) + 7, "warps 4–11", 9, anchor="end", fill=C["ink2"]))
    for r, w in enumerate(cw):
        y = y_cw0 + r * (CW_H + GAP)
        for _, e0, e1, col in CW_SPANS:
            a, bb = ix.get((w, TILE, e0)), ix.get((w, TILE, e1))
            if a is None or bb is None or bb <= a:
                continue
            b.append(R(x(a), y, (bb - a) * PX, CW_H, col, stroke="#666666", sw=0.4))
        rel = ix.get((w, TILE, CMP_S_RELEASED))
        if rel is not None:
            b.append(L(x(rel), y - 1, x(rel), y + CW_H + 1, C["wsync"], 2.0))

    # compute-wide barriers: dashed line where the last warp arrives
    knobs = doc["knobs"]
    for ev, knob in BARRIERS:
        if knobs[knob]:
            continue                                   # this knob removed the barrier in this arm
        if ev == CMP_S_LOADED and not knobs["split_P_dS"]:
            continue                                   # the early S release exists only when dealiased
        ts = [ix.get((w, TILE, ev)) for w in cw]
        if None in ts:
            continue                                   # not traced in this capture
        b.append(L(x(max(ts)), y_cw0 - 6, x(max(ts)), y_bot + 6, C["bar"], 1.3, extra='stroke-dasharray="4,3"'))
    if not aliased:
        rel = ix[(cw[0], TILE, CMP_S_RELEASED)]
        b.append(T(x(rel) + 4, y_cw0 - 4, "S released", 9, fill=C["wsync"], weight="bold"))
    b.append(T(x(min(begs)) + 4, y_bot + 16, "softmax t", 9.5, fill=C["S"], weight="bold"))

    # axis + legend
    b.append(L(X0, y_axis, X1, y_axis, C["ink"], 1.0))
    for c in range(0, CYC_MAX + 1, 1000):
        xx = x(t0 + c)
        b.append(L(xx, y_axis, xx, y_axis + 4, C["ink"], 0.8))
        b.append(T(xx, y_axis + 15, f"{c:,}", 9, anchor="middle", fill=C["ink2"]))
    b.append(T(X0, y_axis + 30, "cycles", 9.5, fill=C["ink2"]))
    lx = X1
    if any(not doc["knobs"][k] for _, k in BARRIERS):
        lab = "compute-wide barrier"
        lx -= 6 * len(lab) + 22
        b.append(L(lx, y_axis + 26.5, lx + 12, y_axis + 26.5, C["bar"], 1.3, extra='stroke-dasharray="3,2"'))
        b.append(T(lx + 16, y_axis + 30, lab, 9.5, fill=C["ink2"]))
        lx -= 8
    for lab, col in reversed(LEGEND):
        tw = 6 * len(lab) + 22
        lx -= tw
        b.append(R(lx, y_axis + 22, 12, 9, col, stroke="#666666", sw=0.4))
        b.append(T(lx + 16, y_axis + 30, lab, 9.5, fill=C["ink2"]))
        lx -= 8

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           f'<rect width="100%" height="100%" fill="white"/>' + "\n".join(b) + "</svg>")
    open(f"figures/{fname}.svg", "w").write(svg)
    try:
        subprocess.run(["convert", "-density", "192", f"figures/{fname}.svg", f"figures/{fname}.png"],
                       check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print("PNG conversion failed:", e)
    return ci, TILE


if __name__ == "__main__":
    for arm, fname in [("baseline", "trace_baseline"), ("both", "trace_both"), ("dealias", "trace_dealias")]:
        ci, tile = render(arm, fname)
        print(f"{arm:9s} drawn CTA {ci} tile {tile}  {aggregates(load(arm))}")
    print(f"{'warpsync':9s} (not drawn) {aggregates(load('warpsync'))}")
