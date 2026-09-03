"""Schematic figures for the blog: TMEM background + main-loop timelines (before/after).
Usage: python render_loop_figs.py  -> figures/tmem_background.svg, mainloop_before.svg, mainloop_after.svg
Timelines are schematic (relative order + dependencies), not measured durations.
"""
import os
os.makedirs("figures", exist_ok=True)
F = 'font-family="Helvetica,Arial,sans-serif"'
C = {"S": "#4C72B0", "dP": "#DD8452", "dV": "#55A868", "dK": "#8172B3",
     "P": "#C44E52", "dS": "#937860", "dQ": "#DA8BC3", "idle": "#F2F2F2",
     "bar": "#B00020", "wsync": "#2E7D32", "ld": "#9DB7D5", "st": "#E39A9C", "sm": "#C9C9C9"}

def T(x, y, s, size=12, anchor="start", weight="normal", fill="#111", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}" {extra}>{s}</text>'
def R(x, y, w, h, fill, stroke="#222", sw=1.0, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'
def svg(w, h, body, fname):
    _write_svg(w, h, body, fname)
    try:
        import cairosvg
        cairosvg.svg2png(url=f"figures/{fname}", write_to=f"figures/{fname[:-4]}.png", scale=2)
    except ImportError:
        print("cairosvg not available; wrote SVG only")

def _write_svg(w, h, body, fname):
    open(f"figures/{fname}", "w").write(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        '<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        '<path d="M0,0 L8,4 L0,8 z" fill="#222"/></marker>'
        '<marker id="arrR" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
        '<path d="M0,0 L8,4 L0,8 z" fill="#B00020"/></marker></defs>' + "\n".join(body) + "</svg>")

# =====================================================================================
# Figure: TMEM background
# =====================================================================================
def tmem_background():
    W, H = 700, 320
    b = [T(20, 24, "Tensor memory (TMEM) on Blackwell", 16, weight="bold")]
    X0, Y0, PX, PY = 110, 60, 1.0, 1.5          # 512 cols -> 563 px, 128 lanes -> 205 px
    W_, H_ = 512*PX, 128*PY
    # column ruler
    for c in range(0, 513, 128):
        x = X0 + c*PX
        b.append(f'<line x1="{x:.1f}" y1="{Y0-4}" x2="{x:.1f}" y2="{Y0}" stroke="#444"/>')
        b.append(T(x, Y0-8, str(c), 10, "middle", fill="#444"))
    b.append(T(X0 + W_/2, Y0-22, "columns", 11, "middle", fill="#444"))
    # lane quadrants: warp w of a warpgroup may only touch lanes [32*(w%4), +32)
    for q in range(4):
        y = Y0 + q*32*PY
        b.append(R(X0, y, W_, 32*PY, ["#EEF3FA", "#E4ECF6", "#EEF3FA", "#E4ECF6"][q], stroke="#666", sw=0.8))
        b.append(T(X0-8, y + 16*PY + 4, f"lanes [{32*q},{32*q+32})", 11, "end"))
        b.append(T(X0-8, y + 16*PY + 17, f"warps {4+q} and {8+q}", 10, "end", fill="#555"))
    b.append(T(X0-8, Y0-8, "lane", 10, "end", fill="#444"))
    # show S accumulator [0,128) and the P alias [0,64) in lane quadrant 1 with two warps
    xS0, xS1 = X0, X0 + 128*PX
    b.append(R(xS0, Y0, xS1-xS0, H_, C["S"], extra='fill-opacity="0.35"'))
    b.append(T(xS0, Y0 + H_ + 16, "S [0,128): each compute warp loads its own 32 lanes", 11, "start", fill=C["S"], weight="bold"))
    q = 1; y = Y0 + q*32*PY
    b.append(R(xS0, y, 64*PX, 32*PY, C["P"], extra='fill-opacity="0.9"'))
    b.append(T(xS0 + 32*PX, y + 20, "warp 5", 11, "middle", fill="white", weight="bold"))
    b.append(T(xS0 + 32*PX, y + 34, "stores P", 11, "middle", fill="white", weight="bold"))
    b.append(T(xS1 + 8, y + 22, "warp 9: still loading S", 11, "start", fill="#111", weight="bold"))
    b.append(T(xS1 + 8, y + 37, "from the same 32 lanes", 10, "start", fill="#333"))
    b.append(f'<path d="M{xS1+6:.1f},{y+42:.1f} L{xS0+66*PX:.1f},{y+42:.1f}" stroke="#111" stroke-width="1.4" marker-end="url(#arr)"/>')
    svg(W, H, b, "tmem_background.svg")

# =====================================================================================
# Figures: main-loop timelines (schematic, drawn in steady state)
# =====================================================================================
# Durations are illustrative. What is drawn to be exact is the ORDER and the GATING:
# every MMA op starts at max(program-order predecessor done, its gating signal), and the
# picture is periodic: tile t+1's events sit exactly one compute-tile period after tile t's.
JIT = [0, 2, -1, 3, 1, -2, 2, 0]   # per-warp x jitter in px: warps are not lock-stepped, but do not drift systematically

def timeline(title, mma_ops, red_ops, cw_phases, deps, notes, fname, jitter):
    """mma_ops: (label, x0, x1, color)            MMA warp issue timeline, x in time units
       red_ops: (label, x0, x1)                   reduce-warp dQ drains
       cw_phases: (label, x0, x1, color)          compute-warp phases (warp-0 reference)
       deps: (row_from, x_from, row_to, x_to, label, red)   rows: 'mma' | 'cw' | 'red'
       notes: (kind, x, text)                     'bar' = CTA-wide barrier, 'wsync' = per-warp sync
       jitter: True -> per-warp jitter on compute rows (after), False -> lock-step (before)"""
    U = 5.2
    W, H = 1130, 380
    X0, Y_MMA, Y_RED, Y_CW = 150, 70, 132, 210
    H_MMA, H_RED, ROWH, NW = 44, 18, 14, 8
    b = [T(20, 26, title, 16, weight="bold")]
    b.append(T(X0, 48, "time  →   (schematic)", 11, fill="#555"))
    # MMA row
    b.append(T(X0-10, Y_MMA + H_MMA/2 + 4, "MMA warp", 12, "end", weight="bold"))
    b.append(T(X0-10, Y_MMA + H_MMA/2 + 17, "(tcgen05.mma issue)", 10, "end", fill="#555"))
    for label, x0, x1, col in mma_ops:
        b.append(R(X0 + x0*U, Y_MMA, (x1-x0)*U, H_MMA, col, extra=('stroke-dasharray="4,3"' if col == C["idle"] else "")))
        b.append(T(X0 + (x0+x1)/2*U, Y_MMA + H_MMA/2 + 5, label, 12 if col != C["idle"] else 10.5, "middle",
                   weight="bold", fill=("#777" if col == C["idle"] else "#111")))
    # reduce row
    b.append(T(X0-10, Y_RED + H_RED/2 + 4, "reduce warps 12-15", 12, "end", weight="bold"))
    b.append(T(X0-10, Y_RED + H_RED/2 + 17, "(drain dQ: TMEM → global)", 10, "end", fill="#555"))
    for label, x0, x1 in red_ops:
        b.append(R(X0 + x0*U, Y_RED, (x1-x0)*U, H_RED, C["dQ"], extra='fill-opacity="0.55"'))
        b.append(T(X0 + (x0+x1)/2*U, Y_RED + H_RED/2 + 4, label, 10, "middle"))
    # compute warps rows
    b.append(T(X0-10, Y_CW + NW*ROWH/2 + 4, "compute warps 4-11", 12, "end", weight="bold"))
    b.append(T(X0-10, Y_CW + NW*ROWH/2 + 17, "(softmax, dS)", 10, "end", fill="#555"))
    for w in range(NW):
        y = Y_CW + w*ROWH
        off = JIT[w] if jitter else 0
        for label, x0, x1, col in cw_phases:
            b.append(R(X0 + x0*U + off, y+1, (x1-x0)*U, ROWH-2, col, stroke="#444", sw=0.6))
    for label, x0, x1, col in cw_phases:
        if label:
            raised = label.startswith("^")
            b.append(T(X0 + (x0+x1)/2*U, Y_CW - (18 if raised else 6), label.lstrip("^"), 10.5, "middle", fill="#222"))
    # barriers / syncs
    for ni, (kind, x, txt) in enumerate(notes):
        xx = X0 + x*U
        ly = Y_CW + NW*ROWH + 16 + (ni % 2) * 13
        if kind == "bar":
            b.append(f'<line x1="{xx:.1f}" y1="{Y_CW-2}" x2="{xx:.1f}" y2="{Y_CW+NW*ROWH+2}" stroke="{C["bar"]}" stroke-width="3"/>')
            b.append(T(xx, ly, txt, 10, "middle", fill=C["bar"], weight="bold"))
        elif kind == "wsync":
            for w in range(NW):
                y = Y_CW + w*ROWH
                off = JIT[w] if jitter else 0
                b.append(f'<line x1="{xx + off:.1f}" y1="{y+1}" x2="{xx + off:.1f}" y2="{y+ROWH-1}" stroke="{C["wsync"]}" stroke-width="2.5"/>')
            b.append(T(xx, ly, txt, 10, "middle", fill=C["wsync"], weight="bold"))
    # dependency arrows
    yb = {"mma": Y_MMA + H_MMA + 2, "red": Y_RED + H_RED + 2, "cw": Y_CW - 30}
    yt = {"mma": Y_MMA + H_MMA + 2, "red": Y_RED - 2, "cw": Y_CW - 30}
    for r0, x0, r1, x1, label, red in deps:
        stroke = C["bar"] if red else "#222"
        mk = "arrR" if red else "arr"
        if r0 == "red" and r1 == "mma":       # short vertical hop
            b.append(f'<path d="M{X0+x0*U:.1f},{Y_RED-1} L{X0+x1*U:.1f},{yt["mma"]}" fill="none" stroke="{stroke}" stroke-width="1.6" marker-end="url(#{mk})"/>')
            continue
        y0, y1 = yb[r0], yt[r1]
        ym = (Y_RED + H_RED + Y_CW - 30) / 2 + (7 if red else -7)
        b.append(f'<path d="M{X0+x0*U:.1f},{y0} L{X0+x0*U:.1f},{ym} L{X0+x1*U:.1f},{ym} L{X0+x1*U:.1f},{y1}" '
                 f'fill="none" stroke="{stroke}" stroke-width="1.6" marker-end="url(#{mk})"/>')
        if label:
            if red:
                b.append(T(X0 + min(x0, x1)*U - 5, ym - 4, label, 10, "end", fill=stroke, weight="bold"))
            elif abs(x1 - x0) < 12:   # short hop: label sits left of the vertical leg
                b.append(T(X0 + min(x0, x1)*U - 5, ym + 12, label, 10, "end", fill=stroke))
            else:                      # long span: label starts just right of the first leg
                b.append(T(X0 + min(x0, x1)*U + 5, ym + 12, label, 10, "start", fill=stroke))
    svg(W, H, b, fname)

# ---- BEFORE (aliased layout, CTA-wide barriers).  MMA trip: PV_t, QK_{t+1}, dK_t, dQ_t, dP_{t+1}.
#      Compute-tile period 106.  QK_{t+1} is gated on the fused "S_t read + P_t written" signal
#      (it overwrites P_t's slot); dK_t on dS_t; dP_{t+1} on the reduce warps draining dQ_t (dQ aliases dP).
timeline(
    "Main loop, before: one tile (steady state)",
    mma_ops=[("dK_{t-1}", 2, 14, C["dK"]), ("dQ_{t-1}", 14, 24, C["dQ"]),
             ("idle", 24, 34, C["idle"]), ("dP_t", 34, 48, C["dP"]),
             ("idle", 48, 60, C["idle"]),
             ("PV_t", 60, 72, C["dV"]), ("QK_{t+1}", 72, 84, C["S"]),
             ("idle: waiting for dS_t", 84, 108, C["idle"]),
             ("dK_t", 108, 120, C["dK"]), ("dQ_t", 120, 130, C["dQ"]),
             ("idle", 130, 140, C["idle"]), ("dP_{t+1}", 140, 154, C["dP"]),
             ("idle", 154, 166, C["idle"]), ("PV_{t+1}", 166, 178, C["dV"])],
    red_ops=[("dQ_{t-1}", 24, 34), ("dQ_t", 130, 140)],
    cw_phases=[("load S_t", 2, 10, C["ld"]),
               ("softmax_t", 12, 46, C["sm"]),
               ("store P_t", 48, 57, C["st"]),
               ("^load dP_t", 62, 70, C["ld"]),
               ("dS_t = P (dP - D)", 72, 92, C["sm"]),
               ("store dS_t", 94, 104, C["st"]),
               ("load S_{t+1}", 108, 116, C["ld"]),
               ("softmax_{t+1}", 118, 152, C["sm"]),
               ("store P_{t+1}", 154, 163, C["st"])],
    deps=[("cw", 59, "mma", 60, "S_t read + P_t written", True),
          ("cw", 106, "mma", 108, "dS_t committed", True),
          ("red", 34, "mma", 34, "dQ_{t-1} drained", False),
          ("red", 140, "mma", 140, "dQ_t drained", False),
          ("cw", 165, "mma", 166, "", True)],
    notes=[("bar", 47, "alias guard"), ("bar", 59, "barrier + signal"), ("bar", 71, "alias guard"),
           ("bar", 106, "barrier + signal"), ("bar", 153, "alias guard"), ("bar", 165, "barrier + signal")],
    fname="mainloop_before.svg", jitter=False)

# ---- AFTER (split_P_dS + warp_sync).  MMA trip: QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}.
#      Compute-tile period 95.  QK_{t+1} is gated on "S_t read" (signalled right after the TMEM load),
#      PV_t on pipeline_P, dK_t on dS_t, dP_{t+1} on the dQ_t drain.  The MMA warp reaches QK_{t+1}
#      only after dK_{t-1}, dQ_{t-1}, dP_t in program order, so QK_{t+1} lands under softmax_t.
timeline(
    "Main loop, after: one tile (steady state)",
    mma_ops=[("dK_{t-1}", 1, 13, C["dK"]), ("dQ_{t-1}", 13, 23, C["dQ"]),
             ("idle", 23, 33, C["idle"]), ("dP_t", 33, 47, C["dP"]),
             ("QK_{t+1}", 47, 59, C["S"]), ("PV_t", 59, 71, C["dV"]),
             ("idle: waiting for dS_t", 71, 96, C["idle"]),
             ("dK_t", 96, 108, C["dK"]), ("dQ_t", 108, 118, C["dQ"]),
             ("idle", 118, 128, C["idle"]), ("dP_{t+1}", 128, 142, C["dP"]),
             ("QK_{t+2}", 142, 154, C["S"]), ("PV_{t+1}", 154, 166, C["dV"]),
             ("idle", 166, 178, C["idle"])],
    red_ops=[("dQ_{t-1}", 23, 33), ("dQ_t", 118, 128)],
    cw_phases=[("load S_t", 2, 10, C["ld"]),
               ("softmax_t", 13, 43, C["sm"]),
               ("store P_t", 44, 52, C["st"]),
               ("^load dP_t", 56, 64, C["ld"]),
               ("dS_t = P (dP - D)", 66, 84, C["sm"]),
               ("store dS_t", 85, 93, C["st"]),
               ("load S_{t+1}", 97, 105, C["ld"]),
               ("softmax_{t+1}", 108, 138, C["sm"]),
               ("store P_{t+1}", 139, 147, C["st"]),
               ("^load dP_{t+1}", 151, 159, C["ld"]),
               ("dS_{t+1}", 161, 178, C["sm"])],
    deps=[("cw", 11, "mma", 47, "S_t read", False),
          ("cw", 53, "mma", 59, "P_t committed", False),
          ("cw", 94, "mma", 96, "dS_t committed", False),
          ("cw", 106, "mma", 142, "S_{t+1} read", False),
          ("cw", 148, "mma", 154, "P_{t+1} committed", False),
          ("red", 33, "mma", 33, "dQ_{t-1} drained", False),
          ("red", 128, "mma", 128, "dQ_t drained", False)],
    notes=[("wsync", 11, "sync_warp"), ("wsync", 53, "sync_warp"), ("wsync", 94, "sync_warp"),
           ("wsync", 106, "sync_warp"), ("wsync", 148, "sync_warp")],
    fname="mainloop_after.svg", jitter=True)

tmem_background()
print(sorted(os.listdir("figures")))
