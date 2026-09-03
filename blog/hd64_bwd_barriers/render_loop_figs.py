"""Schematic figure for the blog: TMEM background.
Usage: python render_loop_figs.py  -> figures/tmem_background.svg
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

tmem_background()
print(sorted(os.listdir("figures")))
