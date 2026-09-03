"""Render to-scale TMEM column maps (512 fp32 columns x 128 lanes) as SVG.
Usage: python render_tmem_figs.py   -> figures/tmem_*.svg
Offsets from flash_bwd_sm100.py :227-254 (hdim 64 / 2-CTA hdim 128, 128x128 tiles).
"""
import os
os.makedirs("figures", exist_ok=True)

C = {  # fills
    "S": "#4C72B0", "dP": "#DD8452", "dV": "#55A868", "dK": "#8172B3",
    "P": "#C44E52", "dS": "#937860", "dQ": "#DA8BC3", "free": "#E8E8E8",
}
PX = 1.6            # px per TMEM column
W = 512 * PX
X0, Y0 = 60, 52     # left margin (row labels), top margin (column ruler)
H_ACC, H_ALIAS = 96, 60
PAD = 8

def box(x0, x1, y, h, fill, label, sub=None, dashed=False, opacity=1.0):
    s = (f'<rect x="{X0+x0*PX:.1f}" y="{y}" width="{(x1-x0)*PX:.1f}" height="{h}" '
         f'fill="{fill}" fill-opacity="{opacity}" stroke="#222" stroke-width="1.2"'
         + (' stroke-dasharray="5,3"' if dashed else '') + '/>')
    cx = X0 + (x0+x1)/2*PX
    if h < 40 and sub:   # short box: label and sub on one line
        s += (f'<text x="{cx:.1f}" y="{y+h/2+5}" text-anchor="middle" '
              f'font-family="Helvetica,Arial,sans-serif" font-size="13" font-weight="bold" fill="#111">{label} ({sub})</text>')
        return s
    s += (f'<text x="{cx:.1f}" y="{y+h/2-(6 if sub else -5)}" text-anchor="middle" '
          f'font-family="Helvetica,Arial,sans-serif" font-size="15" font-weight="bold" fill="#111">{label}</text>')
    if sub:
        s += (f'<text x="{cx:.1f}" y="{y+h/2+12}" text-anchor="middle" '
              f'font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#333">{sub}</text>')
    return s

def figure(title, accum, aliased, note, fname):
    """accum: list of (name, c0, c1); aliased: list of (name, c0, c1, over)."""
    total_h = Y0 + H_ACC + PAD + H_ALIAS + (70 if note else 30)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{X0+W+20:.0f}" height="{total_h}" '
           f'viewBox="0 0 {X0+W+20:.0f} {total_h}" font-family="Helvetica,Arial,sans-serif">',
           f'<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{X0}" y="18" font-size="16" font-weight="bold" fill="#111">{title}</text>']
    # column ruler
    yr = Y0 - 6
    for c in range(0, 513, 64):
        x = X0 + c*PX
        out.append(f'<line x1="{x:.1f}" y1="{yr-4}" x2="{x:.1f}" y2="{yr}" stroke="#444"/>')
        out.append(f'<text x="{x:.1f}" y="{yr-7}" text-anchor="middle" font-size="10" fill="#444">{c}</text>')
    out.append(f'<line x1="{X0}" y1="{yr}" x2="{X0+W:.1f}" y2="{yr}" stroke="#444"/>')
    out.append(f'<text x="{X0-6}" y="{yr-7}" text-anchor="end" font-size="10" fill="#444">col</text>')
    # accumulator row
    y = Y0
    out.append(f'<text x="{X0-8}" y="{y+H_ACC/2+19}" text-anchor="end" font-size="10" fill="#666">128 lanes</text>')
    for name, c0, c1 in accum:
        out.append(box(c0, c1, y, H_ACC, C[name], name if name != "free" else "(free)", f"[{c0},{c1})"))
    # aliased row
    y2 = Y0 + H_ACC + PAD
    out.append(f'<text x="{X0-8}" y="{y2+H_ALIAS/2+5}" text-anchor="end" font-size="12" fill="#111">aliased</text>')
    out.append(f'<rect x="{X0}" y="{y2}" width="{W:.1f}" height="{H_ALIAS}" fill="#FAFAFA" stroke="#BBB" stroke-width="0.8"/>')
    for a in aliased:
        name, c0, c1, over = a[:4]
        row, nrows = (a[4] if len(a) > 4 else (0, 1))
        h = H_ALIAS / nrows
        out.append(box(c0, c1, y2 + row*h, h, C[name], name, over, dashed=True, opacity=0.85))
    # note
    if note:
        out.append(f'<text x="{X0}" y="{y2+H_ALIAS+28}" font-size="12" fill="#333">{note}</text>')
    out.append('</svg>')
    open(f"figures/{fname}", "w").write("\n".join(out))

# ---- hdim 128, 2-CTA (the "good" case): every column used, two aliases + dQ over S
figure("hdim 128, 2-CTA: TMEM full, P/dS/dQ all aliased",
       [("S",0,128),("dV",128,256),("dP",256,384),("dK",384,512)],
       [("P",0,64,"over S"),("dQ",64,128,"over S"),("dS",256,320,"over dP")],
       "P and dS are bf16, packed 2 per fp32 column: a 128-wide tile is 64 columns. "
       "Each CTA of the pair holds 64 of dQ's 128 columns.",
       "tmem_hdim128_2cta.svg")

# ---- hdim 64, before
figure("hdim 64, before",
       [("S",0,128),("dV",128,192),("dP",192,320),("dK",320,384),("free",384,512)],
       [("P",0,64,"over S"),("dS",192,256,"over dP",(0,2)),("dQ",192,256,"over dP",(1,2))],
       "",
       "tmem_hdim64_before.svg")

# ---- hdim 64, after (split_P_dS)
figure("hdim 64, after (split_P_dS): P and dS in dedicated slots",
       [("S",0,128),("dV",128,192),("dP",192,320),("dK",320,384),("P",384,448),("dS",448,512)],
       [("dQ",192,256,"over dP")],
       "S is released the moment compute has loaded it; no P-over-S or dS-over-dP guard. "
       "dQ keeps its dP alias (no columns left; only reorders a cheap wait).",
       "tmem_hdim64_after.svg")
print(os.listdir("figures"))
