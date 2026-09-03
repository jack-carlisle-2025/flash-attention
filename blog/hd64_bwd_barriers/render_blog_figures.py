"""Render the result charts for blog_hd64_bwd.md from data/bench_sustained_run1.json.

Usage: python render_blog_figures.py   -> figures/results_*.svg + .png
Same data as render_blog_tables.py; same hand-emitted-SVG style as render_tmem_figs.py
(no matplotlib dependency). PNGs via cairosvg if available.
"""
import json, os

os.makedirs("figures", exist_ok=True)
PEAK = 2250.0  # TFLOP/s, B200 dense bf16/fp16 tensor-core peak
rows = json.load(open("data/bench_sustained_run1.json"))

FONT = 'font-family="Helvetica,Arial,sans-serif"'
COL = {"before": "#BBBBBB", "after": "#4C72B0",
       "dealias": "#DD8452", "warpsync": "#55A868", "both": "#4C72B0"}


def label(r):
    s = f"s{r['s']//1024}k"
    return s if r["hkv"] == 32 else f"{s} GQA"


def pick(causal, det=False, dtype="torch.bfloat16", hkv=(32,), smin=1024):
    return [r for r in rows if r["causal"] == causal and r["det"] == det
            and r["dtype"] == dtype and r["hkv"] in hkv and r["s"] >= smin]


def text(x, y, s, size=11, anchor="middle", weight="normal", fill="#111", rot=None):
    t = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}"{t}>{s}</text>')


def panel(out, x0, y0, w, h, title, groups, series, ymin, ymax, yticks, fmt, ylab,
          ref_line=None, right_ticks=None):
    """groups: list of (label, {series_key: value}); series: list of (key, legend)."""
    out.append(text(x0 + w / 2, y0 - 10, title, 13, weight="bold"))
    # axes + gridlines
    def Y(v):
        return y0 + h - (v - ymin) / (ymax - ymin) * h
    for v in yticks:
        y = Y(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}" stroke="#E0E0E0"/>')
        out.append(text(x0 - 6, y + 4, fmt(v), 10, anchor="end", fill="#444"))
    if right_ticks:
        for v, s in right_ticks:
            y = Y(v)
            out.append(f'<line x1="{x0+w}" y1="{y:.1f}" x2="{x0+w+4}" y2="{y:.1f}" stroke="#444"/>')
            out.append(text(x0 + w + 7, y + 4, s, 10, anchor="start", fill="#444"))
    if ref_line is not None:
        y = Y(ref_line)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+w}" y2="{y:.1f}" stroke="#222" stroke-dasharray="4,3"/>')
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="#444"/>')
    out.append(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="#444"/>')
    out.append(text(x0 - 40, y0 + h / 2, ylab, 11, fill="#333", rot=-90))
    # bars
    n, k = len(groups), len(series)
    gw = w / n
    bw = gw * 0.75 / k
    for i, (glab, vals) in enumerate(groups):
        gx = x0 + i * gw + gw * 0.125
        for j, (key, _) in enumerate(series):
            v = vals[key]
            x = gx + j * bw
            y = Y(v)
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw-1.5:.1f}" height="{y0+h-y:.1f}" '
                       f'fill="{COL[key]}" stroke="#222" stroke-width="0.6"/>')
            ly = y - 3
            if ref_line is not None and abs(y - Y(ref_line)) < 9:
                ly = y + 12  # label would sit on the reference line: tuck it inside the bar
            out.append(text(x + bw / 2, ly, fmt(v), 9, fill="#222"))
        out.append(text(gx + gw * 0.375, y0 + h + 14, glab, 10, fill="#111"))


def legend(out, x, y, series):
    for j, (key, name) in enumerate(series):
        out.append(f'<rect x="{x}" y="{y-9}" width="12" height="12" fill="{COL[key]}" stroke="#222" stroke-width="0.6"/>')
        out.append(text(x + 17, y + 1, name, 11, anchor="start"))
        x += 17 + 7 * len(name) + 22


def figure(fname, title, panels, series, w=440, h=230, note=None):
    x0, y0 = 70, 60
    gap = 80
    W = x0 + len(panels) * (w + gap)
    H = y0 + h + 80
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
           '<rect width="100%" height="100%" fill="white"/>',
           text(x0, 20, title, 15, anchor="start", weight="bold")]
    for i, p in enumerate(panels):
        panel(out, x0 + i * (w + gap), y0, w, h, **p)
    legend(out, x0, H - 28, series)
    if note:
        out.append(text(x0, H - 10, note, 10, anchor="start", fill="#555"))
    out.append("</svg>")
    svg = "\n".join(out)
    open(f"figures/{fname}.svg", "w").write(svg)
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg.encode(), write_to=f"figures/{fname}.png", scale=2)
    except ImportError:
        print("cairosvg not available; wrote SVG only")


# ---- Figure: before vs after, TFLOP/s -------------------------------------------------
series_ba = [("before", "baseline"), ("after", "this optimization")]
def groups_ba(causal):
    g = []
    for r in pick(causal, hkv=(32, 8)):
        if r["hkv"] == 8 and r["s"] not in (4096, 16384):
            continue
        g.append((label(r), {"before": r["tflops"]["baseline"], "after": r["tflops"]["default"]}))
    return g
yt = list(range(0, 1001, 200))
rt = [(PEAK * p, f"{int(p*100)}%") for p in (0.1, 0.2, 0.3, 0.4)]
figure("results_before_after",
       "FA4 backward, hdim 64, B200 bf16, 32 query heads, 64k tokens per call",
       [dict(title="non-causal", groups=groups_ba(False), series=series_ba, ymin=0, ymax=1000,
             yticks=yt, fmt=lambda v: f"{v:.0f}", ylab="TFLOP/s", right_ticks=rt),
        dict(title="causal", groups=groups_ba(True), series=series_ba, ymin=0, ymax=1000,
             yticks=yt, fmt=lambda v: f"{v:.0f}", ylab="TFLOP/s", right_ticks=rt)],
       series_ba, note="Right axis: fraction of the 2250 TFLOP/s dense peak. 'GQA' rows are 32 query : 8 KV heads; all others MHA.")

# ---- Figure: ablation, speed-up vs baseline --------------------------------------------
series_ab = [("dealias", "dedicated TMEM slots only"), ("warpsync", "per-warp signalling only"), ("both", "both")]
def groups_ab(causal):
    return [(label(r), {k: r["tflops"][k] / r["tflops"]["baseline"] for k in ("dealias", "warpsync", "both")})
            for r in pick(causal, smin=4096)]
yt2 = [1.00, 1.05, 1.10, 1.15]
figure("results_ablation",
       "Ablation: speed-up over baseline, hdim 64 MHA bf16, 64k tokens per call",
       [dict(title="non-causal", groups=groups_ab(False), series=series_ab, ymin=0.98, ymax=1.18,
             yticks=yt2, fmt=lambda v: f"{v:.2f}x", ylab="speed-up", ref_line=1.0),
        dict(title="causal", groups=groups_ab(True), series=series_ab, ymin=0.98, ymax=1.18,
             yticks=yt2, fmt=lambda v: f"{v:.2f}x", ylab="speed-up", ref_line=1.0)],
       series_ab, w=400)
print("wrote figures/results_before_after.{svg,png} figures/results_ablation.{svg,png}")
