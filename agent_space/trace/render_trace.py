"""Render captured iket traces into a single self-contained HTML timeline plate."""
import json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_attn.cute.trace as tr
from build_lanes import lanes_for

ARMS = ["baseline", "dealias", "warpsync", "both"]
ARM_LABEL = {"baseline": "neither", "dealias": "dealias only",
             "warpsync": "warp_sync only", "both": "both"}


def aggregates(doc):
    """Per-arm numbers over every traced CTA, not just the one drawn."""
    q1_rel, inside, n, slip, trip = [], 0, 0, [], []
    cw = doc["compute_warps"]
    for cta in doc["ctas"]:
        ix = {(e["warp"], e["iter"], e["ev"]): e["t"] for e in cta["events"]}
        iters = cta["hdr"]["iters"]
        for j in range(iters - 1):
            qk = ix.get((doc["mma_warp"], j, tr.MMA_QK))
            begs = [ix.get((w, j, tr.CMP_SOFTMAX_BEGIN)) for w in cw]
            ends = [ix.get((w, j, tr.CMP_SOFTMAX_END)) for w in cw]
            begs = [x for x in begs if x is not None]
            ends = [x for x in ends if x is not None]
            if qk is None or not begs or not ends:
                continue
            b0, e1 = min(begs), max(ends)
            n += 1
            q1_rel.append((qk - b0) / max(e1 - b0, 1))
            inside += qk <= e1
        for j in range(iters):
            ends = [ix.get((w, j, tr.CMP_SOFTMAX_END)) for w in cw]
            ends = [x for x in ends if x is not None]
            if len(ends) == len(cw):
                slip.append(max(ends) - min(ends))
            cur = [ix.get((w, j, tr.CMP_ITER)) for w in cw]
            nxt = [ix.get((w, j + 1, tr.CMP_ITER)) for w in cw] if j + 1 < iters else []
            cur = [x for x in cur if x is not None]
            nxt = [x for x in nxt if x is not None]
            if len(cur) == len(cw) and len(nxt) == len(cw):
                trip.append(st.median(nxt) - st.median(cur))
    return {"n": n, "inside": inside, "rel": round(st.median(q1_rel), 3),
            "slip": round(st.median(slip)), "slip_max": max(slip),
            "trip": round(st.median(trip)), "ctas": len(doc["ctas"])}


def build(d):
    data = {}
    for arm in ARMS:
        p = os.path.join(d, f"trace_{arm}.json")
        if not os.path.exists(p):
            continue
        doc = json.load(open(p))
        L = lanes_for(doc)
        L["agg"] = aggregates(doc)
        L["label"] = ARM_LABEL[arm]
        data[arm] = L
    return data


HTML = r"""<title>Where the Backward Pass Overlaps</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@400;500;600;700&family=IBM+Plex+Serif:ital,wght@0,400;0,500;1,400&display=swap">
<style>
:root{
  --plate:#eef1f0; --card:#f7f9f8; --ink:#141d1b; --ink-2:#4a5754; --ink-3:#7d8987;
  --rule:#d2d9d7; --rule-2:#e2e7e6;
  --mma:#b0423a; --mma-soft:#e8c9c5;
  --cmp:#256b66; --cmp-soft:#bcd6d3;
  --ochre:#8a6a33; --ochre-soft:#ddd0b6;
  --wait:#b4bcba; --wait-soft:#dde2e1;
  --ok:#256b66; --no:#b0423a;
  --shadow:0 1px 2px rgba(20,29,27,.06),0 8px 24px -12px rgba(20,29,27,.18);
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --plate:#111614; --card:#171f1d; --ink:#e7ecea; --ink-2:#a3afac; --ink-3:#77837f;
    --rule:#2b3634; --rule-2:#212b29;
    --mma:#e0736a; --mma-soft:#5a2f2b;
    --cmp:#5fb5ae; --cmp-soft:#22423f;
    --ochre:#c8a465; --ochre-soft:#41361f;
    --wait:#5d6b68; --wait-soft:#28312f;
    --ok:#5fb5ae; --no:#e0736a;
    --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
  }
}
:root[data-theme="dark"]{
  --plate:#111614; --card:#171f1d; --ink:#e7ecea; --ink-2:#a3afac; --ink-3:#77837f;
  --rule:#2b3634; --rule-2:#212b29;
  --mma:#e0736a; --mma-soft:#5a2f2b;
  --cmp:#5fb5ae; --cmp-soft:#22423f;
  --ochre:#c8a465; --ochre-soft:#41361f;
  --wait:#5d6b68; --wait-soft:#28312f;
  --ok:#5fb5ae; --no:#e0736a;
  --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.6);
}
*{box-sizing:border-box}
body{
  margin:0; background:var(--plate); color:var(--ink);
  font-family:"IBM Plex Serif",Georgia,serif; font-size:15px; line-height:1.62;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:1280px;margin:0 auto;padding:40px 28px 72px}
.measure{max-width:68ch}
h1,h2,h3,.eyebrow,.lbl,button,th{font-family:"IBM Plex Sans Condensed",system-ui,sans-serif}
.mono,code,.num{font-family:"IBM Plex Mono",ui-monospace,monospace;font-variant-numeric:tabular-nums}
.eyebrow{
  font-size:11px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;
  color:var(--ink-3);margin:0 0 10px
}
h1{font-size:clamp(30px,4.2vw,46px);line-height:1.06;font-weight:600;margin:0 0 14px;text-wrap:balance;
   letter-spacing:-.015em}
h2{font-size:22px;font-weight:600;margin:52px 0 10px;letter-spacing:-.01em}
h3{font-size:15px;font-weight:600;margin:26px 0 6px;letter-spacing:.005em}
p{margin:0 0 14px}
.lede{font-size:17px;color:var(--ink-2)}
a{color:var(--mma)}

/* ---- instrument header ---- */
.rig{
  display:flex;flex-wrap:wrap;gap:18px 26px;align-items:flex-end;justify-content:space-between;
  border-top:2px solid var(--ink);border-bottom:1px solid var(--rule);
  padding:14px 0 12px;margin:30px 0 0
}
.readout{display:flex;flex-wrap:wrap;gap:4px 22px}
.rd{display:flex;flex-direction:column;gap:1px}
.rd .lbl{font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3);font-weight:600}
.rd .num{font-size:14px;font-weight:500}
.seg{display:flex;border:1px solid var(--rule);border-radius:2px;overflow:hidden;background:var(--card)}
.seg button{
  font-size:12px;font-weight:600;letter-spacing:.02em;padding:7px 13px;border:0;cursor:pointer;
  background:transparent;color:var(--ink-2);border-right:1px solid var(--rule-2);white-space:nowrap
}
.seg button:last-child{border-right:0}
.seg button[aria-pressed="true"]{background:var(--ink);color:var(--plate)}
.seg button:focus-visible{outline:2px solid var(--mma);outline-offset:-2px}
.segwrap{display:flex;flex-direction:column;gap:6px}

/* ---- plate ---- */
.plate{
  background:var(--card);border:1px solid var(--rule);border-radius:3px;box-shadow:var(--shadow);
  margin:18px 0 0;padding:14px 14px 8px;overflow-x:auto
}
svg{display:block;width:100%;height:auto;min-width:760px}
.tiles{display:flex;gap:5px;align-items:center;margin:12px 2px 0;flex-wrap:wrap}
.tiles .lbl{font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3);
  font-weight:600;margin-right:4px}
.tchip{
  font-family:"IBM Plex Mono",monospace;font-size:12px;width:26px;height:24px;border-radius:2px;
  border:1px solid var(--rule);background:transparent;color:var(--ink-2);cursor:pointer
}
.tchip[aria-pressed="true"]{background:var(--ink);color:var(--plate);border-color:var(--ink)}
.tchip:focus-visible{outline:2px solid var(--mma);outline-offset:1px}

/* ---- verdict ---- */
.verdict{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1px;
  background:var(--rule);border:1px solid var(--rule);border-radius:3px;margin:20px 0 0;overflow:hidden
}
.vc{background:var(--card);padding:14px 16px}
.vc .lbl{font-size:10px;letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3);font-weight:600}
.vc .big{font-family:"IBM Plex Mono",monospace;font-size:25px;font-weight:500;line-height:1.25;
  letter-spacing:-.02em;margin-top:3px}
.vc .sub{font-size:12.5px;color:var(--ink-2);line-height:1.45;margin-top:2px}
.big.ok{color:var(--ok)} .big.no{color:var(--no)}

/* ---- legend ---- */
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin:14px 2px 0;font-size:12px;color:var(--ink-2)}
.key{display:flex;align-items:center;gap:7px}
.sw{width:16px;height:10px;border-radius:1px;flex:none}
.sw.tick{width:2px;height:14px;border-radius:0}

/* ---- table ---- */
.tw{overflow-x:auto;margin:14px 0 0;border:1px solid var(--rule);border-radius:3px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:13.5px;min-width:560px}
th,td{padding:9px 14px;text-align:right;border-bottom:1px solid var(--rule-2);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-3);font-weight:600}
tbody tr:last-child td{border-bottom:0}
td.num{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums}
tr.hi td{background:var(--cmp-soft)}
.tag{font-family:"IBM Plex Mono",monospace;font-size:11px;padding:1px 6px;border-radius:2px;
  background:var(--wait-soft);color:var(--ink-2)}
.note{font-size:13.5px;color:var(--ink-2)}
.rulebox{border-left:2px solid var(--mma);padding:2px 0 2px 16px;margin:18px 0}
footer{margin-top:56px;padding-top:18px;border-top:1px solid var(--rule);
  font-size:12.5px;color:var(--ink-3)}
@media (prefers-reduced-motion:no-preference){
  rect,line,text{transition:opacity .12s ease}
}
</style>

<div class="wrap">
  <p class="eyebrow">FlashAttention-4 &middot; SM100 backward &middot; in-kernel timeline</p>
  <h1>Where the backward pass overlaps</h1>
  <p class="lede measure">The hdim-64 Blackwell backward got two optimizations: <code class="mono">dealias_P_dS</code>,
  which moves P out of S's tensor-memory columns, and <code class="mono">warp_sync</code>, which drops the
  CTA-wide barrier in front of every pipeline signal. Both are claims about <em>when</em> warps
  do their work &mdash; invisible to a profiler, because it all happens inside one kernel launch. So the warps
  timestamp themselves: every lane below is one warp reading <code class="mono">clock64()</code> at its own phase
  boundaries.</p>

  <div class="rig">
    <div class="readout" id="readout"></div>
    <div class="segwrap">
      <span class="lbl eyebrow" style="margin:0">Optimizations enabled</span>
      <div class="seg" id="seg" role="group" aria-label="Knob arm"></div>
    </div>
  </div>

  <div class="plate">
    <svg id="chart" role="img" aria-label="Warp timeline"></svg>
  </div>

  <div class="tiles" id="tiles"></div>

  <div class="legend">
    <span class="key"><span class="sw" style="background:var(--cmp)"></span>softmax (compute warps)</span>
    <span class="key"><span class="sw" style="background:var(--ochre)"></span>dS</span>
    <span class="key"><span class="sw" style="background:var(--cmp-soft)"></span>load / signal</span>
    <span class="key"><span class="sw" style="background:var(--wait)"></span>waiting on a pipeline</span>
    <span class="key"><span class="sw tick" style="background:var(--mma)"></span>UMMA issued by the MMA warp</span>
  </div>

  <div class="verdict" id="verdict"></div>

  <h2>What the plate shows</h2>
  <div class="measure">
  <p>The dashed red guides drop from each <span class="mono">QK</span> tick on the MMA lane. That tick is the
  moment the MMA warp issues <span class="mono">S.T = K @ Q.T</span> for the <em>next</em> tile. Watch where the
  guides land relative to the teal softmax blocks of the <em>current</em> tile.</p>

  <div class="rulebox">
  <p style="margin:0"><strong>With neither knob</strong>, every guide falls in the gap <em>after</em> a softmax block.
  P is written over S, so <span class="mono">QK<sub>t+1</sub></span> cannot issue until <span class="mono">PV<sub>t</sub></span>
  has consumed P &mdash; which is the end of tile <em>t</em>'s softmax. The tensor cores idle through a whole softmax
  per tile.</p>
  </div>

  <p><strong>With <code class="mono">dealias_P_dS</code></strong>, P gets its own tensor-memory columns, S is released
  the instant it lands in registers, and the guides move <em>inside</em> the softmax blocks. That is the overlap the
  optimization exists to create, drawn directly.</p>

  <p><strong>With <code class="mono">warp_sync</code> as well</strong>, a second overlap appears that has nothing to do
  with the MMA lane: the eight compute warps stop finishing together. On the aliased layout their softmax blocks end
  within ~70 cycles of each other, because the CTA-wide barrier re-synchronizes them every trip. Dealiased and
  per-warp-signalled, they spread over a thousand cycles &mdash; each warp running its own softmax at its own pace.</p>
  </div>

  <h2>The ablation, measured</h2>
  <p class="measure note">Every traced CTA, not just the one drawn. &ldquo;QK inside softmax&rdquo; counts trips where
  the next tile's QK issued before the current tile's softmax had finished on all eight warps.</p>
  <div class="tw"><table id="tbl">
    <thead><tr>
      <th>Optimizations</th><th>QK inside softmax</th><th>QK issue position</th>
      <th>Warp slip</th><th>Trip length</th>
    </tr></thead><tbody></tbody>
  </table></div>
  <p class="measure note" style="margin-top:12px"><em>QK issue position</em> is where the QK tick falls on the
  softmax's own span: <span class="mono">0.0</span> is the instant the softmax starts, <span class="mono">1.0</span>
  the instant it ends, and anything above <span class="mono">1.0</span> is after it finished.
  <em>Warp slip</em> is the spread of softmax-end times across the eight compute warps.
  <em>Trip length</em> is the median cycles from one tile to the next.</p>

  <h2>How to read this honestly</h2>
  <div class="measure">
  <h3>The MMA lane shows issues, not tensor-core busy time</h3>
  <p class="note">The MMA warp only <em>issues</em> asynchronous UMMA instructions; the tensor cores then run on
  their own. A red tick is the issue point, and the grey bars around it are the warp waiting on a pipeline
  mbarrier. When the tensor cores are actually busy is not something the warp can timestamp.</p>

  <h3>Trip lengths here are not speedup numbers</h3>
  <p class="note">Instrumentation costs roughly 30&ndash;50 cycles per stamp, which on this deliberately small
  shape (1 batch, 1 head, 1024 tokens &mdash; 8 CTAs on a 148-SM part) works out to 4.5&ndash;14% of kernel time,
  unevenly across arms. The trace is an instrument for <em>mechanism</em>; the speedup numbers come from the
  uninstrumented benchmark on realistic shapes.</p>

  <h3>The instrumentation does not change the answer</h3>
  <p class="note">Gradients from a traced build differ from an untraced one by 3.8e-6 &mdash; smaller than the
  kernel's own run-to-run nondeterminism of 1.22e-4, which comes from the order dQ atomics land in. No barrier
  or commit moved.</p>

  <h3>Cycles, not nanoseconds</h3>
  <p class="note"><code class="mono">clock64()</code> is an SM-local counter, so stamps are comparable within a
  CTA &mdash; which is all these questions need, since the MMA warp and its compute warps share an SM. Each CTA
  also pairs its clock with the chip-wide <code class="mono">%globaltimer</code> at entry and exit; on this part
  that calibration comes out at <span class="mono" id="ghz"></span>.</p>
  </div>

  <h2>Opening this in Perfetto</h2>
  <div class="measure">
  <p class="note">The same capture exports to Chrome Trace Event JSON via
  <code class="mono">agent_space/trace/export_perfetto.py</code>, for
  <a href="https://ui.perfetto.dev">ui.perfetto.dev</a> (which parses the file in the browser and
  uploads nothing). Each CTA becomes a process, each warp a track with the MMA warp pinned on top,
  each phase a slice, and each UMMA issue an instant named after the tile it produces. Flow arrows
  connect every <span class="mono">QK</span> to the moment the compute warps observe S for that
  tile &mdash; the causal edge dealiasing moves. Open
  <code class="mono">iket_arms.json</code> first: all four arms stack on one ruler.</p>
  </div>

  <footer>
    Captured on an NVIDIA B200 with <code class="mono">agent_space/trace/run_trace.py</code> on branch
    <code class="mono">hd64-bwd-iket-trace</code>. Instrumentation lives in
    <code class="mono">flash_attn/cute/trace.py</code>; it compiles to nothing unless
    <code class="mono">trace=True</code>, which is part of the JIT compile key.
    Method and gates: <code class="mono">AI/IKET_TRACE.md</code>.
  </footer>
</div>

<script>
const DATA = __DATA__;
const ARMS = Object.keys(DATA);
const NS = "http://www.w3.org/2000/svg";
let arm = ARMS.includes("both") ? "baseline" : ARMS[0];
let focus = null;

const TMAX = Math.max(...ARMS.map(a => DATA[a].tmax));
const GUT = 96, W = 1240, PAD_R = 18, AX = 36;
const H_MMA = 30, H_CMP = 21, GAP = 3, SEP = 12;

const KIND = {
  "softmax":  {fill:"var(--cmp)",      h:1.0},
  "dS":       {fill:"var(--ochre)",    h:1.0},
  "load S":   {fill:"var(--cmp-soft)", h:1.0},
  "signal P": {fill:"var(--cmp-soft)", h:1.0},
  "wait S":   {fill:"var(--wait)",     h:0.34},
  "wait Q":   {fill:"var(--wait)",     h:0.34},
  "wait P":   {fill:"var(--wait)",     h:0.34},
  "wait dP":  {fill:"var(--wait)",     h:0.34},
  "wait dS":  {fill:"var(--wait)",     h:0.34},
};

const el = (n, at) => { const e = document.createElementNS(NS, n);
  for (const k in at) e.setAttribute(k, at[k]); return e; };
const x = t => GUT + (t / TMAX) * (W - GUT - PAD_R);

function laneY(D){
  const ys = []; let y = AX;
  D.lanes.forEach((L, i) => {
    const h = L.role === "mma" ? H_MMA : H_CMP;
    ys.push({y, h});
    y += h + GAP + (i === 0 ? SEP : 0);
  });
  return {ys, total: y + 6};
}

function draw(){
  const D = DATA[arm], svg = document.getElementById("chart");
  svg.textContent = "";
  const {ys, total} = laneY(D);
  svg.setAttribute("viewBox", `0 0 ${W} ${total}`);

  // ---- axis ----
  const step = 5000;
  for (let t = 0; t <= TMAX; t += step){
    svg.appendChild(el("line", {x1:x(t), x2:x(t), y1:AX-8, y2:total-6,
      stroke:"var(--rule-2)", "stroke-width":1}));
    const tx = el("text", {x:x(t), y:AX-14, "text-anchor":"middle", fill:"var(--ink-3)",
      "font-size":10.5, "font-family":"IBM Plex Mono, monospace"});
    tx.textContent = t === 0 ? "0 cyc" : (t/1000)+"k";
    svg.appendChild(tx);
  }

  // ---- guides from each QK issue ----
  const mma = D.lanes[0];
  mma.marks.filter(m => m.label === "QK").forEach(m => {
    const dim = focus !== null && m.tile !== focus + 1;
    svg.appendChild(el("line", {x1:x(m.t), x2:x(m.t), y1:ys[0].y, y2:total-6,
      stroke:"var(--mma)", "stroke-width":1, "stroke-dasharray":"2 4",
      opacity: dim ? 0.12 : 0.55}));
  });

  // ---- lanes ----
  D.lanes.forEach((L, i) => {
    const {y, h} = ys[i];
    const lab = el("text", {x:GUT-12, y:y+h/2+3.5, "text-anchor":"end",
      fill: L.role === "mma" ? "var(--mma)" : "var(--ink-2)", "font-size":11,
      "font-weight": L.role === "mma" ? 600 : 400,
      "font-family":"IBM Plex Mono, monospace"});
    lab.textContent = L.name;
    svg.appendChild(lab);
    svg.appendChild(el("line", {x1:GUT, x2:W-PAD_R, y1:y+h, y2:y+h,
      stroke:"var(--rule-2)", "stroke-width":1}));

    L.spans.forEach(s => {
      const k = KIND[s.kind] || {fill:"var(--wait)", h:0.34};
      const bh = h * k.h, by = y + (h - bh)/2;
      const w = Math.max(x(s.t1) - x(s.t0), 0.8);
      const shown = focus === null || s.tile === focus;
      const r = el("rect", {x:x(s.t0), y:by, width:w, height:bh, rx:1,
        fill:k.fill, opacity: shown ? (k.h === 1 ? 0.95 : 0.7) : 0.1});
      const t = el("title");
      t.textContent = `${L.name} · tile ${s.tile} · ${s.kind} · ${s.t1-s.t0} cyc`;
      r.appendChild(t);
      svg.appendChild(r);

      if (s.kind === "softmax" && w > 26){
        const n = el("text", {x:x(s.t0)+w/2, y:y+h/2+3.4, "text-anchor":"middle",
          "font-size":10, "font-family":"IBM Plex Mono, monospace",
          fill:"var(--card)", opacity: shown ? 0.92 : 0.1});
        n.textContent = s.tile;
        svg.appendChild(n);
      }
    });

    L.marks.forEach(m => {
      const isQK = m.label === "QK";
      const shown = focus === null || m.tile === focus + (isQK ? 1 : 0);
      svg.appendChild(el("line", {x1:x(m.t), x2:x(m.t), y1:y+1, y2:y+h-1,
        stroke: isQK ? "var(--mma)" : "var(--ink-3)",
        "stroke-width": isQK ? 2 : 1, opacity: shown ? (isQK ? 1 : 0.5) : 0.1}));
      if (isQK){
        const n = el("text", {x:x(m.t)+3.5, y:y+9, "font-size":9.5,
          "font-family":"IBM Plex Mono, monospace", fill:"var(--mma)",
          opacity: shown ? 0.95 : 0.1});
        n.textContent = m.tile;
        svg.appendChild(n);
      }
    });
  });
}

function verdict(){
  const D = DATA[arm], a = D.agg;
  const pct = Math.round(100*a.inside/a.n);
  const good = pct >= 50;
  document.getElementById("verdict").innerHTML = `
    <div class="vc"><div class="lbl">QK<sub>t+1</sub> issued inside softmax<sub>t</sub></div>
      <div class="big ${good?"ok":"no"}">${a.inside}/${a.n}</div>
      <div class="sub">${pct}% of trips, over ${a.ctas} CTAs</div></div>
    <div class="vc"><div class="lbl">QK issue position</div>
      <div class="big ${a.rel<=1?"ok":"no"}">${a.rel.toFixed(2)}</div>
      <div class="sub">${a.rel<=1 ? "inside the softmax span" : "after the softmax ended"}</div></div>
    <div class="vc"><div class="lbl">Compute-warp slip</div>
      <div class="big">${a.slip}<span style="font-size:14px;color:var(--ink-3)"> cyc</span></div>
      <div class="sub">spread of softmax end across 8 warps; max ${a.slip_max}</div></div>
    <div class="vc"><div class="lbl">Trip length</div>
      <div class="big">${a.trip}<span style="font-size:14px;color:var(--ink-3)"> cyc</span></div>
      <div class="sub">median tile-to-tile, instrumented</div></div>`;
}

function readout(){
  const D = DATA[arm], c = D.cfg, k = D.knobs;
  document.getElementById("readout").innerHTML = [
    ["shape", `b${c.b} h${c.h} s${c.s} d${c.d}`],
    ["dtype", "bf16"],
    ["causal", c.causal ? "yes" : "no"],
    ["CTA drawn", `n_block ${D.hdr.n_block} · SM ${D.hdr.smid}`],
    ["tiles", `${D.iters}`],
    ["split_P_dS", String(k.split_P_dS)],
    ["warp_sync", String(k.warp_sync)],
  ].map(([l,v]) => `<div class="rd"><span class="lbl">${l}</span><span class="num">${v}</span></div>`).join("");
  document.getElementById("ghz").textContent = D.hdr.ghz + " GHz";
}

function table(){
  const tb = document.querySelector("#tbl tbody");
  tb.innerHTML = ARMS.map(a => {
    const g = DATA[a].agg, pct = Math.round(100*g.inside/g.n);
    return `<tr class="${a===arm?"hi":""}"><td><span class="tag">${DATA[a].label}</span></td>
      <td class="num">${g.inside}/${g.n} &nbsp;(${pct}%)</td>
      <td class="num">${g.rel.toFixed(2)}</td>
      <td class="num">${g.slip} cyc</td>
      <td class="num">${g.trip} cyc</td></tr>`;
  }).join("");
}

function tiles(){
  const D = DATA[arm];
  const host = document.getElementById("tiles");
  host.innerHTML = `<span class="lbl">isolate tile</span>`;
  const mk = (label, val) => {
    const b = document.createElement("button");
    b.className = "tchip"; b.textContent = label;
    b.setAttribute("aria-pressed", String(focus === val));
    b.onclick = () => { focus = (focus === val) ? null : val; render(); };
    host.appendChild(b);
  };
  for (let i = 0; i < D.iters; i++) mk(i, i);
  mk("all", null);
}

function segment(){
  const seg = document.getElementById("seg");
  seg.innerHTML = "";
  ARMS.forEach(a => {
    const b = document.createElement("button");
    b.textContent = DATA[a].label;
    b.setAttribute("aria-pressed", String(a === arm));
    b.onclick = () => { arm = a; render(); };
    seg.appendChild(b);
  });
}

function render(){ segment(); readout(); draw(); tiles(); verdict(); table(); }
render();
</script>
"""


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "agent_space/trace/out"
    out = sys.argv[2] if len(sys.argv) > 2 else "agent_space/trace/iket_trace.html"
    data = build(d)
    html = HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    open(out, "w").write(html)
    for a, L in data.items():
        g = L["agg"]
        print(f"  {a:9s} inside={g['inside']}/{g['n']} rel={g['rel']:.2f} "
              f"slip={g['slip']} trip={g['trip']}")
    print(f"-> {out}  {os.path.getsize(out)} bytes")


if __name__ == "__main__":
    main()
