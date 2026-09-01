"""Export iket traces to Chrome Trace Event JSON for the Perfetto UI.

    python agent_space/trace/export_perfetto.py agent_space/trace/out

Writes, into <dir>/perfetto/:
  iket_<arm>.json    every traced CTA of one arm, on one common time axis
  iket_arms.json     CTA 0 of each arm stacked for side-by-side comparison

Open them at https://ui.perfetto.dev (Open trace file). Nothing is uploaded --
the UI parses the file locally in the browser.

Time base
---------
Each CTA stamps `clock64()`, an SM-local cycle counter, so raw cycles from two
CTAs are not on the same axis. Every CTA also stamps `%globaltimer` (chip-wide)
next to `clock64()` at kernel entry, which is exactly the pair needed to map its
cycles onto a common nanosecond axis:

    ns(event) = (gt_entry[cta] - gt_ref) + (clk(event) - clk_entry[cta]) / ghz[cta]

`--time cycles` instead emits raw cycles and labels them as nanoseconds, so the
ruler reads in cycles at the cost of the unit label lying. Either way every
slice carries its exact cycle count and duration in `args`, so the detail pane
is always the source of truth.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flash_attn.cute.trace as tr
from build_lanes import lanes_for, CMP_SPANS, MMA_SPANS, MMA_MARKS

ARMS = ["baseline", "dealias", "warpsync", "both"]
ARM_LABEL = {"baseline": "neither", "dealias": "dealias only",
             "warpsync": "warp_sync only", "both": "both"}

# Perfetto colours slices by name; these are the reserved colour names.
COLOR = {
    "softmax": "thread_state_running",       # the work being overlapped
    "dS": "thread_state_iowait",
    "load S": "thread_state_runnable",
    "signal P": "thread_state_runnable",
    "wait S": "thread_state_unknown",
    "wait Q": "thread_state_unknown",
    "wait P": "thread_state_unknown",
    "wait dP": "thread_state_unknown",
    "wait dS": "thread_state_unknown",
}


def ctx(cta, mode, gt_ref):
    """Return f(t_rel) -> microseconds for one CTA."""
    h = cta["hdr"]
    t0, clk_entry, ghz = h["t0_clk"], h["clk_entry"], (h["ghz"] or 1.0)
    if mode == "cycles":
        return lambda t: (t0 + t - clk_entry) / 1000.0
    off_ns = float(h["gt_entry"] - gt_ref)
    return lambda t: (off_ns + (t0 + t - clk_entry) / ghz) / 1000.0


def emit_cta(ev, doc, cta, pid, mode, gt_ref, label, flows, flow_base, cta_i=None):
    us = ctx(cta, mode, gt_ref)
    h = cta["hdr"]
    ix = {(e["warp"], e["iter"], e["ev"]): e["t"] for e in cta["events"]}
    iters = h["iters"]

    ev.append({"ph": "M", "name": "process_name", "pid": pid, "tid": 0,
               "args": {"name": f"{label} · CTA {pid if cta_i is None else cta_i} "
                                f"(n_block {h['n_block']}, SM {h['smid']})"}})
    ev.append({"ph": "M", "name": "process_sort_index", "pid": pid, "tid": 0,
               "args": {"sort_index": pid}})

    lanes = [(tr.MMA_WARP, "MMA  w12", MMA_SPANS, 0)]
    lanes += [(w, f"cmp  w{w}", CMP_SPANS, i + 1)
              for i, w in enumerate(doc["compute_warps"])]

    for warp, name, spans, order in lanes:
        ev.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": warp,
                   "args": {"name": name}})
        ev.append({"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": warp,
                   "args": {"sort_index": order}})
        for j in range(iters):
            for kind, a, b in spans:
                ta, tb = ix.get((warp, j, a)), ix.get((warp, j, b))
                if ta is None or tb is None or tb <= ta:
                    continue
                ev.append({
                    "ph": "X", "name": kind, "cat": "phase", "pid": pid, "tid": warp,
                    "ts": round(us(ta), 6), "dur": round(us(tb) - us(ta), 6),
                    "cname": COLOR.get(kind, "thread_state_unknown"),
                    "args": {"tile": j, "cycles": tb - ta,
                             "start_cycle": ta, "end_cycle": tb},
                })

    # UMMA issue points on the MMA lane
    for j in range(iters):
        for evid, mark, off in MMA_MARKS:
            t = ix.get((tr.MMA_WARP, j, evid))
            if t is None:
                continue
            tile = j + off
            ev.append({"ph": "i", "name": f"{mark} → tile {tile}" if mark == "QK" else mark,
                       "cat": "umma", "pid": pid, "tid": tr.MMA_WARP,
                       "ts": round(us(t), 6), "s": "t",
                       "args": {"tile": tile, "trip": j, "cycle": t}})
            # A flow from the QK that produces tile `tile` to the moment the compute
            # warps observe S for that tile -- the causal edge the optimization moves.
            if flows and mark == "QK":
                dst = ix.get((doc["compute_warps"][0], tile, tr.CMP_SWAIT_END))
                if dst is not None:
                    fid = flow_base + pid * 1000 + tile
                    ev.append({"ph": "s", "id": fid, "name": "S produced", "cat": "flow",
                               "pid": pid, "tid": tr.MMA_WARP, "ts": round(us(t), 6)})
                    ev.append({"ph": "f", "id": fid, "name": "S produced", "cat": "flow",
                               "bp": "e", "pid": pid, "tid": doc["compute_warps"][0],
                               "ts": round(us(dst), 6)})


def load(d, arm):
    p = os.path.join(d, f"trace_{arm}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="agent_space/trace/out")
    ap.add_argument("--time", choices=["ns", "cycles"], default="ns",
                    help="ns: real time via the globaltimer calibration (default). "
                         "cycles: raw cycles, displayed as if nanoseconds.")
    ap.add_argument("--no-flows", action="store_true")
    a = ap.parse_args()
    outdir = os.path.join(a.dir, "perfetto")
    os.makedirs(outdir, exist_ok=True)
    flows = not a.no_flows

    # one file per arm: every CTA, common axis
    for arm in ARMS:
        doc = load(a.dir, arm)
        if not doc:
            continue
        gt_ref = min(c["hdr"]["gt_entry"] for c in doc["ctas"])
        ev = []
        for i, cta in enumerate(doc["ctas"]):
            emit_cta(ev, doc, cta, i, a.time, gt_ref, ARM_LABEL[arm], flows, 0)
        path = os.path.join(outdir, f"iket_{arm}.json")
        json.dump({"displayTimeUnit": "ns", "traceEvents": ev,
                   "otherData": {"arm": arm, "knobs": json.dumps(doc["knobs"]),
                                 "cfg": json.dumps(doc["cfg"]), "time_base": a.time}},
                  open(path, "w"))
        print(f"  {arm:9s} {len(ev):6d} events -> {path}")

    # one file with all arms stacked, each rebased to its own start
    ev = []
    for k, arm in enumerate(ARMS):
        doc = load(a.dir, arm)
        if not doc:
            continue
        cta = doc["ctas"][0]
        emit_cta(ev, doc, cta, 100 + k, a.time, cta["hdr"]["gt_entry"],
                 ARM_LABEL[arm], flows, 10_000_000 * (k + 1), cta_i=0)
    path = os.path.join(outdir, "iket_arms.json")
    json.dump({"displayTimeUnit": "ns", "traceEvents": ev,
               "otherData": {"note": "CTA 0 of each arm, each rebased to its own start",
                             "time_base": a.time}}, open(path, "w"))
    print(f"  {'arms':9s} {len(ev):6d} events -> {path}")


if __name__ == "__main__":
    main()
