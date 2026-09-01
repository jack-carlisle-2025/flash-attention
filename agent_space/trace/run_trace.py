"""Capture an iket trace of the hdim-64 SM100 backward, for one or more knob arms.

Writes a JSON document per arm: per-CTA headers plus every (warp, iter, event)
cycle stamp, already rebased so that t=0 is the CTA's first recorded event.

    python run_trace.py --out agent_space/trace/out
"""
import argparse, json, os, sys, warnings
warnings.filterwarnings("ignore")
import torch

import flash_attn.cute.trace as tr
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

# name -> (split_P_dS, warp_sync). None = library default policy.
ARMS = {
    "baseline": (False, False),   # P over S, dS over dP, CTA-wide barriers
    "dealias": (True, False),     # dedicated P/dS slots, barriers kept
    "warpsync": (False, True),    # aliased layout, per-warp signalling
    "both": (True, True),         # the shipped hdim64 policy
}


def capture(arm, cfg, device="cuda"):
    spds, ws = ARMS[arm]
    b, s, h, d, causal = cfg["b"], cfg["s"], cfg["h"], cfg["d"], cfg["causal"]
    torch.manual_seed(0)
    q, k, v = [torch.randn(b, s, h, d, device=device, dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3)]
    dout = torch.randn(b, s, h, d, device=device, dtype=torch.bfloat16)
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)

    n_ctas = cfg["n_ctas"]
    buf = torch.zeros(tr.buffer_words(n_ctas), device=device, dtype=torch.int64)

    # warm the JIT cache and the caches/clocks, then capture on a clean buffer
    _flash_attn_bwd(q, k, v, out, dout, lse, causal=causal,
                    split_P_dS=spds, warp_sync=ws, trace_buf=buf)
    torch.cuda.synchronize()
    buf.zero_()
    _flash_attn_bwd(q, k, v, out, dout, lse, causal=causal,
                    split_P_dS=spds, warp_sync=ws, trace_buf=buf)
    torch.cuda.synchronize()
    return decode(buf.cpu(), n_ctas, arm, cfg)


def decode(h, n_ctas, arm, cfg):
    ctas = []
    for c in range(n_ctas):
        hb = tr.header_base(c)
        hdr = {
            "smid": int(h[hb + tr.HDR_SMID]),
            "gt_entry": int(h[hb + tr.HDR_GT_ENTRY]),
            "clk_entry": int(h[hb + tr.HDR_CLK_ENTRY]),
            "gt_exit": int(h[hb + tr.HDR_GT_EXIT]),
            "clk_exit": int(h[hb + tr.HDR_CLK_EXIT]),
            "n_block": int(h[hb + tr.HDR_NBLOCK]),
            "head": int(h[hb + tr.HDR_HEAD_BATCH]) >> 16,
            "batch": int(h[hb + tr.HDR_HEAD_BATCH]) & 0xFFFF,
            "iters": int(h[hb + tr.HDR_ITERS]),
        }
        if hdr["clk_entry"] == 0:
            continue  # CTA slot never ran
        # cycles -> ns, from this CTA's own two calibration pairs
        dclk = hdr["clk_exit"] - hdr["clk_entry"]
        dgt = hdr["gt_exit"] - hdr["gt_entry"]
        hdr["ghz"] = round(dclk / dgt, 4) if dgt > 0 else None

        eb = tr.event_base(c)
        events = []
        for w in range(tr.N_WARPS):
            for it in range(tr.MAX_ITERS):
                base = eb + (w * tr.MAX_ITERS + it) * tr.N_EVENTS
                for ev in range(tr.N_EVENTS):
                    val = int(h[base + ev])
                    if val:
                        events.append({"warp": w, "iter": it, "ev": ev, "clk": val})
        if not events:
            continue
        t0 = min(e["clk"] for e in events)
        for e in events:
            e["t"] = e["clk"] - t0
            del e["clk"]
        hdr["t0_clk"] = t0
        ctas.append({"hdr": hdr, "events": events})
    return {"arm": arm, "cfg": cfg, "knobs": dict(zip(("split_P_dS", "warp_sync"), ARMS[arm])),
            "ctas": ctas,
            "event_names": {str(k): v for k, v in tr.EVENT_NAMES.items()},
            "mma_warp": tr.MMA_WARP, "compute_warps": list(tr.COMPUTE_WARPS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="baseline,both")
    ap.add_argument("--out", default="agent_space/trace/out")
    ap.add_argument("-b", type=int, default=1)
    ap.add_argument("-s", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("-d", type=int, default=64)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--n-ctas", type=int, default=16)
    a = ap.parse_args()
    cfg = {"b": a.b, "s": a.s, "h": a.heads, "d": a.d, "causal": a.causal, "n_ctas": a.n_ctas}
    os.makedirs(a.out, exist_ok=True)
    for arm in a.arms.split(","):
        doc = capture(arm, cfg)
        path = os.path.join(a.out, f"trace_{arm}.json")
        json.dump(doc, open(path, "w"))
        live = [c for c in doc["ctas"] if c["hdr"]["iters"]]
        print(f"{arm:9s} -> {path}  ctas={len(doc['ctas'])} with_work={len(live)} "
              f"events={sum(len(c['events']) for c in doc['ctas'])} "
              f"iters={live[0]['hdr']['iters'] if live else 0} "
              f"ghz={live[0]['hdr']['ghz'] if live else None}")


if __name__ == "__main__":
    main()
