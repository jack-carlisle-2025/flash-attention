"""Does per-warp signalling at the P/LSE site (mechanism A) hold up outside hdim64 1-CTA?

HEADS UP: the 2-CTA rows of this sweep no longer run as-is. warp_sync now drives BOTH
signalling sites and is asserted off at 2-CTA, because the dS/dPsum site races the
sdS_xchg -> peer DSMEM copy there. Taking those rows again means temporarily
reintroducing a second predicate so the P/LSE site can be driven on its own, exactly as
the recorded run did. The results are committed in
artifacts/sweep_warpsync_paired{,2}.json and the verdict is in the warp_sync comment in
flash_bwd_sm100.py; the 1-CTA rows still run unchanged.

Arms: warp_sync=False vs warp_sync=True, split_P_dS pinned False throughout so A is
measured in isolation (at hdim64 1-CTA that means NOT the shipped config -- deliberately,
since the question is about A alone).

Main-kernel-only time via CUPTI, arms interleaved per round, median over rounds.
Gradients cross-checked against the warp_sync=False arm at every shape.
"""
import argparse, json, statistics, warnings
warnings.filterwarnings("ignore")
import torch
from torch.profiler import profile, ProfilerActivity

import flash_attn.cute.utils as fa_utils
import flash_attn.cute.flash_bwd_sm100 as fbs
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

MAIN_KEY = "flash_bwd_sm100"
_last = {}
_orig = fbs.FlashAttentionBackwardSm100.__init__
def _spy(self, *a, **kw):
    _orig(self, *a, **kw)
    _last["cur"] = dict(two_cta=bool(kw.get("use_2cta_instrs")), cluster=kw.get("cluster_size"),
                        hdim=kw.get("head_dim"), warp_sync=bool(getattr(self, "warp_sync", False)),
                        warp_sync_dS=bool(getattr(self, "warp_sync_dS", False)),
                        split_P_dS=bool(getattr(self, "split_P_dS", False)))
fbs.FlashAttentionBackwardSm100.__init__ = _spy

def measure(fn, iters):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters): fn()
        torch.cuda.synchronize()
    return sum(e.self_device_time_total for e in prof.key_averages()
               if e.self_device_time_total > 0 and MAIN_KEY in e.key) / iters

def run(cfg, rounds, iters, warmup):
    b, s, h, d, dv, causal, force1cta = (cfg[k] for k in ("b","s","h","d","dv","causal","force1cta"))
    torch.manual_seed(0)
    mk = lambda nd: torch.randn(b, s, h, nd, device="cuda", dtype=torch.bfloat16)
    q, k, v, do = mk(d), mk(d), mk(dv), mk(dv)
    fa_utils._fa_disable_2cta_enabled = force1cta
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)

    fns, grads, kc = {}, {}, {}
    for name, ws in (("barrier", False), ("warp_sync", True)):
        fn = (lambda ws=ws: _flash_attn_bwd(q, k, v, out, do, lse, causal=causal,
                                            split_P_dS=False, warp_sync=ws)[:3])
        _last["cur"] = None
        for _ in range(warmup): g = fn()
        torch.cuda.synchronize()
        if _last["cur"] is not None: kc[name] = _last["cur"]
        fns[name] = fn
        grads[name] = [t.float().clone() for t in g]
    xchk = max((grads["warp_sync"][i] - grads["barrier"][i]).abs().max().item() for i in range(3))
    del grads

    samples = {n: [] for n in fns}
    for _ in range(rounds):
        for name in ("barrier", "warp_sync"):
            fa_utils._fa_disable_2cta_enabled = force1cta
            samples[name].append(measure(fns[name], iters))
    del q, k, v, do, out, lse, fns
    torch.cuda.empty_cache()
    # Paired: both arms are measured inside the same round, so the per-round ratio
    # cancels clock/thermal drift. Median-of-per-arm-medians does NOT, and at ~1%
    # effect sizes that difference decides the answer.
    ratios = sorted(a / b for a, b in zip(samples["barrier"], samples["warp_sync"]))
    stats = {n: statistics.median(samples[n]) for n in samples}
    stats["ratios"] = ratios
    return stats, xchk, kc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", default="/tmp/sweep_ws.json")
    a = ap.parse_args()
    # (hdim, force_1cta): bwd 2-CTA is head_dim>=128, so 64/96 are 1-CTA only and
    # 128/192 are swept both ways via FA_DISABLE_2CTA.
    # (hdim, hdim_v, force_1cta). hdim192 on SM100 requires head_dim_v=128.
    shapes = [(64, 64, True), (96, 96, True), (128, 128, True), (128, 128, False),
              (192, 128, True), (192, 128, False)]
    res = []
    for d, dv, force1 in shapes:
        for causal in (False, True):
            h = 16
            b, s = (4, 8192) if d <= 128 else (2, 8192)
            cfg = dict(b=b, s=s, h=h, d=d, dv=dv, causal=causal, force1cta=force1)
            try:
                t, xchk, kc = run(cfg, a.rounds, a.iters, a.warmup)
            except Exception as e:
                print(f"d={d:<4} force1cta={force1!s:<5} causal={causal!s:<5} -> SKIP {type(e).__name__}: {str(e)[:90]}", flush=True)
                continue
            cl = kc.get("warp_sync", {}).get("cluster", "?")
            sp = kc.get("warp_sync", {})
            r = t["ratios"]; med = statistics.median(r); nw = sum(1 for x in r if x > 1)
            res.append(dict(cfg=cfg, t=t, xchk=xchk, kcfg=kc, paired_median=med, wins=nw))
            print(f"d={d:<4} cluster={cl} causal={causal!s:<5} | barrier {t['barrier']:8.1f}us "
                  f"warp_sync {t['warp_sync']:8.1f}us | paired {med:.4f}x [{r[0]:.3f},{r[-1]:.3f}] "
                  f"wins {nw}/{len(r)} | xchk {xchk:.5f} | ws_dS={sp.get('warp_sync_dS')}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("wrote", a.out)

main()
