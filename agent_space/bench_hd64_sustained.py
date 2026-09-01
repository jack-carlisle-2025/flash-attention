#!/usr/bin/env python
"""Sustained-load benchmark of the hdim-64 SM100 backward knobs (B200).

Arms (all 1-CTA hdim64 128x128; both knobs are in the JIT compile key):
  baseline : split_P_dS=False, warp_sync=False   (pre-PR main)
  dealias  : split_P_dS=True,  warp_sync=False
  warpsync : split_P_dS=False, warp_sync=True
  both     : split_P_dS=True,  warp_sync=True
  default  : split_P_dS=None,  warp_sync=None    (the kernel's policy)

Timing: per-iteration CUDA events over back-to-back call trains (~1 s per train),
4 rounds per config with a rotating arm order, first iteration of each train dropped,
median of all kept iterations. Back-to-back trains are the training-representative
regime on a power-capped part: the kernel never idles long enough to bank boost
headroom, which bursty timing (do_bench's default 5/10 ms windows) would credit
unevenly to the two arms.

Deterministic configs are gated bit-exact against baseline before they are timed.

    cd /tmp && python /path/to/agent_space/bench_hd64_sustained.py [arm,arm,...] [quick]
"""
import os, sys, json, statistics, torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

D = 64
ARMS = {  # name -> (split_P_dS, warp_sync)
    "baseline": (False, False),
    "dealias":  (True,  False),
    "warpsync": (False, True),
    "both":     (True,  True),
    "default":  (None,  None),
}
CFG = []  # (s, b, hkv, causal, det, dtype); 64k tokens per config, 32 q heads
for s, b in [(1024,64),(2048,32),(4096,16),(8192,8),(16384,4),(32768,2)]:
    for c in (False, True):
        CFG.append((s, b, 32, c, False, torch.bfloat16))      # MHA
for s, b in [(4096,16),(16384,4)]:
    for c in (False, True):
        CFG.append((s, b, 8, c, False, torch.bfloat16))       # GQA 32:8
for s, b in [(4096,16),(16384,4)]:
    for c in (False, True):
        CFG.append((s, b, 32, c, True, torch.bfloat16))       # deterministic MHA
for c in (False, True):
    CFG.append((8192, 8, 32, c, False, torch.float16))        # fp16
if len(sys.argv) > 2 and sys.argv[2] == "quick":
    CFG = [CFG[i] for i in (4, 5, 8, 9, 14, 18)]

def bench(fn, seconds=1.0):
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(); fn(); fn(); e1.record(); torch.cuda.synchronize()
    n = max(5, int(seconds / (e0.elapsed_time(e1) / 2 * 1e-3)))
    ss = [torch.cuda.Event(True) for _ in range(n)]
    ee = [torch.cuda.Event(True) for _ in range(n)]
    for i in range(n):
        ss[i].record(); fn(); ee[i].record()
    torch.cuda.synchronize()
    return [ss[i].elapsed_time(ee[i]) for i in range(1, n)]

arm_names = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else list(ARMS)
rows = []
for s, b, hkv, causal, det, dt in CFG:
    g = torch.Generator(device="cuda").manual_seed(3)
    mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=dt, generator=g)
    q, do_ = mk(b,s,32,D), mk(b,s,32,D)
    k, v = mk(b,s,hkv,D), mk(b,s,hkv,D)
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    def make_arm(name):
        split, ws = ARMS[name]
        return lambda: _flash_attn_bwd(q,k,v,out,do_,lse,causal=causal,deterministic=det,
                                       split_P_dS=split, warp_sync=ws)[:3]
    fns = {a: make_arm(a) for a in arm_names}
    if det:
        ref = fns["baseline"](); torch.cuda.synchronize()
        for a in arm_names:
            got = fns[a](); torch.cuda.synchronize()
            assert all(torch.equal(x, y) for x, y in zip(ref, got)), \
                f"{a} not bit-exact vs baseline on s{s} b{b} det"
    else:
        for a in arm_names: fns[a]()  # compile
    t = {a: [] for a in arm_names}
    for r in range(4):
        order = arm_names[r % len(arm_names):] + arm_names[:r % len(arm_names)]
        for a in order:
            t[a].extend(bench(fns[a]))
    med = {a: statistics.median(t[a]) for a in arm_names}
    flops = 2.5 * 2*b*32*s*(s/2 if causal else s)*(D+D)
    tf = {a: flops/(med[a]*1e-3)*1e-12 for a in arm_names}
    rows.append(dict(s=s,b=b,hkv=hkv,causal=causal,det=det,dtype=str(dt),ms=med,tflops=tf))
    base = med["baseline"]
    print(f"s{s//1024}k b{b} 32:{hkv} {'causal' if causal else 'dense ':6s} {'det' if det else '   '} "
          f"{'fp16' if dt==torch.float16 else 'bf16'}  " +
          "  ".join(f"{a}={tf[a]:4.0f}({base/med[a]:.3f}x)" for a in arm_names), flush=True)
    del q,k,v,do_,out,lse; torch.cuda.empty_cache()
out = os.environ.get("BENCH_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                               "artifacts", "bench_sustained.json"))
json.dump(rows, open(out, "w"), indent=1)
print("wrote", out)
