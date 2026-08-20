"""From-first-principles remeasure of PR #2804 (hdim-64 SM100 bwd, split_P_dS).

Timing: per-iteration CUDA events around back-to-back calls (sustained load = the
training-representative regime on a power-capped B200). 4 rounds per config, arm
order alternates each round, first iteration of each train dropped, median of all
kept iterations.

FLOPs from the definition: one attention fwd = 2*b*h*sq*sk_avg*(d_qk+d_v) MACs*2;
backward does ~2.5x the fwd matmul work (5 GEMMs vs 2). sk_avg = s/2 for causal
(sq == sk), s otherwise.
"""
import statistics, torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

D = 64
CFG = []  # (s, b, hkv, causal, det, dtype)
for s, b in [(1024,64),(2048,32),(4096,16),(8192,8),(16384,4),(32768,2)]:
    for c in (False, True):
        CFG.append((s, b, 32, c, False, torch.bfloat16))          # MHA
for s, b in [(4096,16),(16384,4)]:
    for c in (False, True):
        CFG.append((s, b, 8, c, False, torch.bfloat16))           # GQA 32:8
for s, b in [(4096,16),(16384,4)]:
    for c in (False, True):
        CFG.append((s, b, 32, c, True, torch.bfloat16))           # deterministic
for c in (False, True):
    CFG.append((8192, 8, 32, c, False, torch.float16))            # fp16

def bench(fn, seconds=1.2):
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(); fn(); fn(); e1.record(); torch.cuda.synchronize()
    n = max(5, int(seconds / (e0.elapsed_time(e1) / 2 * 1e-3)))
    ss = [torch.cuda.Event(True) for _ in range(n)]
    ee = [torch.cuda.Event(True) for _ in range(n)]
    for i in range(n):
        ss[i].record(); fn(); ee[i].record()
    torch.cuda.synchronize()
    return [ss[i].elapsed_time(ee[i]) for i in range(1, n)]

rows = []
for s, b, hkv, causal, det, dt in CFG:
    g = torch.Generator(device="cuda").manual_seed(3)
    mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=dt, generator=g)
    q, do_ = mk(b,s,32,D), mk(b,s,32,D)
    k, v = mk(b,s,hkv,D), mk(b,s,hkv,D)
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    arm = lambda on: (lambda: _flash_attn_bwd(q,k,v,out,do_,lse,causal=causal,
                                              deterministic=det, split_P_dS=on)[:3])
    off, on = arm(False), arm(True)
    if det:  # sanity: PR must be bit-identical in deterministic mode
        a, bb = off(), on(); torch.cuda.synchronize()
        assert all(torch.equal(x,y) for x,y in zip(a,bb)), "bit-exactness violated!"
    t = {False: [], True: []}
    for r in range(4):
        for flag in ([False,True] if r%2==0 else [True,False]):
            t[flag].extend(bench(off if not flag else on))
    m0, m1 = statistics.median(t[False]), statistics.median(t[True])
    flops = 2.5 * 2*b*32*s*(s/2 if causal else s)*(D+D)
    tf = lambda ms: flops/(ms*1e-3)*1e-12
    rows.append((s,b,hkv,causal,det,dt,tf(m0),tf(m1),m0/m1))
    print(f"s{s//1024}k b{b} 32:{hkv} {'causal' if causal else 'dense ':6s} "
          f"{'det' if det else '   '} {'fp16' if dt==torch.float16 else 'bf16'}  "
          f"before={tf(m0):5.0f}  after={tf(m1):5.0f}  {m0/m1:.3f}x", flush=True)
    del q,k,v,do_,out,lse; torch.cuda.empty_cache()
import json; json.dump([(r[0],r[1],r[2],r[3],r[4],str(r[5]),r[6],r[7],r[8]) for r in rows],
                       open("/tmp/remeasure.json","w"))
