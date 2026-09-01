"""Independent steady-state ablation measurement. No do_bench.

Method: per-iteration CUDA events around back-to-back calls (kernel trains keep the
GPU under sustained load, matching real training). 6 rounds x 3 arms, arm order
rotates per round, first iteration of every block dropped (transition), median over
all remaining iterations. Deterministic cells are bit-exactness-gated across arms.
"""
import statistics, subprocess, torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

def clk():
    o = subprocess.run(["nvidia-smi","--query-gpu=clocks.sm,power.draw","--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    return o

CELLS = [
    # name, s, b, h, hkv, causal, det
    ("s4k_b16_MHA_nc",      4096, 16, 32, 32, False, False),
    ("s8k_b8_MHA_nc",       8192,  8, 32, 32, False, False),
    ("s32k_b2_MHA_nc",     32768,  2, 32, 32, False, False),
    ("s32k_b2_MHA_causal", 32768,  2, 32, 32, True,  False),
    ("s16k_b4_GQA8_causal",16384,  4, 32,  8, True,  False),
    ("s16k_b4_MHA_nc_det", 16384,  4, 32, 32, False, True),
    ("s16k_b2_MQA_nc_det", 16384,  2, 32,  1, False, True),   # worst sweep cell: 0.985x
    ("s8k_b4_MQA_nc_det",   8192,  4, 32,  1, False, True),   # sweep: 0.988x
]
ARMS = [("baseline", False, False), ("dealias", True, False), ("both", True, True)]
ROUNDS, BLOCK_SECS = 6, 1.5

print(f"idle: {clk()}")
hdr = f"{'cell':<22}{'arm':<10}{'median ms':>10}{'p25-p75':>16}{'iters':>6}{'TF/s':>7}{'speedup':>9}"
print(hdr); print("-"*len(hdr))
summary = []
for name, s, b, h, hkv, causal, det in CELLS:
    g = torch.Generator(device="cuda").manual_seed(7)
    mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16, generator=g)
    q, k, v, do_ = mk(b,s,h,64), mk(b,s,hkv,64), mk(b,s,hkv,64), mk(b,s,h,64)
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    fns, ref = {}, None
    for arm, de, ws in ARMS:
        fn = (lambda de=de, ws=ws: _flash_attn_bwd(q,k,v,out,do_,lse,causal=causal,
              deterministic=det, split_P_dS=de, warp_sync=ws)[:3])
        grads = fn(); torch.cuda.synchronize()
        assert all(torch.isfinite(x).all() for x in grads), (name, arm)
        if det:
            if ref is None: ref = [x.clone() for x in grads]
            else: assert all(torch.equal(a,bb) for a,bb in zip(ref,grads)), f"BITEXACT FAIL {name}/{arm}"
        fns[arm] = fn
    # estimate iter time from baseline to size blocks
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record(); [fns["baseline"]() for _ in range(3)]; e1.record(); torch.cuda.synchronize()
    est = e0.elapsed_time(e1) / 3 * 1e-3
    K = max(6, int(BLOCK_SECS / est))
    times = {a: [] for a,_,_ in ARMS}
    order = [a for a,_,_ in ARMS]
    for r in range(ROUNDS):
        rot = order[r % 3:] + order[:r % 3]
        for arm in rot:
            fn = fns[arm]
            ss = [torch.cuda.Event(True) for _ in range(K)]
            ee = [torch.cuda.Event(True) for _ in range(K)]
            for i in range(K):
                ss[i].record(); fn(); ee[i].record()
            torch.cuda.synchronize()
            times[arm].extend(ss[i].elapsed_time(ee[i]) for i in range(1, K))
    nf = 2.5 * b*h*2*s*(s/2 if causal else s)*128
    med = {a: statistics.median(times[a]) for a in times}
    for arm in order:
        t = sorted(times[arm]); n = len(t)
        p25, p75 = t[n//4], t[3*n//4]
        sp = med["baseline"]/med[arm]
        print(f"{name:<22}{arm:<10}{med[arm]:>10.3f}{f'{p25:.3f}-{p75:.3f}':>16}{n:>6}"
              f"{nf/(med[arm]*1e-3)*1e-12:>7.0f}{sp:>8.3f}x", flush=True)
        summary.append((name, arm, sp))
    print(f"{'':<22}clocks during: {clk()}")
    del q,k,v,do_,out,lse,fns,ref; torch.cuda.empty_cache()
print("\nSPEEDUPS (baseline=1):")
for name,_,_,_,_,_,_ in [ (c[0],)+(0,)*6 for c in CELLS]:
    row = {a: sp for n,a,sp in summary if n==name}
    print(f"  {name:<22} dealias={row['dealias']:.3f}x  both={row['both']:.3f}x")
