"""Per-iteration times under three duty cycles, same process, same tensors.

Tests the mechanism behind the burst/steady gap directly: if sustained load taxes the
optimized (more compute-dense) kernel harder than the stall-bound baseline, then
per-iteration time should RISE with duty for `both` and move less for `baseline`, and
the arm ratio should compress as duty -> 100%.
"""
import statistics, time, torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd
s, b = 32768, 2
g = torch.Generator(device="cuda").manual_seed(7)
mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16, generator=g)
q,k,v,do_ = mk(b,s,32,64), mk(b,s,32,64), mk(b,s,32,64), mk(b,s,32,64)
out,lse,*_ = flash_attn_func(q,k,v,return_lse=True)
f = lambda de,ws: (lambda: _flash_attn_bwd(q,k,v,out,do_,lse,deterministic=False,
                                           split_P_dS=de,warp_sync=ws)[:3])
arms = {"baseline": f(False,False), "both": f(True,True)}
for fn in arms.values(): fn()
torch.cuda.synchronize()
res = {}
for gap_ms in (500, 100, 0):          # long idle between iters -> back-to-back
    for arm, fn in arms.items():
        ts = []
        for i in range(14):
            if gap_ms: time.sleep(gap_ms/1e3)
            e0,e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        res[(gap_ms,arm)] = statistics.median(ts[2:])
    rb, ro = res[(gap_ms,"baseline")], res[(gap_ms,"both")]
    print(f"gap={gap_ms:>4}ms  baseline={rb:7.2f}ms  both={ro:7.2f}ms  ratio={rb/ro:.3f}x", flush=True)
