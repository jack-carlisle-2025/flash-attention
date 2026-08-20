"""Isolate the thermal/power state as the variable.

Same process, same interleaved+rotating measurement, only difference is whether the
GPU was driven to steady state first. Prediction: cold ~1.19x, hot ~1.10x -- i.e. the
faster kernel gives back more of its win once the part is power-limited.
"""
import subprocess, statistics, time, torch
from triton.testing import do_bench
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

def state():
    o=subprocess.run(["nvidia-smi","--query-gpu=clocks.sm,power.draw,temperature.gpu",
                      "--format=csv,noheader,nounits"],capture_output=True,text=True).stdout
    return "/".join(x.strip() for x in o.strip().split(","))

dev, dt, d = "cuda", torch.bfloat16, 64
b, s, h = 16, 4096, 32
g = torch.Generator(device=dev).manual_seed(7)
mk = lambda *sh: torch.randn(*sh, device=dev, dtype=dt, generator=g)
q,k,v,do_ = mk(b,s,h,d), mk(b,s,h,d), mk(b,s,h,d), mk(b,s,h,d)
out,lse,*_ = flash_attn_func(q,k,v,return_lse=True)
f = lambda de,ws: (lambda: _flash_attn_bwd(q,k,v,out,do_,lse,deterministic=False,
                                           split_P_dS=de, warp_sync=ws)[:3])
base, both = f(False,False), f(True,True)
base(); both(); torch.cuda.synchronize()   # compile

def paired(rounds=4, warmup=5, rep=10):
    sb, so = [], []
    for r in range(rounds):
        order = [("b",base),("o",both)] if r%2==0 else [("o",both),("b",base)]
        for tag, fn in order:
            ms = do_bench(fn, warmup=warmup, rep=rep)
            (sb if tag=="b" else so).append(ms)
    return statistics.median(sb), statistics.median(so)

print(f"idle state: {state()}")
mb, mo = paired()
print(f"COLD  base={mb:.3f}ms both={mo:.3f}ms speedup={mb/mo:.3f}x   state={state()}")

a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); bb=a.clone()
t0=time.time()
while time.time()-t0 < 90:
    for _ in range(20): a@bb
    torch.cuda.synchronize()
print(f"after 90s soak: {state()}")
mb2, mo2 = paired()
print(f"HOT   base={mb2:.3f}ms both={mo2:.3f}ms speedup={mb2/mo2:.3f}x   state={state()}")
print(f"\nbaseline slowed {(mb2/mb-1)*100:+.1f}%, optimized slowed {(mo2/mo-1)*100:+.1f}%")
print(f"speedup went {mb/mo:.3f}x -> {mb2/mo2:.3f}x")
