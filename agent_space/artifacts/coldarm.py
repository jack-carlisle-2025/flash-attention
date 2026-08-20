"""Measure ONE arm in a fresh process, the way a naive A/B does it.

If the original numbers came from separate non-interleaved runs, the first-measured
arm pays the clock-ramp cost and looks slow, inflating the apparent speedup.
"""
import sys, torch
from triton.testing import do_bench
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd
de, ws = int(sys.argv[1]), int(sys.argv[2])
warmup, rep = int(sys.argv[3]), int(sys.argv[4])
dev, dt, d = "cuda", torch.bfloat16, 64
b, s, h = 16, 4096, 32
g = torch.Generator(device=dev).manual_seed(7)
mk = lambda *sh: torch.randn(*sh, device=dev, dtype=dt, generator=g)
q,k,v,do_ = mk(b,s,h,d), mk(b,s,h,d), mk(b,s,h,d), mk(b,s,h,d)
out,lse,*_ = flash_attn_func(q,k,v,return_lse=True)
fn = lambda: _flash_attn_bwd(q,k,v,out,do_,lse,deterministic=False,
                             split_P_dS=bool(de), warp_sync=bool(ws))[:3]
fn(); torch.cuda.synchronize()          # compile only, no thermal soak
ms = do_bench(fn, warmup=warmup, rep=rep)
nf = 2.5 * b*h*2*s*s*(d+d)
print(f"COLD de={de} ws={ws} warmup={warmup} rep={rep} ms={ms:.4f} TF={nf/(ms*1e-3)*1e-12:.0f}")
