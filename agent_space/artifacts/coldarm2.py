import sys, subprocess, torch
from triton.testing import do_bench
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd
de, ws, s, b, causal, warmup, rep = (int(x) for x in sys.argv[1:8])
h = hkv = 32
g = torch.Generator(device="cuda").manual_seed(7)
mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16, generator=g)
q,k,v,do_ = mk(b,s,h,64), mk(b,s,hkv,64), mk(b,s,hkv,64), mk(b,s,h,64)
out,lse,*_ = flash_attn_func(q,k,v,causal=bool(causal),return_lse=True)
fn = lambda: _flash_attn_bwd(q,k,v,out,do_,lse,causal=bool(causal),deterministic=False,
                             split_P_dS=bool(de),warp_sync=bool(ws))[:3]
fn(); torch.cuda.synchronize()
ms = do_bench(fn, warmup=warmup, rep=rep)
c = subprocess.run(["nvidia-smi","--query-gpu=clocks.sm","--format=csv,noheader,nounits"],
                   capture_output=True,text=True).stdout.strip()
nf = 2.5*b*h*2*s*(s/2 if causal else s)*128
print(f"COLD de={de} ws={ws} s={s} b={b} c={causal} ms={ms:.4f} TF={nf/(ms*1e-3)*1e-12:.0f} clk={c}")
