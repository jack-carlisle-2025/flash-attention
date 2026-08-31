"""GQA (qhead_per_kvhead=2) variant of the hdim64 2-CTA backward probe.

Expected to fail at *trace* time on the sdK/sV storage-aliasing assert in the
2-CTA SharedStorage branch, because for GQA the dK/dV accumulators are fp32.
"""
import os, sys, torch
from flash_attn.cute import flash_attn_func
import flash_attn.cute.utils as fa_utils

torch.manual_seed(0)
b, s, hq, hkv, d = 1, 256, 2, 1, 64
dev, dt = "cuda", torch.bfloat16
print(f"knob={fa_utils._get_force_bwd_2cta_hdim64()} b={b} s={s} hq={hq} hkv={hkv} d={d}", flush=True)
q = torch.randn(b, s, hq, d, device=dev, dtype=dt, requires_grad=True)
k = torch.randn(b, s, hkv, d, device=dev, dtype=dt, requires_grad=True)
v = torch.randn(b, s, hkv, d, device=dev, dtype=dt, requires_grad=True)
do = torch.randn(b, s, hq, d, device=dev, dtype=dt)
out = flash_attn_func(q, k, v, causal=False)
if isinstance(out, tuple):
    out = out[0]
torch.cuda.synchronize()
print("fwd ok", flush=True)
g = torch.autograd.grad(out, [q, k, v], do)
torch.cuda.synchronize()
print("bwd ok; |dq|=%.4f |dk|=%.4f |dv|=%.4f" % tuple(t.float().abs().max().item() for t in g))
print("PROBE COMPLETE")
