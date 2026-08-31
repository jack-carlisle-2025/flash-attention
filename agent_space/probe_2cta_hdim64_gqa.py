"""GQA (qhead_per_kvhead=2) hdim64 backward probe for the SM100 2-CTA opt-in path.

Exercises the dKV_postprocess path, whose fp32 dK/dV accumulators alias sK/sV
under 2-CTA. Compares dq/dk/dv against an fp32 PyTorch reference.
"""
import os, torch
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

# fp32 reference: broadcast the kv heads to the q heads
qf = q.transpose(1, 2).float()
kf = k.transpose(1, 2).float().repeat_interleave(hq // hkv, dim=1)
vf = v.transpose(1, 2).float().repeat_interleave(hq // hkv, dim=1)
ref = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf).transpose(1, 2)
g_ref = torch.autograd.grad(ref, [q, k, v], do.float())

out = flash_attn_func(q, k, v, causal=False)
out = out[0] if isinstance(out, tuple) else out
torch.cuda.synchronize()
print("fwd ok, max|out-ref| =", (out.float() - ref).abs().max().item(), flush=True)
g = torch.autograd.grad(out, [q, k, v], do)
torch.cuda.synchronize()
for nm, gi, gr in zip(("dq", "dk", "dv"), g, g_ref):
    print(f"  max|{nm} - ref| = {(gi.float() - gr).abs().max().item():.6f} "
          f"(ref absmax {gr.abs().max().item():.4f})")
print("PROBE COMPLETE")
