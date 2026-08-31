"""Localize the residual hdim64+2CTA dq error: per-hdim-column and per-row error
profile of dq vs an fp32 reference. Prints max|err| for each 8-wide hdim slice
and each 32-row band so an offset/rank bug shows up as a structured pattern."""
import os, torch
from flash_attn.cute import flash_attn_func

torch.manual_seed(0)
b, s, h, d = 1, 256, 1, 64
dev, dt = "cuda", torch.bfloat16
qkv = [torch.randn(b, s, h, d, device=dev, dtype=dt, requires_grad=True) for _ in range(3)]
q, k, v = qkv
do = torch.randn(b, s, h, d, device=dev, dtype=dt)
ref = torch.nn.functional.scaled_dot_product_attention(
    *(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
g_ref = torch.autograd.grad(ref, qkv, do.float())
out = flash_attn_func(q, k, v, causal=False)
out = out[0] if isinstance(out, tuple) else out
g = torch.autograd.grad(out, qkv, do)
torch.cuda.synchronize()
print("knob FA_BWD_2CTA_HDIM64=" + os.environ.get("FA_BWD_2CTA_HDIM64", "0"))
for nm, gi, gr in zip(("dq", "dk", "dv"), g, g_ref):
    e = (gi.float() - gr).abs()[0, :, 0, :]  # (s, d)
    print(f"{nm}: max={e.max().item():.6f}")
    print("   per-hdim-8slice:", " ".join(f"{e[:, i:i+8].max().item():.4f}" for i in range(0, d, 8)))
    print("   per-row-32band: ", " ".join(f"{e[i:i+32].max().item():.4f}" for i in range(0, s, 32)))
