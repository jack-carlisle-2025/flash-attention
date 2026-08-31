"""Is the hdim64+2CTA dq a *partial* reduction? dQ = dS @ K with K-extent
tile_n*cta_group=256 split across the 2 CTAs. Compare the kernel dq against the
full reference and against each CTA's half-K partial."""
import os, torch
from flash_attn.cute import flash_attn_func

torch.manual_seed(0)
b, s, h, d = 1, 256, 1, 64
dev, dt = "cuda", torch.bfloat16
qkv = [torch.randn(b, s, h, d, device=dev, dtype=dt, requires_grad=True) for _ in range(3)]
q, k, v = qkv
do = torch.randn(b, s, h, d, device=dev, dtype=dt)

qf, kf, vf, dof = (t.detach().float()[0, :, 0] for t in (q, k, v, do))
scale = d ** -0.5
S = qf @ kf.T * scale
P = torch.softmax(S, dim=-1)
dP = dof @ vf.T
dS = P * (dP - (P * dP).sum(-1, keepdim=True))
dq_full = (dS @ kf) * scale
dq_h1 = (dS[:, :128] @ kf[:128]) * scale
dq_h2 = (dS[:, 128:] @ kf[128:]) * scale

out = flash_attn_func(q, k, v, causal=False)
out = out[0] if isinstance(out, tuple) else out
gq = torch.autograd.grad(out, qkv, do)[0].float()[0, :, 0]
torch.cuda.synchronize()
print("knob=", os.environ.get("FA_BWD_2CTA_HDIM64", "0"))
for nm, cand in (("full", dq_full), ("half1(K 0:128)", dq_h1), ("half2(K 128:256)", dq_h2),
                 ("2*half1", 2 * dq_h1), ("half1+half1", dq_h1 + dq_h1),
                 ("0", torch.zeros_like(dq_full))):
    print(f"  max|dq_kernel - {nm}| = {(gq - cand).abs().max().item():.6f}")
print(f"  |dq_kernel|max={gq.abs().max().item():.4f}  |dq_full|max={dq_full.abs().max().item():.4f}"
      f"  |h1|max={dq_h1.abs().max().item():.4f}  |h2|max={dq_h2.abs().max().item():.4f}")
print("  kernel row0[:8]:", [round(x, 4) for x in gq[0, :8].tolist()])
print("  full   row0[:8]:", [round(x, 4) for x in dq_full[0, :8].tolist()])
print("  h1     row0[:8]:", [round(x, 4) for x in dq_h1[0, :8].tolist()])
print("  h2     row0[:8]:", [round(x, 4) for x in dq_h2[0, :8].tolist()])
