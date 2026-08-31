"""Where exactly is hdim64+2CTA dq wrong? Count and locate the elements whose
error exceeds the bf16 rounding floor."""
import os, torch
from flash_attn.cute import flash_attn_func

torch.manual_seed(0)
b, s, h, d = 1, 256, 1, 128
dev, dt = "cuda", torch.bfloat16
qkv = [torch.randn(b, s, h, d, device=dev, dtype=dt, requires_grad=True) for _ in range(3)]
q, k, v = qkv
do = torch.randn(b, s, h, d, device=dev, dtype=dt)
ref = torch.nn.functional.scaled_dot_product_attention(
    *(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
gq_ref = torch.autograd.grad(ref, qkv, do.float())[0].float()[0, :, 0]
out = flash_attn_func(q, k, v, causal=False)
out = out[0] if isinstance(out, tuple) else out
gq = torch.autograd.grad(out, qkv, do)[0].float()[0, :, 0]
torch.cuda.synchronize()
e = (gq - gq_ref).abs()
bad = e > 0.02
print("knob=", os.environ.get("FA_BWD_2CTA_HDIM64", "0"), " s,d =", s, d)
print("bad elements:", int(bad.sum()), "of", e.numel())
rows = bad.any(-1).nonzero().flatten().tolist()
cols = bad.any(0).nonzero().flatten().tolist()
print("bad rows :", rows[:40], "... n=", len(rows))
print("bad cols :", cols[:70], " n=", len(cols))
if rows:
    r = rows[0]
    print(f"row {r}: bad cols =", bad[r].nonzero().flatten().tolist()[:70])
    print(f"  kernel[{r}][:8]:", [round(x, 4) for x in gq[r, :8].tolist()])
    print(f"  ref   [{r}][:8]:", [round(x, 4) for x in gq_ref[r, :8].tolist()])
    print(f"  ratio [{r}][:8]:", [round(a / b_, 3) if abs(b_) > 1e-4 else None
                                  for a, b_ in zip(gq[r, :8].tolist(), gq_ref[r, :8].tolist())])

# per-row half profile
h1 = e[:, :32].max(-1).values
h2 = e[:, 32:].max(-1).values
print("row: err(cols0:32) err(cols32:64)  [first 16 rows, then every 32nd]")
for r in list(range(16)) + list(range(16, 256, 32)):
    print(f"  r={r:3d}  {h1[r].item():.4f}  {h2[r].item():.4f}")
print("rows with half1 bad:", int((h1 > 0.02).sum()), " half2 bad:", int((h2 > 0.02).sum()))
