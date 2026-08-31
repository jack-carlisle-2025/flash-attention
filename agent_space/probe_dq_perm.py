"""Is the hdim64+2CTA dq error a pure permutation? Test candidate index maps:
kernel[r, h] ?= ref[r', h'] for a few structural candidates."""
import torch
from flash_attn.cute import flash_attn_func

torch.manual_seed(0)
b, s, h, d = 1, 256, 1, 64
dev, dt = "cuda", torch.bfloat16
qkv = [torch.randn(b, s, h, d, device=dev, dtype=dt, requires_grad=True) for _ in range(3)]
q, k, v = qkv
do = torch.randn(b, s, h, d, device=dev, dtype=dt)
ref = torch.nn.functional.scaled_dot_product_attention(
    *(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
R = torch.autograd.grad(ref, qkv, do.float())[0].float()[0, :, 0]   # (256,64)
out = flash_attn_func(q, k, v, causal=False)
out = out[0] if isinstance(out, tuple) else out
K = torch.autograd.grad(out, qkv, do)[0].float()[0, :, 0]
torch.cuda.synchronize()

# work within the first m_block (rows 0..127)
Kb, Rb = K[:128], R[:128]
def err(a, b_): return (a - b_).abs().max().item()
print("quadrant errors (rows x hdim):")
for r0, r1 in ((0, 64), (64, 128)):
    for h0, h1 in ((0, 32), (32, 64)):
        print(f"  rows[{r0}:{r1}] hdim[{h0}:{h1}] : {err(Kb[r0:r1, h0:h1], Rb[r0:r1, h0:h1]):.5f}")
print("\ncandidate maps for the two BAD quadrants:")
# bad A: rows[0:64] hdim[32:64]; bad B: rows[64:128] hdim[0:32]
A, B = Kb[0:64, 32:64], Kb[64:128, 0:32]
cands = {
    "ref[r+64, h-32]  (row+64, hdim-32)": (Rb[64:128, 0:32], Rb[0:64, 32:64]),
    "ref[r, h-32]     (same row, hdim-32)": (Rb[0:64, 0:32], Rb[64:128, 32:64]),
    "ref[r+64, h]     (row+64, same hdim)": (Rb[64:128, 32:64], Rb[0:64, 0:32]),
}
for nm, (ca, cb) in cands.items():
    print(f"  A vs {nm}: {err(A, ca):.5f}   B vs {nm}: {err(B, cb):.5f}")
