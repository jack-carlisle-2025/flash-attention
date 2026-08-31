"""Minimal hdim64 backward probe for the SM100 2-CTA opt-in path.

Run with FA_BWD_2CTA_HDIM64=0/1 to compare the 1-CTA baseline against the
forced 2-CTA path. Prints max |grad - ref| for dq/dk/dv against an fp32
PyTorch reference. Design-phase evidence only -- no fixes here.
"""

import os
import sys

import torch

from flash_attn.cute import flash_attn_func
import flash_attn.cute.utils as fa_utils


def ref_attn(q, k, v, causal):
    q32, k32, v32 = (t.transpose(1, 2).float() for t in (q, k, v))
    return torch.nn.functional.scaled_dot_product_attention(
        q32, k32, v32, is_causal=causal
    ).transpose(1, 2)


def main():
    torch.manual_seed(0)
    b, s, h, d = 1, 256, 1, 64
    causal = False
    dtype = torch.bfloat16
    dev = "cuda"
    print(f"knob FA_BWD_2CTA_HDIM64={os.environ.get('FA_BWD_2CTA_HDIM64', '0')} "
          f"-> _get_force_bwd_2cta_hdim64()={fa_utils._get_force_bwd_2cta_hdim64()}")
    print(f"config: b={b} s={s} h={h} d={d} causal={causal} dtype={dtype}")
    sys.stdout.flush()

    qkv = [
        torch.randn(b, s, h, d, device=dev, dtype=dtype, requires_grad=True)
        for _ in range(3)
    ]
    q, k, v = qkv
    do = torch.randn(b, s, h, d, device=dev, dtype=dtype)

    out_ref = ref_attn(q, k, v, causal)
    g_ref = torch.autograd.grad(out_ref, qkv, do.float(), retain_graph=False)

    print("launching flash_attn_func fwd...", flush=True)
    out = flash_attn_func(q, k, v, causal=causal)
    if isinstance(out, tuple):
        out = out[0]
    torch.cuda.synchronize()
    print("fwd done, max|out-ref| =", (out.float() - out_ref).abs().max().item(), flush=True)

    print("launching backward...", flush=True)
    g = torch.autograd.grad(out, qkv, do)
    torch.cuda.synchronize()
    print("bwd done", flush=True)
    for name, gi, gr in zip(("dq", "dk", "dv"), g, g_ref):
        print(f"  max|{name} - ref| = {(gi.float() - gr).abs().max().item():.6f} "
              f"(ref absmax {gr.abs().max().item():.4f})")
    print("PROBE COMPLETE")


if __name__ == "__main__":
    main()
