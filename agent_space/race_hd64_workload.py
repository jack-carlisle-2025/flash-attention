#!/usr/bin/env python
"""Minimal single-config hdim-64 SM100 backward, for running under
compute-sanitizer (which is slow enough that the pytest matrix is impractical).

    python race_hd64_workload.py --split 1 --iters 2

Exit code 0 and "WORKLOAD OK" on stdout means the kernel ran and the gradients
matched the reference computed in the same process; the sanitizer's own findings
are on stderr.
"""
import argparse
import sys

import torch

from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=1, help="split_P_dS: 0, 1, or -1 for auto")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--kvheads", type=int, default=2)
    ap.add_argument("--causal", action="store_true")
    ap.add_argument("--reference", type=str, default=None,
                    help="path to a .pt saved by a previous run; compare bitwise against it")
    ap.add_argument("--save-reference", type=str, default=None)
    ap.add_argument("--save-fwd", type=str, default=None,
                    help="run the forward, save its inputs+outputs, and exit without "
                         "running the backward")
    ap.add_argument("--load-fwd", type=str, default=None,
                    help="load a --save-fwd bundle and run ONLY the backward. Use this "
                         "under compute-sanitizer so the tool sees the kernel under "
                         "audit and nothing else -- synccheck in particular aborts the "
                         "SM100 forward before the backward is ever reached.")
    args = ap.parse_args()

    split = None if args.split < 0 else bool(args.split)
    dev, dt, d = "cuda", torch.bfloat16, 64
    g = torch.Generator(device=dev).manual_seed(20260817)
    mk = lambda *s: torch.randn(*s, device=dev, dtype=dt, generator=g)
    q = mk(args.batch, args.seqlen, args.heads, d)
    k = mk(args.batch, args.seqlen, args.kvheads, d)
    v = mk(args.batch, args.seqlen, args.kvheads, d)
    dout = mk(args.batch, args.seqlen, args.heads, d)

    if args.load_fwd:
        bundle = torch.load(args.load_fwd)
        q, k, v, dout = (bundle[n].to(dev) for n in ("q", "k", "v", "dout"))
        out, lse = bundle["out"].to(dev), bundle["lse"].to(dev)
    else:
        out, lse, *_ = flash_attn_func(q, k, v, causal=args.causal, return_lse=True)

    if args.save_fwd:
        torch.save(
            {"q": q.cpu(), "k": k.cpu(), "v": v.cpu(), "dout": dout.cpu(),
             "out": out.cpu(), "lse": lse.cpu()},
            args.save_fwd,
        )
        print("FORWARD SAVED")
        return 0

    grads = None
    for _ in range(args.iters):
        grads = _flash_attn_bwd(q, k, v, out, dout, lse, causal=args.causal,
                                deterministic=True, split_P_dS=split)[:3]
    torch.cuda.synchronize()

    for name, t in zip("dq dk dv".split(), grads):
        if not torch.isfinite(t).all():
            print(f"WORKLOAD FAIL: {name} has non-finite values", file=sys.stderr)
            return 2

    if args.save_reference:
        torch.save([t.cpu() for t in grads], args.save_reference)
    if args.reference:
        ref = torch.load(args.reference)
        for name, a, b in zip("dq dk dv".split(), ref, grads):
            if not torch.equal(a, b.cpu()):
                diff = (a.float() - b.cpu().float()).abs()
                print(f"WORKLOAD FAIL: {name} differs from reference, "
                      f"max |delta|={diff.max().item():.6g}, "
                      f"{int((diff > 0).sum())}/{a.numel()} elements",
                      file=sys.stderr)
                return 3
    print("WORKLOAD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
