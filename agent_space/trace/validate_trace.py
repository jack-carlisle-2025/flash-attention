"""Two things the trace numbers are only worth anything if we check.

1. Correctness: an instrumented build must produce the same gradients as an
   uninstrumented one (the emits must not have moved a barrier or a commit).
2. Perturbation: how much does the instrumentation itself slow the kernel down?
   Trip lengths are compared across arms, so a per-arm distortion matters.
"""
import warnings; warnings.filterwarnings("ignore")
import torch, statistics as st
from torch.profiler import profile, ProfilerActivity
import flash_attn.cute.trace as tr
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

ARMS = {"baseline": (False, False), "dealias": (True, False),
        "warpsync": (False, True), "both": (True, True)}
MAIN_KEY = "flash_bwd_sm100"


def make(b, s, h, d, causal):
    torch.manual_seed(0)
    q, k, v = [torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for _ in range(3)]
    dout = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    return q, k, v, out, dout, lse


def grads(arm, t, buf, causal):
    q, k, v, out, dout, lse = t
    spds, ws = ARMS[arm]
    return _flash_attn_bwd(q, k, v, out, dout, lse, causal=causal,
                           split_P_dS=spds, warp_sync=ws, trace_buf=buf)[:3]


def kernel_us(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.self_device_time_total for e in prof.key_averages()
              if MAIN_KEY in e.key and e.self_device_time_total > 0)
    return tot / iters


def main():
    b, s, h, d, causal = 1, 1024, 1, 64, False
    t = make(b, s, h, d, causal)
    buf = torch.zeros(tr.buffer_words(16), device="cuda", dtype=torch.int64)

    print("=== 1. correctness: traced vs untraced gradients (same arm) ===")
    ref = None
    for arm in ARMS:
        g_off = grads(arm, t, None, causal)
        g_on = grads(arm, t, buf, causal)
        torch.cuda.synchronize()
        dmax = max((a - c).abs().max().item() for a, c in zip(g_off, g_on))
        if ref is None:
            ref = g_off
        vs_base = max((a - c).abs().max().item() for a, c in zip(g_off, ref))
        print(f"  {arm:9s} max|traced - untraced| = {dmax:.6g}   "
              f"max|arm - baseline| = {vs_base:.6g}")

    print("\n=== 2. perturbation: main-kernel time, tracing off vs on ===")
    print(f"  {'arm':9s} {'off (us)':>10s} {'on (us)':>10s} {'overhead':>9s}")
    rows = {}
    for arm in ARMS:
        off = kernel_us(lambda a=arm: grads(a, t, None, causal))
        on = kernel_us(lambda a=arm: grads(a, t, buf, causal))
        rows[arm] = (off, on)
        print(f"  {arm:9s} {off:10.2f} {on:10.2f} {100*(on/off-1):8.1f}%")

    base_off = rows["baseline"][0]
    base_on = rows["baseline"][1]
    print("\n=== 3. does tracing change the ARM RANKING? (speedup vs baseline) ===")
    print(f"  {'arm':9s} {'untraced':>10s} {'traced':>10s}")
    for arm in ARMS:
        print(f"  {arm:9s} {base_off/rows[arm][0]:9.3f}x {base_on/rows[arm][1]:9.3f}x")


main()
