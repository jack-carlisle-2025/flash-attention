"""Bit-exact + liveness check of FA_MMA_QK_FIRST (dealiased layout), deterministic=True."""
import os, sys, torch
os.environ.pop("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", None)
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd
CONFIGS = [  # (sq, sk, b, h, hkv, causal, window)
    (128, 256, 3, 4, 4, False, None),      # main_loop_iters == 0
    (384, 384, 2, 4, 4, False, None),
    (1024, 1024, 2, 8, 8, False, None),
    (1024, 1024, 2, 8, 8, True, None),
    (4224, 4224, 1, 4, 4, True, None),     # ragged, multi-tile
    (2048, 4096, 2, 8, 2, False, None),    # sq != sk, GQA
    (8192, 8192, 1, 8, 8, False, None),
    (8192, 8192, 1, 8, 8, False, (1024, 0)),
    (2048, 2048, 4, 8, 8, True, None),
]
bad = 0
for sq, sk, b, h, hkv, causal, window in CONFIGS:
    g = torch.Generator(device="cuda").manual_seed(7)
    mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16, generator=g)
    q, do_ = mk(b, sq, h, 64), mk(b, sq, h, 64); k, v = mk(b, sk, hkv, 64), mk(b, sk, hkv, 64)
    fkw = {} if window is None else dict(window_size=window)
    bkw = {} if window is None else dict(window_size_left=window[0], window_size_right=window[1])
    out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True, **fkw)
    res = {}
    for flag in ("0", "1"):
        os.environ["FA_MMA_QK_FIRST"] = flag
        outs = []
        for rep in range(3):
            gr = _flash_attn_bwd(q, k, v, out, do_, lse, causal=causal, deterministic=True,
                                 split_P_dS=True, warp_sync=True, **bkw)[:3]
            torch.cuda.synchronize(); outs.append([t.clone() for t in gr])
        assert all(torch.equal(a, b) for a, b in zip(outs[0], outs[1])) and all(torch.equal(a, b) for a, b in zip(outs[0], outs[2])), "self-inconsistent"
        res[flag] = outs[0]
    eq = all(torch.equal(a, b) for a, b in zip(res["0"], res["1"]))
    if not eq:
        bad += 1
        d = [((a.float() - b.float()).abs().max().item(), int((a != b).sum())) for a, b in zip(res["0"], res["1"])]
        print(f"sq{sq} sk{sk} b{b} h{h}:{hkv} {'causal' if causal else ('local' if window else 'dense')}: WRONG {d}", flush=True)
    else:
        print(f"sq{sq} sk{sk} b{b} h{h}:{hkv} {'causal' if causal else ('local' if window else 'dense')}: bit-exact", flush=True)
print("RESULT:", "ALL BIT-EXACT" if bad == 0 else f"{bad} MISMATCH")
