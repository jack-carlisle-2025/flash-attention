"""Bit-exact sweep of sync_warp variants on the ALIASED layout (split_P_dS=False),
deterministic=True, against the all-CTA-barrier reference (FA_WARPSYNC_SITES=NONE).

Variants are selected by env vars that the kernel ctor reads and that are part of the
JIT compile key (FA_WARPSYNC_SITES, FA_PAIR_BARRIER_BD), so one process can run all of
them.  --contend runs a background stream of large GEMMs on a second CUDA stream to
perturb warp scheduling (widens any timing-masked WAR window).
"""
import os, sys, time, argparse, torch
os.environ.setdefault("FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC", "1")
os.environ.pop("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", None)
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd

VARIANTS = {
    "NONE":    {"FA_WARPSYNC_SITES": "NONE", "FA_PAIR_BARRIER_BD": "0"},
    "CE":      {"FA_WARPSYNC_SITES": "CE",   "FA_PAIR_BARRIER_BD": "0"},
    "CE+pair": {"FA_WARPSYNC_SITES": "CE",   "FA_PAIR_BARRIER_BD": "1"},
    "BD":      {"FA_WARPSYNC_SITES": "BD",   "FA_PAIR_BARRIER_BD": "0"},
    "BCDE":    {"FA_WARPSYNC_SITES": "BCDE", "FA_PAIR_BARRIER_BD": "0"},
}
# (sq, sk, b, h, hkv, causal, window, dtype)
CONFIGS = [
    (1024, 1024, 2, 8, 8, False, None, torch.bfloat16),
    (1024, 1024, 2, 8, 8, True,  None, torch.bfloat16),
    (384,  384,  2, 4, 4, False, None, torch.bfloat16),   # M9-detecting shape
    (128,  256,  3, 4, 4, False, None, torch.bfloat16),   # main_loop_iters == 0
    (4224, 4224, 1, 4, 4, False, None, torch.bfloat16),   # multi-tile, ragged
    (4224, 4224, 1, 4, 4, True,  None, torch.bfloat16),
    (2048, 4096, 2, 8, 2, False, None, torch.bfloat16),   # sq != sk, GQA
    (8192, 8192, 1, 8, 8, False, None, torch.bfloat16),
    (8192, 8192, 1, 8, 8, True,  None, torch.bfloat16),
    (8192, 8192, 1, 8, 8, False, (1024, 0), torch.bfloat16),  # local
    (2048, 2048, 4, 8, 8, False, None, torch.float16),
    (2048, 2048, 4, 8, 8, True,  None, torch.float16),
]

def set_variant(name):
    for k, v in VARIANTS[name].items():
        os.environ[k] = v

def run_bwd(inp, out, lse, causal, window, variant):
    set_variant(variant)
    q, k, v, do_ = inp
    kw = {}
    if window is not None:
        kw = dict(window_size_left=window[0], window_size_right=window[1])
    gr = _flash_attn_bwd(q, k, v, out, do_, lse, causal=causal, deterministic=True,
                         split_P_dS=False, warp_sync=(variant != "NONE"), **kw)[:3]
    torch.cuda.synchronize()
    return [t.clone() for t in gr]

class Contender:
    def __init__(self, on):
        self.on = on
        if on:
            self.stream = torch.cuda.Stream()
            self.a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
            self.b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    def __enter__(self):
        if self.on:
            with torch.cuda.stream(self.stream):
                for _ in range(12):
                    self.a @ self.b
        return self
    def __exit__(self, *a):
        if self.on:
            self.stream.synchronize()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="CE,CE+pair,BD,BCDE")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--contend", action="store_true")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="index of first config to run")
    args = ap.parse_args()
    variants = args.variants.split(",")
    tally = {v: [0, 0] for v in variants}  # [ok, bad]
    for cfg in CONFIGS[args.start:]:
        sq, sk, b, h, hkv, causal, window, dt = cfg
        for seed in range(args.seeds):
            g = torch.Generator(device="cuda").manual_seed(11 + seed)
            mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=dt, generator=g)
            q, do_ = mk(b, sq, h, 64), mk(b, sq, h, 64)
            k, v = mk(b, sk, hkv, 64), mk(b, sk, hkv, 64)
            kw = {} if window is None else dict(window_size=window)
            out, lse, *_ = flash_attn_func(q, k, v, causal=causal, return_lse=True, **kw)
            inp = (q, k, v, do_)
            ref = run_bwd(inp, out, lse, causal, window, "NONE")
            tag = f"sq{sq} sk{sk} b{b} h{h}:{hkv} {'causal' if causal else ('local' if window else 'dense ')} {str(dt)[6:]} seed{seed}"
            line = []
            for vname in variants:
                worst = None
                for r in range(args.repeats):
                    with Contender(args.contend):
                        got = run_bwd(inp, out, lse, causal, window, vname)
                    bad = [(n, int((x != y).sum()), (x.float() - y.float()).abs().max().item())
                           for n, x, y in zip(("dq", "dk", "dv"), ref, got) if not torch.equal(x, y)]
                    if bad:
                        worst = bad
                        break
                if worst is None:
                    tally[vname][0] += 1; line.append(f"{vname}=OK")
                else:
                    tally[vname][1] += 1
                    line.append(f"{vname}=WRONG({','.join(f'{n}:{c}el/max{m:.3g}' for n,c,m in worst)})")
            print(f"{tag:52s} " + "  ".join(line), flush=True)
            del q, k, v, do_, out, lse, ref; torch.cuda.empty_cache()
    print("\nTALLY (configs x seeds; each with %d repeats%s):" % (args.repeats, ", under GEMM contention" if args.contend else ""))
    for vname in variants:
        ok, bad = tally[vname]
        print(f"  {vname:8s} bit-exact {ok}/{ok+bad}" + ("" if bad == 0 else f"   <-- {bad} MISMATCH"))

if __name__ == "__main__":
    main()
