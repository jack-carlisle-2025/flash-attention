#!/usr/bin/env python
"""2x2 ablation benchmark for the hdim-64 SM100 backward: TMEM dealiasing x per-warp
signalling.

The PR bundles two independent optimizations behind one flag. This measures them
separately, so the default can be chosen from data rather than from the fact that
they happened to land together:

    arm            split_P_dS  warp_sync   what it is
    baseline           F           F       pre-PR main
    dealias            T           F       optimization 1 alone
    warpsync           F           T       optimization 2 alone, at the two sites where it
                                           is safe on the aliased layout (C/E; the B/D
                                           alias guards keep the CTA barrier)
    warpsync_pair      F           T       as warpsync, but B/D use a 64-thread barrier
                                           per TMEM lane quad (FA_PAIR_BARRIER_BD=1)
    both               T           T       dealias + signalling (original MMA loop order)
    both_qkfirst       T           T       both + QK_{t+1} issued before the PV_t wait
    default          auto        auto      the kernel's own choice (both unless
                                           deterministic, then warpsync)

History: `warpsync` was reported as DEADLOCKING in the first version of this harness.
That was a bug in the kernel's ablation knob (its site-C sync_warp arm omitted the
pipeline_S_P arrive), not a property of the kernel; see
agent_space/sync_warp_independence.md. With the knob fixed, warp_sync on the aliased
layout defaults to sites C and E and is correct by construction; sync_warp at B or D on
that layout is wrong (cross-warp alias) and the kernel refuses it unless explicitly
unlocked for bisection. Every arm is still gated on bit-exactness vs baseline on the
deterministic configs, so a regression there shows up as EXCLUDED, not as a number.

Method (following the conventions in benchmarks/benchmark_attn.py and the
reporting style of merged perf PRs, e.g. #2488 / #2642 / #2738):

  * `triton.testing.do_bench` for timing (median), the same primitive the repo's
    own benchmark uses, at the same default warmup/rep.
  * BWD FLOPs = 2.5 x the forward `flops()` count -- the repo's `flops_mult`.
  * MFU against `get_peak_flops` for the detected device.
  * **Paired, interleaved, cyclic arm order.** All arms for a config are timed
    inside the same round, and the starting arm rotates per round. A one-shot
    A/B/A/B ordering lets clock drift and thermal ramp masquerade as a speedup;
    rotating cancels the first-order drift term.
  * Per-round paired speedups, then geomean + a paired 95% CI over rounds. As in
    #2738, that interval reports **timing repeatability within these cells**, not
    a claim that the shape grid is a random sample of anything.
  * Correctness gate: in deterministic mode every arm must be bitwise equal to
    baseline before its timing is reported.

Usage:
    # lock clocks first (root): nvidia-smi -lgc 1755
    python agent_space/bench_hd64_2x2.py --sweep primary --rounds 5
    python agent_space/bench_hd64_2x2.py --sweep all --rounds 5 --out results.json
    python agent_space/bench_hd64_2x2.py --report results.json
"""

import argparse
import itertools
import json
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass, asdict

import torch
from triton.testing import do_bench

# NB: do NOT put the repo root on sys.path -- the top-level `flash_attn/__init__.py`
# is FA2 and needs a compiled extension, which shadows the `flash_attn.cute` editable
# install. Run this from anywhere except the repo root.
from flash_attn.cute.bench_utils import flops
from flash_attn.cute.interface import (
    flash_attn_func,
    flash_attn_varlen_func,
    _flash_attn_bwd,
)

BWD_FLOPS_MULT = 2.5  # benchmarks/benchmark_attn.py:516

# (name, split_P_dS, warp_sync, expected_valid, env)
# env: knobs the kernel ctor reads; they are part of the JIT compile key, so switching
# them per arm inside one process builds distinct kernels.
ARMS = [
    ("baseline", False, False, True, {"FA_PAIR_BARRIER_BD": "0", "FA_MMA_QK_FIRST": "0"}),
    ("dealias", True, False, True, {"FA_PAIR_BARRIER_BD": "0", "FA_MMA_QK_FIRST": "0"}),
    ("warpsync", False, True, True, {"FA_PAIR_BARRIER_BD": "0", "FA_MMA_QK_FIRST": "0"}),
    ("warpsync_pair", False, True, True, {"FA_PAIR_BARRIER_BD": "1", "FA_MMA_QK_FIRST": "0"}),
    ("both", True, True, True, {"FA_PAIR_BARRIER_BD": "0", "FA_MMA_QK_FIRST": "0"}),
    # both + the MMA loop reordered (QK_{t+1} issued before the PV_t wait); dealiased only
    ("both_qkfirst", True, True, True, {"FA_PAIR_BARRIER_BD": "0", "FA_MMA_QK_FIRST": "1"}),
    # split_P_dS=None, warp_sync=None, FA_MMA_QK_FIRST unset: whatever the kernel picks.
    ("default", None, None, True, {"FA_PAIR_BARRIER_BD": "0"}),
]
VALID_ARMS = [a[0] for a in ARMS if a[3]]
INVALID_PROBE = {}   # filled by --probe-invalid, carried into the results json
SOAK_SECONDS = 30


def thermal_soak(seconds):
    """Drive the GPU to steady-state clocks before measuring.

    Clock locking (`nvidia-smi -lgc`) is unavailable in many containers, including
    this one -- the call is refused with "current user does not have permission".
    Merged perf PRs in this repo lock clocks (e.g. #2488 @ 1755 MHz); we cannot, so
    the defenses are (a) this soak, so nothing is measured during the boost ramp,
    and (b) paired interleaved rounds with a rotating arm order, so residual drift
    is shared across arms instead of landing on whichever ran last.
    """
    if seconds <= 0:
        return
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(50):
            a @ b
        torch.cuda.synchronize()
    sm = None
    try:
        import subprocess
        sm = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu",
                             "--format=csv,noheader"], capture_output=True, text=True,
                            timeout=20).stdout.strip()
    except Exception:
        pass
    print(f"thermal soak {seconds}s done; clocks/temp now: {sm}", flush=True)


def peak_flops(dtype=torch.bfloat16):
    table = {"GB200": 2.5e15, "GB300": 2.5e15, "B300": 2.25e15, "B200": 2.25e15,
             "H100": 989e12, "H200": 989e12}
    name = torch.cuda.get_device_name(0)
    for k, v in table.items():
        if k in name:
            return v * (2.0 if dtype == torch.float8_e4m3fn else 1.0)
    return None


@dataclass
class Config:
    seqlen: int
    nheads: int
    nheads_kv: int
    causal: bool
    deterministic: bool
    dtype: str = "bf16"
    window: tuple = (None, None)
    varlen: bool = False
    varlen_mixed: bool = False   # random lengths in [1, seqlen] instead of uniform
    batch: int = 0               # 0 -> total_seqlen // seqlen
    total_seqlen: int = 32768

    def resolved_batch(self):
        return self.batch if self.batch else max(1, self.total_seqlen // self.seqlen)

    @property
    def label(self):
        gqa = f"{self.nheads}:{self.nheads_kv}"
        bits = [f"s{self.seqlen}", f"b{self.resolved_batch()}", f"h{gqa}", self.dtype]
        if self.causal:
            bits.append("causal")
        if self.window != (None, None):
            bits.append("local")
        if self.varlen:
            bits.append("varlen")
        if self.varlen_mixed:
            bits.append("mixed")
        bits.append("det" if self.deterministic else "nondet")
        return "_".join(bits)


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
HDIM = 64


def build_repro_sweep():
    """Exact reproduction of the grid in the PR's original tables.

    Two differences from `primary` matter and were the source of an earlier
    mismatch: the batch schedule is total_seqlen=64k (b64/b32/b16/b8/b4/b2), i.e.
    twice the repo's 32k default, and the local window is w=1024 rather than 256.
    """
    T = 65536
    cfgs = []
    # Dense MHA, 32 heads, bf16
    for s in (1024, 2048, 4096, 8192, 16384, 32768):
        for causal in (False, True):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=causal,
                               deterministic=False, total_seqlen=T))
    # GQA 32/8
    for s in (2048, 4096, 8192, 16384):
        for causal in (False, True):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=8, causal=causal,
                               deterministic=False, total_seqlen=T))
    # deterministic s4k / s16k
    for s in (4096, 16384):
        for causal in (False, True):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=causal,
                               deterministic=True, total_seqlen=T))
    # fp16 s8k
    for causal in (False, True):
        cfgs.append(Config(seqlen=8192, nheads=32, nheads_kv=32, causal=causal,
                           deterministic=False, dtype="fp16", total_seqlen=T))
    # local window w=1024
    for s in (8192, 16384):
        cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=False,
                           deterministic=False, window=(1024, 1024), total_seqlen=T))
    # small grid: b1, 8 heads, s16k
    for causal in (False, True):
        cfgs.append(Config(seqlen=16384, nheads=8, nheads_kv=8, causal=causal,
                           deterministic=False, batch=1, total_seqlen=T))
    # varlen, mixed lengths <= 8k
    for causal in (False, True):
        cfgs.append(Config(seqlen=8192, nheads=32, nheads_kv=32, causal=causal,
                           deterministic=False, varlen=True, varlen_mixed=True,
                           total_seqlen=T))
    return cfgs


def build_sweep(which):
    """Config grids. hdim is always 64 -- it is the only shape split_P_dS supports."""
    cfgs = []
    seqlens = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    # nheads=32 is the repo default for headdim <= 64 (benchmark_attn.py:409).
    gqa = [(32, 32), (32, 8), (32, 1)]

    if which in ("primary", "all"):
        for s, (h, hkv), causal, det in itertools.product(seqlens, gqa, [False, True], [False, True]):
            cfgs.append(Config(seqlen=s, nheads=h, nheads_kv=hkv, causal=causal, deterministic=det))

    if which in ("secondary", "all"):
        mid = [2048, 8192, 32768]
        # sliding window
        for s, causal, det in itertools.product(mid, [False, True], [False, True]):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=causal,
                               deterministic=det, window=(256, 256)))
        # fp16
        for s, causal, det in itertools.product(mid, [False, True], [False, True]):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=causal,
                               deterministic=det, dtype="fp16"))
        # varlen
        for s, causal, det in itertools.product(mid, [False, True], [False, True]):
            cfgs.append(Config(seqlen=s, nheads=32, nheads_kv=32, causal=causal,
                               deterministic=det, varlen=True))
        # low-occupancy tails: single batch, few heads
        for s, det in itertools.product([4096, 16384], [False, True]):
            cfgs.append(Config(seqlen=s, nheads=4, nheads_kv=4, causal=False,
                               deterministic=det, batch=1))
    return cfgs


def make_tensors(cfg, seed=0):
    dev = "cuda"
    dt = DTYPES[cfg.dtype]
    b, s = cfg.resolved_batch(), cfg.seqlen
    g = torch.Generator(device=dev).manual_seed(seed)
    mk = lambda *sh: torch.randn(*sh, device=dev, dtype=dt, generator=g)
    q = mk(b, s, cfg.nheads, HDIM)
    k = mk(b, s, cfg.nheads_kv, HDIM)
    v = mk(b, s, cfg.nheads_kv, HDIM)
    dout = mk(b, s, cfg.nheads, HDIM)
    t = dict(q=q, k=k, v=v, dout=dout)
    if cfg.varlen:
        from einops import rearrange
        if cfg.varlen_mixed:
            # Random lengths in [1, seqlen]; keeps the same batch count so the total
            # token budget is roughly half the uniform case, matching "mixed <= 8k".
            gcpu = torch.Generator().manual_seed(seed + 1)
            lens = torch.randint(1, s + 1, (b,), generator=gcpu).tolist()
            cu = torch.tensor([0] + list(itertools.accumulate(lens)), device=dev,
                              dtype=torch.int32)
            total = int(cu[-1])
            dt2 = DTYPES[cfg.dtype]
            g2 = torch.Generator(device=dev).manual_seed(seed + 2)
            mk2 = lambda *sh: torch.randn(*sh, device=dev, dtype=dt2, generator=g2)
            t["q"] = mk2(total, cfg.nheads, HDIM)
            t["k"] = mk2(total, cfg.nheads_kv, HDIM)
            t["v"] = mk2(total, cfg.nheads_kv, HDIM)
            t["dout"] = mk2(total, cfg.nheads, HDIM)
            t["cu_seqlens_q"] = cu
            t["cu_seqlens_k"] = cu
            t["max_seqlen_q"] = t["max_seqlen_k"] = max(lens)
            t["_mean_len"] = sum(lens) / len(lens)
        else:
            for n in ("q", "k", "v", "dout"):
                t[n] = rearrange(t[n], "b s h d -> (b s) h d").contiguous()
            t["cu_seqlens_q"] = torch.arange(b + 1, device=dev, dtype=torch.int32) * s
            t["cu_seqlens_k"] = t["cu_seqlens_q"]
            t["max_seqlen_q"] = t["max_seqlen_k"] = s
    return t


def forward(cfg, t):
    if cfg.varlen:
        out, lse, *_ = flash_attn_varlen_func(
            t["q"], t["k"], t["v"], cu_seqlens_q=t["cu_seqlens_q"], cu_seqlens_k=t["cu_seqlens_k"],
            max_seqlen_q=t["max_seqlen_q"], max_seqlen_k=t["max_seqlen_k"],
            causal=cfg.causal, window_size=cfg.window, return_lse=True)
    else:
        out, lse, *_ = flash_attn_func(t["q"], t["k"], t["v"], causal=cfg.causal,
                                       window_size=cfg.window, return_lse=True)
    return out, lse


def bwd_callable(cfg, t, out, lse, split_P_dS, warp_sync, env=None):
    kw = dict(causal=cfg.causal, window_size_left=cfg.window[0],
              window_size_right=cfg.window[1], deterministic=cfg.deterministic,
              split_P_dS=split_P_dS, warp_sync=warp_sync)
    if cfg.varlen:
        kw.update(cu_seqlens_q=t["cu_seqlens_q"], cu_seqlens_k=t["cu_seqlens_k"],
                  max_seqlen_q=t["max_seqlen_q"], max_seqlen_k=t["max_seqlen_k"])
    env = dict(env or {})
    def fn():
        os.environ.pop("FA_WARPSYNC_SITES", None)   # always the layout default
        os.environ.pop("FA_MMA_QK_FIRST", None)     # kernel default unless the arm pins it
        os.environ.update(env)
        return _flash_attn_bwd(t["q"], t["k"], t["v"], out, t["dout"], lse, **kw)[:3]
    return fn


def cfg_flops(cfg):
    """Attended-area FLOP count, x2.5 for the backward.

    `bench_utils.flops` ignores window_size whenever causal=True, which massively
    overcounts a causal *sliding-window* config -- it charges the full causal
    triangle instead of the banded region. Express causal+local as a pure window
    instead: causal means nothing to the right of the diagonal, i.e. right=0.
    (Speedups are time ratios and were never affected by this; only the TFLOP/s and
    MFU columns were.)
    """
    b, s = cfg.resolved_batch(), cfg.seqlen
    causal, window = cfg.causal, tuple(cfg.window)
    if causal and window != (None, None):
        causal, window = False, (window[0], 0)
    if cfg.varlen_mixed:
        # Charging batch * seqlen^2 would overcount by ~3x: the realized lengths are
        # uniform in [1, seqlen], and FLOPs go as len^2, so E[len^2] = s^2/3 rather
        # than s^2. Sum the actual per-sequence cost using the same seeded lengths
        # make_tensors() draws.
        gcpu = torch.Generator().manual_seed(1)   # seed=0 in make_tensors -> seed+1
        lens = torch.randint(1, s + 1, (b,), generator=gcpu).tolist()
        return sum(flops(1, cfg.nheads, L, L, HDIM, HDIM, causal=causal,
                         window_size=window) for L in lens) * BWD_FLOPS_MULT
    return BWD_FLOPS_MULT * flops(b, cfg.nheads, s, s, HDIM, HDIM,
                                  causal=causal, window_size=window)


# ------------------------------------------------------------------ measurement


def measure_config(cfg, rounds, warmup, rep, arm_timeout_s, verbose=True):
    """Returns dict: arm -> {'times': [s per round], 'valid': bool, 'note': str}."""
    t = make_tensors(cfg)
    out, lse = forward(cfg, t)
    fns, results = {}, {}

    ref = None
    for name, de, ws, expect_valid, env in ARMS:
        rec = {"times": [], "valid": True, "note": "", "expected_valid": expect_valid}
        if not expect_valid:
            # Arms marked invalid are not run in-process (a hang would take the sweep
            # with it); characterize them with `--probe-invalid`. None currently.
            rec.update(valid=False, note="known-invalid arm; probed out of process")
            results[name] = rec
            continue
        try:
            fn = bwd_callable(cfg, t, out, lse, de, ws, env)
            grads = fn()          # compile + one execution
            torch.cuda.synchronize()
            if not all(torch.isfinite(x).all().item() for x in grads):
                rec.update(valid=False, note="non-finite gradients")
            elif cfg.deterministic:
                if ref is None and name == "baseline":
                    ref = [x.clone() for x in grads]
                elif ref is not None:
                    if not all(torch.equal(a, b) for a, b in zip(ref, grads)):
                        md = max((a.float() - b.float()).abs().max().item()
                                 for a, b in zip(ref, grads))
                        rec.update(valid=False, note=f"not bit-exact vs baseline (max {md:.3g})")
            if rec["valid"]:
                fns[name] = fn
        except Exception as e:                      # compile failure, illegal access, ...
            rec.update(valid=False, note=f"{type(e).__name__}: {str(e)[:120]}")
        results[name] = rec
        if verbose and not rec["valid"]:
            print(f"      {name:9s} EXCLUDED: {rec['note']}", flush=True)

    # Interleaved rounds with a rotating start, so drift does not land on one arm.
    order = [n for n, *_ in ARMS if n in fns]
    for r in range(rounds):
        rot = order[r % len(order):] + order[: r % len(order)] if order else []
        for name in rot:
            ms = do_bench(fns[name], warmup=warmup, rep=rep)
            results[name]["times"].append(ms * 1e-3)
    return results


def run_sweep(cfgs, rounds, warmup, rep, arm_timeout_s, out_path):
    pk = peak_flops()
    dev = torch.cuda.get_device_name(0)
    rows = []
    t_start = time.time()
    thermal_soak(SOAK_SECONDS)
    for i, cfg in enumerate(cfgs, 1):
        print(f"[{i}/{len(cfgs)}] {cfg.label}", flush=True)
        try:
            res = measure_config(cfg, rounds, warmup, rep, arm_timeout_s)
        except Exception as e:
            print(f"      CONFIG FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        nf = cfg_flops(cfg)
        row = {"cfg": asdict(cfg), "label": cfg.label, "flops": nf, "arms": {}}
        base_med = None
        for name, rec in res.items():
            if rec["times"]:
                med = statistics.median(rec["times"])
                rec["median_s"] = med
                rec["tflops"] = nf / med * 1e-12
                rec["mfu"] = (nf / med / pk * 100) if pk else None
                if name == "baseline":
                    base_med = med
            row["arms"][name] = rec
        if base_med:
            for name, rec in row["arms"].items():
                if rec.get("median_s"):
                    rec["speedup"] = base_med / rec["median_s"]
                    # per-round paired speedups (same round index = same thermal state)
                    bt = row["arms"]["baseline"]["times"]
                    rec["paired"] = [b / x for b, x in zip(bt, rec["times"])]
        rows.append(row)
        summary = "  ".join(
            f"{n}={row['arms'][n].get('tflops', float('nan')):.0f}TF"
            f"({row['arms'][n].get('speedup', float('nan')):.3f}x)"
            for n in VALID_ARMS if n in row["arms"] and row["arms"][n].get("median_s"))
        print(f"      {summary}", flush=True)
        torch.cuda.empty_cache()

    payload = {
        "device": dev, "peak_flops": pk, "rounds": rounds, "warmup": warmup, "rep": rep,
        "torch": torch.__version__, "elapsed_s": time.time() - t_start,
        "clock_locked_mhz": os.environ.get("BENCH_LOCKED_MHZ"),
        "invalid_arm_probe": INVALID_PROBE,
        "rows": rows,
    }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"\nwrote {out_path}  ({len(rows)} configs, {payload['elapsed_s']/60:.1f} min)")
    return payload


# ------------------------------------------------------------------ reporting


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def paired_ci(per_round_geomeans, conf=0.95):
    """CI over rounds of the per-round geomean speedup. Reports timing
    repeatability across rounds, not sampling error over shapes."""
    n = len(per_round_geomeans)
    if n < 2:
        return (float("nan"), float("nan"))
    logs = [math.log(x) for x in per_round_geomeans]
    m = statistics.mean(logs)
    se = statistics.stdev(logs) / math.sqrt(n)
    tcrit = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
             8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96)
    return (math.exp(m - tcrit * se), math.exp(m + tcrit * se))


def report(payload, group_keys=("deterministic",), min_delta=0.02):
    rows = payload["rows"]
    pk = payload.get("peak_flops")
    # Re-derive FLOPs/throughput from the stored medians, so a fix to the FLOP
    # accounting applies to already-collected data without re-measuring.
    for r in rows:
        nf = cfg_flops(Config(**r["cfg"]))
        r["flops"] = nf
        for rec in r["arms"].values():
            if rec.get("median_s"):
                rec["tflops"] = nf / rec["median_s"] * 1e-12
                rec["mfu"] = (nf / rec["median_s"] / pk * 100) if pk else None
    print(f"\ndevice: {payload['device']}   peak {pk/1e12:.0f} TFLOP/s"
          if pk else f"\ndevice: {payload['device']}")
    lock = payload.get("clock_locked_mhz")
    print(f"rounds={payload['rounds']} warmup={payload['warmup']} rep={payload['rep']}  "
          f"clocks={'locked @ ' + lock + ' MHz' if lock else 'NOT LOCKED'}")
    print(f"BWD FLOPs = {BWD_FLOPS_MULT}x fwd count (repo convention)\n")

    # correctness first
    bad = [(r["label"], n, a["note"]) for r in rows for n, a in r["arms"].items()
           if not a["valid"]]
    by_arm = {}
    for label, n, note in bad:
        by_arm.setdefault(n, []).append((label, note))
    if by_arm:
        print("=" * 78)
        print("CORRECTNESS GATE")
        print("=" * 78)
        for n, items in by_arm.items():
            expect = next(a[3] for a in ARMS if a[0] == n)
            tag = "expected -- known-invalid arm" if not expect else "*** UNEXPECTED ***"
            print(f"  {n}: excluded in {len(items)}/{len(rows)} configs  [{tag}]")
            for label, note in items[:3]:
                print(f"      {label}: {note}")
            if len(items) > 3:
                print(f"      ... and {len(items)-3} more")
        print()

    for arm in VALID_ARMS:
        if arm == "baseline":
            continue
        print("=" * 78)
        print(f"ARM: {arm}   (vs baseline)")
        print("=" * 78)
        buckets = {}
        for r in rows:
            a = r["arms"].get(arm, {})
            if not a.get("paired"):
                continue
            key = tuple(r["cfg"][k] for k in group_keys)
            buckets.setdefault(key, []).append((r, a))
        for key, items in sorted(buckets.items()):
            sp = [a["speedup"] for _, a in items]
            nrounds = min(len(a["paired"]) for _, a in items)
            per_round = [geomean([a["paired"][i] for _, a in items]) for i in range(nrounds)]
            lo, hi = paired_ci(per_round)
            tw_num = sum(r["arms"]["baseline"]["median_s"] for r, _ in items)
            tw_den = sum(a["median_s"] for _, a in items)
            w = sum(1 for x in sp if x > 1 + min_delta)
            losses = sum(1 for x in sp if x < 1 - min_delta)
            neut = len(sp) - w - losses
            keystr = ", ".join(f"{k}={v}" for k, v in zip(group_keys, key))
            print(f"  {keystr:<24} cells={len(sp):>3}  geomean={geomean(sp):.3f}x "
                  f"[{lo:.3f}, {hi:.3f}]  weighted={tw_num/tw_den:.3f}x  "
                  f"min={min(sp):.3f}x  max={max(sp):.3f}x  W/N/L={w}/{neut}/{losses}")
        print()

    # per-config detail
    print("=" * 78)
    print("PER-CONFIG (TFLOP/s, speedup vs baseline)")
    print("=" * 78)
    hdr = f"{'config':<44}" + "".join(f"{a:>18}" for a in VALID_ARMS)
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: (r["cfg"]["deterministic"], r["cfg"]["causal"],
                                         r["cfg"]["seqlen"])):
        line = f"{r['label']:<44}"
        for a in VALID_ARMS:
            rec = r["arms"].get(a, {})
            if rec.get("median_s"):
                sp = rec.get("speedup", 1.0)
                line += f"{rec['tflops']:>10.0f} {sp:>6.3f}x"
            else:
                line += f"{'—':>18}"
        print(line)


def probe_arm(de, ws, det, seqlen=1024):
    """One-shot correctness/liveness probe for a single arm. Run as a subprocess so a
    deadlock shows up as a timeout instead of a wedged benchmark."""
    cfg = Config(seqlen=seqlen, nheads=8, nheads_kv=8, causal=False,
                 deterministic=bool(det), batch=2)
    t = make_tensors(cfg)
    out, lse = forward(cfg, t)
    print("PROBE_FWD_OK", flush=True)
    grads = bwd_callable(cfg, t, out, lse, bool(de), bool(ws))()
    torch.cuda.synchronize()
    finite = all(torch.isfinite(x).all().item() for x in grads)
    ref = bwd_callable(cfg, t, out, lse, False, False)()
    torch.cuda.synchronize()
    bitexact = all(torch.equal(a, b) for a, b in zip(ref, grads))
    print(f"PROBE_DONE finite={finite} bitexact={bitexact}", flush=True)
    return 0


def probe_invalid(timeout_s):
    """Characterize every arm marked invalid, out of process, under a timeout."""
    import subprocess

    verdicts = {}
    for name, de, ws, expect_valid, arm_env in ARMS:
        if expect_valid:
            continue
        cmd = [sys.executable, os.path.abspath(__file__), "--probe-arm",
               f"{int(de)},{int(ws)},1"]
        env = dict(os.environ, PYTHONWARNINGS="ignore",
                   FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC="1", **arm_env)
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                               cwd="/tmp", env=env)
            outp = p.stdout + p.stderr
            tail = outp.strip().splitlines()[-1][:160] if outp.strip() else "no output"
            if "PROBE_DONE" in outp:
                line = [ln for ln in outp.splitlines() if "PROBE_DONE" in ln][-1]
                verdicts[name] = ("COMPLETED", line.strip())
            elif "PROBE_FWD_OK" in outp:
                verdicts[name] = ("BACKWARD FAILED", tail)
            else:
                verdicts[name] = ("FAILED BEFORE BACKWARD", tail)
        except subprocess.TimeoutExpired as e:
            got_fwd = "PROBE_FWD_OK" in ((e.stdout or "") if isinstance(e.stdout, str)
                                         else (e.stdout or b"").decode(errors="replace"))
            verdicts[name] = ("HANG (deadlock)",
                              f"no completion in {timeout_s}s; forward "
                              f"{'reached' if got_fwd else 'not confirmed'}")
        verdicts[name] = verdicts[name] + (round(time.time() - t0, 1),)
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["primary", "secondary", "all", "smoke", "repro"],
                    default="primary")
    ap.add_argument("--rounds", type=int, default=5)
    # NB: do_bench's warmup/rep are MILLISECONDS of wall time, not iteration counts.
    # The repo default (5/10) gives long-seqlen cells only one or two timed
    # iterations, which is far too few -- pass something larger for those.
    ap.add_argument("--warmup", type=int, default=5,
                    help="do_bench warmup in MILLISECONDS (repo default 5)")
    ap.add_argument("--rep", type=int, default=10,
                    help="do_bench rep window in MILLISECONDS (repo default 10); "
                         "use 300+ for stable long-seqlen numbers")
    ap.add_argument("--arm-timeout", type=int, default=300)
    ap.add_argument("--soak", type=int, default=30,
                    help="seconds of GEMM load before measuring, to reach steady-state "
                         "clocks (clock locking is unavailable in this container)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="skip measurement, report an existing json")
    ap.add_argument("--probe-arm", default=None,
                    help="internal: 'de,ws,det' -- run one arm once and exit")
    ap.add_argument("--probe-invalid", action="store_true",
                    help="characterize the known-invalid arms out of process")
    ap.add_argument("--probe-timeout", type=int, default=420)
    ap.add_argument("--group-by", default="deterministic",
                    help="comma-separated cfg keys to bucket the summary by")
    args = ap.parse_args()

    global SOAK_SECONDS
    SOAK_SECONDS = args.soak

    if args.probe_arm:
        de, ws, det = (int(x) for x in args.probe_arm.split(","))
        return probe_arm(de, ws, det)

    if args.probe_invalid:
        v = probe_invalid(args.probe_timeout)
        print("\n" + "=" * 78)
        print("KNOWN-INVALID ARM PROBE (out of process, under timeout)")
        print("=" * 78)
        for name, (verdict, detail, secs) in v.items():
            print(f"  {name:10s} {verdict:<22} {secs:>6.1f}s   {detail}")
        return 0

    if args.report:
        with open(args.report) as f:
            report(json.load(f), group_keys=tuple(args.group_by.split(",")))
        return 0

    if args.sweep == "repro":
        cfgs = build_repro_sweep()
    else:
        cfgs = build_sweep(args.sweep) if args.sweep != "smoke" else [
            Config(seqlen=4096, nheads=32, nheads_kv=32, causal=c, deterministic=d)
            for c in (False, True) for d in (False, True)
        ]
    print(f"{len(cfgs)} configs x {len(ARMS)} arms x {args.rounds} rounds")
    payload = run_sweep(cfgs, args.rounds, args.warmup, args.rep, args.arm_timeout, args.out)
    report(payload, group_keys=tuple(args.group_by.split(",")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
