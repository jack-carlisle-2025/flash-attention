# Copyright (c) 2025, Tri Dao.
"""Race-condition audit for the hdim-64 SM100 backward `split_P_dS` / `warp_sync`
optimizations.

  1. **TMEM dealiasing** (`split_P_dS`) -- P moves out of S, dS moves out of dP,
     into the spare columns [384, 512) that the hdim-64 1-CTA backward never used.
     The two CTA-wide barriers that ordered the P-over-S and dS-over-dP overwrites
     go with the alias, S is released right after it is loaded, and the MMA warp
     issues QK_{t+1} before it waits for PV_t.
  2. **Per-warp signalling** (`warp_sync`) -- at every site where the compute
     warps signal a pipeline mbarrier, the CTA-wide
     `compute_sync_barrier.arrive_and_wait()` is replaced by `cute.arch.sync_warp()`,
     on the argument that each of those mbarriers already expects one arrival
     *per compute warp*. On the dealiased layout that is every compute barrier in
     the main loop; on the aliased layout the two alias guards are not signalling
     sites and keep the CTA-wide barrier.

Both knobs are in the JIT cache key, and `split_P_dS=False, warp_sync=False`
reproduces the original control flow exactly. That is what makes a differential
test possible.

Layers, weakest assumption first:

  * `TestStaticInvariants`  -- no GPU. Proves the dealiasing introduces no new
    TMEM overlap and that every barrier weakened to `sync_warp` sits in front of
    an 8-arrival (== one per compute warp) mbarrier. These are the claims that
    make the change correct *by construction*; if one breaks, no amount of
    passing execution matters.
  * `TestDifferentialBitExact` -- GPU. `deterministic=True` makes the backward
    bitwise reproducible, so *any* bit of difference is a defect. Compares
    split vs baseline, and split vs itself over many repeats.
  * `TestTimingPerturbation` -- GPU. Same oracle, moved interleavings: SM
    contention from a background GEMM stream, an occupancy sweep, and
    split/baseline launches interleaved so each inherits the other's L2 and
    clock state.
  * `TestLiveness` -- GPU. The removed trailing `sync_object_full.arrive` and the
    new `producer_phase_S` toggle are hang risks. Runs the kernel in a
    subprocess under a hard timeout (an in-process hang would block
    `cudaDeviceSynchronize` and take the session with it), including
    `main_loop_iters == 0`.

Sensitivity of the dynamic layers is *measured*, not assumed: see
`agent_space/race_hd64_verify.py mutate`, which re-runs
`TestDifferentialBitExact` against a set of deliberately sabotaged kernels and
reports which races the suite actually catches -- plus a perturbation control and
an isolation variant that separates the two optimizations. Read that output
before trusting a green run here; `AI/RACE_AUDIT_HD64_SPLIT_PDS.md` records the
known limits.

Run:
    pytest tests/cute/test_hd64_split_pds_race.py -x -q            # from OUTSIDE the repo root
    RACE_SOAK=1 pytest tests/cute/test_hd64_split_pds_race.py -q   # long soak
"""

import itertools
import os
import sys
import threading

import pytest
import torch

from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd


# Long-soak knob. The defaults are sized for a pre-merge gate (~minutes); the
# soak multiplies repeat counts by 20 for an overnight run.
SOAK = os.getenv("RACE_SOAK", "0") == "1"
REPEATS = 400 if SOAK else 20
CONTENTION_REPEATS = 200 if SOAK else 10

_CC = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
IS_SM100 = _CC[0] == 10
requires_sm100 = pytest.mark.skipif(
    not IS_SM100, reason=f"split_P_dS is SM100/SM110 only, got sm_{_CC[0]}{_CC[1]}"
)


# --------------------------------------------------------------------------
# Layer 0: static invariants (no GPU)
# --------------------------------------------------------------------------

# Every TMEM accumulator the hdim-64 1-CTA backward addresses, as
# (name, offset attribute, width in fp32 columns). P and dS are 16-bit values
# packed two-per-fp32-column over `tile_m`, hence `tile_m // 2`.
def _tmem_regions(k):
    return [
        ("S", k.tmem_S_offset, k.tile_n),
        ("dV", k.tmem_dV_offset, k.tile_hdimv),
        ("dP", k.tmem_dP_offset, k.tile_m),
        ("dQ", k.tmem_dQ_offset, k.tile_hdim // (2 if k.use_2cta_instrs else 1)),
        ("dK", k.tmem_dK_offset, k.tile_hdim),
        ("P", k.tmem_P_offset, k.tile_m // 2),
        ("dS", k.tmem_dS_offset, k.tile_m // 2),
    ]


def _alias_pairs(k):
    """Set of frozenset({a, b}) for every pair of TMEM regions that overlap."""
    out = set()
    for (n1, s1, c1), (n2, s2, c2) in itertools.combinations(_tmem_regions(k), 2):
        if min(s1 + c1, s2 + c2) > max(s1, s2):
            out.add(frozenset((n1, n2)))
    return out


def _high_water(k):
    return max(s + c for _, s, c in _tmem_regions(k))


def _kernel(split_P_dS, **kw):
    cfg = dict(head_dim=64, head_dim_v=64, tile_m=128, tile_n=128, use_2cta_instrs=False)
    cfg.update(kw)
    k = FlashAttentionBackwardSm100(split_P_dS=split_P_dS, **cfg)
    k._setup_attributes()
    return k


# The parameter axes that reach the SM100 backward and could plausibly change the
# TMEM budget or the warp geometry. `(head_dim, head_dim_v, use_2cta_instrs)` are
# bound together because the kernel rejects some pairings outright (hdim 192
# requires 2-CTA), and we want the *reachable* space, not the cartesian product.
_SHAPES = [
    (64, 64, False),
    (64, 64, True),
    (64, 32, False),
    (32, 64, False),
    (96, 96, False),
    (128, 128, False),
    (128, 128, True),
    (192, 128, True),
]
_STATIC_CONFIGS = [
    dict(head_dim=hd, head_dim_v=hdv, use_2cta_instrs=two_cta, is_causal=c, is_local=lo,
         deterministic=det, qhead_per_kvhead=gqa)
    for hd, hdv, two_cta in _SHAPES
    for c in (False, True)
    for lo in (False, True)
    for det in (False, True)
    for gqa in (1, 4)
]


def _kernel_or_skip(split_P_dS, **cfg):
    """Build a kernel, skipping configs the kernel rejects for reasons unrelated
    to split_P_dS (e.g. tile-size/2-CTA pairings). Only the split_P_dS assertion
    itself is allowed to propagate."""
    try:
        return _kernel(split_P_dS, **cfg)
    except AssertionError as e:
        if "split_P_dS" in str(e):
            raise
        pytest.skip(f"config unreachable: {e}")


class TestStaticInvariants:
    """Source-level facts. These are the reason the change is correct at all."""

    def test_dealiasing_introduces_no_new_overlap(self):
        """The core safety property of optimization (1).

        A dealiasing change is only safe if the set of overlapping TMEM region
        pairs *shrinks*. Anything newly overlapping would be a race that no
        amount of barrier reasoning can fix.
        """
        base = _alias_pairs(_kernel(False))
        split = _alias_pairs(_kernel(True))
        new = split - base
        assert not new, f"split_P_dS introduces new TMEM aliasing: {[set(p) for p in new]}"
        # And specifically: the three pairs the PR claims to remove are gone.
        assert frozenset(("S", "P")) in base and frozenset(("S", "P")) not in split
        assert frozenset(("dP", "dS")) in base and frozenset(("dP", "dS")) not in split
        assert frozenset(("dQ", "dS")) in base and frozenset(("dQ", "dS")) not in split
        # dP x dQ is pre-existing and deliberately untouched.
        assert frozenset(("dP", "dQ")) in split

    def test_P_and_dS_are_disjoint_from_every_other_region(self):
        k = _kernel(True)
        regions = _tmem_regions(k)
        by_name = {n: (s, c) for n, s, c in regions}
        for moved in ("P", "dS"):
            ms, mc = by_name[moved]
            for n, s, c in regions:
                if n == moved:
                    continue
                overlap = min(ms + mc, s + c) - max(ms, s)
                assert overlap <= 0, (
                    f"{moved} [{ms},{ms + mc}) overlaps {n} [{s},{s + c}) by {overlap} cols"
                )

    def test_tmem_high_water_within_hardware_limit(self):
        """split_P_dS spends the TMEM budget exactly to the limit -- zero slack.

        This is a real fragility of the design, not a bug: any future config that
        widens a region while eligible would silently overflow, so pin it.
        """
        k = _kernel(True)
        hw = _high_water(k)
        assert hw <= k.tmem_alloc_cols, f"TMEM overflow: {hw} > {k.tmem_alloc_cols}"
        assert hw == k.tmem_alloc_cols == 512, (
            f"expected the eligible config to fill TMEM exactly; got {hw}/{k.tmem_alloc_cols}"
        )

    @pytest.mark.parametrize("cfg", _STATIC_CONFIGS, ids=lambda c: "_".join(map(str, c.values())))
    def test_eligibility_gate_never_overflows_tmem(self, cfg):
        """Auto-on must imply it fits, and must imply 1-CTA 128x128 hdim64."""
        k = _kernel_or_skip(None, **cfg)
        if not k.split_P_dS:
            return
        assert _high_water(k) <= k.tmem_alloc_cols
        assert not k.use_2cta_instrs and k.tile_m == 128 and k.tile_n == 128
        assert k.tile_hdim == 64 and k.tile_hdimv == 64
        assert not _alias_pairs(k) - _alias_pairs(_kernel(False, **cfg))
        assert k.P_stage == 1

    @pytest.mark.parametrize("cfg", _STATIC_CONFIGS, ids=lambda c: "_".join(map(str, c.values())))
    def test_forcing_split_on_ineligible_config_is_rejected(self, cfg):
        """A forced `split_P_dS=True` on an ineligible config must assert, not
        silently produce an overlapping or out-of-range TMEM map. Eligibility is
        the shape gate, not the default (the default is also off for deterministic
        runs, where forcing it on is allowed)."""
        k = _kernel_or_skip(None, **cfg)
        eligible = (not k.use_2cta_instrs and k.tile_m == 128 and k.tile_n == 128
                    and k.tile_hdim == 64 and k.tile_hdimv == 64)
        if eligible:
            _kernel(True, **cfg)  # must construct
            return
        with pytest.raises(AssertionError):
            _kernel(True, **cfg)

    @pytest.mark.parametrize("cfg", _STATIC_CONFIGS, ids=lambda c: "_".join(map(str, c.values())))
    def test_default_policy(self, cfg):
        """The shipped default: both knobs on whenever the shape is eligible, with no
        exception for deterministic causal. That case was carved out while the two
        layouts measured within noise of each other there; the 2026-09-03
        remeasurement (blog/hd64_bwd_barriers) puts the dealiased layout 1.050x over
        baseline on those cells against 1.012-1.018x for the aliased one, worst cell
        1.003x, so the carve-out was retired."""
        k = _kernel_or_skip(None, **cfg)
        eligible = (not k.use_2cta_instrs and k.tile_m == 128 and k.tile_n == 128
                    and k.tile_hdim == 64 and k.tile_hdimv == 64)
        assert k.warp_sync == eligible
        assert k.split_P_dS == eligible

    def test_weakened_barriers_front_full_warp_arrival_mbarriers(self):
        """The load-bearing premise of optimization (2).

        `sync_warp` is only a legal substitute for a CTA-wide barrier if the
        mbarrier being signalled behind it already joins all compute warps --
        i.e. its arrival count equals the number of compute warps, with exactly
        one arrival per warp (`elect_one`). If any of these counts ever becomes
        1 (single-thread signalling), the `sync_warp` sites become races.

        The four affected mbarriers and their cooperative groups:
          pipeline_S_P  consumer -> len(compute_warp_ids) * cta_group_size  (:1201)
          pipeline_P    producer -> len(compute_warp_ids) * cta_group_size  (:1239)
          pipeline_dS   producer -> len(compute_warp_ids) * cta_group_size  (:1239)
          pipeline_LSE / pipeline_dPsum consumer -> len(compute_warp_ids) * 1  (:1273)
        """
        k = _kernel(True)
        n_warps = len(k.compute_warp_ids)
        assert n_warps == 8, n_warps
        assert k.cta_group_size == 1, "split_P_dS must be 1-CTA; 2-CTA changes every count here"
        for name, count in [
            ("pipeline_S_P.consumer", n_warps * k.cta_group_size),
            ("pipeline_P.producer", n_warps * k.cta_group_size),
            ("pipeline_dS.producer", n_warps * k.cta_group_size),
            ("pipeline_LSE/dPsum.consumer", n_warps * 1),
        ]:
            assert count == n_warps, f"{name} expects {count} arrivals, not one per warp"
        # The named barrier that was removed spanned exactly these warps, so the
        # mbarrier join is the same population -- not a subset.
        assert k.compute_sync_barrier.num_threads == n_warps * 32

    def test_dedicated_P_pipeline_exists_only_when_split(self):
        assert _kernel(True).P_stage == 1
        assert _kernel(False).P_stage == 0

    def test_pipeline_primitives_still_elect_one_thread_per_warp(self):
        """Guard an assumption about `nvidia-cutlass-dsl`, not about this repo.

        The `sync_warp` sites are only safe because each arrive that follows them
        lands on the mbarrier exactly once per warp. Two different mechanisms
        provide that, and both must keep holding:

          * `PipelineAsyncUmma.producer_commit` / `PipelineUmmaAsync.consumer_release`
            are unguarded arrives -- the kernel wraps them in `elect_one` itself.
          * `PipelineTmaAsync.consumer_release` (LSE, dPsum) elects internally via
            `is_signaling_thread`, which for a 1x1x1x1 cta_layout_vmnk reduces to
            `tidx % 32 == 0`. The kernel does *not* wrap these, so if a future DSL
            release drops that guard, all 256 compute threads would arrive on an
            8-arrival barrier and the pipeline would run ahead.

        Also: `producer_acquire` must stay a pure wait. The kernel calls it from
        all 256 compute threads without electing, which is only legal if it never
        arrives.
        """
        import inspect as _i

        import cutlass.pipeline as cp

        assert "is_signaling_thread" in _i.getsource(cp.PipelineTmaAsync.consumer_release), (
            "PipelineTmaAsync.consumer_release no longer self-elects one thread per warp; "
            "the sync_warp before pipeline_dPsum/LSE consumer_release is now insufficient"
        )
        for cls in (cp.PipelineAsyncUmma, cp.PipelineUmmaAsync):
            src = _i.getsource(cls.producer_acquire)
            assert "arrive" not in src, (
                f"{cls.__name__}.producer_acquire now arrives; the kernel calls it from all "
                "256 compute threads on an 8-arrival barrier"
            )

    def test_source_tripwires(self):
        """Guard the *shape* of the weakened sites.

        Textual tripwires cannot prove correctness. What they do is fail loudly on
        the two edits that would silently turn this design into a race: dropping
        an `elect_one`/fence around a per-warp arrive, or moving the P-slot
        acquire after the first P store.
        """
        import inspect as _i

        src = open(_i.getsourcefile(FlashAttentionBackwardSm100)).read()
        lines = src.splitlines()

        def line_of(needle, start=0):
            for i in range(start, len(lines)):
                if needle in lines[i]:
                    return i
            raise AssertionError(f"tripwire lost its anchor: {needle!r} not found")

        def window(i, n=8):
            return "\n".join(lines[i : i + n])

        # (a) The P-slot WAR guard precedes the first P TMEM store.
        acq = line_of("pipeline_P.producer_acquire(producer_state_P)")
        store = line_of("tStP_r2t[None, stage, None, None]", acq)
        assert acq < store, "P producer_acquire must precede the first P TMEM store"

        # (b) Early S release: fenced, warp-synced, and elected. The window spans
        #     the warp_sync / CTA-barrier if-else.
        i = line_of("# S is in registers: release it now, before the softmax")
        w = window(i, 11)
        assert "fence_view_async_tmem_load" in w, "early S release lost its tmem-load fence"
        assert "cute.arch.sync_warp()" in w, "early S release lost its sync_warp"
        assert "elect_one" in w, "early S release lost its elect_one"
        assert "pipeline_S_P.consumer_release" in w

        # (c) P commit: fenced, warp-synced, elected.
        i = line_of("# The P (or S_P) and LSE mbarriers expect one arrival per compute warp")
        w = window(i, 10)
        assert "cute.arch.sync_warp()" in w and "elect_one" in w
        assert "pipeline_P.producer_commit" in w
        assert "fence_view_async_tmem_store" in "\n".join(lines[i - 4 : i]), (
            "P commit lost its preceding tmem-store fence"
        )

        # (d) dS / dPsum site: warp-synced; dS commit explicitly elected, dPsum
        #     release relies on the DSL's internal election (see the test above).
        i = line_of("# The dS and dPsum mbarriers expect one arrival per compute warp")
        w = window(i, 18)
        assert "cute.arch.sync_warp()" in w
        assert "pipeline_dPsum.consumer_release" in w
        assert "elect_one" in w and "pipeline_dS.producer_commit" in w
        assert "fence_view_async_shared" in "\n".join(lines[i - 3 : i]), (
            "dS site lost its shared-memory fence"
        )

        # (e) Every surviving `compute_sync_barrier.arrive_and_wait()` must sit behind
        #     a `warp_sync`/`split_P_dS` guard. If one leaks onto the shipped path the
        #     performance claim is wrong; if a *needed* one was deleted, layers 1-3 are
        #     what catch it.
        for n, line in enumerate(lines):
            if "compute_sync_barrier.arrive_and_wait()" not in line:
                continue
            guard = "\n".join(lines[max(0, n - 6) : n])
            assert any(t in guard for t in ("self.warp_sync", "not self.split_P_dS", "else:")), (
                f"compute_sync_barrier at line {n + 1} is not gated off the shipped path"
            )

        # (f) The two alias guards of the aliased layout are cross-warp hazards (warp
        #     w's P/dS columns sit under warp w+4's S/dP lanes) and must stay CTA-wide
        #     barriers: `warp_sync` must not be able to reach them.
        for anchor in ("# P overwrites S, and warp w's P columns", "# dS overwrites dP,"):
            i = line_of(anchor)
            w = window(i, 4)
            assert "compute_sync_barrier.arrive_and_wait()" in w, f"alias guard lost: {anchor}"
            assert "sync_warp" not in w and "self.warp_sync" not in w, (
                f"alias guard weakened to per-warp: {anchor}"
            )


# --------------------------------------------------------------------------
# Shared GPU fixtures / helpers
# --------------------------------------------------------------------------

# Configs chosen to move the things a race in this change would depend on:
#   * main_loop_iters (== #Q blocks - 1): 0 exercises the prologue/epilogue
#     alone, which is where the removed trailing `sync_object_full.arrive` lives.
#   * iteration parity, because producer_phase_S toggles once per QK.
#   * tiles per CTA, so barrier phases carry across tile boundaries.
#   * unaligned seqlens, so the masked prologue/epilogue blocks run.
DENSE_CONFIGS = [
    # (b, sq, sk, h, hkv, causal, local, softcap, dtype_str) -- comment: why
    (4, 128, 128, 4, 4, False, False, 0.0, "bf16"),    # main_loop_iters == 0
    (4, 129, 129, 4, 4, False, False, 0.0, "bf16"),    # + ragged tail
    (2, 256, 256, 4, 4, False, False, 0.0, "bf16"),    # 1 iter (odd parity)
    (2, 384, 384, 4, 4, False, False, 0.0, "bf16"),    # 2 iters (even parity)
    (2, 512, 512, 8, 8, True, False, 0.0, "bf16"),     # causal: skipped blocks
    (2, 1024, 1024, 8, 2, False, False, 0.0, "bf16"),  # GQA 4x
    (2, 1024, 1024, 8, 1, True, False, 0.0, "bf16"),   # MQA + causal
    (1, 2048, 2048, 4, 4, False, True, 0.0, "bf16"),   # sliding window
    (1, 2048, 2048, 4, 4, True, True, 0.0, "bf16"),    # causal + window
    (1, 1000, 3000, 4, 4, False, False, 15.0, "bf16"), # sq != sk, softcap
    (1, 3000, 1000, 4, 4, True, False, 15.0, "bf16"),  # sq > sk, causal
    (2, 1024, 1024, 4, 4, False, False, 0.0, "fp16"),  # fp16
    (1, 4224, 4224, 2, 2, True, False, 0.0, "bf16"),   # many tiles per CTA
    (1, 8192, 8192, 1, 1, False, False, 0.0, "bf16"),  # long, low occupancy
    (8, 512, 512, 16, 4, True, False, 0.0, "bf16"),    # high occupancy, GQA
]

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _cfg_id(c):
    b, sq, sk, h, hkv, causal, local, softcap, dt = c
    return (
        f"b{b}_sq{sq}_sk{sk}_h{h}x{hkv}_{dt}"
        f"{'_causal' if causal else ''}{'_local' if local else ''}"
        f"{'_softcap' if softcap else ''}"
    )


def _make_inputs(cfg, seed, device="cuda"):
    b, sq, sk, h, hkv, causal, local, softcap, dt = cfg
    dtype = _DTYPES[dt]
    g = torch.Generator(device=device).manual_seed(seed)
    d = 64
    mk = lambda *s: torch.randn(*s, device=device, dtype=dtype, generator=g)
    return dict(
        q=mk(b, sq, h, d), k=mk(b, sk, hkv, d), v=mk(b, sk, hkv, d), dout=mk(b, sq, h, d),
        causal=causal,
        window_size=(256, 256) if local else (None, None),
        softcap=softcap,
    )


def _forward(inp):
    out, lse, *_ = flash_attn_func(
        inp["q"], inp["k"], inp["v"],
        causal=inp["causal"],
        window_size=inp["window_size"],
        softcap=inp["softcap"],
        return_lse=True,
    )
    return out, lse


def _backward(inp, out, lse, split_P_dS, deterministic=True):
    dq, dk, dv = _flash_attn_bwd(
        inp["q"], inp["k"], inp["v"], out, inp["dout"], lse,
        causal=inp["causal"],
        window_size_left=inp["window_size"][0],
        window_size_right=inp["window_size"][1],
        softcap=inp["softcap"],
        deterministic=deterministic,
        split_P_dS=split_P_dS,
    )[:3]
    return dq, dk, dv


def _assert_bitwise(a, b, label, cfg_id):
    for name, x, y in zip(("dq", "dk", "dv"), a, b):
        if torch.equal(x, y):
            continue
        diff = (x.float() - y.float()).abs()
        n_bad = int((diff > 0).sum())
        idx = int(diff.argmax())
        raise AssertionError(
            f"{label} [{cfg_id}]: {name} differs in {n_bad}/{x.numel()} elements; "
            f"max |delta|={diff.max().item():.6g} at flat index {idx} "
            f"({x.flatten()[idx].item()!r} vs {y.flatten()[idx].item()!r}). "
            f"deterministic=True makes this kernel bitwise reproducible, so any "
            f"difference is a defect, not numerical noise."
        )


# --------------------------------------------------------------------------
# Layer 1: differential bit-exactness (the primary oracle)
# --------------------------------------------------------------------------


@requires_sm100
class TestDifferentialBitExact:
    """`deterministic=True` removes atomic-order nondeterminism from dQ
    accumulation, so the backward is a pure function of its inputs. Both the
    split and baseline paths must therefore be bitwise identical -- to each
    other and to themselves. A race in the P/dS/S TMEM handshake corrupts
    values, so it shows up here as a bit difference."""

    @pytest.mark.parametrize("cfg", DENSE_CONFIGS, ids=_cfg_id)
    def test_split_matches_baseline(self, cfg):
        inp = _make_inputs(cfg, seed=1234)
        out, lse = _forward(inp)
        base = _backward(inp, out, lse, split_P_dS=False)
        split = _backward(inp, out, lse, split_P_dS=True)
        _assert_bitwise(base, split, "split_P_dS=True vs False", _cfg_id(cfg))

    @pytest.mark.parametrize("cfg", DENSE_CONFIGS, ids=_cfg_id)
    def test_split_is_self_consistent(self, cfg):
        """Repeat the split path. Catches an intermittent race that happened to
        agree with baseline on the single comparison above."""
        inp = _make_inputs(cfg, seed=99)
        out, lse = _forward(inp)
        ref = _backward(inp, out, lse, split_P_dS=True)
        for i in range(REPEATS):
            got = _backward(inp, out, lse, split_P_dS=True)
            _assert_bitwise(ref, got, f"split self-consistency iter {i}", _cfg_id(cfg))

    @pytest.mark.parametrize("varlen_seed", [0, 1, 2])
    def test_varlen_split_matches_baseline(self, varlen_seed):
        """Varlen changes the tile schedule and the number of loop iterations per
        CTA, which is exactly what the removed trailing arrive is sensitive to."""
        torch.manual_seed(varlen_seed)
        d, h, hkv = 64, 4, 4
        lens_q = [1, 128, 129, 255, 511, 1024, 3]
        lens_k = [1, 200, 129, 128, 700, 1024, 64]
        cu_q = torch.tensor([0] + list(itertools.accumulate(lens_q)), device="cuda",
                            dtype=torch.int32)
        cu_k = torch.tensor([0] + list(itertools.accumulate(lens_k)), device="cuda",
                            dtype=torch.int32)
        tq, tk = sum(lens_q), sum(lens_k)
        mk = lambda n, nh: torch.randn(n, nh, d, device="cuda", dtype=torch.bfloat16)
        q, k, v, dout = mk(tq, h), mk(tk, hkv), mk(tk, hkv), mk(tq, h)
        from flash_attn.cute.interface import flash_attn_varlen_func

        out, lse, *_ = flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k), return_lse=True,
        )
        res = {}
        for flag in (False, True):
            res[flag] = _flash_attn_bwd(
                q, k, v, out, dout, lse, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=max(lens_q), max_seqlen_k=max(lens_k),
                deterministic=True, split_P_dS=flag,
            )[:3]
        _assert_bitwise(res[False], res[True], "varlen split vs baseline", f"seed{varlen_seed}")

    @pytest.mark.parametrize("cfg", DENSE_CONFIGS[:6], ids=_cfg_id)
    def test_nondeterministic_mode_is_bounded(self, cfg):
        """`deterministic=False` uses atomic dQ accumulation, so run-to-run bit
        differences are expected and are *not* evidence of a race. Assert only
        what must still hold: finite values, and agreement with the deterministic
        result to within float32 accumulation-order error. Bit-exactness is
        deliberately not asserted here -- conflating atomic reordering with a
        race is the easiest way to get a false positive."""
        inp = _make_inputs(cfg, seed=7)
        out, lse = _forward(inp)
        det = _backward(inp, out, lse, split_P_dS=True, deterministic=True)
        for _ in range(3):
            nd = _backward(inp, out, lse, split_P_dS=True, deterministic=False)
            for name, a, b in zip(("dq", "dk", "dv"), det, nd):
                assert torch.isfinite(b).all(), f"{name} has non-finite values [{_cfg_id(cfg)}]"
                scale = a.float().abs().max().clamp(min=1e-6)
                rel = (a.float() - b.float()).abs().max() / scale
                assert rel < 2e-2, f"{name} rel diff {rel.item():.4g} [{_cfg_id(cfg)}]"


# --------------------------------------------------------------------------
# Layer 2: timing perturbation
# --------------------------------------------------------------------------


class _Contender:
    """Background GPU load on a separate stream, to perturb warp scheduling and
    SM residency without touching the kernel's codegen."""

    def __init__(self, size=4096):
        self.stop = threading.Event()
        self.size = size
        self.thread = None

    def _run(self):
        s = torch.cuda.Stream()
        a = torch.randn(self.size, self.size, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(self.size, self.size, device="cuda", dtype=torch.bfloat16)
        with torch.cuda.stream(s):
            while not self.stop.is_set():
                for _ in range(8):
                    a @ b
        s.synchronize()

    def __enter__(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=60)
        torch.cuda.synchronize()


@requires_sm100
class TestTimingPerturbation:
    """A race that never loses the interleaving never fails. These tests keep the
    oracle and change only the timing: SM contention, occupancy, and L2 state.
    Per AI/DEBUG_METHODOLOGY.md, repeated runs of unchanged source reuse the same
    cubin, so they sample timing rather than codegen -- which is precisely what
    is wanted here."""

    @pytest.mark.parametrize("cfg", DENSE_CONFIGS, ids=_cfg_id)
    def test_bitexact_under_sm_contention(self, cfg):
        inp = _make_inputs(cfg, seed=555)
        out, lse = _forward(inp)
        ref = _backward(inp, out, lse, split_P_dS=False)
        with _Contender():
            for i in range(CONTENTION_REPEATS):
                got = _backward(inp, out, lse, split_P_dS=True)
                _assert_bitwise(ref, got, f"under contention iter {i}", _cfg_id(cfg))

    def test_bitexact_across_occupancy_sweep(self):
        """Sweep batch*heads so CTAs-per-SM, the tail wave, and the persistent
        scheduler's tile-to-CTA mapping all change."""
        for b, h in [(1, 1), (1, 3), (2, 5), (3, 7), (5, 11), (8, 16), (17, 2)]:
            cfg = (b, 1024, 1024, h, h, False, False, 0.0, "bf16")
            inp = _make_inputs(cfg, seed=31337 + b * 100 + h)
            out, lse = _forward(inp)
            base = _backward(inp, out, lse, split_P_dS=False)
            for _ in range(3):
                split = _backward(inp, out, lse, split_P_dS=True)
                _assert_bitwise(base, split, "occupancy sweep", _cfg_id(cfg))

    def test_bitexact_with_interleaved_launches(self):
        """Interleave the two variants back to back so each launch inherits the
        other's L2 and clock state, rather than running two clean batches."""
        cfg = (2, 2048, 2048, 8, 8, True, False, 0.0, "bf16")
        inp = _make_inputs(cfg, seed=4242)
        out, lse = _forward(inp)
        ref = _backward(inp, out, lse, split_P_dS=False)
        for i in range(REPEATS):
            flag = bool(i % 2)
            got = _backward(inp, out, lse, split_P_dS=flag)
            _assert_bitwise(ref, got, f"interleaved iter {i} (split={flag})", _cfg_id(cfg))


# --------------------------------------------------------------------------
# Layer 3: liveness
# --------------------------------------------------------------------------


@requires_sm100
class TestLiveness:
    """The split path removes the trailing `pipeline_S_P.sync_object_full.arrive`
    and adds a separate `producer_phase_S` toggle. An arrive/wait imbalance shows
    up as a hang, not as wrong numbers, so it needs its own oracle: bounded
    completion.

    A hang inside this process would block `cudaDeviceSynchronize` forever and
    take the whole test session with it, so the kernel runs in a subprocess under
    a hard timeout. `main_loop_iters == 0` is included because that is the path
    where the removed arrive used to be the only one.
    """

    WATCHDOG_SECONDS = 600

    @pytest.mark.parametrize(
        "seqlen_q,seqlen_k,causal,why",
        [
            (128, 128, False, "main_loop_iters == 0"),
            (128, 8192, False, "0 iters, many KV tiles"),
            (8192, 128, True, "many iters, one KV tile"),
            (16384, 16384, True, "long causal, many tiles per CTA"),
            (129, 129, False, "0 iters + ragged tail"),
            (257, 257, True, "odd iteration parity"),
        ],
        ids=lambda v: str(v).replace(" ", ""),
    )
    def test_completes_within_watchdog(self, seqlen_q, seqlen_k, causal, why):
        import subprocess

        workload = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "agent_space", "race_hd64_workload.py",
        )
        assert os.path.exists(workload), workload
        # Run each variant with the same inputs and require bitwise agreement, so
        # this doubles as a differential check on the shapes most likely to
        # unbalance the S handshake.
        env = dict(os.environ, PYTHONWARNINGS="ignore")
        env.pop("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", None)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ref = os.path.join(tmp, "ref.pt")
            common = [
                sys.executable, workload, "--seqlen", str(max(seqlen_q, seqlen_k)),
                "--batch", "1", "--heads", "1", "--kvheads", "1", "--iters", "3",
            ] + (["--causal"] if causal else [])
            for stage, extra in [("baseline", ["--split", "0", "--save-reference", ref]),
                                 ("split", ["--split", "1", "--reference", ref])]:
                try:
                    p = subprocess.run(common + extra, cwd=tmp, env=env,
                                       capture_output=True, text=True,
                                       timeout=self.WATCHDOG_SECONDS)
                except subprocess.TimeoutExpired:
                    pytest.fail(
                        f"HANG: {stage} did not finish in {self.WATCHDOG_SECONDS}s "
                        f"(sq={seqlen_q} sk={seqlen_k} causal={causal}: {why}). "
                        f"An arrive/wait imbalance in the S/P handshake looks exactly "
                        f"like this."
                    )
                assert "WORKLOAD OK" in p.stdout, (
                    f"{stage} failed (sq={seqlen_q} sk={seqlen_k} causal={causal}: {why})\n"
                    f"stdout:\n{p.stdout[-2000:]}\nstderr:\n{p.stderr[-2000:]}"
                )
