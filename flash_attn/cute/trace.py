# Copyright (c) 2026, Tri Dao.
"""In-kernel timeline tracing ("iket trace") for the SM100 backward kernel.

The kernel is warp-specialized: warps 0-3 reduce, 4-11 compute, 12 issues the
UMMAs, 13 loads. The interesting question about the hdim-64 optimizations is a
question about *when* those warps do their work relative to each other -- does
``QK_{t+1}`` really issue while the compute warps are still in the softmax of
tile ``t``, and do the eight compute warps really slip apart once the CTA-wide
barriers are gone. Neither is visible in a profiler: both happen inside a single
kernel launch, and ``ncu`` counters are unavailable in this container.

So the warps timestamp themselves. Each traced site stores one ``clock64()``
sample into a fixed, per-(cta, warp, iter, event) slot of a gmem buffer. The
slots are computed, never allocated, so there are no atomics and no contention
between warps -- a traced site costs one SR read and one 8-byte store.

``clock64()`` is an SM-local cycle counter, so samples are directly comparable
only within a CTA. That is enough for the overlap questions above (one CTA's
MMA warp against its own compute warps). To place several CTAs on one axis, each
CTA also writes a header pairing its ``clock64`` with ``%globaltimer``, which is
chip-wide; the decoder fits an affine map per CTA from that pair.

Nothing here is compiled unless ``trace=True`` is passed to the kernel object,
which is part of the JIT compile key: with tracing off, every ``emit`` below is
a ``const_expr`` no-op and the buffer argument is ``None``.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cutlass_dsl import const_expr


# ---------------------------------------------------------------------------
# Buffer geometry. Shared by the device emit sites and the host decoder.
# ---------------------------------------------------------------------------

N_WARPS = 16  # warps per CTA in the bwd kernel
MAX_ITERS = 64  # per-CTA main-loop trips recorded; later trips are dropped
N_EVENTS = 32  # event ids per (warp, iter)
HDR_WORDS = 8  # per-CTA header words

#: Per-CTA header slots.
HDR_SMID = 0
HDR_GT_ENTRY = 1
HDR_CLK_ENTRY = 2
HDR_GT_EXIT = 3
HDR_CLK_EXIT = 4
HDR_NBLOCK = 5
HDR_HEAD_BATCH = 6
HDR_ITERS = 7

# ---------------------------------------------------------------------------
# Event ids. Disjoint ranges per warp role so the decoder can read a raw slot
# without knowing which warp wrote it.
# ---------------------------------------------------------------------------

# MMA warp (warp 12) -- it *issues* async UMMAs, so these are issue points and
# the ends of the waits in front of them, not the tensor cores' busy time.
MMA_ITER = 0  # top of the main-loop trip
MMA_QWAIT_END = 1  # Q tile for the next QK has arrived
MMA_SWAIT_END = 2  # the S slot is free -- the gate that dealiasing relaxes
MMA_QK = 3  # S.T = K @ Q.T issued        (tile t+1)
MMA_PVWAIT_END = 4  # P is readable
MMA_PV = 5  # dV += P.T @ dO issued       (tile t)
MMA_DSWAIT_END = 6  # dS committed by the compute warps
MMA_DSQ = 7  # dK += dS.T @ Q issued      (tile t)
MMA_DSK = 8  # dQ = dS @ K issued         (tile t)
MMA_DOV = 9  # dP.T = V @ dO.T issued     (tile t+1)

# Compute warps (4-11).
CMP_ITER = 16  # top of the trip
CMP_LSEWAIT_END = 17
CMP_SWAIT_END = 18  # S is full: the MMA warp's QK for this tile has landed
CMP_S_LOADED = 19  # S -> registers (T2R) complete
CMP_S_RELEASED = 20  # early S release (split_P_dS arm only)
CMP_SOFTMAX_BEGIN = 21
CMP_SOFTMAX_END = 22  # after the last P store
CMP_P_COMMIT = 23  # P slot committed / S_P released
CMP_DPWAIT_END = 24
CMP_DS_BEGIN = 25
CMP_DS_END = 26  # dS committed
# Alias guards (aliased layout only). Emitted by each warp just before it arrives at the
# compute-wide barrier, so max over the eight warps is the moment the barrier opens.
CMP_ALIAS_P = 27  # P-over-S guard, softmax stage 0
CMP_ALIAS_DS0 = 30  # dS-over-dP guard, dS stage 0
CMP_ALIAS_DS1 = 31  # dS-over-dP guard, dS stage 1

# Load warp (13).
LOAD_ITER = 28
LOAD_ISSUED = 29

EVENT_NAMES = {
    MMA_ITER: "iter", MMA_QWAIT_END: "Q wait end", MMA_SWAIT_END: "S-slot wait end",
    MMA_QK: "QK issue", MMA_PVWAIT_END: "P wait end", MMA_PV: "PV issue",
    MMA_DSWAIT_END: "dS wait end", MMA_DSQ: "dSQ issue", MMA_DSK: "dSK issue",
    MMA_DOV: "dOV issue",
    CMP_ITER: "iter", CMP_LSEWAIT_END: "LSE wait end", CMP_SWAIT_END: "S wait end",
    CMP_S_LOADED: "S loaded", CMP_S_RELEASED: "S released",
    CMP_SOFTMAX_BEGIN: "softmax begin", CMP_SOFTMAX_END: "softmax end",
    CMP_P_COMMIT: "P commit", CMP_DPWAIT_END: "dP wait end",
    CMP_DS_BEGIN: "dS begin", CMP_DS_END: "dS end",
    CMP_ALIAS_P: "alias guard P", CMP_ALIAS_DS0: "alias guard dS s0", CMP_ALIAS_DS1: "alias guard dS s1",
    LOAD_ITER: "iter", LOAD_ISSUED: "loads issued",
}

#: Warp id -> role, for the decoder's lane grouping.
REDUCE_WARPS = (0, 1, 2, 3)
COMPUTE_WARPS = (4, 5, 6, 7, 8, 9, 10, 11)
MMA_WARP = 12
LOAD_WARP = 13


def buffer_words(num_ctas: int) -> int:
    """Total Int64 elements needed to trace ``num_ctas`` CTAs."""
    return num_ctas * (HDR_WORDS + N_WARPS * MAX_ITERS * N_EVENTS)


def header_base(cta: int) -> int:
    return cta * (HDR_WORDS + N_WARPS * MAX_ITERS * N_EVENTS)


def event_base(cta: int) -> int:
    return header_base(cta) + HDR_WORDS


# ---------------------------------------------------------------------------
# Device side
# ---------------------------------------------------------------------------


@cute.jit
def emit(
    mTrace: Optional[cute.Tensor],
    cta_slot: Int32,
    warp_idx: Int32,
    iter_idx: Int32,
    event_id: cutlass.Constexpr[int],
) -> None:
    """Stamp ``clock64()`` into the slot for (cta_slot, warp_idx, iter_idx, event_id).

    One lane per warp stores. Out-of-range CTAs and iterations are dropped, so
    the caller never has to bound its loop.
    """
    if const_expr(mTrace is None):
        return
    stride_cta = HDR_WORDS + N_WARPS * MAX_ITERS * N_EVENTS
    # The buffer arrives through TVM FFI with a dynamic extent, so this bound is a
    # runtime compare, not a const_expr one.
    num_slots = cute.size(mTrace) // stride_cta
    if cta_slot >= 0 and cta_slot < num_slots and iter_idx < MAX_ITERS:
        if cute.arch.lane_idx() == 0:
            idx = (
                cta_slot * stride_cta
                + HDR_WORDS
                + (warp_idx * MAX_ITERS + iter_idx) * N_EVENTS
                + event_id
            )
            mTrace[idx] = cute.arch.clock64()


@cute.jit
def emit_header(
    mTrace: Optional[cute.Tensor],
    cta_slot: Int32,
    slot: cutlass.Constexpr[int],
    value: Int64,
) -> None:
    """Write one per-CTA header word. Caller guards which warp/lane calls this."""
    if const_expr(mTrace is None):
        return
    stride_cta = HDR_WORDS + N_WARPS * MAX_ITERS * N_EVENTS
    # The buffer arrives through TVM FFI with a dynamic extent, so this bound is a
    # runtime compare, not a const_expr one.
    num_slots = cute.size(mTrace) // stride_cta
    if cta_slot >= 0 and cta_slot < num_slots:
        mTrace[cta_slot * stride_cta + slot] = value


@cute.jit
def emit_calibration(
    mTrace: Optional[cute.Tensor],
    cta_slot: Int32,
    at_exit: cutlass.Constexpr[bool],
) -> None:
    """Pair this CTA's ``clock64`` with the chip-wide ``%globaltimer``.

    Two such pairs (entry and exit) give the decoder an affine map from this
    CTA's cycle domain onto a common nanosecond axis.
    """
    if const_expr(mTrace is None):
        return
    stride_cta = HDR_WORDS + N_WARPS * MAX_ITERS * N_EVENTS
    # The buffer arrives through TVM FFI with a dynamic extent, so this bound is a
    # runtime compare, not a const_expr one.
    num_slots = cute.size(mTrace) // stride_cta
    if cta_slot >= 0 and cta_slot < num_slots:
        if cute.arch.lane_idx() == 0:
            gt = Int64(cute.arch.globaltimer())
            clk = cute.arch.clock64()
            emit_header(mTrace, cta_slot, HDR_GT_EXIT if const_expr(at_exit) else HDR_GT_ENTRY, gt)
            emit_header(
                mTrace, cta_slot, HDR_CLK_EXIT if const_expr(at_exit) else HDR_CLK_ENTRY, clk
            )
            if const_expr(not at_exit):
                emit_header(mTrace, cta_slot, HDR_SMID, Int64(cute.arch.smid()))
