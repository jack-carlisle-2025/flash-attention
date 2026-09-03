# Optimization Diaries #1: Removing the compute-wide barriers from the FlashAttention-4 hdim-64 backward

*Jack Carlisle. Measured 2026-09-03 on an NVIDIA B200 at unlocked clocks (driver
595.71.05, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.6.2, quack-kernels 0.6.4) with
`flash-attn-4` at the kernel of commit `b32fcc60`
(PR [#2804](https://github.com/Dao-AILab/flash-attention/pull/2804)), bf16 unless stated.*

## Introduction

In this post we will be considering the backward pass of
[FlashAttention-4](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/)
(FA4), written in CuTe DSL for NVIDIA Blackwell GPUs. The backward pass consists of three
kernels: preprocess, main, and postprocess. The main kernel does almost all of the work, and
we will refer to this main kernel as "FA4 backward" from here on out. At head
dimension 128, FA4 backward is highly performant, achieving **1237 TFLOP/s (55% of peak)**.
At head dimension 64 the same kernel achieves only
**26–32% of the 2250 TFLOP/s dense peak** on the same shapes. This indicates that there is plenty
of room for improvement in the hdim 64 case. We will describe a small but substantial
optimization which improves the FA4 backward performance in this case.

Our optimization uses the quarter of tensor memory (TMEM) that is idle only in the hdim
64 case to give the bf16 tiles P and dS their own slots, instead of writing them over the
fp32 accumulators S and dP they are computed from. Dealiasing removes a cross-warp hazard
in the compute warps, and with it the two *compute-wide* barriers, which we call *alias
guards*, that the baseline kernel needs to protect against it. By compute-wide we mean a
named barrier that joins all eight compute warps, 256 threads, but not the load, MMA or
reduce warps of the CTA. It also frees the MMA warp to issue
the next tile's S GEMM under the current tile's softmax rather than after it. Once the
alias guards are gone, the compute-wide barriers that remain in the loop can be replaced by
per-warp syncs, leaving a main loop with **no compute-wide barrier at all**. The result is a
speed-up of **1.06–1.15× on every non-deterministic hdim-64 shape** we measured, taking
long-sequence dense attention from 731 to 841 TFLOP/s and grouped-query attention to
**903 TFLOP/s (40% of peak)**, with gradients bit-identical to the original kernel. The
code is in
[`flash_bwd_sm100.py`](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_bwd_sm100.py),
behind the constructor knob `split_P_dS`.

## Background: the hdim-64 backward on Blackwell

The FA4 backward pass computes

$$
\begin{aligned}
S &= QK^\top, & P &= \exp(S - L), & dP &= dO\,V^\top, & dS &= P \circ (dP - D), \\
dV &= P^\top dO, & dK &= dS^\top Q, & dQ &= dS\,K .
\end{aligned}
$$

The computation is parallelized over batches, attention heads, and KV tiles. Each CTA
owns one tile of K and V and loops over the Q tiles that attend to it. Each CTA computes
the dK and dV tiles corresponding to the KV tile it owns. At each iteration of the main
loop it also computes a contribution to the dQ tile corresponding to the current Q tile.
These contributions are reduced via `cp.reduce.async.bulk` into an
fp32 accumulator in global memory.

As is typically the case for attention-like kernels, the FA4 backward kernel is **warp-specialized**. Work is divided among the CTA's sixteen warps as follows.

| role | warps | description |
|---|--:|---|
| **load** | 1 | issues the TMA loads K, V, Q and dO |
| **MMA** | 1 | issues every `tcgen05.mma` instruction |
| **compute** | 8 | computes P from S, and computes dS from dP |
| **reduce** | 4 | reads each partial dQ from tensor memory and adds it into the global accumulator |
| **relay / empty** | 2 | idle at hdim 64; the relay warp forwards the dS exchange between CTAs in the 2-CTA kernel |

We will focus on the MMA warp and the compute warpgroups. For each iteration of the main loop, the MMA
warp issues five GEMMs, and between them, the compute warps do two pointwise computations.
Since each CTA owns a KV tile, the kernel keeps every intermediate in KV-major form —
that is, it computes Sᵀ, Pᵀ, dPᵀ and dSᵀ rather than S, P, dP and dS. The computational steps of each main loop iteration are described in the table below.

| step | who | reads | writes |
|---|---|---|---|
| Sᵀ = K Qᵀ | MMA warp | K, Q (SMEM) | Sᵀ (TMEM, fp32) |
| Pᵀ = exp(Sᵀ − L) | compute warps | Sᵀ (TMEM) | Pᵀ (TMEM, bf16) |
| dPᵀ = V dOᵀ | MMA warp | V, dO (SMEM) | dPᵀ (TMEM, fp32) |
| dSᵀ = Pᵀ ∘ (dPᵀ − D) | compute warps | Pᵀ (RMEM), dPᵀ (TMEM) | dSᵀ (TMEM, bf16; and SMEM) |
| dV += Pᵀ dO, dK += dSᵀ Q, dQ = dS K | MMA warp | Pᵀ, dSᵀ (TMEM), dSᵀ (SMEM) | dV, dK, dQ (TMEM) |

For brevity we will drop the transposes from here on and simply write S, P, dP and dS for the
tiles the kernel holds.

At this point, we can identify the reason for the performance difference in the head dimension 128 versus 64 case: GEMM FLOPs scale with the head dimension, so going from hdim 128 to hdim 64 halves the tensor-core work per main loop iteration. On the other hand, the FLOPs computed by the compute warp are independent of head dimension. This means that in the hdim 64 case, there is less tensor-core compute to hide the latency of the pointwise compute warp operations. Moreover, at hdim 128
the kernel uses the 2-CTA form of `tcgen05.mma`, in which a pair of CTAs share the Q
and dO operands; at hdim 64 it uses the 1-CTA instructions. Both effects push the critical
path off the tensor cores and onto the compute warps.

## Pre-optimization: the baseline main loop

As a reminder, the accumulators of the `tcgen05.mma` GEMMs live in tensor memory (TMEM),
a 128-lane × 512-column array of 32-bit cells per SM, which warps read and write with
`tcgen05.ld` and `tcgen05.st`. The hdim-64 backward allocates it as follows.

![hdim 64, before](figures/tmem_hdim64_before.svg)

*Figure 1. The baseline TMEM map at hdim 64. The top row shows the fp32 accumulators
written by `tcgen05.mma`; the bottom row shows the bf16 tiles the compute warps write over
them: P over S, and dS (and the dQ partial) over dP. Columns [384, 512) are unused.*

The four fp32 accumulators occupy columns [0, 384). P and dS are bf16, so a 128-wide tile
of either needs only 64 columns, and rather than allocate new columns for them the kernel
writes P over S and dS over dP — each is only needed once its source has been consumed.
That leaves a quarter of TMEM idle.

An important restriction on TMEM access is that each warp may only access its own 32-lane
sector: warps 0, 1, 2, and 3 of a warpgroup own lanes [0, 32), [32, 64), [64, 96), and
[96, 128), respectively. In FA4 backward the eight compute warps make up two warpgroups,
so warps *w* and *w*+4 share the same lanes. Combined with the aliasing, this creates a
hazard between warps, which is depicted below.

![TMEM background](figures/tmem_background.svg)

*Figure 2. The hazard created by storing P over S. Each compute warp loads its own 32
lanes of S; warp 5 could start storing P over S before warp 9 has finished reading the
same lanes.*

If P is stored over S, warp 5's P store lands in lanes [32, 64), columns [0, 64) — exactly
where warp 9 may still be loading its S. A hazard between two different warps cannot be
fenced by either warp alone: every warp must have finished loading S before any warp
stores P. We call this an **alias guard**; there is one for P over S and one for dS over
dP, and each is a compute-wide barrier. The P guard runs once per tile; the dS guard sits
inside the two-stage dS loop and runs once per stage:

```python
cute.arch.fence_view_async_tmem_load()
# P overwrites S, and warp w's P columns sit under warp w+4's S lanes:
# every warp must have loaded S before any warp stores P.
self.compute_sync_barrier.arrive_and_wait()
```

The alias guards are the barriers the aliasing *forces*. Note where they sit: inside the
per-stage softmax and dS loops, the short, latency-bound sections where a barrier hurts
most. Each one holds all eight compute warps at the pace of the slowest, so the warps move
through the loop in lock-step.

The aliasing also fixes the MMA warp's schedule. Every hand-off between roles in the
kernel is an `mbarrier`, wrapped in a CuTe DSL pipeline object. In the baseline the compute
warps release S and announce P with a single fused signal, "S read and P written", because
the two are the same columns:

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
self.compute_sync_barrier.arrive_and_wait()
with cute.arch.elect_one():
    pipeline_S_P.consumer_release(consumer_state)   # "S read and P written"
pipeline_LSE.consumer_release(consumer_state_LSE)
```

Because S *is* P, the MMA warp cannot issue the next tile's S GEMM into the slot until the
current tile's dV GEMM has consumed P out of it. The MMA warp's trip is
`PV_t, QK_{t+1}, dK_t, dQ_t, dP_{t+1}`, and the tensor core idles through the whole softmax
of tile *t* before the next S can start.

There are two more compute-wide barriers per tile, one in front of each of the two signals the
compute warps send after their stores. Unlike the alias guards they protect no cross-warp
hazard, and we return to them briefly at the end of the next section. That is four barrier
sites, and five compute-wide barriers executed per tile.

![baseline trace](figures/trace_baseline.svg)

*Figure 3. One tile of the baseline main loop, measured from in-kernel timestamps (one
CTA, SM cycles). Top: the GEMMs the MMA warp issues. Below: the eight compute warps. The
lanes move in lock-step, because the five compute-wide barriers per tile (red dashed lines,
drawn where the last warp arrives) hold every warp to the pace of the slowest. QK for the next tile is issued only after the softmax has ended:
the tensor core is idle for the whole softmax.*

## Post-optimization: dedicated TMEM slots for P and dS

The cheapest resource on the SM was the 128 idle TMEM columns. P and dS are bf16, packed
two per 32-bit column, so a 128-wide tile of either needs 64 columns and the two fit
exactly:

```python
if self.split_P_dS:
    # P/dS are bf16 packed two per column: a 128-wide tile is tile_m // 2 columns
    self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim        # [384, 448)
    self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2       # [448, 512)
```

![hdim 64, after](figures/tmem_hdim64_after.svg)

*Figure 4. The TMEM map with dedicated slots. Nothing the compute warps write overlaps
anything they read. dQ keeps its alias over dP: the budget fits exactly two slots, and
de-aliasing dS retires a barrier whereas de-aliasing dQ would only reorder an
already-cheap wait.*

With the TMEM allocation changed, we make three further modifications to the kernel that
the new layout allows.

**1. Remove the alias guards.** Warp *w*'s P store now lands in columns [384, 448), which
no warp reads S from, and its dS store in [448, 512), which no warp reads dP from. The
hazard of Figure 2 cannot occur, so we no longer emit either barrier. The per-warp
ordering the sites still need — this warp's TMEM loads must complete before this warp's
stores — is a fence within the warp, not a barrier across warps.

**2. Release S earlier.** In the baseline S could only be released once P had been stored
over it. We now release S the moment it is in registers, before the softmax. To do so we
split the fused "S read and P written" handshake into `pipeline_S_P`, meaning "S read"
only, and a new one-stage `pipeline_P` for "P written":

```python
cute.copy(thr_copy_t2r, tStS_t2r, tSrS_t2r)       # S -> registers
if const_expr(self.split_P_dS):
    # S is in registers: release it now, before the softmax,
    # so the MMA warp can issue the next QK into the slot.
    cute.arch.fence_view_async_tmem_load()
    cute.arch.sync_warp()
    with cute.arch.elect_one():
        pipeline_S_P.consumer_release(consumer_state_S)
```

**3. Reorder the MMA warp.** QK_{t+1} writes S's columns and PV_t reads P's; the two now
touch different columns, so we let the MMA warp issue QK_{t+1} as soon as "S read" is
signalled, without waiting for PV_t. Its trip becomes `QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}`:
the next S tile is computed under the current softmax instead of after it, and the tensor
core no longer sits idle through the softmax.

The price is one extra handshake per tile, the new `pipeline_P`, in exchange for two
compute-wide barriers. Measured on its own (Figure 7) the dealiasing is worth about 2% on
dense shapes and 3–4% on causal ones. The earlier QK does not shorten the critical path,
because the compute warps *are* the critical path and S_{t+1} was ready in time before;
the gain is the two alias guards, less the second handshake.

**The remaining barriers.** With the alias guards gone, every compute-wide barrier left in
the loop sits in front of an `mbarrier` signal: before the new S release, before the P
commit and before the dS commit. Each of those `mbarrier`s already expects one arrival from
every compute warp. They guard no cross-warp hazard, only that each warp's own stores are
fenced before it arrives, which a `sync_warp` inside the warp provides. Replacing them
(constructor knob `warp_sync`) leaves the main loop with **no compute-wide barrier at all**,
and lets the eight warps drift apart through the softmax and dS section instead of
lock-stepping through it. This substitution is only legal once the alias guards are gone:
`sync_warp` in warp *w* says nothing about warp *w*+4. The results below are measured with
both in place; we do not dwell on the second, since it is the dealiasing that makes it
possible.

![shipped trace](figures/trace_both.svg)

*Figure 5. The same tile in the shipped kernel, same scale. QK for the next tile now
issues in the middle of the softmax, and the eight warps drift freely, since nothing in the
loop makes them wait for each other. The tile is 18% shorter (median over 56 tiles).*

## Results

We measure under sustained load: back-to-back trains of calls with per-iteration CUDA
events, arms interleaved in rotating order, median reported (Appendix B). Every
configuration processes 64k tokens per call with 32 query heads; TFLOP/s count the
backward as 2.5× the forward's attended-area FLOPs.

![before vs after](figures/results_before_after.svg)

*Figure 6. FA4 backward at hdim 64 before and after, B200, bf16. The right axis is the
fraction of the 2250 TFLOP/s dense peak.*

Every configuration measured improves by 6–15%, deterministic ones included, and the
gain grows with sequence length. Long-sequence dense multi-head attention goes from 731
to 841 TFLOP/s (1.150×); grouped-query attention with 32:8 heads reaches 903 TFLOP/s
non-causal and 842 TFLOP/s causal (1.075× and 1.123×); fp16 behaves like bf16 (1.131×). A wider sweep of 124
configurations — sequence lengths 512 to 32k, MHA/GQA/MQA, dense, causal, local and
variable-length, both dtypes, deterministic and not — gives a geometric-mean speed-up of
**1.129× non-deterministic**, with a worst non-deterministic cell of 1.023× and no cell
anywhere in the grid below 0.99×.

| shape (64k tokens) | mode | before, TFLOP/s | after, TFLOP/s | speed-up |
|---|---|--:|--:|--:|
| b2 s32k h32:32 | dense | 731 | 841 | 1.150× |
| b2 s32k h32:32 | causal | 705 | 808 | 1.147× |
| b4 s16k h32:8 | dense | 840 | 903 | 1.075× |
| b4 s16k h32:8 | causal | 750 | 842 | 1.123× |
| b8 s8k h32:32 fp16 | dense | 692 | 782 | 1.131× |
| b4 s16k h32:32 | dense, deterministic | 709 | 774 | 1.091× |
| b4 s16k h32:32 | causal, deterministic | 664 | 725 | 1.093× |

The ablation in Figure 7 separates the dealiasing from the per-warp signalling it
enables. Dedicated slots alone are worth about 2% on dense and 3–4% on causal. Per-warp
signalling without dealiasing is worth 8–9% on dense and essentially nothing on causal
(1.00–1.01×), because the two alias guards inside the per-stage loops have to stay, and
those loops are shortest on causal shapes. Together they are worth 13–15% on dense and
11–15% on causal: most of the win is only reachable once the alias guards are gone.

![ablation](figures/results_ablation.svg)

*Figure 7. Speed-up over baseline for each change alone and for both together.*

The trace of the dedicated-slots-only arm shows what that 2–4% buys, and what it does not.

![dealias-only trace](figures/trace_dealias.svg)

*Figure 8. The same tile with dedicated slots only, same scale. Dealiasing alone moves QK
under the softmax, and the warps begin to drift within it. But their S releases (green)
line up, their signal P sections end together, and their dS sections start together: those
are the three compute-wide barriers this arm keeps (red dashed lines), one in front of each
`mbarrier` signal.
The tile is under 3% shorter, because the warps still wait for the slowest three times per
tile.*

**Deterministic mode.** With `deterministic=True` the kernel is partly paced by something
these changes do not touch. Each CTA's reduce warps wait on a semaphore for the previous
KV tile's add into the dQ accumulator, so the tile loop advances at the speed of that
serial chain, and the wait propagates back through the single dQ TMEM slot to the MMA and
compute warps. That chain caps the gain — over the 124-configuration sweep the
deterministic half improves by a geometric-mean 1.050× against 1.129× for the
non-deterministic half — but it does not erase it: the deterministic rows of Table 3 pick
up 7–9%, so the serial add is not the only thing those tile loops wait on.

Getting that number required retiring a default. The kernel used to exclude deterministic
causal runs from the dedicated-slot layout, on the reasoning above plus a measurement in
which the two layouts came out within 2% of each other there. On the toolchain in the
byline they are about 3.5% apart — over the 30 deterministic causal cells of the sweep the
dealiased layout is 1.050× baseline against 1.015× for the aliased one, worst cell 1.003×
— so the carve-out is gone and both knobs are now on wherever they are legal. The
deterministic causal rows above are the ones that changed: 1.01× under the old default,
1.07–1.09× under the new one.

**Correctness.** Neither change alters arithmetic or reduction order, so under
`deterministic=True` the gradients are bit-identical to the original kernel for every
combination of the two knobs, and we gate every benchmark arm on that. The race audit
([`AI/RACE_AUDIT_HD64_SPLIT_PDS.md`](https://github.com/jack-carlisle-2025/flash-attention/blob/hd64-bwd-split-tmem-audit/AI/RACE_AUDIT_HD64_SPLIT_PDS.md))
works on three levels: by construction, enumerating every TMEM region to show the overlap
set shrinks to the pre-existing dP×dQ alias and that every per-warp site fronts an
eight-arrival `mbarrier`; dynamically, comparing bit-exact against baseline across
main-loop lengths 0–64, both parities, ragged and variable-length sequences, and under SM
contention with a liveness watchdog; and by *measured sensitivity*, re-aliasing P or dS
with the barriers removed and checking that the test suite catches it.

## Conclusion

Spending 128 idle TMEM columns removed a cross-warp hazard, and with it two barriers
that no amount of clever synchronization could have removed while the hazard existed. It
also let the tensor core start the next S under the current softmax, and made it legal to
retire the two barriers that remained. The hdim-64 FA4 backward now runs its main loop
without a single compute-wide barrier, 6–15% faster on every shape we measured and up to 903
TFLOP/s, with bit-identical gradients.

Two things from this entry transfer beyond FlashAttention.

- **Ask what the SM is not using.** For a kernel below its target, the cheapest resource
  is often one that is simply idle. Here it was a quarter of tensor memory.
- **A barrier is a claim; check what it guards.** Writing down, for every barrier, the
  specific hazard it protects is what separated the two alias guards, which the layout
  forced, from the two that guarded nothing their `mbarrier`s did not already guarantee —
  and showed that changing the layout makes the forced ones unnecessary. Measured alone,
  the layout change looks small (≈1.03×); what it is worth is what it unlocks.

The deterministic rows are the reminder inside the same PR, twice over. Know what is
pacing the kernel before speeding something up: a serial chain the change does not touch
caps what a shorter compute path can return, to 1.05× here rather than 1.13×. And a
default tuned to one measurement is a claim with an expiry date — the carve-out that
reasoning justified was still in the kernel, costing 5% on those shapes, until this
post's numbers were re-taken on a newer toolchain. The next entry in this series picks
up that thread.

## Appendix A: why not the 2-CTA kernels?

The optimization does not carry over to the 2-CTA hdim-128 backward. Its TMEM map is
full — S, dV, dP, dK at 128 columns each, with dQ aliased onto half of S — so there is
nothing to de-alias and both alias guards stay. The dS signalling site cannot go per-warp
either, since the peer CTA receives the dS tile by one thread bulk-copying a shared-memory
buffer written by all eight warps. That leaves one barrier site of four as a candidate, the
smallest share of the 1-CTA win, and we did not pursue it.

![hdim 128, 2-CTA](figures/tmem_hdim128_2cta.svg)

*Figure 9. The 2-CTA hdim-128 TMEM map. All 512 columns are in use.*

## Appendix B: benchmark method

All numbers are from a B200 at unlocked clocks. Figures 6 and 7 use
`bench_hd64_sustained.py`: for each configuration the four arms (baseline, dedicated slots
only, per-warp signalling only, both) plus the shipped default run as back-to-back call
trains with per-iteration CUDA events, in rotating order across rounds, and the per-arm
median is reported. Both knobs are part of the JIT cache key, so the arms are distinct
compiled kernels selectable through `_flash_attn_bwd(split_P_dS=..., warp_sync=...)`. The
124-configuration sweep uses `do_bench` with 5 ms warm-up and 10 ms of measurement over
five interleaved rounds, and every arm is gated bit-exact against baseline on the 62
deterministic configurations. Table 1 uses `bench_hd128_sustained.py`, the same script
with `D = 128` and the baseline arm only; at hdim 128 the two knobs are inert, so every
arm compiles the same 2-CTA kernel. Tables regenerate from
`data/bench_sustained_run1.json` and `data/bench_hd128_run1.json` via
`render_blog_tables.py`, figures via `render_blog_figures.py`. Every run was made twice;
the two runs agree to within 1% on every cell, and the post quotes run 1.

The timelines in Figures 3, 5 and 8 come from an instrumented build of the kernel in which
each traced site stores one `clock64()` sample to a fixed per-(CTA, warp, trip, event) slot
in global memory; there are no atomics, and a site costs roughly 30–50 cycles. The build is
off by default and part of the JIT key. It is the same 1-CTA hdim-64 kernel as the measured
commit apart from the instrumentation, verified by diff. Traces cover b1 h1 s1024 d64 bf16
non-causal, 8 CTAs and 8 trips each; the aggregates quoted in the captions are medians over
all 56 complete tiles, and each figure draws the tile closest to those medians. Raw traces
are in `data/trace/`, rendered by `render_trace_figs.py`.
