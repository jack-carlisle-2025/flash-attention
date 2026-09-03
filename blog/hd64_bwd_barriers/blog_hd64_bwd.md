# Optimization Diaries #1: Removing the CTA-wide barriers from the FlashAttention-4 hdim-64 backward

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

Our optimization involves the removal of all CTA-wide barriers from the backward main
loop at head dimension 64. This is achieved by using the free TMEM that is available only in the hdim 64 case to dealias P and dS from S. By doing this, we remove a potential cross-warp hazard, and can ensure correctness of the kernel with warp-wide syncs, rather than CTA-wide syncs. The result is a speed-up of **1.06–1.15× on every non-deterministic hdim-64
shape** we measured, taking long-sequence dense attention from 731 to 841 TFLOP/s and
grouped-query attention to **903 TFLOP/s (40% of peak)**, with gradients bit-identical to
the original kernel. The code is in
[`flash_bwd_sm100.py`](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/cute/flash_bwd_sm100.py),
behind the constructor knobs `split_P_dS` and `warp_sync`.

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

In order to describe our partial remedy to this performance loss, let's recall some fundamental Blackwell design specs.

**Tensor memory (TMEM):** The Blackwell `tcgen05.mma` instructions invoke the high-throughput tensor cores. The accumulators for the GEMMs computed by these instructions live in a dedicated memory locale called Tensor memory (TMEM). This is a 128-lane × 512-column array of 32-bit cells per SM. Warps read from and write to TMEM with the `tcgen05.ld` and
`tcgen05.st` instructions, respectively.

The hdim-64 backward allocates TMEM as follows.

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
hazard between warps.

![TMEM background](figures/tmem_background.svg)

*Figure 2. The hazard created by storing P over S. Each compute warp loads its own 32
lanes of S; warp 5 could start storing P over S before warp 9 has finished reading the
same lanes.*

## The baseline main loop

If P is stored over S, warp 5's P store lands in lanes [32, 64), columns [0, 64) — exactly
where warp 9 may still be loading its S. A hazard between two different warps cannot be
fenced by either warp alone: every warp must have finished loading S before any warp
stores P. We call this an **alias guard**; there is one for P over S and one for dS over
dP, and each is a CTA-wide barrier among the 256 compute threads:

```python
cute.arch.fence_view_async_tmem_load()
# P overwrites S, and warp w's P columns sit under warp w+4's S lanes:
# every warp must have loaded S before any warp stores P.
self.compute_sync_barrier.arrive_and_wait()
```

The alias guards are the barriers the aliasing *forces*. To see the other two, we need
to look at how the compute warps hand their results back to the MMA warp. Every hand-off
between roles in the kernel is an `mbarrier`, wrapped in a CuTe DSL pipeline object, and
the pipelines the compute warps signal — for S, P, dP, dS and the auxiliary LSE and dPsum
buffers — are created with an arrival count of eight, one elected lane per compute warp:

```python
pipeline_PdS_producer_group = cutlass.pipeline.CooperativeGroup(
    cutlass.pipeline.Agent.Thread,
    len(self.compute_warp_ids) * self.cta_group_size,   # 8: one elected lane per warp
)
```

The `mbarrier` itself, in other words, performs the cross-warp AND of "every compute warp
is done with X". Nevertheless, in the baseline each of these signals is preceded by a
CTA-wide barrier that brings all eight warps together first — once after the P store, and
once after the dS store:

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
self.compute_sync_barrier.arrive_and_wait()          # convergence point
with cute.arch.elect_one():
    pipeline_S_P.consumer_release(consumer_state)   # "S read and P written"
pipeline_LSE.consumer_release(consumer_state_LSE)
```

Four CTA-wide barriers per tile, each holding all eight warps at the pace of the slowest.
The aliasing also fixes the MMA warp's schedule: because S *is* P, the next tile's S GEMM
cannot be issued until the current tile's dV GEMM has consumed P. The MMA warp's trip is
`PV_t, QK_{t+1}, dK_t, dQ_t, dP_{t+1}`, and the tensor core idles through the whole softmax
of tile *t* before the next S can start.

![main loop, before](figures/mainloop_before.svg)

*Figure 3. One tile of the baseline main loop in steady state (schematic: order and gating
are exact, durations are illustrative). Top row: the GEMMs the MMA warp issues; middle row: the
reduce warps draining the dQ partial out of TMEM, which gates the next dP because dQ aliases
dP; bottom rows: the eight compute warps, which are the critical path. Red lines are the four
CTA-wide barriers per tile — two alias guards, which hold every warp until all have finished
reading S (or dP) before any warp stores P (or dS) over it, and two convergence points before
an `mbarrier` signal. Each one stalls all eight warps at the pace of the slowest, so the rows
move in lock-step. QK_{t+1} cannot be issued until P_t is written, because S_{t+1} would land
on top of it, and it is ordered behind PV_t; dK_t waits for dS_t. The tensor core is idle for
most of the softmax.*

## The optimization: a main loop with no CTA-wide barrier

### Step 1: dedicated TMEM slots for P and dS

The cheapest resource on the SM was the 128 idle TMEM columns. P and dS need 64 each, so
they fit exactly:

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

Three things follow. Both alias guards are simply not emitted. S can be released the
moment it is in registers, before the softmax, rather than after P has been stored on
top of it; the fused "S read and P written" handshake splits into `pipeline_S_P`, now
meaning "S read" only, and a new one-stage `pipeline_P` for "P written":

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

And the MMA warp may issue QK_{t+1} before it waits for PV_t, since the two now touch
different columns. Its trip becomes `QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}`: the next S tile
is computed under the current softmax instead of after it.

On its own this step buys only about 2% on dense shapes and 3–4% on causal ones
(Figure 7) — a small fraction of what the pair is worth. The earlier QK does not shorten
the critical path — the compute warps *are* the critical path, and S_{t+1} was ready in
time before — and it costs a second handshake per tile, which eats most of what removing
the two alias guards gives back. Its value is that it makes the second step legal.

### Step 2: per-warp signalling

Look again at the two convergence barriers. Each sits in front of an `mbarrier` that
expects eight arrivals, one per compute warp. The barrier added nothing the `mbarrier` did
not already guarantee; it only forced all eight warps to wait for the slowest before
every signal. What the site actually needs is per-warp: this warp's own stores must be
fenced and complete before its elected lane arrives. That is `sync_warp`:

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
cute.arch.sync_warp()                                 # this warp's stores are done
with cute.arch.elect_one():
    pipeline_P.producer_commit(producer_state_P)      # one of eight arrivals
pipeline_LSE.consumer_release(consumer_state_LSE)
```

The same substitution applies at the S release above and at the dS commit. The eight
warps now drift apart through the softmax and dS section instead of lock-stepping through
it, and the main loop runs with **no CTA-wide barrier at all**.

![main loop, after](figures/mainloop_after.svg)

*Figure 5. One tile after both changes, drawn to the same schematic as Figure 3. With P and
dS in their own TMEM slots both alias guards are gone, and the remaining signals need only one
`mbarrier` arrival per warp: each warp fences its own stores, executes `sync_warp` (green
ticks), and its elected lane arrives. No compute warp waits for another inside the loop; the
warps are no longer lock-stepped, though they cannot drift far, since every hand-off still
completes only when all eight have arrived. "S_t read" is signalled right after the TMEM load,
so QK_{t+1} is issued as soon as the MMA warp reaches it in program order — under softmax_t
rather than after it — and PV_t moves behind it. The dQ drain still gates dP_{t+1}, as before.*

Why could this not be done without Step 1? Because the alias guards are *not* signalling
sites. The hazard they protect is between warp *w*'s store and warp *w*+4's load, and
`sync_warp` in warp *w* says nothing about warp *w*+4. On the aliased layout those two
barriers must stay CTA-wide, and they sit inside the per-stage softmax and dS loops — the
short, latency-bound sections where a barrier hurts most. Per-warp signalling alone
therefore recovers only part of the win, and almost none of it on causal shapes, where
the tile loops are shortest.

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

The ablation in Figure 7 is the mechanism in numbers, and it is the clearest evidence
that the two changes are one change. Dedicated slots alone are worth about 2% on dense
and 3–4% on causal: the extra handshake gives back most of what the earlier QK buys.
Per-warp signalling alone is worth 8–9% on dense attention and essentially nothing on
causal (1.00–1.01×), because the two alias guards inside the per-stage loops have to
stay, and those loops are shortest on causal shapes. Neither arm alone predicts the
pair: together the two changes are worth 13–15% on dense and 11–15% on causal — on
causal shapes a step worth 3% and a step worth 0% combine into one worth 11–15%.

![ablation](figures/results_ablation.svg)

*Figure 7. Speed-up over baseline for each change alone and for both together.*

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

Spending 128 idle TMEM columns bought back two barriers that no amount of clever
synchronization could have removed, and once those were gone the remaining two turned out
to guard nothing the `mbarrier`s behind them did not already guarantee. The hdim-64 FA4
backward now runs its main loop without a single CTA-wide barrier, 6–15% faster on every
shape we measured and up to 903 TFLOP/s, with bit-identical gradients.

Three things from this entry transfer beyond FlashAttention.

- **Ask what the SM is not using.** For a kernel below its target, the cheapest resource
  is often one that is simply idle. Here it was a quarter of tensor memory.
- **A barrier is a claim; check what it guards.** Writing down, for every barrier, the
  specific hazard it protects is what separated the two that were load-bearing from the
  two that were redundant — and showed how to make the load-bearing ones unnecessary.
- **Changes that only work together look useless alone.** Measured one at a time on
  causal shapes, the two steps were ≈1.03× and ≈1.00×; together they are ≈1.11–1.15×.
  A 2×2 ablation is cheap, and it would have been easy to stop after the first arm came
  back nearly flat.

The deterministic rows are the reminder inside the same PR, twice over. Know what is
pacing the kernel before speeding something up: a serial chain the change does not touch
caps what a shorter compute path can return, to 1.05× here rather than 1.13×. And a
default tuned to one measurement is a claim with an expiry date — the carve-out that
reasoning justified was still in the kernel, costing 5% on those shapes, until this
post's numbers were re-taken on a newer toolchain. The next entry in this series picks
up that thread.

## Appendix A: why not the 2-CTA kernels?

Neither step carries over to the 2-CTA hdim-128 backward. Its TMEM map is full — S, dV,
dP, dK at 128 columns each, with dQ aliased onto half of S — so there is nothing to
de-alias and both alias guards stay. The dS signalling site is not per-warp either: the
peer CTA receives the dS tile by one thread bulk-copying the whole shared-memory buffer,
written by all eight warps, over DSMEM, and a copy issued by one thread of data written
by seven other warps needs a CTA-wide join before it is issued. That leaves one barrier
of four as a candidate, the smallest share of the 1-CTA win, and we did not pursue it.

![hdim 128, 2-CTA](figures/tmem_hdim128_2cta.svg)

*Figure 8. The 2-CTA hdim-128 TMEM map. All 512 columns are in use.*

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
