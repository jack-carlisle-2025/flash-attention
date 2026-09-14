# Faster FlashAttention forward on B200 (SM100) at head_dim 64

**Branch:** `sm100-hd64-fwd-opt`, based on flash-attention `8d3a3b8`.
**Files changed:** `flash_attn/cute/flash_fwd_sm100.py`, `flash_attn/cute/interface.py`, `flash_attn/cute/utils.py`.
**Result:** the benchmark suite's headline went from **27.3 % to 31.6 %** of the B200's peak compute throughput.
Softcap attention is **3.65x** faster, and non-causal attention is **1.14x** faster. All tests and both
sanitizers pass.

This document explains what was changed and why, for readers who know roughly what attention does but have
not worked inside this kernel before. If you only have five minutes, read *The short version* and the results
table.

---

## The short version

The forward kernel splits the attention computation into small tiles and runs them on a pipeline of warps
(the threads that execute kernel code), each warp with a fixed job: some compute scores, some compute softmax,
some fix up the output. At head_dim 64, the warps were spending a lot of time **waiting for each other**, and
one feature (softcap) was spending most of its time in **a slow fallback path for division**.

We made five changes, all switched on only for SM100 with head_dim 64:

| # | Change | Plain-language idea | Who benefits |
|---|---|---|---|
| C1 | Softcap: multiply by `1/softcap` instead of dividing by `softcap` | Division compiled to a slow per-element fallback call; multiplication does not | Softcap: **3.65x** |
| C2 | Profiling markers (IKET ranges) | Labels around the wait and compute sections so a trace shows where time goes | Nobody directly; the traces pointed at C3's target and confirmed C4 worked |
| C3 | Looser handshake between softmax and correction warps | Stop making one group of warps wait for another group's unrelated result | Non-causal: about **+10 %** |
| C4 | Give P its own memory slots, then reorder the MMA warp's work | The same idea as upstream PR #2804 for the backward pass | Non-causal: another **2-4 %**, causal long sequences: **~2 %** |
| C5 | `ex2_emu_freq` 16 → 8 | Change a tuning knob that head_dim 64 never had a tuned value for | Non-causal: **+1.4 %**, fp8: **+4.3 %** |

Every change is behind a **compile-time gate**. Where a change made some variant slower, it is switched off for
that variant, so the kernel emits exactly the original code there. Other head dims, other GPUs, the backward
pass, and the MLA/head_dim-256 kernels are untouched.

---

## Background you need

You can skip this section if these words are already familiar.

- **Q, K, V, S, P, O.** Attention computes scores `S = Q·Kᵀ`, turns them into probabilities `P = softmax(S)`,
  and produces the output `O = P·V`. The kernel does this tile by tile, so it never holds a whole `S` matrix.
- **Tile.** A block of the attention matrix, 128 × 128 at head_dim 64.
- **Warp.** A thread that runs kernel code. This kernel gives warps roles: softmax (0-7), correction (8-11),
  MMA (12), epilogue (13), load (14), empty (15).
- **MMA.** The matrix-multiply accelerator. The MMA warp **issues** the matrix multiplies (`QK` computes S,
  `PV` computes O) to it and does not do the arithmetic itself.
- **TMEM.** Fast on-chip tile memory that warps and the MMA share, laid out in columns (512 of them here). Two
  things that live in the same columns cannot be in use at the same time.
- **Barrier / pipeline.** The kernel's synchronization primitives. One warp **waits** until another **commits**
  or **releases** a signal, for example "S for this stage is ready". Most of this work is about which of these
  waits are really needed.
- **q_stage.** When the query is longer than one tile, the kernel processes queries in 2 stages at once
  (stage 0 and stage 1), so most structures come in pairs.
- **Epilogue.** Work done at the end of the computation, for example computing and storing the log-sum-exp
  (`return_lse`) or folding in learnable sinks.
- **ex2 emulation.** The softmax needs `exp`. The kernel can replace an exact exponent-by-2 step with a cheaper
  emulated sequence, re-correcting every `ex2_emu_freq` steps. A lower value corrects more often.
- **Bit-identical.** Output bytes are exactly equal to the original kernel's. A change that only reorders
  synchronization should be bit-identical. A change to the arithmetic, such as C1 or C5, moves the last bits,
  so we check the result is still just as accurate.
- **Static (compile-time) gate.** `if const_expr(...)` is decided when the kernel is compiled. A disabled branch
  produces no code at all, which is how we guarantee untouched paths emit the original kernel.

---

## Results

Measured on one B200 with `bench_fwd_hd64.py --rounds 3`. Time is the median over the whole public call, and
65,536 query tokens are processed per call. "% of target" is throughput divided by the B200's peak compute
throughput (2250 TFLOP/s for bf16, 4500 for fp8), the yardstick flash-attention's own benchmarks use for MFU.
No attention kernel reaches 100 %.

| Variant | Before (ms) | After (ms) | Speed-up |
|---|---:|---:|---:|
| dense non-causal MHA, 8k | 5.977 | 5.239 | **1.14x** |
| dense non-causal GQA-4, 8k | 5.986 | 5.252 | **1.14x** |
| softcap causal GQA-4, 8k | 17.559 | 4.812 | **3.65x** |
| fp8 causal GQA-4, 32k | 9.622 | 9.203 | **1.05x** |
| dense causal MHA, 32k | 10.504 | 10.377 | 1.01x |
| dense causal GQA-4, 32k | 10.441 | 10.277 | 1.02x |
| dense causal MQA, 8k | 2.764 | 2.745 | 1.01x |
| lse causal GQA-4, 8k | 2.765 | 2.774 | 1.00x |
| sliding window 1024, 32k | 1.038 | 1.048 | 0.99x |
| varlen causal GQA-4 | 2.511 | 2.554 | 0.98x |
| paged KV (page 128) prefill | 4.911 | 4.965 | 0.99x |
| **Headline (geometric mean of % of target)** | **27.31 %** | **31.57 %** | |

**How to read the small numbers.** "Before" and "after" come from different processes hours apart, and on this
machine that alone moves results by about ±1 %. So a 0.98x-0.99x in this table is not by itself a slowdown.
Keep/revert decisions were made with **interleaved A/B runs**: the old and new kernels alternate in separate
processes at least 3 times, with a fixed matmul "witness" in each process to catch machine drift. The noise
floor was 1.5 %, and no change was kept that made any suite variant slower than that in the A/B.

Why the headline gain is mostly softcap: the headline is a geometric mean over 11 variants, and softcap was 6x
slower than everything else, so fixing it moves the mean the most.

---

## The changes in detail

### C1: Softcap without division (`utils.py`, `interface.py`)

**What softcap does:** `score = softcap * tanh(score / softcap)`, which smoothly limits large attention scores.

**The problem:** in the compiled kernel, `score / softcap` became an IEEE division instruction (`div.rn.f32`)
that on SM100 takes a **slow fallback subroutine for every element**. The static instruction census of the
compiled binary (`attrs`) showed 384-386 each of the fallback-related instructions `FCHK`, `CALL.REL` and
`BSSY`, which the other variants do not have. That is why softcap was 6.4x slower than plain attention.

**The fix:** the kernel computes `1.0 / softcap` once, before compiling, and multiplies by it instead.
`create_softcap_scoremod_hd64_sm100` is otherwise identical to the original `create_softcap_scoremod`.
`interface.py` picks it only when the architecture is SM100 and head_dim = head_dim_v = 64. After the change the
census shows no fallback instructions, and the kernel has about half as many instructions (10,368 → 4,886).

**Bits:** `x * (1/c)` can differ from `x / c` by at most 1 ULP (the smallest representable step) before `tanh`.
The softcap tests pass with a wide margin.

**Result:** softcap is 17.56 → 4.81 ms (**3.65x**).

### C2: Profiling markers (`flash_fwd_sm100.py`)

We added `iket.range_push(...)` / `iket.range_pop()` pairs around the waits and compute sections, for example
`sm_wait_S`, `sm_compute`, `sm_wait_stats`, `mma_wait_PO`, `mma_wait_K`, `mma_wait_V` and `corr_rescale`. With
IKET tracing on, you get nanoseconds per step for each section. These traces are what showed the waits that C3
and C4 remove. The original forward kernel had no markers, and Nsight Compute's hardware counters were not
available on this machine, so traces were the main way to see *where* time went. All benchmark numbers above
were measured with the markers compiled in.

### C3: Looser softmax ↔ correction handshake (non-causal only)

**Before:** each softmax warp computes per-row statistics (row max/sum) and hands them to the correction warps
through `pipeline_sm_stats`. After using stage `s`'s statistics, a correction warp released the slot of the
**other** stage (`q_stage - 1 - stage`). So the softmax warp for a stage was held in lock-step with the other
stage's progress, even though the correction warp was already done with its own stage's data. An IKET trace showed about **344 ns per softmax step** spent in `sm_wait_stats`.

**After:** the correction warp releases a stage's slot **as soon as it has used that stage's statistics**. The
softmax warp for that stage can move on without waiting for the other stage. `sm_wait_stats` dropped to
**about 49 ns per step**.

**Gate:** `hd64_fast_stats = hd64_fast and not is_causal and not is_local`. On causal and varlen attention the
same change was 2.6-4.0 % *slower*. We did not find out why within this work, so it is off there.

**Result:** dense non-causal MHA 5.978 → 5.44 ms (**+9.8 %**). Bit-identical.

### C4: The backward pass's idea, applied to the forward (four steps)

**Starting point:** upstream PR #2804 (`d86dabd`) sped up the head_dim-64 **backward** by giving two matrices
their own TMEM slots instead of sharing slots. That let warps stop waiting for each other. Read
`NOTE [hdim64 dedicated P/dS TMEM slots]` in `flash_bwd_sm100.py`.

**The forward's version of the problem.** At head_dim 64 the forward stores `P` in the **same TMEM columns as
`S`** (the second half of each stage's S columns). So the MMA warp could not issue the next scores
`QK_{i+1}` (which writes S) until the current `PV_i` had read P. Everything moved in lock-step:

```
before:   PV_i (reads P_i) ──► QK_{i+1} (writes S_{i+1}) ──► PV_{i+1} ──► QK_{i+2} ...
after:    QK_{i+1} (writes S_{i+1}) ──► PV_i (reads P_i) ──► QK_{i+2} ──► PV_{i+1} ...
          (legal only because P_i no longer lives where S_{i+1} is written)
```

Issuing `QK_{i+1}` earlier means the softmax warps get their next scores sooner, so they spend less time idle.
We built this in four steps and tested each one on its own:

- **4a: P gets its own columns.** At head_dim 64 the forward used TMEM columns [0, 384) of 512, so there was
  room. P for stage 0 and stage 1 now lives in columns [384, 448) and [448, 512). This is a layout change only,
  bit-identical.
- **4b: a new "softmax has read S_i" signal (`pipeline_s_consumed`).** Once P no longer protects S, the MMA
  warp needs an explicit way to know that S's columns can be overwritten. Softmax warps commit this signal right
  after loading S. The signal is committed once before the kernel starts so the very first tile is not blocked,
  the same trick the correction warps already use. Order-preserving, bit-identical.
- **4c: the MMA warp announces each O_i (`pipeline_o_acc`).** The original code relied on an implicit ordering:
  "if softmax finished, O from the previous step must be done". Reordering in 4d breaks that assumption, so the
  MMA warp now commits an explicit "O_i accumulated" signal every step, and the correction warps wait for it.
  Bit-identical.
- **4d: the actual reorder.** In the MMA loop, issue `QK_{i+1}` for both stages first, then `PV_i`. On the
  softmax side, wait for the O signal from 4c before storing P (`sm_wait_O`), because the previous `PV` might
  still be reading that P slot. IKET traces confirmed the intent: `sm_wait_S` went from 280 → 145 ns per step
  and `mma_wait_PO` from 491 → 393 ns. The measured cost of the new wait is 42 ns per step.

**Gates.** Steps 4a-4c use `hd64_fast`, which is SM100, 1-CTA, head_dim = head_dim_v = 64, and **not sliding
window**: on sliding window the extra signalling cost 2.7 % and nothing repaid it. Step 4d uses
`hd64_mma_reorder`, which additionally turns the reorder **off** for:

- **fp8:** the reorder was 33 % *slower* on fp8 (9.20 → 12.25 ms). P is stored differently there.
- **causal attention that has an lse epilogue (`return_lse` or learnable sinks) or a `score_mod` (softcap):**
  the reorder made these 2-3 % slower. This was the trickiest decision; see *How the causal gate was found*.

`hd64_mma_reorder` is set inside `__call__` rather than `__init__`, because it depends on the query dtype and on
whether `lse`/`learnable_sink` were passed, which are only known at trace time. The compile cache key in
`interface.py` already includes `lse is None`, the `score_mod` hash and the sink dtype, so a kernel compiled for
one case is never reused for another.

**Result:** non-causal a further **2-4 %**, causal MHA/GQA-4 at 32k **-2.0 % / -1.9 %** time, causal MQA **-1.2 %**.
All of C4 is bit-identical.

#### How the causal gate was found

The first version of 4d was on for every bf16/fp16 path. The A/B showed the two long causal 32k variants getting
~2 % faster, but `lse_causal_gqa4_s8k` +2.0 % and `softcap_causal_gqa4_s8k` +3.2 % *slower*. The losers and
winners differed in sequence length, which is only known at runtime, so it cannot be used in a compile-time gate.
The safe fallback was to turn 4d off for all causal attention, giving up the 2 %.

Then we asked the question the other way: *is it the shape or the feature?* We benchmarked the losers' exact
shape (batch 8, 8k, GQA-4, causal) **without** lse. That version got faster with 4d (-1.5 %), while the same
shape with lse got slower (+2.05 %) in both rounds. So the loss comes from lse, not from the shape. lse, sinks
and softcap *are* known at compile time, so the gate could be narrowed to exclude just them. That recovered the
~2 % on the causal 32k variants with no variant getting slower.

The lesson: when a change helps some cases and hurts others, look for a compile-time property that separates
them before giving up the win.

### C5: `ex2_emu_freq` 16 → 8 (non-causal and fp8)

head_dim 64 has no entry in `_TUNING_CONFIG`, so it inherited the generic default of 16. Setting it to 8 was
faster on non-causal bf16/fp16 (+1.4 % on top of C3/C4) and on fp8 (+4.3 % in the A/B). On causal, sliding window, softcap
and lse it was 1.7-2.6 % slower, so it is gated to `hd64_fast_stats` plus the fp8 head_dim-64 path.

**Bits:** this changes how often the exponent emulation is corrected, so the last bits of the softmax differ from
the original kernel. The error against a float64 reference is unchanged to 4 digits.

---

## How we know it is correct

All of the following were run on the final code:

| Check | Result |
|---|---|
| Correctness tests, full tier (40 cases: causal/non-causal, window, MHA/GQA/MQA, varlen, paged KV, split-KV, softcap, mask_mod ± block sparsity, sinks, lse, fp16/bf16/fp8, a backward guard) | **40/40 pass** |
| Every forward output is bitwise repeatable (same input twice gives same bytes; a race shows up here first) | **39/39** |
| Bit-identical to the original kernel | 20/32. The rest are the softcap (C1) and non-causal/fp8 (C5) cases, both expected |
| `compute-sanitizer --tool memcheck` | Clean: 13 known `cuGetProcAddress_v2` probes from cuda-python, also reported on the original kernel |
| `compute-sanitizer --tool racecheck` | **0 hazards** |
| Independent acceptance script (different seeds, float64 reference, includes a backward check) | Pass in every round |

The correctness tests compare each output against an **independent float64 implementation of attention**. An
output passes if `max|kernel − float64| ≤ RTOL × max|eager_same_dtype − float64| + ATOL`, where
`eager_same_dtype` is a plain PyTorch implementation at the kernel's precision. In words: the kernel may be at
most RTOL times as inaccurate as naive attention at the same dtype. RTOL is 2, or 3 for softcap and gradients,
or 8 for fp8. ATOL is a tiny floor tied to the dtype's rounding step.

---

## Known limitations and open items

- **Varlen is at the edge of the noise floor.** In the A/B, `varlen_causal_gqa4` is +1.1-1.5 % slower than the
  original, at but not above the 1.5 % floor. About 1.2 % of that was already present before the causal-gate refinement;
  its cause was not isolated. If it matters for your workload, measure varlen with C3-C5 individually
  switched off to find the source before adding a gate.
- **4d introduces a small stack spill** (40-48 bytes per thread, 11 stack slots in the compiled code): values
  that do not fit in registers are stored to and reloaded from the stack. One attempted fix, removing a duplicated pipeline state, turned out to be optimized away already;
  the compiled binary was byte-identical. Whether the spill costs anything could not be measured, because
  Nsight Compute's hardware counters were not available on this machine.
- **C3's loss on causal attention is not explained**, only measured and gated off.
- **Not explored:** other `ex2_emu_freq` values besides 8, and different tile or stage configurations for
  head_dim 64.
- **Measured on one B200** with driver 595.91.07, CUDA 13.2, torch 2.14.0, nvidia-cutlass-dsl 4.7.1. Numbers on
  other systems will differ.

---

## Where this came from

Most of this work was done by an automated planner / executor / judge loop, where an independent judge re-ran
every test and benchmark each round. It ran for 5 rounds in 3 hours. The causal-gate refinement and the final
verification were done afterwards by hand. If you want to change this code, the most useful habits from the
process were:

1. **Change one thing, then A/B it** against the previous state in alternating processes, with a witness
   benchmark.
2. **Build synchronization changes in small, bit-identical steps** (4a → 4b → 4c → 4d), running the smoke tests
   after each step, so a hang or race points to one step.
3. **Put markers around every wait before guessing** which one matters.
4. **Gate at compile time, never at runtime**, so disabled paths are guaranteed to emit the original code.
