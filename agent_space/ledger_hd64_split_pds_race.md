# Ledger: race audit of `split_P_dS` (hd64-bwd-split-tmem, d17d5ba)

Protocol: `AI/DEBUG_METHODOLOGY.md`. Every claim below is either **Observed**
(greppable in a saved artifact, cited `file:line`) or **Inferred**.

## Toolchain (pinned)

| Component | Version |
|---|---|
| GPU | NVIDIA B200, sm_100 (`torch.cuda.get_device_capability() == (10, 0)`) |
| Driver | 595.84 |
| CUDA / nvcc | 13.1, V13.1.115 |
| compute-sanitizer | 2025.4.1.0 (build 37093031) |
| torch | 2.13.0+cu130 |
| nvidia-cutlass-dsl | 4.6.2 |
| quack-kernels | 0.6.4 |
| apache-tvm-ffi | 0.1.13.post2 |
| flash-attn-4 | 4.0.0b27.dev2+gd17d5ba |
| venv | `/workspace/fa4env` |

JIT disk cache left **disabled** (`FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED` unset)
for every run in this audit, so no run can load a stale cubin.

## What the change actually is

Note on terminology: the PR moves **TMEM** (tensor memory) accumulators, not
SMEM. SMEM is touched only indirectly — the CTA-wide barrier that is being
removed also happened to stand in front of SMEM (`sdS`, `sdPsum`) traffic.

`split_P_dS` (auto-on for 1-CTA / hdim64 / 128x128 tiles) does three things:

1. **Dealias P and dS** — `flash_bwd_sm100.py:219-226`.
2. **Unfuse the S/P handshake** — `pipeline_P` (new, 1 stage) gates PV;
   `pipeline_S_P` now only carries "S has been read".
3. **Replace all 4 CTA-wide `compute_sync_barrier.arrive_and_wait()` with
   `cute.arch.sync_warp()`** — `flash_bwd_sm100.py:3231`, `:3329`, `:3457`, and the deletion at
   the old dP->dS site `:3360-3362`. In `split_P_dS` mode the compute warps run the whole main loop with **zero** CTA-wide barriers (`compute_sync_barrier` survives only in the `else` arms at `:3318`, `:3334`, `:3362`, `:3459`).

## Observed: TMEM region map (artifact `agent_space/artifacts/tmem_map.txt`)

hdim64, tile_m=tile_n=128, 1-CTA, `tmem_alloc_cols=512`:

| region | baseline | split_P_dS |
|---|---|---|
| S  | [0,128)   | [0,128)   |
| dV | [128,192) | [128,192) |
| dP | [192,320) | [192,320) |
| dQ | [192,256) | [192,256) |
| dK | [320,384) | [320,384) |
| P  | **[0,64)**    | **[384,448)** |
| dS | **[192,256)** | **[448,512)** |
| high-water | 384 | **512 (== limit, zero slack)** |

Alias pairs, baseline: `S x P`, `dP x dQ`, `dP x dS`, `dQ x dS`.
Alias pairs, split:    `dP x dQ` only (pre-existing, untouched by this PR).

**Inferred:** the dealiasing removes 3 of 4 alias pairs and introduces none, so
it cannot create a new TMEM address conflict. The residual risk is therefore not
the dealiasing itself but the *barriers that were deleted alongside it*.

## Theory ledger

### T1 — Early S release races the next QK (TMEM WAR on S)
- **Theory:** a compute warp releases the S stage after its own `t2r` load;
  the MMA warp then issues QK_{i+1} over S[0,128). If the release does not
  join all 8 compute warps, a lagging warp reads corrupted S.
- **Predicts:** `pipeline_S_P`'s *empty* mbarrier expects exactly 8 arrivals
  (one per compute warp), and the release is `sync_warp` + `elect_one`.
- **Falsified by:** an expected-arrival count of 1, or a release not guarded by
  `elect_one`.
- **Status: FALSIFIED (safe).** `pipeline_S_P` consumer_group =
  `len(self.compute_warp_ids) * self.cta_group_size` = 8*1 = 8
  (`flash_bwd_sm100.py:1201-1203`); release is
  `fence_view_async_tmem_load(); sync_warp(); elect_one -> consumer_release`
  (`flash_bwd_sm100.py:3228-3233`). The mbarrier *is* the 8-warp join, so the
  CTA-wide barrier was redundant for this edge.

### T2 — P slot is overwritten before the previous PV UMMA consumed it
- **Theory:** dedicated P has 1 stage; without a WAR guard, compute warps
  overwrite P while `mma_pdo` of iteration i-1 still reads it.
- **Predicts:** a `pipeline_P.producer_acquire` precedes the first P store, and
  `producer_acquire` is a pure *wait* (so calling it from all 256 threads is
  legal).
- **Falsified by:** `producer_acquire` containing an `arrive`, or the acquire
  being placed after the first `cute.copy(thr_copy_r2t, ...)`.
- **Status: FALSIFIED (safe).** Acquire at `flash_bwd_sm100.py:3313` sits inside
  `if stage == 0` (`:3310`) *before* the r2t copy at `:3319`.
  `cutlass.pipeline.PipelineAsyncUmma.producer_acquire` is
  `sync_object_empty.wait(...)` with no arrive (artifact
  `agent_space/artifacts/pipeline_semantics.txt`).

### T3 — `sync_warp` is too weak for the dS / dPsum / LSE / P signals
- **Theory:** the deleted CTA-wide barrier was the cross-warp join; a per-warp
  `sync_warp` lets warp A signal while warp B still has work outstanding.
- **Predicts:** every mbarrier now signalled under `sync_warp` expects one
  arrival *per compute warp* (8), i.e. the mbarrier itself joins the warps; and
  the only consumer of the data those warps produce is the MMA/load warp
  gated by that mbarrier (no compute-warp-to-compute-warp data flow).
- **Falsified by:** any of the 4 barriers expecting 1 arrival; or a
  compute-warp read of another compute warp's `sdS`/`sdPsum` slice.
- **Status: FALSIFIED (safe).** Arrival counts all 8:
  `pipeline_PdS_producer_group` (dS, P) `:1239-1242`;
  `pipeline_consumer_group_compute` (LSE, dPsum) `:1273-1276`;
  `pipeline_consumer_group_MMA_AsyncThread` (S_P) `:1201-1203`.
  The one cross-warp/cross-CTA SMEM exchange (`sdS_xchg`, `:3445-3452` / `:3470-3476`) is
  `use_2cta_instrs`-only and `split_P_dS` requires `not use_2cta_instrs`
  (`:142-155`), so it is unreachable here.

### T4 — Deleted dP->dS barrier (`:3360`) still had a job
- **Theory:** the barrier guaranteed all warps loaded dP before any warp
  overwrote it with dS; dS moved, but dP still aliases dQ.
- **Predicts:** dS's new range [448,512) is disjoint from dP [192,320) and
  dQ [192,256); dP/dQ ordering is carried by `pipeline_dP`/`pipeline_dQ`, not by
  `compute_sync_barrier`.
- **Falsified by:** any overlap of dS with dP or dQ.
- **Status: FALSIFIED (safe)** per the region map above.

### T5 — Arrive/wait imbalance -> hang or phase skew
- **Theory:** the new `producer_phase_S` toggle plus the *removal* of the
  trailing `pipeline_S_P.sync_object_full.arrive` after the main loop
  (`:2796-2799`) unbalances the S handshake; the MMA-side P waits are at
  `:2722-2725` (prologue) and `:2784-2787` (main loop). Damage would appear at
  tile boundaries or with `main_loop_iters == 0`.
- **Predicts:** a hang, or corruption that appears only for particular
  iteration-count parities / multi-tile-per-CTA schedules.
- **Falsified by:** bit-exact agreement with baseline across configs spanning
  `main_loop_iters` 0..64, both parities, single- and multi-tile-per-CTA,
  causal/local (which change the tile count), and varlen.
- **Status: FALSIFIED (safe), within the tested envelope.** Bit-exact against
  baseline across the whole dense matrix (`main_loop_iters` 0..64, both
  parities, unaligned seqlens, causal/local, GQA/MQA, softcap, fp16/bf16,
  4224 and 8192 multi-tile), varlen with ragged lengths incl. 1 and 3, under SM
  contention, across an occupancy sweep, and with interleaved split/baseline
  launches. No hang in any liveness config (`main_loop_iters == 0`,
  0-iters/many-KV-tiles, many-iters/one-KV-tile, 16k causal) under a 600 s
  subprocess watchdog. Artifact: `agent_space/artifacts/`.

### T7 — The P WAR guard is redundant in this schedule
Raised *after* M3 and AMP_M3 both came back MISSED, to distinguish "the suite is
blind" from "there is nothing to see".
- **Theory:** compute's P store for iteration i+1 is already ordered after
  PV_i's completion, because the MMA warp issues QK_{i+1} (body step 1) *before*
  PV_i (body step 5), same-warp UMMA ops complete in issue order, and compute
  cannot begin iteration i+1 until the S_full mbarrier signals QK_{i+1}
  *completion*. `pipeline_P.producer_acquire` therefore never blocks.
- **Predicts:** (a) stalling the MMA warp ~100 us between "P ready" and PV does
  not corrupt anything even with the acquire deleted; (b) deleting the acquire
  does not measurably speed the kernel up, because it was never waiting.
- **Falsified by:** AMP_M3 producing a bit mismatch, or the no-acquire build
  being measurably faster (which would mean the acquire *does* block, the window
  *is* real, and the oracle simply cannot see it — a much worse conclusion).
- **Cost to check:** ~5 min.
- **Status: CONFIRMED.** (a) The amplifier is real, not a no-op: the stalled
  build runs 45x slower (0.175 -> 7.995 ms/iter at b1/sq4096/h2, artifact
  `agent_space/artifacts/amp_timing.txt`), and both AMP_only and AMP_M3 are
  bit-exact. (b) Timing with vs without the acquire: 0.173/0.174/0.174 vs
  0.172/0.172/0.173 ms/iter — no gap beyond the cost of the deleted
  instruction itself.
- **Consequence:** the acquire is correct defensive code, not dead code. Keep
  it: it is what makes the design safe if the MMA body's QK/PV order ever
  changes. But its absence is *unobservable* from outside the kernel in this
  schedule, which is why M3 is MISSED and why that MISS is not a suite defect.

### T8 — "warp_sync without split_P_dS deadlocks" (added 2026-08-21)
- **Theory (as shipped in the PR text):** on the aliased layout the CTA-wide barriers
  are load-bearing and weakening them hangs the kernel.
- **Predicts:** the hang survives when every mbarrier arrive is kept in place; and a
  printf bisection shows the MMA warp parked on a wait whose arrivals were all issued.
- **Falsified by:** finding a site whose `sync_warp` arm simply omits an arrive.
- **Status: FALSIFIED.** Site C's `sync_warp` arm omitted `pipeline_S_P.consumer_release`
  (e5d2f8a, 1589002). With the arrive restored no subset of sites hangs; subsets
  containing both C and D give **wrong values** instead (cross-warp alias at B/D, see
  `agent_space/sync_warp_independence.md` and `artifacts/bisect_matrix_fixedknob.txt`).
  The correct statement: C/E are safe per-warp on either layout; B/D are genuine
  cross-warp guards on the aliased layout.

### T6 — Suite sensitivity (meta-theory, the load-bearing one)
- **Theory:** a green race suite means nothing unless the suite has been shown
  to fail on a real race of this exact class.
- **Predicts:** each sabotage mutant M1..M7 (see `agent_space/race_hd64_verify.py`)
  is caught.
- **Falsified by:** any mutant passing -> that mutant's race class is *outside*
  the suite's detection envelope, and must be reported as an uncovered gap.
- **Status: CONFIRMED, and it found a real limit.** See "Suite sensitivity"
  below. The suite catches every *address-level* hazard immediately (M7/M8/M9,
  under 15 s each) and catches the P write-after-read hazard once the window is
  widened (AMP_M3). It does **not** catch the removal of individual fences or
  `sync_warp` calls (M1, M2, M4, M5, M6). `race_hd64_verify.py codegen` shows
  none of those six is INERT -- every one really does delete an instruction from
  the backward PTX -- so they are genuine limits of a black-box oracle, not
  no-op mutants.

## Tool caveats recorded up front

- `compute-sanitizer --tool=racecheck` instruments **shared memory only**. It
  does **not** see TMEM (`tcgen05.ld`/`tcgen05.st`) conflicts. It therefore
  cannot confirm or deny T1/T2/T4 — those rest on the static region map plus
  the bit-exact differential.
- racecheck on this kernel has **known false positives** on the LSE/dPsum raw
  `cp.async.bulk` path (`AI/RACECHECK_TMA_HAZARD.md`; still present at
  `flash_bwd_sm100.py:1962`). Per `AI/DEBUG_METHODOLOGY.md` this makes raw
  racecheck output Tier 3. Only **differential** racecheck (signatures present
  with `split_P_dS=True` and absent with `split_P_dS=False`) is admissible.

---

## Differential compute-sanitizer (observed)

Forward cached outside the sanitizer, so every pass instruments the **backward
kernel only**. Artifacts: `agent_space/artifacts/sanitizer_<tool>_split{0,1}.txt`.

| tool | split=0 | split=1 | signatures on both paths | new on split |
|---|---|---|---|---|
| racecheck | 2049 err | 2049 err | `WAR: Read@:3368 Write@:2190` (the documented `cp.async.bulk` dPsum false positive) | **none** |
| synccheck | 448 err, launch dies | 416 err, launch dies | `Barrier error / Divergent thread(s) @ :1653` (`tmem.wait_for_alloc()` in the warp-role dispatch) | **none** |
| initcheck | 12288 err | 12288 err | `Uninitialized __global__ read @ at::native::vectorized_elementwise_kernel` — the harness's own `.abs()`, not our kernel | **none** |
| memcheck | 13 err | 13 err | `CUDA_ERROR_INVALID_VALUE on cuGetProcAddress_v2` — driver-binding noise | **none** |

**Caveat that must not be lost:** synccheck aborts in the kernel *prologue* on
both paths (`workload_ok=False`), so it never instruments the compute main loop.
Warp specialization means barriers are deliberately reached by a subset of the
block, which synccheck calls divergence. The tool best suited to checking
optimization 2 therefore contributes **nothing** here; that weight is carried by
the arrival-count proof (T3) and by mutant M9.

---

## Suite sensitivity (observed)

Artifact: `agent_space/artifacts/mutate_*.txt`, `agent_space/artifacts/ptx/`.

### Mutation results (clean run, `/tmp/mutate_v2.log`)

| mutant | outcome | expected? |
|---|---|---|
| M1 drop S load fence | MISSED | no — see below |
| M2 drop S sync_warp | MISSED | no — see below |
| M3 drop P acquire | MISSED | resolved by T7 |
| M4 drop P commit sync_warp | MISSED | no — see below |
| M5 drop P store fence | MISSED | no — see below |
| M6 drop dS sync_warp | MISSED | no — see below |
| **M7 re-alias dS onto dP** | **DETECTED** (bit mismatch, 15 s) | yes |
| **M8 re-alias P onto S** | **DETECTED** (bit mismatch, 14 s) | yes |
| **M9 both re-aliased, barriers deleted** | **DETECTED** (bit mismatch, 14 s) | yes |
| ISO_dealias_only | PASSED | yes — the two optimizations are independently sound |
| AMP_only_delay_MMA_before_PV | PASSED | yes — the amplifier alone is harmless |
| AMP_M3_no_P_acquire | PASSED | no — resolved by T7 |
| CONTROL_neutral_edit | PASSED | yes — the suite is not reacting to codegen churn |

The two results that matter most:

* **M9 DETECTED.** Weakening the synchronization *on the layout the barriers were
  written for* is caught in 14 s. So the oracle can see this exact failure mode;
  the shipped code passing is informative, not vacuous.
* **ISO_dealias_only PASSED.** Optimization 1 with optimization 2 reverted is
  also bit-exact, so the two are not covering for each other. If a future
  regression appears, this variant tells you which half to blame.

### Codegen delta per missed mutant (`codegen` mode)

Baseline backward PTX: 2420 instructions; `bar.sync` 20, `bar.warp.sync` 6,
`tcgen05.wait` 8, `fence.*` 15, `mbarrier.*` 80, `tcgen05.ld` 8, `tcgen05.st` 4.

| mutant | PTX delta | verdict |
|---|---|---|
| M1 drop S load fence | `tcgen05.wait::ld.sync.aligned` −1 | CHANGED |
| M2 drop S sync_warp | `bar.warp.sync` −1 | CHANGED |
| M3 drop P acquire | `mbarrier.try_wait.parity` −1 (−8 instrs) | CHANGED, but see T7 |
| M4 drop P commit sync_warp | `bar.warp.sync` −1 | CHANGED |
| M5 drop P store fence | `tcgen05.wait::st.sync.aligned` −1 | CHANGED |
| M6 drop dS sync_warp | `bar.warp.sync` −1 | CHANGED |

**Observed / Inferred split.** *Observed:* each mutant removes exactly the
expected instruction, and the bit-exact suite still passes. *Inferred:* for
M2/M4/M6 the runtime effect is close to nil because the data those sites move
travels on **warp-wide** `tcgen05.ld`/`tcgen05.st` instructions (8 and 4 in the
whole kernel — one per site, not one per lane), so there is no intra-warp skew
for `bar.warp.sync` to prevent; its real job at those sites is to stop the
compiler from hoisting the elected thread's arrive above the warp's stores, and
in *these binaries* it did not need to. That licenses only "the stronger
primitive was unnecessary in these binaries" (per `AI/DEBUG_METHODOLOGY.md`,
"Ablation: useful, and weaker than it feels") — not "the `sync_warp` calls are
removable". They should stay.

For M1/M5 the removed instruction is a real hardware wait; the inference is that
the intervening softmax work covers the TMEM latency on this part. Also not a
license to remove them.

### Relation to the risk the PR actually takes

The three risk classes the change creates, and the suite's power against each:

| risk | present in the PR? | detected by the suite? |
|---|---|---|
| new TMEM aliasing | **no** (proven statically, T1/T4) | yes — M7/M8/M9 caught in <15 s |
| a needed cross-warp join deleted | **no** (mbarriers are 8-arrival joins, T3) | yes — M9 is exactly this case, caught |
| P write-after-read on the new 1-stage slot | guarded by `producer_acquire` (T2), *and* independently closed by MMA program order (T7) | not observable — because there is nothing to observe (T7), not because the oracle is weak |

So coverage lines up with the risk surface. The mutants that are missed
correspond to defects the PR did not make — it removes no fence and *adds* the P
acquire — and in the one case that was chased to the bottom (M3/T7) the miss
turned out to mean the hazard is doubly guarded, not that the oracle is blind.

Residual honest gap: M1 and M5 delete real hardware waits
(`tcgen05.wait::ld` / `::st`) and are still not observed. Unlike the acquire,
those are not shown to be redundant — the reading is only that the TMEM latency
is covered by the intervening softmax work in these binaries. They must stay.
