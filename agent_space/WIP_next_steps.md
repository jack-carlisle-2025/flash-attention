> **CLOSED 2026-08-21.** The open thread below is resolved in
> `agent_space/sync_warp_independence.md`: the site-C hang was a missing
> `pipeline_S_P.consumer_release` in the ablation knob's `sync_warp` arm (not a protocol
> property), sites C/E are safe per-warp, sites B/D are genuine cross-warp alias guards
> (`tmem_layout_trace.txt`), and the remaining matrix cells are now measured. Kept for
> the record; the "leading hypothesis" here is retired.

# WIP — where we stopped, and the open thread

Status at end of session. Nothing here is finished; the bisection below is the live
experiment and it is ~70% complete.

## Question being answered

Why can't the `sync_warp` optimization ship without the TMEM dealiasing? The PR
description asserts it deadlocks; we were pinning down *which* barrier is
load-bearing and *why* it fails as a hang rather than as wrong numbers.

## Method

Added a per-site mask (`FA_WARPSYNC_SITES` env var, read in
`FlashAttentionBackwardSm100.__init__` -> `self.ws_sites`) so `sync_warp` can be
applied to any subset of the four compute-barrier sites while the rest keep the
CTA-wide `compute_sync_barrier`. Sites:

| site | what it guards | present when |
|---|---|---|
| **B** | S/P alias guard, stage 0, before the first P store | non-split only |
| **C** | post-P-store signal: convergence before `pipeline_S_P.consumer_release` + `pipeline_LSE.consumer_release` | both paths |
| **D** | dP -> dS alias guard | non-split only |
| **E** | dS / dPsum signal convergence | both paths |

Run on the **aliased** layout (`split_P_dS=False, warp_sync=True`), deterministic,
s1024 b2 h8, comparing bitwise against the all-barriers reference.
Scripts: `artifacts/bisect_sites.py`, `artifacts/bisect_run2.sh`.

**Cache hygiene matters here and cost us one invalid run.** `ws_sites` is *not* part
of the JIT compile key, so with `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` every
variant loads the first variant's cubin and everything looks bit-exact. The runner
now explicitly `env -u`'s that variable. If this becomes a permanent knob, add it to
the compile key in `interface.py`.

## Results so far (cache disabled — valid)

| sites using sync_warp | outcome |
|---|---|
| NONE (reference) | OK |
| B | OK (bit-exact) |
| D | OK (bit-exact) |
| E | OK (bit-exact) |
| BD | OK (bit-exact) |
| BE | OK (bit-exact) |
| DE | OK (bit-exact) |
| **C** | **HANG** |
| **BC** | **HANG** |
| **CD** | **HANG** |
| **CE** | **HANG** |
| **BCDE** | **HANG** |

Not yet run: BCD, BCE, BDE, CDE (BDE should complete; the other three contain C and
should hang if the pattern holds).

**Site C is necessary and sufficient for the hang**, at this config. Every subset
containing C hangs; every subset without it is bit-exact.

## What this means, and what it does not

Established: the load-bearing barrier is **not** either alias guard. Sites B and D —
the two barriers that exist *specifically* because P aliases S and dS aliases dP —
are individually removable at this config with bit-exact results. So the reason
`sync_warp` can't ship alone is (at least at this config) a **synchronization
protocol** problem at site C, not the aliasing per se.

Site C is the convergence point in front of two signals: `pipeline_S_P.consumer_release`
and `pipeline_LSE.consumer_release`. The original comment there says the syncwarp is
unnecessary "because we already have the compute_sync_barrier before this" — so the
barrier was doing double duty as the pre-arrive convergence. In the non-split path
`pipeline_S_P` carries a **fused** handshake: one mbarrier signalling both "S read"
and "P written", with the MMA warp issuing two parity-differentiated
`sync_object_empty.wait` calls per iteration (`flash_bwd_sm100.py` ~2736-2830). The
split path unfuses that into `pipeline_S_P` (S-read only) + `pipeline_P`.

**Leading hypothesis (UNTESTED):** the fused single-mbarrier-two-events protocol
requires the 8 compute warps to arrive as one atomic cohort per iteration, and the
CTA-wide barrier is what makes the cohort atomic. `sync_warp` lets the 8 arrivals
interleave across the parity boundary, so a phase completes on a mixed cohort, the
MMA warp's parity-differentiated wait is satisfied by the wrong event, and a
subsequent wait never unblocks. **Note:** a counter-argument exists — the
full/empty handshake appears to prevent a warp from lapping — so this needs a real
test, not more armchair reasoning.

## Next steps

1. Finish the matrix (BCD, BCE, BDE, CDE) to confirm C is the sole factor.
2. Localize the hang: printf-bisect per `AI/DEBUG_2CTA.md`, or dump which mbarrier
   each warp is parked on, to see whether the stall is the MMA's `S_empty.wait` or a
   compute-side `consumer_wait`.
3. Discriminate the hypothesis: does site C hang because of the *fused* S_P
   handshake, or because of the LSE release convergence? Try `sync_warp` at C with
   only the LSE release moved after a barrier, and vice versa.
4. If the fused handshake is the culprit, the interesting design question follows:
   **can the handshake be unfused without moving P?** That would decouple the two
   optimizations and let the sync win (the larger share: +7-8% marginal) apply to
   configs where TMEM columns are too scarce to dealias — notably hdim 128, which
   has no spare slots.
5. Independent of the above: the deterministic dense MQA/GQA regression (-1.0 to
   -1.6%, tracks the dealias arm) is unexplained and worth a look, since it is the
   only slice the PR makes worse.

## Also in this commit

- `draft_dobench_units_note.md` — draft note for coworkers on the
  `benchmark_attn.py` warmup/rep units mismatch (help text says iterations,
  `do_bench` takes milliseconds). Repro: `artifacts/dobench_check.py`, which
  call-counts `do_bench` and matches the ms model exactly (8/23/91 calls at
  5/10, 25/100, 200/400 on a 6.93 ms kernel).
- `artifacts/remeasure.py` + `remeasure.json` — independent from-first-principles
  re-measurement of the PR, 22 configs, agrees with the campaign numbers to the
  TFLOP in overlapping cells (+4.5% to +12.6%).
