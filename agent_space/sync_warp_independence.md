# Is the `sync_warp` optimization safe without the TMEM dealiasing?

Status: **answered** (2026-08-21). Supersedes the open thread in `WIP_next_steps.md`.
Lecture-notes version of this material: `agent_space/lecture_hd64_bwd_optimizations.md`.
Protocol: `AI/DEBUG_METHODOLOGY.md`. Observed claims cite an artifact; everything else is
marked Inferred.

Environment: B200 (sm_100), driver 595.84, CUDA 13.1, torch 2.13.0+cu130,
nvidia-cutlass-dsl 4.6.2, quack-kernels 0.6.4, venv `/workspace/fa4env`, JIT disk cache
**disabled** for every run. Scripts run with cwd `/workspace` (the repo-root
`flash_attn/__init__.py` imports the FA2 extension, which is not installed).

## TL;DR

1. **The "deadlock" was a bug in the ablation knob, not a property of the kernel.** In
   both audit commits (e5d2f8a, 1589002) the aliased-layout `warp_sync` arm at site C
   executed `sync_warp()` and then fell out of the `if/else` *without* calling
   `pipeline_S_P.consumer_release`. The MMA warp's pre-PV `sync_object_empty.wait` never
   collected its 8 arrivals, so every build with C in `sync_warp` mode hung. That is the
   entire explanation of "site C is necessary and sufficient for the hang". The fix is
   to hoist the release out of the barrier arm (`flash_bwd_sm100.py`, site C). With it,
   **no subset of sites hangs** (`artifacts/bisect_matrix_fixedknob.txt`).
   Consequently the PR #2804 description's sentence "signaling alone on the aliased
   layout deadlocks (measured)" and the 2x2 report's "DEADLOCKS" cell are wrong and
   must be corrected (see "Corrections to ship").

2. **Per-warp signalling is safe by construction at sites C and E on the aliased
   layout, and unsafe at sites B and D.** C and E front 8-arrival mbarriers
   (`pipeline_S_P` empty, `pipeline_LSE`, `pipeline_dS`, `pipeline_dPsum`), so the
   mbarrier is the cross-warp join (the T3 argument of the race audit carries over
   unchanged). B and D exist *because* P aliases S and dS aliases dP, and the t2r/r2t
   partition makes those aliases **cross-warp**: see the layout section. The fixed-knob
   bisection confirms it empirically — every subset that weakens both C and D is
   **wrong**, not hung (CD, BCD, CDE, BCDE), every subset that keeps D or keeps C is
   bit-exact at s1024 b2 h8. D's race is only masked while the CTA barrier at C
   re-converges the warps each iteration; weaken C and the warps drift far enough for a
   fast warp's dS store to land before a slow warp's dP load.

3. **So the two optimizations *can* be decoupled, at half strength.**
   (Follow-up, sections 8-10: `warp_sync` without `split_P_dS` is now a valid
   configuration defaulting to the C/E sites; the MMA loop issues the next QK before the
   PV wait on the dealiased layout (`mma_qk_first`); and the shipped default is
   `warp_sync` whenever eligible + `split_P_dS` (with the reorder) everywhere except
   deterministic causal — no cell of the 124-config ablation below 0.994x.) The shippable
   sync-only variant on the aliased layout is `sync_warp` at C and E with B and D kept
   as real joins. The join at B/D need not be CTA-wide: the hazard is confined to the
   pair of warps sharing a TMEM lane quad (warp `w` and `w+4`), so a 64-thread named
   barrier per lane quad is the weakest join that is still correct by construction
   (`FA_PAIR_BARRIER_BD=1`). Measured numbers: see "Benchmark of the arms".

## 1. Root cause of the hang (Observed)

`git show e5d2f8a:flash_attn/cute/flash_bwd_sm100.py`, site C:

```python
                elif const_expr(self.warp_sync):
                    cute.arch.sync_warp()
                else:
                    self.compute_sync_barrier.arrive_and_wait()
                    if const_expr(not self.tile_hdim == 192):
                        with cute.arch.elect_one():
                            pipeline_S_P.consumer_release(consumer_state_S_P_dP)
```

The `consumer_release` is inside the `else`. 1589002 only added the `"C" in
self.ws_sites` guard and kept the structure. `pipeline_S_P.sync_object_empty` is
initialised for 8 arrivals (`:1201-1203`); with zero arrivals the MMA warp blocks forever
at `pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)` before `mma_pdo_fn`
(`:2769` / `:2831`), the compute warps block at the next `pipeline_S_P.consumer_wait`
(which needs QK_{i+1}, which the MMA warp issues only after PV_i), and the launch never
returns. Nothing about parity, cohorts, or phase skew is involved; the "leading
hypothesis" in `WIP_next_steps.md` is retired.

Falsifiable prediction made before the run: with the release restored, `C` alone is
bit-exact and no subset hangs. Observed: confirmed, 15/15 subsets terminate
(`artifacts/bisect_matrix_fixedknob.txt`).

What the earlier evidence actually showed: the 2x2 harness's `warpsync` probe and the
`FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC` assert were both built on this knob, so they
measured the knob bug. Mutant **M9** is unaffected — it re-aliases P/dS inside the
*split* path, where there is no B/D barrier at all and the MMA's next QK races the P
store; its bit mismatch is genuine and still licenses "the oracle can see a real race".

## 2. Why B and D are genuine guards: the TMEM partition (Observed)

`artifacts/tmem_layout_trace.py` evaluates `copy_utils.make_tmem_copy` (Ld32x32b x32 for
t2r, St32x32b x16 for r2t, `num_wg=2`) on identity tensors — pure layout algebra, no
launch. Output (`artifacts/tmem_layout_trace.txt`), for compute warp `w = warp_idx % 4`
in warpgroup `g`:

| | S read (t2r), TMEM cols of S[0,128) | P write (r2t), TMEM cols of P[0,64) |
|---|---|---|
| g = 0 | lanes [32w,32w+32), cols **[0,32)** and [64,96) | lanes [32w,32w+32), cols [0,16) and **[32,48)** |
| g = 1 | lanes [32w,32w+32), cols **[32,64)** and [96,128) | lanes [32w,32w+32), cols **[16,32)** and [48,64) |

On the aliased layout P occupies TMEM cols [0,64) — the same physical columns as S's
first 64 columns. So warp (g=0, w) stores P into cols [32,48), which warp (g=1, w) reads
as S stage 0; and warp (g=1, w) stores P into cols [16,32), which warp (g=0, w) reads as
S stage 0. Same lanes, different warps: a **cross-warp write-after-read**. The dS-over-dP
alias has the identical structure (dS cols [0,64) of the dP region; same partition).

Consequences (Inferred):

- Site B (fence `tcgen05.wait::ld` + join before the first P store) and site D (same
  before the first dS store) are load-bearing on the aliased layout. `sync_warp` there
  only orders a warp against *itself*, which the hardware already guarantees; it does
  nothing for the cross-warp pair.
- The only conflicting pair is (warp `4+w`, warp `8+w`): the 4 lane quads are mutually
  independent. So the *minimal* correct join at B/D is a 64-thread barrier per lane quad,
  not the 256-thread compute barrier. Implemented as `NamedBarrierBwdSm100.ComputePair{0..3}`
  (ids 6-9, unused elsewhere in this kernel; epilogue uses 1-2, Compute 3, dQaccReduce 4,
  TmemPtr 5) selected by `warp_idx % 4`, behind `FA_PAIR_BARRIER_BD=1`.
- Why "B alone" and "D alone" were bit-exact in the old matrix and still are: the S loads
  are issued by all 8 warps within a few cycles of the same mbarrier flip and the first P
  store comes a full exp stage later; likewise for dP/dS *as long as the CTA barrier at C
  has just re-converged the warps*. That is timing, not ordering. The new matrix shows D's
  window opening the moment C stops re-converging (CD wrong, D alone fine). B's window
  did not open at this shape even with C and E weakened (BCE bit-exact) — it is narrower,
  but it is the same class of hazard and is not licensed by a green run.

## 3. Fixed-knob bisection matrix (Observed)

`artifacts/bisect_run3.sh` + `bisect_sites.py`; aliased layout (`split_P_dS=False,
warp_sync=True`), deterministic, s1024 b2 h8 bf16, bitwise vs the all-barrier reference,
240 s timeout per variant, one process per variant, disk cache unset.

| sites using `sync_warp` | old knob (1589002) | fixed knob |
|---|---|---|
| NONE (reference) | OK | OK |
| B, D, E, BD, BE, DE | bit-exact | bit-exact |
| **C** | **HANG** | **bit-exact** |
| CE, BC, BCE, BDE | HANG / not run | **bit-exact** |
| **CD, BCD, CDE, BCDE** | HANG / not run | **WRONG** (66k-367k elements differ, max 0.08-0.18) |

Reading: the hang is gone everywhere; the wrong-answer set is exactly {subsets ⊇ {C, D}}.

## 4. Multi-config sweep of the candidate variants (Observed)

`artifacts/sweep_variants.py`: 12 configs (incl. `main_loop_iters == 0`, ragged
multi-tile 4224, sq != sk GQA, causal, local window, fp16, 8k), deterministic, each
variant run 3x per config against the all-barrier reference; then the same under a
background stream of 8192^3 bf16 GEMMs to perturb warp scheduling.

Raw output: `artifacts/sweep_variants_output.txt` (the local-window config needed a
kwarg fix and was run, with the two fp16 configs, in a second invocation; the first
invocation's traceback at that point is harmless).

| variant | what it is | plain: bit-exact configs | under contention |
|---|---|--:|--:|
| `CE` | sync_warp at C and E, CTA barrier at B and D | **12/12** | **12/12** |
| `CE+pair` | sync_warp at C and E, 64-thread lane-quad barrier at B and D | **12/12** | **12/12** |
| `BD` | sync_warp at B and D only (C and E keep the CTA barrier) | 12/12 | 12/12 |
| `BCDE` | sync_warp at all four sites | 1/12 | 1/12 |

`BCDE` fails on every config except `sq128 sk256` (`main_loop_iters == 0`, so the loop
body that contains site D never executes — consistent with D being the site that
fires). Mismatches are large (max |delta| up to 0.74 in dq, 0.60 in dk; hundreds of
thousands of elements at 8k) and hit dq *and* dk, which both consume dS: the corrupted
value is the dS fragment overwritten before the partner warp's dP load, exactly the
hazard the layout section predicts. `BD` stays bit-exact everywhere — the same timing
masking as in the matrix: the CTA barriers at C and E re-converge the 8 warps every
half-iteration, so the B and D windows never open. That is why "B alone / D alone OK"
in the old matrix was never evidence of safety.

Inferred from the above: the variants `CE` and `CE+pair` are correct by construction
(every cross-warp edge is joined by an 8-arrival mbarrier or by a barrier that covers
the conflicting pair) **and** pass the same differential oracle, plain and perturbed,
that catches M7/M8/M9 and `BCDE`. They are the candidates for a sync-only mode; the
next section prices them.


## 5. Benchmark of the arms (Observed)

`artifacts/bench_arms.py` → `artifacts/bench_arms_output.txt`, `bench_arms.json`. Same
22-config grid and timing method as `remeasure.py` (sustained CUDA-event trains, 4
rounds, arm order rotated each round, first iteration dropped, median; clocks unlocked,
1965 MHz / ~200 W idle before and after). Six arms, all 1-CTA hdim64 128x128, speedup =
baseline ms / arm ms:

- `baseline` — pre-PR main (aliased layout, 4 CTA barriers)
- `CE` — aliased, sync_warp at C/E, CTA barrier at B/D — *safe by construction*
- `CEpair` — aliased, sync_warp at C/E, 64-thread lane-quad barrier at B/D — *safe by construction*
- `BCDE` — aliased, sync_warp at all four — **wrong answers** (the bench's own
  deterministic check flagged it on all 4 det configs, as expected); included only as
  the upper bound of "what would sync-alone be worth if B/D were free"
- `dealias` — `split_P_dS=True, warp_sync=False`
- `both` — `split_P_dS=True, warp_sync=True`, what PR #2804 ships

| config | baseline TF/s | `CE` | `CEpair` | `BCDE` (unsafe) | `dealias` | `both` (PR) |
|---|--:|--:|--:|--:|--:|--:|
| s1k b64 32:32 dense bf16 | 564 | 1.043x | 1.048x | 1.068x | 0.990x | 1.053x |
| s1k b64 32:32 causal bf16 | 403 | 1.007x | 1.001x | 1.026x | 1.004x | 1.042x |
| s2k b32 32:32 dense bf16 | 656 | 1.052x | 1.056x | 1.085x | 0.984x | 1.062x |
| s2k b32 32:32 causal bf16 | 525 | 1.012x | 1.004x | 1.029x | 1.003x | 1.053x |
| s4k b16 32:32 dense bf16 | 714 | 1.060x | 1.064x | 1.096x | 0.980x | 1.068x |
| s4k b16 32:32 causal bf16 | 623 | 1.009x | 1.007x | 1.022x | 1.001x | 1.062x |
| s8k b8 32:32 dense bf16 | 747 | 1.062x | 1.071x | 1.105x | 0.979x | 1.077x |
| s8k b8 32:32 causal bf16 | 689 | 1.005x | 1.005x | 1.021x | 0.998x | 1.068x |
| s16k b4 32:32 dense bf16 | 768 | 1.063x | 1.073x | 1.107x | 0.976x | 1.074x |
| s16k b4 32:32 causal bf16 | 727 | 1.011x | 1.010x | 1.023x | 0.998x | 1.073x |
| s32k b2 32:32 dense bf16 | 778 | 1.064x | 1.074x | 1.112x | 0.975x | 1.078x |
| s32k b2 32:32 causal bf16 | 750 | 1.009x | 1.009x | 1.024x | 0.997x | 1.079x |
| s4k b16 32:8 dense bf16 | 763 | 1.030x | 1.038x | 1.074x | 1.014x | 1.061x |
| s4k b16 32:8 causal bf16 | 633 | 1.010x | 1.031x | 1.095x | 1.019x | 1.080x |
| s16k b4 32:8 dense bf16 | 839 | 1.031x | 1.040x | 1.086x | 1.014x | 1.072x |
| s16k b4 32:8 causal bf16 | 759 | 1.008x | 1.043x | 1.121x | 1.025x | 1.101x |
| s4k b16 32:32 dense det bf16 | 698 | 1.012x | 1.010x | 1.015x | 0.988x | 0.996x |
| s4k b16 32:32 causal det bf16 | 601 | 1.015x | 1.011x | 1.030x | 0.995x | 1.015x |
| s16k b4 32:32 dense det bf16 | 758 | 1.007x | 1.005x | 1.011x | 0.984x | 0.986x |
| s16k b4 32:32 causal det bf16 | 702 | 1.019x | 1.019x | 1.034x | 0.997x | 1.012x |
| s8k b8 32:32 dense fp16 | 731 | 1.065x | 1.068x | 1.103x | 0.975x | 1.073x |
| s8k b8 32:32 causal fp16 | 669 | 1.010x | 1.008x | 1.029x | 0.999x | 1.076x |

| slice | n | `CE` | `CEpair` | `BCDE` (unsafe) | `dealias` | `both` (PR) | `CEpair`/`both` |
|---|--:|--:|--:|--:|--:|--:|--:|
| all 22 | 22 | 1.027x | 1.031x | 1.059x | 0.995x | 1.057x | 0.976x |
| non-det dense | 9 | 1.052x | 1.059x | 1.093x | 0.987x | 1.069x | 0.991x |
| non-det causal | 9 | 1.009x | 1.013x | 1.043x | 1.005x | 1.070x | 0.946x |
| deterministic MHA | 4 | 1.013x | 1.011x | 1.022x | 0.991x | 1.002x | 1.009x |


Reading (Inferred from the table):

- **Sync-only is real and worth having on the dense non-causal slice: `CEpair` +5.9%
  geomean vs `both` +6.9%** — 86% of the PR's win with zero TMEM cost, i.e. the part of
  the design that could carry over to hdim 128 (no spare TMEM columns). `CE` (CTA
  barriers kept at B/D) is within a point of `CEpair`; the pair barrier buys +0.4-1.0%
  on dense and up to +3.5% on GQA causal (s16k 32:8: 1.008x → 1.043x).
- **On causal it is not.** `CE`/`CEpair` are +1% on causal MHA where `both` is +4-8%.
  With causal masking the tiles are shorter and the S/P handshake — the *dealiased*
  part of the PR (S released right after the TMEM load so the next QK overlaps the
  softmax) — is what matters; per-warp signalling alone cannot shorten that critical
  path. That matches the 2x2 report's attribution (dealias contributes more on
  causal) and explains why `dealias` alone was +3-11% causal on 08-20 in that report.
- **The unsafe upper bound `BCDE` is only ~3 points above `CEpair`** (dense 1.093x vs
  1.059x). So most of the value of retiring B/D comes from the dealiasing's handshake
  change, not from the barriers themselves; a hypothetical "free" B/D is not a big prize.
- **Today `dealias` alone is slightly negative on dense MHA (-1 to -2.5%)** and `both`
  is +5-8%, while on 08-20 `dealias` alone measured +2.5-4.8%. Both days agree that the
  signalling is the larger share; today's data says the dealiasing on its own does not
  pay on dense MHA on this box at all. Together with the flat deterministic slice in
  section 6, this is a second sign that the `dealias` arm's contribution is smaller and
  less stable than the PR text states; the combined arm's dense/causal numbers are what
  reproduce.
- Deterministic MHA: everything is within ±2%; `CEpair` is +1.1% and `both` +0.2%.

Caveat: unlocked clocks, single box, one day; the bracket to trust is ~±1 point on the
geomeans (the rotating interleave removes drift, not noise). `nvidia-smi -lgc` is
refused in this container.

## 7. Recommendation

1. **Ship PR #2804 as is for hdim 64** (`both` is best or tied-best on every
   non-deterministic slice), but **correct its text**: the "deadlocks" claims become the
   B/D-cross-warp statement (already edited into `PR_DESCRIPTION_hd64_bwd.md` and
   `PR_BODY_2804.md`; re-run `update_pr_2804.sh`).
1b. **Consider sync-only (`warp_sync=True, split_P_dS=False`, now a valid
   configuration) as the default for `deterministic=True` and for small grids** — it is
   ≥ the PR there and has no regression cells (section 8).
2. **Treat the sync-only variant as the hdim-128 follow-up.** `CEpair` delivers most of
   the dense win without TMEM. For hdim 128 the sites and mbarrier arrival counts need
   re-deriving (2-CTA path, different pipelines, `pipeline_dS` doubling as the S-read
   signal) — nothing here transfers automatically except the method: classify each
   barrier site as mbarrier-fronted (per-warp OK) or alias-guard (needs a join covering
   the conflicting warps), and check the join's scope against the TMEM partition.
3. **Do not promote `FA_WARPSYNC_SITES` / `FA_PAIR_BARRIER_BD` to API.** They are in the
   JIT compile key now (so the cache pitfall in `WIP_next_steps.md` is closed), but they
   remain env-driven debug knobs; the aliased `warp_sync` combination stays behind
   `FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC`, whose message now says "ablation-only"
   rather than "deadlocks".

## Open items

- ~~The early "S read" release is not on the MMA critical path under the current loop order.~~
  **Done in section 10** (`mma_qk_first`, default on with `split_P_dS`). Original note:
  `QK_{t+2}` is issued after the blocking `P_{t+1}` wait before `PV_{t+1}` (`flash_bwd_sm100.py`
  MMA main loop), so the dealiased handshake cannot let the next QK issue earlier as the PR
  text claims; the measured ≈0 effect of `dealias` alone is consistent with that. What the
  dealiasing buys today is retiring sites B/D (in combination with `warp_sync`). What it
  *enables* is hoisting `QK_{t+2}` above the PV wait (legal only with P off S), which would
  hide the QK latency compute eats at the top of every iteration; it must fit `Q_stage=2`, so
  the issue point is after `dK_t` releases `Q_t`. Not attempted. See the lecture notes
  `agent_space/lecture_hd64_bwd_optimizations.md`, §3.3.

- The deterministic-MHA slice of the PR did not reproduce today (section 6) and the
  `dealias` arm is negative on dense MHA (section 5). Not a sync_warp question; worth a
  locked-clock re-run before the PR numbers are quoted again.
- Site B's window never opened in any run (BCE bit-exact, BD bit-exact under
  contention). It is the same hazard class as D and must keep its join, but an
  amplifier (stall the partner warp between its mbarrier wake-up and its `tcgen05.ld`)
  would make the suite *demonstrate* it, as AMP_M3 did for the P acquire.
- `synccheck` still cannot run on this kernel; the arrival-count argument for C/E is
  source-level.


## 6. Today's re-measurement of PR #2804 as shipped (Observed)

`artifacts/remeasure_2026-08-21.{txt,json}` (same script and grid as
`artifacts/remeasure.py`; 22 configs; sustained trains, 4 interleaved rounds, median):

| config | stored (08-20) before → after | stored x | today before → after | today x |
|---|---|--:|---|--:|
| s1k b64 32:32 dense bf16 | 558 → 597 | 1.070x | 564 → 595 | 1.056x |
| s1k b64 32:32 causal bf16 | 395 → 420 | 1.063x | 403 → 421 | 1.044x |
| s2k b32 32:32 dense bf16 | 644 → 701 | 1.088x | 659 → 697 | 1.057x |
| s2k b32 32:32 causal bf16 | 518 → 553 | 1.067x | 526 → 555 | 1.055x |
| s4k b16 32:32 dense bf16 | 697 → 770 | 1.105x | 715 → 763 | 1.068x |
| s4k b16 32:32 causal bf16 | 610 → 661 | 1.085x | 625 → 663 | 1.061x |
| s8k b8 32:32 dense bf16 | 728 → 816 | 1.121x | 748 → 805 | 1.076x |
| s8k b8 32:32 causal bf16 | 671 → 732 | 1.091x | 689 → 736 | 1.068x |
| s16k b4 32:32 dense bf16 | 745 → 836 | 1.122x | 768 → 825 | 1.075x |
| s16k b4 32:32 causal bf16 | 710 → 775 | 1.092x | 727 → 780 | 1.073x |
| s32k b2 32:32 dense bf16 | 754 → 850 | 1.126x | 778 → 839 | 1.077x |
| s32k b2 32:32 causal bf16 | 731 → 804 | 1.100x | 750 → 810 | 1.080x |
| s4k b16 32:8 dense bf16 | 775 → 821 | 1.058x | 764 → 813 | 1.065x |
| s4k b16 32:8 causal bf16 | 637 → 690 | 1.083x | 633 → 686 | 1.083x |
| s16k b4 32:8 dense bf16 | 856 → 915 | 1.069x | 842 → 902 | 1.070x |
| s16k b4 32:8 causal bf16 | 765 → 855 | 1.116x | 759 → 839 | 1.105x |
| s4k b16 32:32 dense det bf16 | 684 → 715 | 1.045x | 699 → 696 | 0.996x |
| s4k b16 32:32 causal det bf16 | 592 → 625 | 1.056x | 601 → 611 | 1.016x |
| s16k b4 32:32 dense det bf16 | 733 → 773 | 1.055x | 758 → 749 | 0.987x |
| s16k b4 32:32 causal det bf16 | 685 → 732 | 1.069x | 702 → 711 | 1.012x |
| s8k b8 32:32 dense fp16 | 707 → 795 | 1.124x | 731 → 785 | 1.074x |
| s8k b8 32:32 causal fp16 | 655 → 716 | 1.094x | 669 → 721 | 1.077x |

Geomean speedup: all 22 — stored 1.086x, today 1.058x; non-deterministic (18) — stored
1.093x, today 1.070x; deterministic MHA (4) — stored 1.056x, **today 1.003x**
(0.987x–1.016x). The non-deterministic slice reproduces the PR within ~2 points (today's
baselines run 1-3% faster than on 08-20 and the optimized arm 1-2% slower, consistent
with an unlocked-clock box). The deterministic MHA slice does **not** reproduce today: it
is flat, with one cell at -1.3%. That slice was already the weakest in every earlier
campaign (+1.3% dealias-only, +4-7% both) and it is the one the PR's own regression
(deterministic dense MQA/GQA) lives in; treat "+4-7% deterministic" in the PR
description as not robust across days on this box. Not investigated further here
(out of scope for the sync_warp question; see "Open items").



## 8. Knob fixed for real: `warp_sync=True, split_P_dS=False` is now a valid configuration

Follow-up to sections 1-5. Two changes:

- `FlashAttentionBackwardSm100.__init__`: with `FA_WARPSYNC_SITES` unset, the aliased
  layout now defaults to `ws_sites = {C, E}` (the dealiased layout keeps `{B, C, D, E}`,
  where B and D do not exist). `FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC=1` is required
  only when `FA_WARPSYNC_SITES` explicitly names B or D on the aliased layout without
  `FA_PAIR_BARRIER_BD=1` — i.e. the bisection's known-wrong builds.
- `bench_hd64_2x2.py`: the `warpsync` arm is no longer marked invalid, and a fifth arm
  `warpsync_pair` (`FA_PAIR_BARRIER_BD=1`) is added. Arms now carry an env dict; the
  knobs are in the JIT compile key so one process builds all five kernels. The
  bit-exact-vs-baseline gate on deterministic configs is unchanged, so a regression
  would show as EXCLUDED rather than a number.

### 2x2 (now 2x2+1) rerun, same regime as the 08-20 campaign

`agent_space/bench_hd64_2x2.py --sweep all --rounds 5` → `artifacts/bench_2x2_all_2026-08-21.json`,
`bench_2x2_run_2026-08-21.log`; full 124-row TFLOP/s table in
`artifacts/bench_2x2_table_2026-08-21.md` (`render_2x2_table.py`). `do_bench` 5/10 ms,
5 rotating rounds, 45 s soak — the same burst-leaning regime as the 08-20 campaign, so
compare against that table, not against section 5's sustained numbers. **Correctness
gate: 0 exclusions** — `warpsync` and `warpsync_pair` are bit-exact vs baseline on all
62 deterministic configs.

| slice (geomean vs baseline) | n | dealias | **warpsync** (C/E) | **warpsync_pair** | both (PR) |
|---|--:|--:|--:|--:|--:|
| all | 124 | 1.006x | 1.025x | 1.029x | 1.048x |
| non-deterministic | 62 | 1.012x | 1.040x | 1.050x | 1.089x |
| deterministic | 62 | 0.999x | 1.010x | 1.009x | 1.009x |
| non-det dense (MHA/GQA/MQA) | 26 | 1.000x | 1.057x | 1.064x | 1.080x |
| non-det causal | 24 | 1.022x | 1.024x | 1.040x | 1.104x |
| non-det MHA 32:32 dense | 10 | 0.981x | 1.085x | 1.084x | 1.089x |
| non-det MHA 32:32 causal | 10 | 1.009x | 1.027x | 1.024x | 1.102x |
| varlen | 12 | 1.004x | 1.036x | 1.035x | 1.047x |
| local | 12 | 1.015x | 1.008x | 1.010x | 1.043x |
| fp16 | 12 | 0.990x | 1.035x | 1.035x | 1.053x |

Reading (Inferred):

- Sync-only at C/E captures **essentially all of the PR's dense-MHA win** (1.085x vs
  1.089x on 32:32 dense; on s4k/s8k it is ahead: 805 vs 781, 810 vs 803 TF/s) and ~70%
  of the dense win overall; on **causal** it is a quarter of it (1.024x vs 1.104x) — same
  split as the sustained run in section 5.
- The pair barrier is worth +1-2 points on GQA/MQA dense and causal (it lets the four
  lane quads drift independently), nothing on MHA 32:32.
- The small-grid configs (b1, h4:4) are where `warpsync_pair` **beats** the PR
  (1.138x vs 1.127x at s16k; 1.096x vs 1.079x at s4k): there the dealiased handshake's
  extra P pipeline costs more than it gains and per-warp signalling is the whole win.
- **Deterministic**: `warpsync` is ≥ `both` on 50 of 62 configs and never below 0.995x,
  whereas `both` regresses to 0.976-0.986x on h4:4 and dense MHA/MQA ≥ 4k. Sync-only is
  the better deterministic default; the PR's deterministic regressions track the
  `dealias` arm (0.979-0.987x in those cells), as the 08-20 report already inferred.
- Whole-campaign drift vs 08-20: `both` 1.048x today vs 1.070x, `dealias` 1.006x vs
  1.027x; baselines today are 1-3% faster. Unlocked clocks; the arms within a run are
  paired, the two days are not.



## 9. Default policy change and its validation

Change (`flash_bwd_sm100.py`): `warp_sync` defaults to on whenever the shape is eligible;
`split_P_dS` defaults to on only when eligible **and** `deterministic=False`. Rationale:
section 8's rule scoring — the per-cell oracle over 124 configs is 1.052x, `both`
everywhere 1.048x with six cells < 0.99x (worst 0.976x), `det -> sync-only else both`
1.049x with **no** cell < 0.99x (worst 0.997x), i.e. within 0.3 points of the oracle;
finer branches (small grids, dense-vs-causal in the deterministic slice) buy ≤ 0.1 point
and were not adopted. `test_default_policy` in `tests/cute/test_hd64_split_pds_race.py`
pins the rule and the per-layout `ws_sites`.

Validation: the 2x2 harness gained a `default` arm (`split_P_dS=None, warp_sync=None`)
that is gated bit-exact against `baseline` on every deterministic config like the others.

Rerun: `bench_hd64_2x2.py --sweep all --rounds 5`, six arms →
`artifacts/bench_2x2_all_default_2026-08-21.{json,log}`, table
`bench_2x2_table_default_2026-08-21.md`, checker `check_default_arm.py`.
**0 exclusions**: `default` is bit-exact vs `baseline` on all 62 deterministic configs.

| slice (geomean vs baseline) | n | dealias | warpsync | warpsync_pair | both | **default** |
|---|--:|--:|--:|--:|--:|--:|
| all | 124 | 1.008x | 1.028x | 1.031x | 1.051x | 1.047x |
| non-deterministic | 62 | 1.017x | 1.044x | 1.054x | 1.095x | 1.086x |
| deterministic | 62 | 0.999x | 1.011x | 1.009x | 1.009x | 1.009x |
| non-det dense | 26 | 1.003x | 1.063x | 1.069x | 1.085x | 1.079x |
| non-det causal | 24 | 1.029x | 1.028x | 1.044x | 1.111x | 1.096x |
| varlen | 12 | 1.008x | 1.040x | 1.039x | 1.052x | 1.049x |
| local | 12 | 1.015x | 1.008x | 1.010x | 1.043x | 1.037x |
| fp16 | 12 | 0.996x | 1.041x | 1.038x | 1.057x | 1.055x |

Cells < 0.99x: `both` 6 (worst 0.974x), **`default` 0 (worst 0.995x)** — the regression
slice is gone, which was the point of the change.

`default` vs the arm it resolves to (`check_default_arm.py`): deterministic →
`warpsync`, ratio 0.998 (0.975..1.007); non-deterministic → `both`, ratio **0.992**
(0.954..1.008), 14 cells more than 2% apart, all in the same direction. Since those are
the same resolved flags, same `ws_sites`, same compile inputs (`interface.py` passes
`None` straight through), that had to be either a codegen difference or a measurement
artifact. Checked on the worst cell (s8k b4 32:1 causal, 0.954 in the sweep) with a
sustained alternating A/B, 6 rounds x 119 iterations, CUDA events
(`artifacts/default_vs_both_ab.txt`): `both` 3.4663 ms, `default` 3.4677 ms, explicit
`split_P_dS=None, warp_sync=None` 3.4670 ms — **0.04% apart**. So the kernels are
identical and the 0.8% sweep-level gap is positional: with `do_bench` at 5/10 ms
windows each arm is timed for ~1-2 iterations, and `default` is always the last arm,
immediately after `both`. The rotating start shares drift *across rounds*; it does not
remove the within-round neighbour effect at such short windows. This is the same
short-window fragility documented in `draft_dobench_units_note.md`, now seen from the
other side. Consequence for reading any table from this harness: differences of ≤ 1%
between adjacent arms are not resolvable; the section-5 sustained numbers are the ones
to quote for sub-percent claims.

Net: the shipped default now measures 1.086x non-deterministic / 1.009x deterministic
in this regime (identical to `both` / `warpsync` within measurement), with no
regression cell. Remaining headroom to the per-cell oracle is 0.8 points and is
noise-level per cell.



## 10. The MMA-loop reorder the dealiasing enables (`mma_qk_first`)

Section 9's open item, done. In the original loop every `QK_{t+1}` is issued *after* the
blocking wait for `P_t` in front of `PV_t`, so releasing S early never let a QK issue
earlier. On the dealiased layout (P off S) the MMA warp may legally issue `QK_{t+1}` before
`PV_t`: trip $t$ becomes `[QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}]` (prologue issues `QK_0`,
`dP_0` only; the last PV moves to the tail). `Q_stage = 2` is respected: `Q_t` and `Q_{t+1}`
are the two live tiles at the QK, and `Q_{t+2}` loads after `dK_t` releases `Q_t`. dV uses a
dynamic `zero_init=not accumulate_dV` like dK. Knob `FA_MMA_QK_FIRST` (default on with
`split_P_dS`; in the compile key).

Correctness (`artifacts/qkfirst_check.py` → `qkfirst_check_output.txt`): bit-exact vs the
original order on 9 configs incl. `main_loop_iters == 0`, ragged multi-tile, GQA, local,
causal; 3 repeats; no hangs. The 2x2 rerun's deterministic gate: 0 exclusions.

Sustained, 22 configs (`artifacts/bench_arms_qkfirst_output.txt`, `.json`), speed-up vs
baseline:

| slice | n | both | **both + qkfirst** | ratio |
|---|--:|--:|--:|--:|
| all | 22 | 1.057x | 1.064x | 1.007 |
| non-det dense | 9 | 1.068x | 1.076x | 1.008 |
| non-det causal | 9 | 1.071x | 1.072x | 1.001 |
| GQA 32:8 | 4 | 1.079x | 1.086x | 1.006 |
| deterministic MHA | 4 | 1.002x | **1.022x** | 1.020 |

Never meaningfully worse than `both`; long dense sequences gain the most (s16k 1.075x →
1.085x, s32k 1.077x → 1.088x, GQA dense s16k 1.069x → 1.085x), and the deterministic dense
cells flip from regressions (0.987x/0.993x) to gains (1.009x/1.013x).

2x2 harness, 124 configs, 7 arms (`artifacts/bench_2x2_table_qkfirst_2026-08-21.md`,
`bench_2x2_all_qkfirst_2026-08-21.{json,log}`): `both_qkfirst` is the best arm in 74/124 cells.

| slice | n | dealias | warpsync | warpsync_pair | both | **both_qkfirst** | default |
|---|--:|--:|--:|--:|--:|--:|--:|
| all | 124 | 1.009x | 1.028x | 1.033x | 1.052x | 1.056x | 1.050x |
| non-det | 62 | 1.017x | 1.046x | 1.056x | 1.096x | 1.096x | 1.092x |
| deterministic | 62 | 1.000x | 1.011x | 1.009x | 1.010x | 1.017x | 1.009x |
| non-det dense | 26 | 1.003x | 1.063x | 1.071x | 1.086x | 1.088x | 1.084x |
| non-det causal | 24 | 1.029x | 1.031x | 1.048x | 1.112x | 1.103x | 1.098x |
| varlen | 12 | 1.008x | 1.043x | 1.040x | 1.053x | 1.062x | 1.060x |
| local | 12 | 1.015x | 1.009x | 1.010x | 1.043x | 1.052x | 1.045x |
| fp16 | 12 | 0.998x | 1.041x | 1.039x | 1.059x | 1.068x | 1.053x |

(`default` here still reflects the pre-§10 policy — sync-only for deterministic — and sits
one arm after `both_qkfirst` in the rotation; the ≤1% gaps to `both_qkfirst` on non-det
are the positional artifact of section 9.)

Policy rescoring (`artifacts/score_policies.py`, oracle 1.061x):

| rule | all | det | worst cell | cells < 0.99 |
|---|--:|--:|--:|--:|
| det → warpsync, else both_qkfirst (section 9 policy + reorder) | 1.053x | 1.011x | 0.995x | 0 |
| both_qkfirst everywhere | 1.056x | 1.017x | 0.983x | 1 |
| **det & causal → warpsync, else both_qkfirst** | 1.054x | 1.013x | 0.994x | 0 |
| det & causal & s ≥ 16k → warpsync, else both_qkfirst | 1.056x | 1.017x | 0.994x | 0 |

`both_qkfirst` beats sync-only in 40/62 deterministic cells and loses by >1% in 6 — all
long-sequence deterministic **causal** (s16k/s32k causal MQA/GQA, causal varlen; worst
0.983x). The seqlen-gated rule scores best but is a noise-level heuristic; the shipped
policy is the third row: **`split_P_dS = eligible and not (deterministic and is_causal)`**,
`warp_sync = eligible`, `mma_qk_first = split_P_dS`. Pinned by `test_default_policy`.

Mechanism note for the lecture: this closes the §3.3 caveat — the early S release is now
consumed by a QK that really is issued a softmax earlier, and the measured gain is where the
compute warps used to stall on S-full at the top of each iteration: long dense sequences
and the deterministic path (where that stall was not hidden behind anything else).

## Corrections to ship

- PR #2804 description, "Ablation" paragraph and optimization 2's last sentence: replace
  "signaling alone on the aliased layout deadlocks (measured)" with: signalling alone is
  safe at the two mbarrier-fronted sites and unsafe at the two alias-guard sites; the
  earlier hang was an ablation-harness bug (missing mbarrier arrive). The coupling claim
  survives in weaker form: the *full* sync win needs the dealiasing because only the
  dealiasing retires B and D.
- `agent_space/bench_report_hd64_2x2.md`, "The empty cell is not a missing measurement":
  same correction; the cell is now measured (arms `CE` / `CEpair` / `BCDE` in section 5).
- `AI/RACE_AUDIT_HD64_SPLIT_PDS.md`: note the knob bug, and that M9 is unaffected.
- `WIP_next_steps.md`: closed by this document.
