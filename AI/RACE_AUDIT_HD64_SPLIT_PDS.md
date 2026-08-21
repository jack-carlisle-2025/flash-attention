# Race audit: hdim-64 SM100 backward `split_P_dS` / `warp_sync`

How the hdim-64 backward's TMEM dealiasing and per-warp signalling were verified
free of new race conditions, what the verification does and does not establish,
and how to re-run it. Companion to `AI/DEBUG_METHODOLOGY.md` (protocol) and
`AI/RACECHECK_TMA_HAZARD.md` (why racecheck output on this kernel needs care).

Artifacts: `agent_space/ledger_hd64_split_pds_race.md` (hypothesis ledger, with the
falsifiable-prediction trail for every claim below),
`agent_space/artifacts/` (raw tool output).

---

## What is being audited

Two independent knobs on `FlashAttentionBackwardSm100`, both hdim-64 1-CTA only:

1. **TMEM dealiasing** (`split_P_dS`). P moves out of S, dS out of dP, into the
   columns [384, 512) that this configuration never used. The two CTA-wide
   barriers that ordered the P-over-S and dS-over-dP overwrites go with the
   alias; S is released right after it is loaded (its own `pipeline_S_P`
   handshake, with a new `pipeline_P` gating the PV UMMA); and the MMA warp
   issues QK_{t+1} before it waits for PV_t.
2. **Per-warp signalling** (`warp_sync`). At every site where the compute warps
   signal a pipeline mbarrier, the CTA-wide
   `compute_sync_barrier.arrive_and_wait()` is replaced by
   `cute.arch.sync_warp()`. With both knobs on, the eight compute warps run the
   whole main loop with **no CTA-wide barrier at all**; every cross-warp join is
   carried by an mbarrier instead. On the aliased layout the two alias guards are
   not signalling sites and keep the CTA-wide barrier (see "The aliased layout"
   below).

Both knobs are in the JIT cache key and `split_P_dS=False, warp_sync=False` is
the original control flow byte for byte, which is what makes a differential
oracle possible. Exploit that; do not hand-revert the patch to build a baseline.

## Why "run it and see" is not enough here

Three properties of this change defeat the obvious test:

- **racecheck cannot see the risk.** `compute-sanitizer --tool=racecheck`
  instruments **shared memory only**. The P/dS/S hazards live in **TMEM**
  (`tcgen05.ld`/`tcgen05.st`), which it does not model. A clean racecheck run
  says nothing about optimization 1.
- **racecheck already lies on this kernel.** The LSE/dPsum raw `cp.async.bulk`
  path produces known false positives (`AI/RACECHECK_TMA_HAZARD.md`;
  `flash_bwd_sm100.py:1962`). Raw output is Tier 3.
- **A green run proves little.** FA4 JIT-compiles per configuration, so any edit
  reshuffles codegen; and a race that never loses its interleaving never fails.

So the audit is layered, and the dynamic layers' sensitivity is **measured**
rather than assumed.

---

## Layer 0 — static invariants (`TestStaticInvariants`, no GPU, ~4 s)

These are the claims that make the change correct *by construction*. If one
breaks, no amount of passing execution matters.

**The dealiasing cannot introduce a new conflict.** Enumerate every TMEM region
the kernel addresses and compute the overlap set under both flag values:

| region | baseline | split_P_dS |
|---|---|---|
| S | [0,128) | [0,128) |
| dV | [128,192) | [128,192) |
| dP | [192,320) | [192,320) |
| dQ | [192,256) | [192,256) |
| dK | [320,384) | [320,384) |
| P | **[0,64)** | **[384,448)** |
| dS | **[192,256)** | **[448,512)** |
| overlapping pairs | S×P, dP×dQ, dP×dS, dQ×dS | **dP×dQ only** |
| high-water | 384 / 512 | **512 / 512** |

The overlap set *shrinks* by three pairs and gains none. `dP×dQ` is pre-existing
and untouched. Note the high-water mark: `split_P_dS` spends the TMEM budget
exactly to the hardware limit, with zero slack — a real fragility of the design,
so the test pins it rather than merely asserting `<=`.

**Every weakened barrier fronts an 8-arrival mbarrier.** `sync_warp` is a legal
substitute for a CTA-wide barrier only if the mbarrier behind it already joins
all eight compute warps, one arrival each. It does, at every signalling site:

| pipeline | group | arrivals | election |
|---|---|---|---|
| `pipeline_S_P` consumer | `:1201` | `len(compute_warp_ids) * cta_group_size` = 8 | kernel `elect_one` |
| `pipeline_P` producer | `:1239` | 8 | kernel `elect_one` |
| `pipeline_dS` producer | `:1239` | 8 | kernel `elect_one` |
| `pipeline_LSE`/`dPsum` consumer | `:1273` | 8 | **DSL-internal** `is_signaling_thread` |

The last row is a dependency on `nvidia-cutlass-dsl`, not on this repo:
`PipelineTmaAsync.consumer_release` elects internally, and with a 1×1×1×1
`cta_layout_vmnk` that reduces to `tidx % 32 == 0`. The kernel therefore does
*not* wrap those releases in `elect_one` — so if a future DSL release drops that
guard, all 256 compute threads would arrive on an 8-arrival barrier and the
pipeline would run ahead. `test_pipeline_primitives_still_elect_one_thread_per_warp`
guards exactly that, along with `producer_acquire` staying a pure wait (the
kernel calls it from all 256 threads without electing).

Plus textual tripwires on the shape of each weakened site (fence present,
`sync_warp` present, `elect_one` present, P-slot acquire before the first P
store), a check that no `compute_sync_barrier` leaks onto the dealiased path, and
a check that the two alias guards of the aliased layout cannot be reached by
`warp_sync`.

### The aliased layout: signalling sites vs alias guards

`warp_sync` is also valid with `split_P_dS=False`, and the distinction it rests
on is worth stating because it is what makes the two knobs independent. The
compute-warp main loop has four CTA-wide barriers:

| site | what it fronts | per-warp legal? |
|---|---|---|
| S/P alias guard (stage 0, before the first P store) | nothing — orders the P-over-S overwrite | **no**: cross-warp |
| post-P-store signal | `pipeline_S_P` / `pipeline_P` + `pipeline_LSE`, 8 arrivals | yes |
| dP/dS alias guard | nothing — orders the dS-over-dP overwrite | **no**: cross-warp |
| dS / dPsum signal | `pipeline_dS` + `pipeline_dPsum`, 8 arrivals | yes |

The alias guards are cross-warp because of the t2r/r2t partition
(`agent_space/artifacts/tmem_layout_trace.txt`): `make_tmem_copy` gives warp w
lanes [32w, 32w+32) in both warpgroups, so warp w's P (dS) store lands under warp
w+4's S (dP) read. Weakening either guard to `sync_warp` produces wrong gradients
(measured, fixed-knob bisection over all 16 site subsets: every subset that
weakens the dP/dS guard together with the post-P-store signal fails
bit-exactness; the signal sites alone are bit-exact everywhere). On the
dealiased layout those two guards do not exist, so there `warp_sync` replaces
every barrier.

## Layer 1 — differential bit-exactness (`TestDifferentialBitExact`)

With `deterministic=True` the backward is a pure function of its inputs, so
**any** bit of difference is a defect, not numerical noise. Three comparisons:
split vs baseline, split vs itself over N repeats, and varlen split vs baseline.

The config matrix is chosen for what a race in *this* change depends on, not for
coverage aesthetics: `main_loop_iters == 0` (the path where the removed trailing
`sync_object_full.arrive` used to be the only one), both iteration parities
(`producer_phase_S` toggles once per QK), multi-tile-per-CTA, unaligned seqlens,
causal/local (which change tile counts), GQA/MQA, softcap, both dtypes, and
varlen with ragged lengths including 1 and 3.

`deterministic=False` is checked separately and *only* for finiteness and a
tolerance bound. Its dQ accumulation is atomic, so run-to-run bit differences
are expected; asserting bit-exactness there would be a false-positive machine.

## Layer 2 — timing perturbation (`TestTimingPerturbation`)

Same oracle, different interleavings: a background bf16 GEMM stream contending
for SMs, an occupancy sweep over `batch × heads` (which moves CTAs-per-SM, the
tail wave, and the tile-to-CTA mapping), and interleaved split/baseline launches
so each inherits the other's L2 and clock state instead of running as two clean
batches. Repeated runs of unchanged source reuse the same cubin, so they sample
timing rather than codegen — which is the point.

## Layer 3 — liveness (`TestLiveness`)

An arrive/wait imbalance shows up as a hang, not as wrong numbers, so it needs
its own oracle. Configs include `main_loop_iters == 0`, 0-iters-with-many-KV-tiles,
many-iters-with-one-KV-tile, and long causal, each under a watchdog.

## Layer 4 — differential compute-sanitizer (`race_hd64_verify.py sanitize`)

All four tools (`racecheck`, `synccheck`, `initcheck`, `memcheck`) run for **both**
flag values, and signatures are reported as a set difference. Signatures present
on both paths are pre-existing and inadmissible; only *new-on-split* ones count,
and only those located inside `flash_bwd_sm100.py` can be about this change at all.

Two mechanics matter, and both were learned the hard way:

**The forward must be run outside the sanitizer.** The harness caches the
forward's outputs (`--save-fwd` / `--load-fwd` on `race_hd64_workload.py`) so each
sanitizer pass instruments the backward and nothing else. Without this,
synccheck kills the SM100 *forward* (100 barrier errors at
`flash_fwd_sm100.py:1420`, then `unspecified launch failure`) and the backward
under audit never runs — the pass looks clean because nothing was measured.

**Signatures must be built from source locations, never addresses or counts.**
racecheck reports one error per byte: a single logical hazard appears as 2049
errors at consecutive shared-memory addresses. Collapsing on
`(kind, read site, write site)` turns that into one comparable signature.

### Two known tool limitations on this kernel

| tool | what it reports on *both* paths | reading |
|---|---|---|
| `racecheck` | 1 signature, 2049 errors: `WAR: Read@flash_bwd_sm100.py:3368 Write@:2190` | The documented `cp.async.bulk` false positive — `:2190` is `copy_stats` writing `sdPsum` via raw TMA, `:3368` is the thread-level `autovec_copy` reading it. Exactly the pattern in `AI/RACECHECK_TMA_HAZARD.md`. |
| `synccheck` | 352 errors, all at `flash_bwd_sm100.py:1653` (`tmem.wait_for_alloc()` inside the warp-role dispatch), then the launch dies | **synccheck is unusable on warp-specialized FA4 kernels.** A barrier reached by a subset of the block is the whole point of warp specialization; synccheck calls it "Divergent thread(s) in block" and aborts in the prologue. It therefore never reaches the compute main loop, so it contributes **nothing** to checking optimization 2. Do not read a clean synccheck run here as evidence. |

The synccheck limitation is the most important caveat in this document: the one
tool that actually models barrier semantics cannot be pointed at the code the
sync change touches. That weight is carried instead by Layer 0's arrival-count
proof and by mutant M9.

`initcheck` (12288 errors) and `memcheck` (13 errors) are identical on both paths
and attributed outside the kernel — a PyTorch `vectorized_elementwise_kernel`
(`AbsFunctor`) from the harness's own comparison code, and
`cuGetProcAddress_v2` noise from the CUDA python bindings.

## Layer 5 — sabotage controls (`race_hd64_verify.py mutate`)

**The load-bearing layer.** A race suite that has never been shown to fail
proves nothing, so the suite's sensitivity is measured by injecting known races
and checking they are caught. Each mutant is applied to the kernel, the bit-exact
selection is re-run in a fresh process (no JIT disk cache, so no stale cubin),
and the file is restored via `git checkout`.

| mutant | injected defect |
|---|---|
| M1 | early S release without `fence_view_async_tmem_load` |
| M2 | early S release without `sync_warp` |
| M3 | P slot written with no WAR guard (`producer_acquire` removed) |
| M4 | P commit without `sync_warp` |
| M5 | P commit without `fence_view_async_tmem_store` |
| M6 | dS/dPsum signal without `sync_warp` |
| M7 | dS re-aliased onto dP, barrier still deleted |
| M8 | P re-aliased onto S, barrier still deleted |
| M9 | **both** re-aliased, barriers deleted — per-warp signalling at the two cross-warp alias guards |
| AMP_M3_no_P_acquire | M3 plus a ~100 us stall of the MMA warp between "P ready" and PV, widening the write-after-read window |
| AMP_only_delay_MMA_before_PV | *expected to pass*: the stall alone, to show the amplifier is harmless |
| ISO_dealias_only | *expected to pass*: optimization 1 kept, `warp_sync` defaulted off |
| CONTROL_neutral_edit | *expected to pass*: a dead local, same edit size |

M7/M8/M9 are the targeted controls: they recreate precisely the hazards the
deleted barriers used to prevent, in the layout those barriers were written for.
`ISO_dealias_only` separates the two optimizations — if it passes while the
shipped code also passes, they are independently sound rather than mutually
compensating, and if the two ever diverge it says which one to blame.
`CONTROL_neutral_edit` is the perturbation control from
`AI/DEBUG_METHODOLOGY.md`: if a semantically neutral edit also "fails", the suite
is reacting to codegen churn and every green result above is worthless.

Mutants that are MISSED are reported as coverage gaps, not swept up. A MISSED
result is then classified by `race_hd64_verify.py codegen`, which dumps the
backward kernel's PTX with and without each mutant and diffs the opcode
histogram:

* **INERT** — same instruction stream, so the mutant never tested anything and
  its MISSED status says nothing about the suite.
* **CHANGED** — the guard really is gone from the binary and the suite still
  passed. That is a genuine limit, and it is reported as one.

Register numbers and labels shift on any edit, so raw text diffs are useless
here; opcode counts are stable and are exactly what matters
(`bar.sync`, `bar.warp.sync`, `tcgen05.wait`, `fence.*`, `mbarrier.*`).

## Layer 6 — soak (`race_hd64_verify.py stress`)

`RACE_SOAK=1` multiplies repeat counts by 20 and the whole dynamic suite is
re-run in a loop for a wall-clock budget.

---

## Running it

Run from **outside** the repo root — the top-level `flash_attn/__init__.py` is
FA2 and needs a compiled extension, so it shadows the `flash_attn.cute` editable
install when `cwd` is the repo root.

```bash
cd /tmp && pytest /path/to/repo/tests/cute/test_hd64_split_pds_race.py -q

# from the repo root (the driver handles cwd itself):
python agent_space/race_hd64_verify.py sanitize
python agent_space/race_hd64_verify.py mutate
python agent_space/race_hd64_verify.py mutate --only M7,M9,ISO
python agent_space/race_hd64_verify.py stress --minutes 60
RACE_SOAK=1 pytest .../test_hd64_split_pds_race.py -q
```

Leave `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED` unset for every run in this audit
so no result can come from a stale cubin.

---

## Results (B200, driver 595.84, CUDA 13.1, cutlass-dsl 4.6.2)

* **Layer 0** — static assertions pass. Alias set shrinks from
  {S×P, dP×dQ, dP×dS, dQ×dS} to {dP×dQ}; nothing new. Every weakened barrier
  fronts an 8-arrival mbarrier. TMEM high-water exactly 512/512.
* **Layers 1–3** — bit-identical to baseline on every config tried, no hang.
* **Layer 4** — 0 new sanitizer signatures inside the audited kernel, for all
  four tools. Pre-existing signatures on both paths only (see the table above).
* **Layer 6** — 20 min soak at `RACE_SOAK=1` (repeat counts x20): 7/7 rounds pass.
* **Layer 5** — the three address-level mutants (M7, M8, **M9**) are each caught
  in about 15 s. `CONTROL_neutral_edit` passes, so the suite is not reacting to
  codegen churn. `ISO_dealias_only` passes, so the two optimizations are
  independently sound rather than mutually compensating.

**Sensitivity is not 100%, and the gaps were chased rather than reported raw.**
Six mutants that delete a single fence or `sync_warp` are MISSED, and `codegen`
mode confirms none is INERT — each really removes an instruction. Two different
explanations, established separately:

* **M3 (P write-after-read).** Resolved: the guard is redundant *in this
  schedule*. The MMA warp issues QK_{i+1} before PV_i, same-warp UMMA ops
  complete in issue order, and compute cannot start iteration i+1 until the
  S_full mbarrier signals QK_{i+1}'s *completion*. Checked two ways:
  a ~100 us `nanosleep` stall of the MMA warp before PV makes the kernel 45x
  slower (0.175 → 7.995 ms/iter, so the stall is real) yet corrupts nothing with
  the acquire deleted; and deleting the acquire does not speed the kernel up
  (0.174 vs 0.172 ms/iter), i.e. it was never waiting. **Keep the acquire** — it
  is what makes the design safe if that QK/PV order ever changes — but its
  absence is unobservable from outside the kernel today.
* **M1, M2, M4, M5, M6 (fences and `sync_warp`).** Not resolved, and reported as
  a real limit. For M2/M4/M6 the likely reason is that the data those sites move
  travels on *warp-wide* `tcgen05.ld`/`tcgen05.st` instructions (8 and 4 in the
  entire kernel — one per site, not one per lane), so there is no intra-warp skew
  for `bar.warp.sync` to prevent; its job there is to stop the compiler hoisting
  the elected thread's arrive above the warp's stores, and in these binaries it
  did not need to. For M1/M5 the removed instruction is a real hardware wait
  whose latency is evidently covered by the intervening softmax work. Per
  `AI/DEBUG_METHODOLOGY.md` ("Ablation: useful, and weaker than it feels") this
  licenses only "the stronger primitive was unnecessary *in these binaries*".
  **None of these should be removed.**

Note that all six correspond to defects the change does not make: it deletes no
fence and it *adds* the P acquire. The mutants that map onto the risk the change
actually takes — new aliasing, or weakening synchronization on an aliased
layout — are all caught.

## What this establishes, and what it does not

**Establishes.** The dealiasing cannot introduce a new TMEM conflict (Layer 0 is
a proof over the region map, not a sample). Every barrier weakened to `sync_warp`
fronts an mbarrier that joins all eight compute warps, so the CTA-wide barrier
was redundant for that edge (Layer 0, source-level). Under the layers above the
split path is bit-identical to baseline, and the suite is demonstrably able to
catch the injected races listed in Layer 5.

**Does not establish.** Testing cannot prove the absence of a race. Specifically:

- A race whose window is never lost on *this* GPU, driver, and cubin remains
  invisible. Layer 2 widens the sampled interleavings; it does not enumerate
  them.
- The bit-exact oracle only sees races that **change a value**. A benign
  reordering, or a corrupted value that is later overwritten, passes.
- Layer 0's guarantees are about the *source*. A ptxas miscompile that reorders
  across a fence is out of scope; that would need the SASS diff described in
  `AI/DEBUG_METHODOLOGY.md`.
- Coverage is hdim-64 1-CTA 128×128, the only configuration either knob can be
  enabled in. Nothing here speaks to other head dims.
- Any mutant reported MISSED marks a race class the suite cannot see; read the
  `mutate` output before trusting a green run. Six are currently MISSED (above).
- `synccheck`, the only tool that models barrier semantics, cannot be pointed at
  this kernel at all. That is the single largest hole in the evidence for
  optimization 2, and it is why Layer 0's arrival-count argument is load-bearing
  rather than merely corroborating.
