# 2-CTA at head_dim=64 — SM100 backward: §4.9 compressed design

Branch `2cta-hdim64-bwd`. Iteration 0, DESIGN phase. **No kernel logic was changed
this phase**; the only non-comment edits are the opt-in knob (§5) in
`flash_attn/cute/utils.py` + `flash_attn/cute/interface.py`.

Target file: `flash_attn/cute/flash_bwd_sm100.py` (4171 lines, `FlashAttentionBackwardSm100`).
Raw site enumeration: `agent_space/audit_raw.txt`.
Baseline evidence: `agent_space/probe_log.md`.

---

## 1. Reference and regime [§4.1, §4.2]

- Regime: compute-bound attention backward (5 GEMMs per (m_block, n_block) tile).
  Unchanged by the CTA-group choice.
- **Reference for this change = the hdim128 2-CTA path of this same kernel.** It is
  the closest possible reference: same file, same roles, same pipelines, same TMEM
  map shape; hdim64 differs only in the *extent* of the hdim-indexed dimensions.
  The dedicated hd256 2-CTA bwd kernels (`sm100_hd256_2cta_fmha_backward_*`) use a
  different role/pipeline decomposition and are **not** the diff base — copying
  from them would violate §4.9.3 minimal-diff.
- hdim192 2-CTA in this file is a *different* design point (dV/dK swapped in TMEM,
  Q and Qt sharing `pipeline_Q`, S↔dP TMEM overlap instead of S↔dQ). hdim64 must
  follow the hdim128 shape, not the hdim192 shape.

## 2. Feasibility arithmetic [§4.4, §5.6, Appendix B]

All numbers below are **measured**, not hand-derived: they are printed by
instantiating the kernel class and calling `_setup_attributes()` /
`_get_tiled_mma()` / `_setup_smem_layout()` inside a `@cute.jit` trace
(`/tmp/smem_calc2.py`, `/tmp/tx_calc.py`; outputs quoted verbatim in REPORT.md).

### (i) TMEM column map — hdim64 + 2-CTA

`tmem_alloc_cols = get_max_tmem_alloc_cols("sm_100") = 512`. The non-192 branch
(`__init__` l.196–213 `else`) yields, for tile_m = tile_n = 128:

| region | offset | width (cols) | span | source |
|---|---|---|---|---|
| S (= P, aliased) | `tmem_S_offset = 0` | `tile_m = 128` | `[0, 128)` | `mma_tiler_kq=(256,128,64)` → N=128 |
| dV | `tmem_dV_offset = 0 + tile_n = 128` | `tile_hdimv = 64` | `[128, 192)` | `mma_tiler_pdo=(256,64,128)` → N=64 |
| dP (= dS, aliased) | `tmem_dP_offset = 128 + 64 = 192` | `tile_m = 128` | `[192, 320)` | `mma_tiler_vdo=(256,128,64)` → N=128 |
| **dQ** | `tmem_dQ_offset = tile_hdim//2 = 32` | `tile_hdim/cta_group = 32` | **`[32, 64)` ⊂ S** | `mma_tiler_dsk=(128,64,256)`, 2-SM N-split |
| dK | `tmem_dK_offset = 192 + 128 = 320` | `tile_hdim = 64` | `[320, 384)` | `mma_tiler_dsq=(256,64,128)` → N=64 |

**End = 384 ≤ 512.** (hdim128 2-CTA lands at exactly 512, so hdim64 has 128 free
columns — a future optimization lever, not used now.)

Two deliberate aliases, each with a named protecting sync edge:

1. **S ≡ P** at `[0,128)` — protected by `pipeline_S_P` (`consumer_release` at
   l.3229 after the P TMEM store; `sync_object_empty.wait` before `mma_pdo_fn`).
   hdim-independent.
2. **dP ≡ dS** at `[192,320)` — protected by `pipeline_dP` (`consumer_release`
   at l.3320 after the dS TMEM store). hdim-independent.
3. **dQ ⊂ S** at `[32,64)` — 2-CTA-only. Protected by **two** edges:
   - MMA→compute direction: `pipeline_dQ.sync_object_empty.wait(0, producer_phase_dQ)`
     before `mma_qk_fn` (l.2571) — S may not be recomputed until dQ has been
     drained by the reduce warps.
   - compute→MMA direction: `pipeline_dS` **doubles as the "S TMEM load complete"
     signal** (l.3145) — the dQ MMA (which writes `[32,64)`) may not issue until
     the compute warps have finished `tcgen05.ld`-ing S out of `[0,128)`.
     **This is the mechanism that is mis-wired at hdim64 — see §3.**

   Note the hdim128 map has dQ at `[64,128)`, also strictly inside S `[0,128)`, so
   the overlap *and* therefore the need for the deferred-commit protocol are
   structurally identical at hdim64. There is no hdim64-specific reason to change
   the protocol — only to *apply* it.

### (ii) Smem budget (per CTA), bf16, tile_m = tile_n = 128

| buffer | hdim64 1-CTA | hdim64 2-CTA | hdim128 2-CTA |
|---|---|---|---|
| sQ (`Q_stage`) | 32.00 KB (2 stg) | 8.00 KB (1 stg) | 16.00 KB |
| sK | 16.00 | 16.00 | 32.00 |
| sV | 16.00 | 16.00 | 32.00 |
| sdO | 16.00 | 8.00 | 16.00 |
| sdS | 32.00 | 32.00 | 32.00 |
| sLSE | 1.00 | 0.50 | 0.50 |
| sdPsum | 0.50 | 0.50 | 0.50 |
| sdQaccum | 32.00 | 16.00 | 16.00 |
| sQt | — | 8.00 | 16.00 |
| sdOt | — | 8.00 | 16.00 |
| sKt | — | 16.00 | 32.00 |
| sdS_xchg | — | 16.00 | 16.00 |
| **total** | **145.50** (after sQ/sdO aliasing) | **145.00** | **225.00** |

Budget: 227 KB usable smem/CTA on SM100. hdim64 2-CTA at **145.00 KB** has
~82 KB headroom (hdim128 2-CTA is nearly saturated at 225 KB) — so no
stage-count reduction is required, and `Q_stage = 1` is inherited purely from the
2-CTA branch, not forced by capacity. (Raising `Q_stage` for hdim64/2-CTA is a
tuning option for a later phase, not a correctness requirement; it would also
require re-checking the `pipeline_Q`/`pipeline_Qt` phase arithmetic, so it is
explicitly **out of scope** for BUILD.)

Note per-CTA sizes are half the cluster tile in the 2-SM N-split direction: sQ =
64 rows × 64 hdim × 2 B = 8 KB (the MMA-N extent `tile_m = 128` is split across
the pair), while sK = 128 × 64 × 2 B = 16 KB (each CTA owns its own n rows).

### (iii) TMA `tx_count` [§5.6]

`tma_copy_bytes[name] = cta_group_size × size_in_bytes(dtype, sX_layout[0:3])` for
Q/K/V/dO (l.686–697) — the cluster-wide byte count charged on the leader
mbarrier, per the SM100 2-CTA rule.

| entry | hdim64 1-CTA | hdim64 2-CTA | hdim128 2-CTA | formula |
|---|---|---|---|---|
| Q | 16384 | 16384 | 32768 | `cg × 64 × tile_hdim × 2` (N-split) |
| K | 16384 | 32768 | 65536 | `cg × tile_n × tile_hdim × 2` |
| V | 16384 | 32768 | 65536 | `cg × tile_n × tile_hdimv × 2` |
| dO | 16384 | 16384 | 32768 | `cg × 64 × tile_hdimv × 2` |
| LSE | 512 | 512 | 512 | `tile_m × 4` (per-CTA, not multiplied) |
| dPsum | 512 | 512 | 512 | `tile_m × 4` |
| dQ | 16384 | 4096 | 4096 | `tile_m × dQ_reduce_ncol × 4` (=128×8×4) |
| dKacc | 16384 | 16384 | 16384 | `tile_n × dK_reduce_ncol × 4` |
| dS | 32768 | 32768 | 32768 | `tile_n × tile_m × 2` (hdim-independent) |
| sdS_xchg | 16384 | 16384 | 16384 | `dS/2`; equals `cosize(sdS_xchg_layout)×2 = 16384` ✓ |

Every 2-CTA-relevant count scales with `cta_group_size` exactly where it should,
and the DSMEM exchange byte count matches its source buffer exactly at hdim64
(16384 = 16384). **VERDICT: OK, no change.**

### (iv) dQ-reduce divisibility

`_setup_attributes` 2-CTA non-192 branch: `dQ_reduce_ncol = 16 if deterministic else 8`,
`dQ_reduce_ncol_t2r = 32`, `sdQaccum_stage = 2 if deterministic else 4`.

- l.257 `assert (tile_hdim // cta_group_size) % dQ_reduce_ncol == 0`
  → `32 % 8 == 0` ✓ (non-det), `32 % 16 == 0` ✓ (det).
- `dQaccum_reduce_stage = tile_hdim // dQ_reduce_ncol` = 8 (non-det) / 4 (det);
  per-CTA `// cta_group_size` = 4 / 2 — integral ✓ (l.3596).
- `dQaccum_reduce_stage_t2r = tile_hdim // 32` = 2; per-CTA = **1** ✓ (l.3592).
  The trace-time assert at l.3591–3594 (`t2r reduce stage mismatch`) compares this
  against the actual `Ld32x32bOp(Repetition(32))` partition of a 32-column per-CTA
  dQ TMEM tile → 32/32 = 1. **It did not fire in the probe**, empirically
  confirming the derivation.
- l.3734 inner store loop count `tile_hdim // cta_group_size // dQ_reduce_ncol`
  = `64//2//8` = 4 (non-det) / 2 (det) ✓.
- `dQ_cluster_full/empty_mbar` arrays sized `dQaccum_reduce_stage // 2` = 4 / 2,
  but only initialized/used under `self.cluster_reduce_dQ`, which is hard-`False`
  (l.259). Dead storage in every config. **VERDICT: OK.**

### (v) Epilogue sub-tiling

`sdK_epi_tile = (tile_n, gcd(128/2, tile_hdim//2)) = (128, gcd(64,32)) = (128, 32)`;
`num_epi_stages = max(1, (tile_hdim//2) // 32) = max(1, 1) = **1**`.
Identical for `sdV`. hdim128 2-CTA gives `(128, 64)`, also 1 stage. So the
"headdim_64 gets 1 stage" comment at l.419 holds unchanged under the doubled-N
mma tilers, because the **epilogue is indexed by `tile_hdim`, not by the MMA-M
extent** — the doubled dimension (`cta_group_size × tile_n`) is the *rows* of dK/dV
and each CTA writes only its own 128 rows. **VERDICT: OK.**

*But see the GQA finding in §3.2 — the dKV_postprocess (GQA/MQA) epilogue path
does not use `sdK_epi_tile` at all and IS broken at hdim64/2-CTA.*

### (vi) Register split [§5.7, Appendix B]

2-CTA branch (l.196–213): `reduce = 136`, `compute = 136` (×2 warpgroups),
`load = 104`, `mma = 104`, `empty = 24`.
`136 + 2×136 + max(104,104) = 512 ≤ 512` ✓ (assert at l.215–221 passes; measured).
Identical to the hdim128 2-CTA split. **VERDICT: OK, no change.**

---

## 3. Site-by-site audit

Verdicts: **OK** = correct as written at hdim64/2-CTA · **MUST-CHANGE** ·
**VERIFY-IN-BUILD** = believed correct, must be confirmed by the correctness grid.

### 3.1 `tile_hdim` comparison sites (section A of `audit_raw.txt`)

| line | code | hdim64+2CTA behaviour | verdict |
|---|---|---|---|
| 78 | `check_hdim_oob = head_dim != tile_hdim` | 64 == 64 → False; no hdim predication | OK |
| 79 | `check_hdim_v_oob` | same | OK |
| 84 | `assert tile_hdim <= 128 or (192 and 128)` | 64 ≤ 128 → passes | OK |
| 85 | `assert tile_hdimv <= 128` | passes | OK |
| 90 | `assert tile_hdim != 192 or use_2cta` | vacuous | OK |
| 181 | `if use_2cta and tile_hdim==192 and tile_hdimv==128:` TMEM map | False → `else` branch → the hdim128 2-CTA map, correct per §2(i) | OK |
| 216 | `if tile_hdim == 192:` register override | False → keeps the 2-CTA split, sum 512 | OK |
| 244 | `if use_2cta and tile_hdim == 192:` dQ-reduce config | False → `use_2cta` branch (ncol 8/16), §2(iv) | OK |
| 257 | `assert (tile_hdim//cta_group) % dQ_reduce_ncol == 0` | 32 % 8 / 32 % 16 → 0 | OK |
| 768–771 | `sQt_size/sdOt_size/sdS_xchg_size = cosize(...) if tile_hdim <= 128 else 0` | True → dedicated buffers allocated (8/8/16 KB), so `sdS_xchg` does **not** alias `sdQaccum` | OK |
| 1139 | `if tile_hdim == 192:` init `dQaccum_empty_mbar` | False → mbar left uninitialized, **and** never arrived/waited at hdim≤128 (its only uses are l.3338 and l.3789, both under `tile_hdim == 192`). Consistent. | OK |
| 1267 | `if tile_hdim == 192: pipeline_Qt = pipeline_Q` | False → separate `pipeline_Qt` on `Qt_mbar_ptr`, matching the generic 2-CTA load/MMA schedule | OK |
| 1302 | `if use_2cta and tile_hdim <= 128:` → real `sQt` tensor | True → uses `storage.sQt` (allocated by l.768) | OK |
| 1319 | `if tile_hdim <= 128:` → real `sdS_xchg` tensor | True → uses `storage.sdS_xchg` | OK |
| 1329 | `if use_2cta and tile_hdim <= 128:` → real `sdOt` | True → uses `storage.sdOt` | OK |
| 1938 | load prologue `if use_2cta and tile_hdim == 192:` | False → generic dense load schedule (separate `pipeline_Qt`, `pipeline_Kt`) | OK |
| 2176 | block-sparse `if use_2cta and tile_hdim == 192:` | False → `produce_block_sparse_q_loads_bwd_sm100_default`. Block-sparse + 2-CTA additionally requires `kv_subtile_factor % 2 == 0` (l.931) — enforced by `block_sparse_bwd_supports_2cta` in the interface, which the opt-in keeps as a conjunct | VERIFY-IN-BUILD |
| 2444 | MMA `if use_2cta and tile_hdim == 192:` | False → `elif use_2cta` mainloop at l.2521, the hdim128 2-CTA schedule | OK |
| 3139 | compute `if tile_hdim == 192:` (S-drain via `pipeline_S_P`) | False | OK |
| **3145** | `elif use_2cta and tile_hdim <= 128:` deferred `pipeline_dS.producer_commit` at top of iteration (`iter_idx > 0`) | **True at hdim64** — issues a commit | see §3.2 |
| 3228 | `if not tile_hdim == 192:` release `pipeline_S_P` after P store | True → correct (matches hdim128) | OK |
| 3338 | `if tile_hdim == 192:` wait `dQaccum_empty_mbar` before `sdS_xchg` write | False → correct, `sdS_xchg` has its own buffer at hdim ≤ 128 | OK |
| **3351** | `if not (use_2cta and tile_hdim == 128):` end-of-iteration `pipeline_dS.producer_commit` | **True at hdim64** — issues a *second* commit | **MUST-CHANGE** |
| **3379** | `if use_2cta and tile_hdim == 128:` post-loop final `pipeline_dS.producer_commit` | **False at hdim64** — the final commit is missing | **MUST-CHANGE** |
| 3639 | `delay_semaphore_release = not tile_hdim == 192 and not use_block_sparsity` | True → same as hdim128 2-CTA | OK |
| 3791 | reduce `if tile_hdim == 192:` arrive `dQaccum_empty_mbar` | False → consistent with l.1139 | OK |
| 3802 | `if sdQaccum_stage > 1 and not tile_hdim == 192:` extra drain in deterministic | True (`sdQaccum_stage` = 4 non-det / 2 det) → same as hdim128 | OK |
| 4004 | `tile_hdim = self.tile_hdim if K_or_V=="K" else tile_hdimv` | 64 either way | OK |

### 3.2 `use_2cta_instrs` / `cta_group_size` sites without an hdim guard

| line(s) | what it does | hdim64 verdict |
|---|---|---|
| 87–88 | `use_2cta_instrs = use_2cta and cluster_size == 2`; `cta_group_size = 2` | OK (interface passes `cluster_size = 2`) |
| 95–104 | mma tilers scale MMA-M by `cta_group_size`, `mma_tiler_dsk` K = `tile_n × cg` | OK — measured `kq/vdo=(256,128,64)`, `pdo/dsq=(256,64,128)`, `dsk=(128,64,256)` |
| 125, 931–934 | `kv_subtile_factor % cta_group_size == 0` for block sparse | VERIFY-IN-BUILD (interface conjunct already guards) |
| 196–213 | register split | OK, §2(vi) |
| 237 | `Q_stage = 1` | OK — smem has 82 KB headroom, so this is a schedule choice inherited from the 2-CTA branch, not a capacity constraint |
| 244–257 | dQ reduce config | OK, §2(iv) |
| 264 | `cta_group = tcgen05.CtaGroup.TWO` | OK |
| 654–684 | `tma_load_op = CopyBulkTensorTileG2SOp(cta_group)`; `tma_atom_dOt/Qt/Kt` built only for 2-CTA | OK (built successfully — the probe compiled) |
| 686–697 | `tma_copy_bytes` × `cta_group_size` | OK, §2(iii) |
| **757–765** | `assert sdV_bytes <= sV_bytes` / `sdK_bytes <= sK_bytes` (2-CTA aliases dK→sK, dV→sV) | **MUST-CHANGE for GQA/MQA.** With `qhead_per_kvhead > 1`, `dKV_postprocess=True` → `sdK_layout = (tile_n × dK_reduce_ncol, 2)` fp32 = 128×32×2×4 = **32768 B**, but `sK` at hdim64 is only 128×64×2 = **16384 B** → assert fires. At hdim128 `sK` is 32768 B so it fits exactly, which is why this never showed up. **Confirmed by traceback**, `agent_space/probe_gqa_on.log` |
| 1126–1146 | 2-CTA mbar pointers + init (`dS_cluster_full/empty/leader`, arrive counts 1/1/2) | OK — counts are cluster-structural, hdim-independent |
| 1165 | `TmemAllocator(is_two_cta=True, two_cta_tmem_dealloc_mbar_ptr=...)` | OK — dealloc mbar is per-cluster, hdim-independent; TMEM request is always 512 cols |
| 1174, 1199, 1213 | pipeline arrival counts × `cta_group_size` (`S_P`/`dP`/`dKV` consumers = 8 warps × 2; `dQ` consumers = 4 warps × 2; `dS` producers = 8 warps × 2) | OK — thread counts, not hdim |
| 1266–1341 | 2-CTA tensor construction (`sQt`, `sKt`, `sdS_xchg`, `sdOt`, `sdV`→`sV`, `sdK`→`sK`) | OK for MHA; see the 757–765 row for GQA |
| 1438–1451 | relay warp gets `num_regs_mma` and runs `self.relay(...)` | OK |
| 1777, 1793, 1906, 2103 | load warp: `n_block // cta_group_size` for K/V/Kt tiles, `Qt`/`dOt`/`Kt` loads | OK — hdim-independent |
| 2248 | `use_2cta_instrs=` forwarded to the mask/score helper | OK |
| 2315, 2377 | `use_smem_dS_for_mma_dK and not use_2cta` → dS from TMEM under 2-CTA | OK (`use_smem_dS_for_mma_dK` is hard-`False` anyway) |
| 2338–2390 | `cta_group=cta_group_size` on every `gemm_ptx_w_idx` | OK |
| 2364 | `num_unroll_groups = 2 if use_2cta` for the dQ MMA | VERIFY-IN-BUILD — it unrolls the `K = tile_n × 2 = 256` reduction of `mma_tiler_dsk`; that K extent is hdim-independent (256 at both hdim64 and hdim128), so 2 groups remains valid. Confirm numerically in the grid. |
| 2521–2645 | the generic 2-CTA MMA mainloop | OK structurally; it is the counterpart of the §3.3 bug |
| 2826–2827, 3063, 3279–3280, 3460–3462, 3552 | cluster tile arithmetic `tile_n × cta_group_size`, `n_block // cta_group_size` | OK — hdim-independent |
| 3008–3017 | `sdS_xchg` r2s partition; `exchange_stage = cta_rank ^ 1` | OK — the `stage` loop has `num_stages = 2` from `tile_m = 128` (S is `tile_n × tile_m`, hdim-independent), so `exchange_stage ∈ {0,1}` is in range |
| 3309–3318, 3357–3376 | dS staging + `cpasync_bulk_s2cluster` DSMEM exchange (`tx = dS/2 = 16384` = `cosize(sdS_xchg)`) | OK, §2(iii) |
| 3535–3536, 3646–3651 | block-sparse group arithmetic w/ `kv_subtile_factor // cta_group_size` | VERIFY-IN-BUILD |
| 3591–3599 | reduce-warp stage split + `stage_offset = expected_reduce_stages × cta_rank` | OK, §2(iv); the trace assert already passed |
| 3734 | inner store loop bound `tile_hdim // cg // dQ_reduce_ncol` = 4 | OK |
| 3914, 3968 | non-TMA epilogue `gdV/gdK[..., n_block // cta_group_size]` over `mma_tiler_pdo[0] = 256` rows | VERIFY-IN-BUILD (this is the varlen-MHA store path; exercised by the varlen grid) |
| 4015, 4102 | `cta_group_tile_n = tile_n × cg` used for the epilogue identity tensor | OK |
| `interface.py:2024` | `if cluster_size == 2 and num_n_blocks % 2: seqlen_k_rounded += n_block_size` | OK — already keyed on `cluster_size`, applies to hdim64 automatically. This is what makes non-tile-divisible seqlens legal at cluster 2. |

### 3.3 The leading MUST-CHANGE: `pipeline_dS` commit accounting

**Mechanism (why the deferral exists).** dQ TMEM `[32,64)` lies inside S `[0,128)`.
In the 2-CTA MMA mainloop (l.2568–2607) iteration *j* issues, in order:
`S(j+1)` → `dK(j)` → `dP(j+1)` → **`dQ(j)`** → `dV(j+1)`. The `dQ(j)` UMMA writes
the columns that `S(j+1)` was just written into, so it must not issue until the
compute warps have `tcgen05.ld`-ed `S(j+1)` out of TMEM. `pipeline_dS` is the edge
the MMA warp already waits on before `mma_dsk_fn()` (l.2593), so the kernel
**overloads `pipeline_dS.producer_commit` to mean "dS(j) is stored AND S(j+1) is
drained"** — and therefore defers the commit for iteration *j* to the top of
compute iteration *j+1*, right after the S load (l.3145).

**Commit/acquire accounting** for `N = m_block_max - m_block_min` iterations,
`pipeline_dS` `num_stages = 1`:

| | acquires (l.3308) | commits l.3145 | commits l.3351 | commit l.3379 | total commits | MMA `consumer_wait`s |
|---|---|---|---|---|---|---|
| hdim128 2-CTA (works) | N | N−1 | 0 (guarded off) | 1 | **N** | N (`N−1` in-loop + 1 tail) |
| **hdim64 2-CTA (today)** | N | N−1 | **N** | **0** | **2N−1** | N |

`2N−1 ≠ N` on a 1-stage pipeline: the second commit of iteration 0 arrives on the
full barrier with no matching `producer_acquire`, the producer/consumer phases
desynchronise, and the kernel deadlocks — **matching the observed symptom exactly**
(clean compile, memcheck-clean, never retires; `agent_space/probe_log.md`).

**Proposed change (BUILD):** make all three sites agree on `<= 128`, i.e.

- l.3351 `if const_expr(not (self.use_2cta_instrs and self.tile_hdim == 128)):`
  → `... and self.tile_hdim <= 128)):`
- l.3379 `if const_expr(self.use_2cta_instrs and self.tile_hdim == 128):`
  → `... and self.tile_hdim <= 128:`

This is a 2-token diff and restores the exact hdim128 accounting (N acquires,
N commits, N waits) at hdim64, which is correct because the S/dQ TMEM overlap and
the MMA issue order are identical (§2(i)).

**FALSIFIABLE PREDICTION [§6.4].** After *only* these two edits (plus the §3.4
GQA fix, which is orthogonal and affects a different config), the step-3 probe
`FA_BWD_2CTA_HDIM64=1 python agent_space/probe_2cta_hdim64.py` **completes within
its 300 s timeout and reports dq/dk/dv max-abs-error at the same 0.003906 level as
the 1-CTA baseline**. If it still hangs, or completes with a materially larger
error, the S↔dQ TMEM cycle is *not* the (only) defect and the hypothesis is
refuted — go to `AI/DEBUG_2CTA.md` step 2 (printf bisection of the five MMA
stages) rather than patching further `const_expr` guards.

### 3.4 Second MUST-CHANGE: GQA/MQA smem aliasing

`agent_space/probe_gqa_on.log` (verbatim):

```
  File "/workspace/flash-attention/flash_attn/cute/flash_bwd_sm100.py", line 764, in __call__
    assert sdV_bytes <= sV_bytes, "sdV doesn't fit in sV storage allocation (2-CTA)"
AssertionError: sdV doesn't fit in sV storage allocation (2-CTA)
```

Arithmetic: for `qhead_per_kvhead > 1`, `dKV_postprocess = True` (l.486) forces
fp32 dK/dV accumulation, so `sdK_layout = sdV_layout = (tile_n × dK_reduce_ncol, 2)`
with `dK_reduce_ncol = gcd(32, tile_hdim//2) = 32` → **32768 B, independent of
hdim**. The 2-CTA branch aliases these onto `sK`/`sV`, which are
`tile_n × tile_hdim × 2 B` = 32768 B at hdim128 (exact fit) but **16384 B at
hdim64** (2× too small).

Two candidate fixes, to be decided in BUILD (prefer the smaller diff that keeps
hdim128 byte-identical):

- **(a) narrow the reduce granularity for the aliasing case**: `dK_reduce_ncol =
  gcd(32, tile_hdim // 2, tile_hdim // 2)`… concretely make `dK_reduce_ncol` such
  that `tile_n × dK_reduce_ncol × 4 ≤ tile_n × tile_hdim × 2`, i.e.
  `dK_reduce_ncol ≤ tile_hdim / 2` → 32 at hdim128 (unchanged) and 16 at hdim64.
  It must still divide `tile_hdim // 2 = 32` ✓. Halves the dKacc TMA-reduce size
  and doubles the number of reduce steps in the GQA epilogue only.
- **(b) size the 2-CTA `sK`/`sV` MemRanges as `max(sK_bytes, sdK_bytes)` /
  `max(sV_bytes, sdV_bytes)`**, mirroring `sQ_alloc_bytes`/`sdO_alloc_bytes` in the
  1-CTA branch. Cost at hdim64 2-CTA: +16 KB each → 177 KB ≤ 227 KB ✓
  (§2(ii) headroom). Zero change at hdim128 (max is already equal).

(b) is the more faithful copy of the existing 1-CTA construction and does not
touch a TMA granularity, so it is the recommended default; (a) is the fallback if
the extra 32 KB ever conflicts with a later stage-count increase.

### 3.5 Summary of required changes for BUILD

1. `flash_bwd_sm100.py:3351`, `:3379` — `== 128` → `<= 128` (§3.3).
2. `flash_bwd_sm100.py` 2-CTA `SharedStorage` `sK`/`sV` sizing, or `dK_reduce_ncol`
   (§3.4) — needed only for `qhead_per_kvhead > 1`.
3. Nothing else. In particular: **no** new role, **no** new pipeline, **no** change
   to the TMEM map, tilers, register split, tx counts, or the relay/DSMEM
   exchange. [§4.9.3]

---

## 4. Design block (added to `flash_bwd_sm100.py`) [§4.8]

Added this phase as a **comment-only diff** at `flash_bwd_sm100.py:2-81`
(verified: `git diff -U0 -- flash_attn/cute/flash_bwd_sm100.py` has 0 added
non-comment lines and 0 removed lines). Per §4.9.1 the file had no design block,
so reconstructing one for the 2-CTA path is itself part of this contribution.
It records: reference + compile key; the five 2-CTA MMA tilers incl. the dQ
N-split; the TMEM column maps for hdim64 and hdim128 side by side; stages;
smem totals vs the 227 KB budget; the register split; the tx_count ×
`cta_group_size` rule; and every 2-CTA sync edge — in particular the
`pipeline_dS`-doubles-as-S-drain protocol and its one-commit-per-iteration
invariant, stated so that the §3.3 bug is impossible to reintroduce.

---

## 5. Force-ON mechanism (plumbed this phase)

There is no force-ON env var upstream (only `FA_DISABLE_2CTA`). Mechanism chosen:
a new **`FA_BWD_2CTA_HDIM64=1`** knob mirroring the existing pattern.

- `flash_attn/cute/utils.py`: `_fa_force_bwd_2cta_hdim64` module constant +
  `_get_force_bwd_2cta_hdim64()` accessor.
- `flash_attn/cute/interface.py` (SM100 bwd gate): 
  `use_2cta_instrs = (head_dim >= 128 or force_2cta_hdim64) and not requested_disable_2cta and block_sparse_bwd_supports_2cta(...)`,
  with `force_2cta_hdim64 = _get_force_bwd_2cta_hdim64() and head_dim == 64 and head_dim_v == 64`.

Properties: opt-in (unset ⇒ byte-identical behaviour to `main`);
`FA_DISABLE_2CTA=1` still wins; restricted to `head_dim == head_dim_v == 64`;
block-sparse compatibility conjunct preserved. It is an env knob rather than a
`flash_attn_func` kwarg so the whole pytest grid can be re-run unmodified.

---

## 6. Test-harness spec [§5.1] — commands for BUILD

**Environment caveat (measured, applies to pytest too).** *Every* command must be
run from a cwd outside the repo (use `/tmp`) and address the test file by
absolute path. From the repo root, `import flash_attn` resolves to the FA2
`flash_attn/__init__.py` in the working tree instead of the editable
`flash_attn.cute` namespace package and collection dies with:

```
tests/cute/test_flash_attn.py:21: in <module>
    from flash_attn.cute.cache_utils import JITCache
flash_attn/__init__.py:8: in <module>
    from flash_attn.flash_attn_interface import (
E   ModuleNotFoundError: No module named 'flash_attn_2_cuda'
```

So: `cd /tmp && pytest -q /workspace/flash-attention/tests/cute/test_flash_attn.py ...`.

**Test-id format** (from `pytest --collect-only -q`):
`test_flash_attn_output[<seqlen_q>-<seqlen_k>-<d>-<causal>-<local>-<softcap>-<deterministic>-<...>-<...>-<mha|mqa|gqa>-<dtypeN>]`,
e.g. `test_flash_attn_output[1-1-64-False-0-0.0-False-False-False-mha-dtype0]`.
head_dim is the **third** field, so the d=64 selector is a `-k` expression on
`"-64-"` anchored by the seqlen pair, e.g. `-k "256-256-64- or 203-203-64-"`.
A bare `-k "64"` matches seqlens too and is wrong.

### 6.1 Two-pass fast flow (repo `CLAUDE.md`)

```bash
cd /tmp
# pass 1 — parallel compile, no GPU
FA_BWD_2CTA_HDIM64=1 FLASH_ATTENTION_FAKE_TENSOR=1 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
  pytest -n 64 -x -q /workspace/flash-attention/tests/cute/test_flash_attn.py \
    -k "test_flash_attn_output and (256-256-64- or 1024-1024-64- or 203-203-64- or 384-384-64-)"
# pass 2 — execute from cache
FA_BWD_2CTA_HDIM64=1 FLASH_ATTENTION_FAKE_TENSOR=0 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
  pytest -x -q /workspace/flash-attention/tests/cute/test_flash_attn.py \
    -k "test_flash_attn_output and (256-256-64- or 1024-1024-64- or 203-203-64- or 384-384-64-)"
```

`tests/cute/test_flash_attn.py` l.505–540 already runs the backward whenever
`dv == d and d <= 128`, so d=64 bwd coverage exists — the knob only changes which
kernel it dispatches to. Enumerate the available seqlen pairs with
`pytest --collect-only -q ... | grep -o "output\[[0-9]*-[0-9]*-64-" | sort -u`
before pinning the final selector.

### 6.2 Required correctness grid (the BUILD exit gate)

| # | grid | command sketch | why |
|---|---|---|---|
| G1 | hdim64, **knob ON**, dtype {bf16, fp16} × {causal, non-causal} × seqlen divisible {256, 1024} × MHA/GQA/MQA | `FA_BWD_2CTA_HDIM64=1 pytest -q tests/cute/test_flash_attn.py -k "..."` | the feature |
| G2 | hdim64, **knob ON**, seqlen **not** divisible by `tile_n × cluster = 256`: {113, 203, 384, 385, 512+1} | same, `-k` on those seqlens | exercises `interface.py:2024` odd-`num_n_blocks` padding + the OOB predicates |
| G3 | hdim64, **knob ON**, varlen | `FA_BWD_2CTA_HDIM64=1 pytest -q tests/cute/test_flash_attn_varlen.py -k "64"` | the non-TMA `epilogue_dKV` path (l.3914/3968), untested by G1 |
| G4 | hdim64, **knob OFF** — full file | `pytest -q tests/cute/test_flash_attn.py -k "64"` | zero regression on the 1-CTA baseline |
| G5 | hdim {128, 192, 256} default gate, knob unset | `pytest -q tests/cute/test_flash_attn.py` (full) | the §4.9.4 classic failure: breaking an untouched config |
| G6 | block sparsity + mask/score mod | `pytest -q tests/cute/test_block_sparsity.py tests/cute/test_mask_mod.py tests/cute/test_score_mod.py` | guards the VERIFY-IN-BUILD rows (2176, 3535, 3646) |
| G7 | deterministic bwd at hdim64 knob ON | `-k "deterministic"` subset | `dQ_reduce_ncol=16`, `sdQaccum_stage=2` branch |

### 6.3 Sanitizers (§6.3 caveat: raw `cp.async.bulk` gives racecheck false positives — see `AI/RACECHECK_TMA_HAZARD.md`)

```bash
cd /tmp
CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 900 \
  /usr/local/cuda/bin/compute-sanitizer --tool=memcheck \
  /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py
CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 1800 \
  /usr/local/cuda/bin/compute-sanitizer --tool=racecheck \
  /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py
```
Expect memcheck fully clean. For racecheck, every reported hazard must be
attributed to a `cp.async.bulk` destination (the documented false positive) before
being dismissed.

### 6.4 Performance (PERF phase only, §7.1)

Named target: **the existing 1-CTA hdim64 bwd path at identical shapes.**
One variable per measurement = the `FA_BWD_2CTA_HDIM64` knob; everything else held
fixed. Median over ≥ 30 iters after ≥ 10 warmup iters.

```bash
cd /tmp
for S in 1024 4096 16384; do for C in "" "--causal"; do
  for KNOB in 0 1; do
    FA_BWD_2CTA_HDIM64=$KNOB CUDA_VISIBLE_DEVICES=0 /root/.venv/bin/python3 \
      /workspace/flash-attention/flash_attn/cute/benchmark.py \
      --bwd --headdim 64 --seqlen $S $C --batch-heads-fill-gpu
  done; done; done
```
(Exact `benchmark.py` flag names to be pinned in PERF against `--help`.)
FACTS records ncu counters as DENIED in this container, so any perf *mechanism*
claim falls back to a SASS census + sweeps (§7.1.1), not ncu metrics.

---

## 7. Open questions for the planner

1. §3.4 fix choice (a) vs (b) — recommend (b), decide with the BUILD diff in hand.
2. `Q_stage = 1` at hdim64/2-CTA leaves 82 KB of smem unused. Likely the single
   biggest perf lever for this path, but it is a §4.4 stage-count change with
   pipeline-phase consequences — **PERF phase, not BUILD**.
3. Whether to also opt hdim96 (`tile_hdim = 96`) in. The l.257 assert would pass
   (`96//2 = 48`; `48 % 8 = 0` and `48 % 16 = 0`), but
   `dQaccum_reduce_stage_t2r // cta_group_size = (96 // 32) // 2 = 3 // 2` is
   **not integral**, so the l.3591 t2r stage assert would fire. hdim96 therefore
   needs its own `dQ_reduce_ncol_t2r`. Out of scope for this task (spec says
   hdim64 only); noted so nobody widens the gate casually.
