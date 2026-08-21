# Two optimizations to the FA4 Blackwell hdim-64 backward: per-warp signalling and TMEM dealiasing

Lecture notes, ~60 minutes. Branch `hd64-bwd-split-tmem-audit`; all `:NNN` citations are
`flash_attn/cute/flash_bwd_sm100.py` line numbers on that branch unless another file is named.
Measurements are on one NVIDIA B200 (driver 595.84, CUDA 13.1, cutlass-dsl 4.6.2), clocks unlocked.

**Audience.** You know CUDA, warp specialization, TMA and mbarriers at the Hopper (SM90) level.
You have not worked with Blackwell's tensor memory or with this kernel.

**Time budget.** §1 background 25 min · §2 `sync_warp` 15 min · §3 TMEM dealiasing 20 min
(the last 4 minutes of §3 are the evidence tables). Checkpoint questions close each section;
answers are folded.

**Sources.** `agent_space/sync_warp_independence.md` (the investigation these notes
summarize), `agent_space/PR_DESCRIPTION_hd64_bwd.md`, `AI/RACE_AUDIT_HD64_SPLIT_PDS.md`,
`agent_space/ledger_hd64_split_pds_race.md`, `agent_space/artifacts/` (raw data).

---

## 0. Three Blackwell facts to hold in your head (2 min, folded into §1)

1. **Tensor memory (TMEM) is a fourth memory.** Each SM has 128 lanes × 512 columns of 32-bit
   cells (256 KB). It is addressed by (lane, column), not by byte; it is read and written by
   warps with `tcgen05.ld` / `tcgen05.st` (a warp can only touch the 32 lanes of its own lane
   quad, `warp_id % 4`), and it is where `tcgen05.mma` writes its accumulators. It is **not**
   shared memory: `compute-sanitizer racecheck` cannot see it, and the aliasing hazards in this
   lecture are TMEM hazards.
2. **`tcgen05.mma` is issued by one thread and completes asynchronously.** A single elected
   thread of one warp issues the MMA; completion is signalled through an mbarrier
   (`tcgen05.commit`). MMAs issued by the same thread complete in issue order.
3. **The A operand of an MMA may come from TMEM.** That is why P and dS — which are *produced*
   by the compute warps and *consumed* by the MMA warp — live in TMEM in this kernel.

---

## 1. Background: the backward pass on this kernel (25 min)

### 1.1 The math (4 min)

Forward, per head, with $s = 1/\sqrt{d}$ (or the user's `softmax_scale`):

$$S = s\,QK^\top,\qquad P = \mathrm{softmax}(S),\qquad O = PV,\qquad
L_i = m_i + \log\sum_j e^{S_{ij}-m_i}\ \text{(the saved log-sum-exp)}.$$

Backward, given $dO$:

$$dV = P^\top dO,\qquad dP = dO\,V^\top,\qquad
D_i = \sum_d dO_{id}\,O_{id} = \mathrm{rowsum}(dO\circ O),$$
$$dS = P\circ(dP - D\mathbf{1}^\top),\qquad dQ = s\,dS\,K,\qquad dK = s\,dS^\top Q.$$

Three implementation facts follow the math:

- **P is recomputed, not stored.** With the LSE from the forward, $P_{ij} = e^{S_{ij}-L_i}$ is a
  pure function of one tile. The kernel works in base 2:
  $P_{ij} = \exp_2\!\big(S_{ij}\cdot s\log_2 e \;-\; L_i\log_2 e\big)$. The pre-process kernel
  stores $L\log_2 e$ (`flash_bwd_preprocess.py:434-444`) and the main kernel bakes
  $s\log_2 e$ into one FMA (`:1006-1009`, `:3398-3404`):

  ```python
  tSrS_cur[2*v], tSrS_cur[2*v+1] = cute.arch.fma_packed_f32x2(
      ((tSrS_cur[2*v], tSrS_cur[2*v+1])),
      (softmax_scale_log2, softmax_scale_log2),
      (-lse_pair[0], -lse_pair[1]),
  )
  tSrS_cur[2*v]     = cute.math.exp2(tSrS_cur[2*v],     fastmath=True)
  tSrS_cur[2*v + 1] = cute.math.exp2(tSrS_cur[2*v + 1], fastmath=True)
  ```
- **$D$ is a separate pre-kernel.** `flash_bwd_preprocess.py:389-394` computes
  `rowsum(dO * O)` once per Q row; the main kernel reads it as `dPsum`. The same pre-kernel zeroes
  the fp32 `dq_accum` buffer (`:432-433`). The post-process kernel applies the scale:
  $dQ = s\cdot\texttt{dq\_accum}$ (`flash_bwd_postprocess.py:574`). $dK$ is scaled in the
  main kernel's epilogue (`:3687`); $dV$ is never scaled (`:3667`).
- **Everything is computed transposed.** The MMA tilers (`:96-107`) compute $S^\top = KQ^\top$,
  $dP^\top = V\,dO^\top$, so every accumulator tile has **KV rows and Q columns**. LSE and
  $D$ are per-Q quantities, hence per-*column* broadcasts inside the tile. Keep this picture:

  ```
           Q columns (m) ──────────────►
   KV    ┌───────────────────────────┐
   rows  │  S^T tile: 128 × 128      │   one thread owns one KV row
   (n)   │  P^T, dP^T, dS^T: same    │   and 64 of the 128 Q columns
    │    └───────────────────────────┘
    ▼
  ```

Tensor shapes at the interface (`interface.py:2044-2066`, `:2129-2147`), dense path:
`q (b, s_q, h, d)`, `k/v (b, s_k, h_kv, d)`, `out/dout (b, s_q, h, d)`, `lse (b, h, s_q)` fp32;
`dq/dk/dv` like their primals; `dq_accum (b, h, s_q_rounded · d_rounded)` fp32;
`dpsum`, `lse_log2 (b, h, s_q_rounded)` fp32. For hdim 64, `d_rounded = 64`.

### 1.2 Tiling and ownership (3 min)

A CTA owns **one KV tile** (`n_block`, 128 rows of K and V) and loops over **all Q tiles**
(`m_block`, 128 rows each). Grid = `(ceil(s_k/128), heads, batch)`
(`tile_scheduler.py:283-308`), `main_loop_iters = m_block_max - m_block_min - 1` (`:2812-2816`).
Causal/local masking shrinks the m-range per KV tile (`block_info.py:71-84`):

```python
m_block_max = cute.ceil_div(seqlen_info.seqlen_q, self.tile_m)
m_block_min = 0
if const_expr(self.is_causal or ...):
    m_idx = n_block * self.tile_n + seqlen_info.seqlen_q - seqlen_info.seqlen_k
    m_block_min = max(m_block_min, m_idx // self.tile_m)
```

Consequences for the data flow:

- $dK$ and $dV$ for this KV tile accumulate **in TMEM across the whole m-loop** and are stored
  once at the end (epilogue).
- $dQ$ is different: every m-iteration produces a *partial* $dQ_m = dS_m K$ that must be summed
  across all CTAs (all KV tiles). It is reduced with a **TMA bulk reduce-add** (`red.add.f32`)
  into `dq_accum` in global memory — or, in `deterministic=True` mode, in a fixed order
  guarded by a per-m-block semaphore.

```
  S^T for one head, tiled 128x128               causal: KV tile n only needs
                                                 Q tiles m >= n
  m_block:  0    1    2    3    4                ┌─┬─┬─┬─┬─┐
          ┌────┬────┬────┬────┬────┐             │█│█│█│█│█│ n=0
  n_block │    │    │    │    │    │ 0           ├─┼─┼─┼─┼─┤
          ├────┼────┼────┼────┼────┤             │ │█│█│█│█│ n=1
          │    │    │    │    │    │ 1           ├─┼─┼─┼─┼─┤
          ├────┼────┼────┼────┼────┤             │ │ │█│█│█│ n=2
          │░░░░│░░░░│░░░░│░░░░│░░░░│ 2  ◄── one CTA: fixed n, loops m
          └────┴────┴────┴────┴────┘
```

### 1.3 Warp specialization (5 min)

One CTA is 16 warps = 512 threads with fixed roles (`:226-243`):

```python
self.reduce_warp_ids  = (0, 1, 2, 3)
self.compute_warp_ids = (4, 5, 6, 7, 8, 9, 10, 11)
self.mma_warp_id      = 12
self.load_warp_id     = 13
self.relay_warp_id    = 14     # 2-CTA only; idle here
self.empty_warp_id    = 15
```

| role | warps | threads | regs/thread (dense/det · causal) | job |
|---|---|---|---|---|
| **load** | 13 | 32 | 88 | TMA loads of Q, K, V, dO; bulk copies of LSE, dPsum |
| **MMA** | 12 | 32 | 88 | allocates TMEM; issues every `tcgen05.mma`; signals accumulators ready |
| **compute** | 4–11 (two warpgroups) | 256 | 136 · 144 | TMEM→RMEM loads of S, dP; softmax recompute; dS; RMEM→TMEM/SMEM stores of P, dS; dK/dV epilogue |
| **reduce** | 0–3 | 128 | 152 · 136 | TMEM→RMEM of dQ partial; SMEM staging; TMA reduce-add into `dq_accum` |
| empty, relay | 15, 14 | 64 | 24 | donate registers |

Register split at `:297-307` (`setmaxnreg` in the dispatch chain `:1538-1737`, e.g. compute
warps `increase(num_regs_compute)` at `:1668`); the sum is asserted ≤ 512 per thread-slot.
Note how unbalanced this is: **one** warp issues all the math, **eight** warps do the
element-wise work, and the latter are the ones we will be synchronizing.

The one CTA-wide named barrier among the compute warps — the object §2 is about (`:245-248`):

```python
self.compute_sync_barrier = cutlass.pipeline.NamedBarrier(
    barrier_id=int(NamedBarrierBwdSm100.Compute),
    num_threads=len(self.compute_warp_ids) * cute.arch.WARP_SIZE,   # 256
)
```

```mermaid
flowchart LR
    L["load warp 13<br/>TMA / bulk copy"]
    M["MMA warp 12<br/>tcgen05.mma issue<br/>TMEM owner"]
    C["compute warps 4..11<br/>2 warpgroups, 256 thr<br/>softmax, dS"]
    R["reduce warps 0..3<br/>dQ partial -> dq_accum"]
    G[(global memory)]
    L -- "Q, dO (smem, mbarrier tx)" --> M
    L -- "LSE, dPsum (smem)" --> C
    M -- "S, dP (TMEM)" --> C
    C -- "P, dS (TMEM) + dS (smem)" --> M
    M -- "dQ (TMEM)" --> R
    M -- "dK, dV (TMEM, end of tile)" --> C
    R -- "red.add.f32" --> G
    C -- "dK, dV (TMA store)" --> G
```

### 1.4 The five GEMMs and where their operands live (4 min)

| GEMM (as computed) | function | tiler (`:96-107`) | A operand | B operand | accumulator |
|---|---|---|---|---|---|
| $S^\top = K\,Q^\top$ | `mma_qk_fn` `:2439-2449` | (128, 128, 64) | K, smem | Q, smem | S, TMEM |
| $dP^\top = V\,dO^\top$ | `mma_dov_fn` `:2451-2461` | (128, 128, 64) | V, smem | dO, smem | dP, TMEM |
| $dV \mathrel{+}= P^\top dO$ | `mma_pdo_fn` `:2463-2473` | (128, 64, 128) | **P, TMEM** (`tA_addr=tmem_P_offset`) | dO, smem | dV, TMEM |
| $dK \mathrel{+}= dS^\top Q$ | `mma_dsq_fn` `:2491-2499` | (128, 64, 128) | **dS, TMEM** (`tA_addr=tmem_dS_offset`) | Q, smem | dK, TMEM |
| $dQ = dS\,K$ | `mma_dsk_fn` `:2475-2482` | (128, 64, 128) | dS, **smem** (`sdS`) | K, smem | dQ, TMEM |

Two things to notice. (i) Because the accumulators are stored KV-major, "$P^\top$" and
"$dS^\top$" as A operands are simply the tiles *as stored* in TMEM — no transpose is done. (ii)
$dQ$ needs $dS$ with the other majorness, so compute warps write dS **twice**: once to TMEM
(for dK) and once to SMEM (for dQ). That second store is why SMEM traffic appears in the
compute loop at all.

### 1.5 Memory map and pipelines (6 min)

**SMEM** (`:330-353`; total 232 448 B, i.e. the full 227 KB): Q 2 stages, dO 1, K 1, V 1,
LSE 2, dPsum 1, sdS 1, sdQaccum 2. K rides on Q's mbarrier with `extra_tx_count`, V on dO's
(`:2159-2208`), so the prologue costs two barrier round-trips, not four. The epilogue reuses
`sQ` for dK and `sdO` for dV.

**TMEM** (512 columns, `:279-296`), baseline ("aliased") layout:

```
column:  0        128      192          320      384              512
         ├────────┼────────┼────────────┼────────┼────────────────┤
         │   S    │   dV   │     dP     │   dK   │     (free)     │   accumulators
         │ P ░░░░ │        │ dS ░░░░░░  │        │                │   P over S[0,64)
         │        │        │ dQ ▒▒▒▒▒▒  │        │                │   dS over dP[0,64)
         └────────┴────────┴────────────┴────────┴────────────────┘   dQ over dP[0,64)
```

P and dS are bf16, packed two per 32-bit column, so a 128-column logical tile occupies
**64** TMEM columns (`:289-290`). In the baseline, P overlaps the first half of S and dS
overlaps the first half of dP (which dQ also overlaps). High-water mark: 384 of 512.

**Pipelines** (`:1266-1406`). Every cross-role hand-off is an mbarrier pair wrapped in a
CUTLASS-DSL pipeline object. The column to memorize is *arrivals*:

| pipeline | class | stages | producer → consumer | consumer/producer-side arrivals |
|---|---|---|---|---|
| `pipeline_Q`, `pipeline_dO` | `PipelineTmaUmma` | 2, 1 | load → MMA | tx-count (bytes) |
| `pipeline_LSE`, `pipeline_dPsum` | `PipelineTmaAsync` | 2, 1 | load → compute | **8** (one per compute warp) |
| `pipeline_S_P`, `pipeline_dP` | `PipelineUmmaAsync` | 1 | MMA → compute | **8** |
| `pipeline_dKV` | `PipelineUmmaAsync` | 2 (slot 0 = dV, 1 = dK) | MMA → compute (epilogue) | 8 |
| `pipeline_dQ` | `PipelineUmmaAsync` | 1 | MMA → reduce | 4 |
| `pipeline_dS` | `PipelineAsyncUmma` | 1 | compute → MMA | **8** |
| `pipeline_P` (dealiased layout only) | `PipelineAsyncUmma` | 1 | compute → MMA | **8** |

```python
pipeline_consumer_group_MMA_AsyncThread = cutlass.pipeline.CooperativeGroup(
    cutlass.pipeline.Agent.Thread, len(self.compute_warp_ids) * self.cta_group_size   # 8
)
# AsyncThread producers and UMMA consumers
# Only 1 thread per warp will signal
pipeline_PdS_producer_group = cutlass.pipeline.CooperativeGroup(
    cutlass.pipeline.Agent.Thread, len(self.compute_warp_ids) * self.cta_group_size,  # 8
)
```

*Eight arrivals, one elected lane per warp.* The mbarrier itself already performs the
cross-warp AND of "all compute warps are done with X". Hold that thought for §2.

```mermaid
flowchart TB
    subgraph load["load warp"]
        LQ[Q,K tx] ; LD[dO,V tx] ; LL[LSE] ; LP[dPsum]
    end
    subgraph mma["MMA warp"]
        QK[S = K Q^T] ; DOV[dP = V dO^T] ; DSQ[dK += dS^T Q] ; DSK[dQ = dS K] ; PDO[dV += P^T dO]
    end
    subgraph compute["8 compute warps"]
        SM[softmax: P] ; DS[dS = P*(dP-D)]
    end
    subgraph reduce["4 reduce warps"]
        RQ[dQ -> dq_accum]
    end
    LQ -- pipeline_Q --> QK
    LD -- pipeline_dO --> DOV
    LL -- pipeline_LSE --> SM
    LP -- pipeline_dPsum --> DS
    QK -- pipeline_S_P full --> SM
    SM -- "pipeline_S_P empty (S read)<br/>pipeline_P (P written)" --> PDO
    DOV -- pipeline_dP full --> DS
    DS -- pipeline_dS --> DSQ
    DS -- pipeline_dS --> DSK
    DSK -- pipeline_dQ --> RQ
```

### 1.6 One iteration, both sides (3 min)

**MMA warp**, main loop (`:2802-2811` comment, body `:2821-2879`; prologue `:2764-2799`,
tail `:2880-2893`). The kernel has two orders, selected by `mma_qk_first` (`:210`; on by
default on the dealiased layout, and the only legal order on the aliased one). Shipped
order, per trip $t$:

```python
for _ in cutlass.range(main_loop_iters, unroll=1):
    # (1) S.T = K @ Q.T            -- for Q tile t+1; gated on "S_t read" only
    handle_Q_next = pipeline_Q_consumer.wait_and_advance()
    if const_expr(self.split_P_dS):
        pipeline_S_P.sync_object_empty.wait(0, producer_phase_S)
    mma_qk_fn(B_idx=handle_Q_next.index)
    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
    if const_expr(self.mma_qk_first):
        # (1b) dV += P_t.T @ dO_t  -- the previous tile's PV; blocks until P_t is written
        pipeline_P.consumer_wait(consumer_state_P)
        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
        accumulate_dV = True
        pipeline_P.consumer_release(consumer_state_P)
        pipeline_dO.consumer_release(consumer_state_dO)
    # (2) dK += dS.T @ Q           -- dS_t
    pipeline_dS.consumer_wait(consumer_state_dS)
    mma_dsq_fn(B_idx=handle_Q.index, zero_init=not accumulate_dK)
    handle_Q.release()                                              # frees the slot for Q_{t+2}
    # (3) dQ = dS @ K              -- dQ_t, handed to the reduce warps
    mma_dsk_fn()
    pipeline_dQ.sync_object_full.arrive(0, pipeline_dQ.producer_mask, cta_group)
    pipeline_dS.consumer_release(consumer_state_dS)
    # (4) dP = V @ dO.T            -- for tile t+1
    pipeline_dO.consumer_wait(consumer_state_dO)
    pipeline_dQ.sync_object_empty.wait(0, producer_phase_acc)       # dQ aliases dP
    mma_dov_fn(B_idx=consumer_state_dO.index)
    pipeline_dP.sync_object_full.arrive(0, pipeline_dP.producer_mask, cta_group)
    # (5) original order only: dV += P_{t+1}.T @ dO here, behind a blocking wait for P_{t+1}
    if const_expr(not self.mma_qk_first):
        ...  # pipeline_P (dealiased) or the fused pipeline_S_P empty wait (aliased), then mma_pdo_fn
```

The prologue issues $QK_0$ and $dP_0$ (and, in the original order, $PV_0$); the tail issues
the last PV in the shipped order. So one trip straddles two compute iterations: it finishes
tile $t$ (PV, dK, dQ) and starts tile $t+1$ (S, dP). The one **blocking wait on the compute
warps** in the MMA body is the P wait in front of PV. In the *original* order it sits at
step (5), and the next trip's QK is behind it in program order; in the shipped order QK
comes first and only the PV waits. Why that matters, and why the aliased layout cannot use
the shipped order, is §3.

**Compute warps**, one iteration (`:3291-3598`). Eight warps, each thread owning one KV row
and 64 Q columns in two 32-column *stages* (`num_stages = 2`):

| step | what | lines |
|---|---|---|
| wait LSE, wait S full | `pipeline_LSE.consumer_wait`, `pipeline_S_P.consumer_wait` | `:3307`, `:3312-3315` |
| **t2r S** | `cute.copy(thr_copy_t2r, tStS_t2r, tSrS_t2r)` | `:3319` |
| *(dealiased only)* early release of S | fence, join, `elect_one → pipeline_S_P.consumer_release` | `:3321-3330` |
| softmax recompute | FMA + `exp2` + `cvt_f16`, per stage | `:3381-3405` |
| **site B** (stage 0, before the first P store) | aliased: `fence_view_async_tmem_load` + **join**; dealiased: `pipeline_P.producer_acquire` | `:3406-3425` |
| **r2t P** | `cute.copy(thr_copy_r2t, tSrP_r2t_f32, tStP_r2t)` | `:3426-3430` |
| fences | `fence_view_async_tmem_store`, `fence_view_async_shared` | `:3432-3433` |
| **site C** | **join**, then `elect_one →` (dealiased) `pipeline_P.producer_commit` / (aliased) `pipeline_S_P.consumer_release`; then `pipeline_LSE.consumer_release` | `:3434-3464` |
| wait dPsum, wait dP full | | `:3469-3470` |
| **t2r dP** (per stage), fence | | `:3479-3480` |
| **site D** (aliased only, per stage, before the dS store) | **join** | `:3481-3492` |
| dS = P ∘ (dP − D) | `sub_packed_f32x2`, `mul_packed_f32x2` | `:3509-3515` |
| **r2t dS** and **r2s dS** | TMEM for dK, SMEM `sdS` for dQ | `:3553-3556`, `:3569` |
| fences | | `:3572-3573`, `:3586` |
| **site E** | **join**, then `pipeline_dPsum.consumer_release`, `elect_one → pipeline_dS.producer_commit` | `:3584-3598` |

"**join**" is the thing under discussion: in the pre-PR kernel all four are
`compute_sync_barrier.arrive_and_wait()` — 256 threads rendezvous four times per iteration
(five, counting both D stages).

**Reduce warps** (`:3961-3969`): wait dQ full, t2r, fence, `sync_warp`, `elect_one →
pipeline_dQ.consumer_release` — releasing the dQ TMEM (which aliases dP) as early as
possible — then stage through SMEM and issue the bulk reduce-add. In deterministic mode
the reduce waits on a per-m-block semaphore before the reduce-add and increments it after,
so partials land in a fixed order.

Timeline of the baseline (aliased layout, original order), two lanes:

```
   MMA   ──QK(t+1)──dK(t)──dQ(t)──dP(t+1)──▌wait P(t+1)▐──PV(t+1)──QK(t+2)──dK(t+1)── ...
                                             ▲                       │
                                 fused arrive: "S(t+1) read           │ S full
                                  AND P(t+1) written"                  ▼
 compute ──▌wait S(t+1)▐─t2r S─softmax─[B]─st P─[C]──dS(t+1)...──[E]──▌wait S(t+2)▐─ ...
```

Note the compute lane: after site E it waits for $S_{t+2}$, which the MMA only starts
issuing after $P_{t+1}$ was complete — a QK latency of pure stall per iteration.

<details><summary><b>Checkpoints §1</b></summary>

1. *Why is $D = \mathrm{rowsum}(dO\circ O)$ computed in a separate kernel?* It is a per-Q-row
   quantity independent of the KV tile; computing it once avoids re-reading $O$ in every CTA.
2. *Which GEMMs can the MMA warp issue without ever waiting on a compute warp?* $S$ and $dP$:
   both depend only on TMA loads (and on the accumulator slot being free).
3. *Name the four rendezvous points in the compute loop and what each protects.* B: S/P alias
   (all S loads done before any P store); C: arrive for "P written" (+ LSE buffer free);
   D: dP/dS alias (all dP loads done before any dS store); E: arrive for "dS written"
   (+ dPsum buffer free).
</details>

---

## 2. Optimization: per-warp signalling — `warp_sync` (15 min)

### 2.1 The claim (3 min)

At each of the four sites, replace the 256-thread `compute_sync_barrier` by a per-warp
`__syncwarp` (`cute.arch.sync_warp()`). Each warp then fences *its own* TMEM/SMEM stores,
converges *itself*, and its elected lane arrives on the mbarrier. Site E (`:3584-3589`):

```python
cute.arch.fence_view_async_shared()
if const_expr(self.warp_sync and "E" in self.ws_sites):
    # The dS and dPsum mbarriers expect one arrival per warp
    cute.arch.sync_warp()
else:
    self.compute_sync_barrier.arrive_and_wait()
pipeline_dPsum.consumer_release(consumer_state_dPsum)
...
with cute.arch.elect_one():
    pipeline_dS.producer_commit(producer_state_dS)
```

**When is this legal?** Exactly when the thing being signalled is an mbarrier that expects one
arrival *per warp* (§1.5: eight). Then the mbarrier is the cross-warp AND, and the CTA-wide
barrier in front of it was redundant convergence — it made eight warps wait for the slowest
before *any* of them could arrive, when the consumer (the MMA or load warp) would have waited
for the eighth arrival anyway. From the race audit (`AI/RACE_AUDIT_HD64_SPLIT_PDS.md`, Layer 0):

| pipeline behind the site | arrivals | who elects |
|---|---|---|
| `pipeline_S_P` consumer (site C, aliased) / `pipeline_P` producer (site C, dealiased) | 8 | kernel `elect_one` |
| `pipeline_LSE` consumer (site C) | 8 | DSL-internal `is_signaling_thread` (`tidx % 32 == 0`) |
| `pipeline_dS` producer, `pipeline_dPsum` consumer (site E) | 8 | kernel `elect_one` / DSL-internal |

(The DSL-internal election is a dependency on `nvidia-cutlass-dsl`; a static test pins it.)

**Why it is worth anything.** The softmax/dS section is latency-bound scalar work
(`exp2`, packed FMAs, TMEM loads with ~hundreds of cycles of latency). With four CTA-wide
barriers per iteration the eight warps move in lock-step and every stall of one warp is a
stall of all. Per-warp signalling lets them drift: a warp that finishes its `exp2` early
stores its P and arrives; the MMA still sees one "P written" event when the eighth arrives.

So far this is the argument for sites **C and E**, which front mbarriers. Sites **B and D** do
not front anything — they are there to order TMEM accesses *between compute warps*. That is
where the story gets interesting.

### 2.2 The detective story: "sync_warp alone deadlocks" (4 min)

The PR shipped the two optimizations coupled, with the statement that per-warp signalling
*without* the TMEM dealiasing "deadlocks (measured)". The 2x2 ablation harness had an empty
cell; an `assert` refused the combination. The stored investigation notes asked: *which*
barrier is load-bearing and *why* does it fail as a hang rather than wrong numbers? They
bisected by site and found "C is necessary and sufficient for the hang", and speculated about
parity and arrival cohorts.

The actual cause was one indentation level. The ablation knob's site-C code, in the version
that produced every "deadlock" measurement:

```python
elif const_expr(self.warp_sync):
    cute.arch.sync_warp()
else:
    self.compute_sync_barrier.arrive_and_wait()
    if const_expr(not self.tile_hdim == 192):
        with cute.arch.elect_one():
            pipeline_S_P.consumer_release(consumer_state_S_P_dP)   # only in the else-arm!
```

The `sync_warp` arm never arrived on `pipeline_S_P`. The MMA warp's blocking wait before PV
(`:2871`) never collected its eight arrivals; the compute warps then blocked on the next S
full (which needs the next QK, which is behind PV in program order). A guaranteed hang, with
no protocol subtlety involved. Hoist the release out of the `else` (`:3434-3460`, with the
in-code NOTE) and re-run the bisection (`artifacts/bisect_matrix_fixedknob.txt`, aliased
layout, deterministic, bitwise vs the all-barrier reference):

| sites using `sync_warp` | old knob | fixed knob |
|---|---|---|
| B, D, E, BD, BE, DE | bit-exact | bit-exact |
| **C**, CE, BC, BCE, BDE | **hang** / not run | **bit-exact** |
| **CD, BCD, CDE, BCDE** | hang / not run | **wrong** (66k–367k elements differ, max 0.08–0.18) |

Nothing hangs. The wrong-answer set is *exactly* the subsets containing both C and D. The
methodological lesson (now in the audit doc's addendum): a liveness failure in an *ablation
arm* must be root-caused like any other hang before it is promoted to a design claim; a
printf bisection, or reading the branch, would have found it in minutes.

### 2.3 Why B and D are real guards: the TMEM partition (5 min)

Why does "D alone" pass but "C and D" fail? Because D guards a genuine cross-warp hazard whose
window only opens when the warps are allowed to drift — and the barrier at C is what kept
re-converging them each iteration. To see the hazard, look at how the 8 warps partition a
128×128 TMEM tile. The tiled copy is built once (`copy_utils.py:52-62`, used at `:3150`,
`:3159` with `num_wg = 2`):

```python
tiler_mn  = (cute.make_layout((128 * num_rep * num_wg // 32, 32), stride=(32, 1)),)
layout_tv = cute.make_layout(
    ((32, 4, num_wg), (num_rep, 32)), stride=((0, 1, 4 * num_rep), (4, 4 * num_rep * num_wg))
)
```

Evaluated on identity tensors (`artifacts/tmem_layout_trace.py` → `tmem_layout_trace.txt`),
with $w = \texttt{warp\_idx} \bmod 4$ and $g$ the warpgroup:

| | S read (`Ld32x32b` ×32), TMEM cols of S | P write (`St32x32b` ×16), TMEM cols of P |
|---|---|---|
| $g = 0$ (warps 4–7) | lanes $[32w, 32w{+}32)$, cols **[0,32)** and [64,96) | lanes $[32w, 32w{+}32)$, cols [0,16) and **[32,48)** |
| $g = 1$ (warps 8–11) | lanes $[32w, 32w{+}32)$, cols **[32,64)** and [96,128) | lanes $[32w, 32w{+}32)$, cols **[16,32)** and [48,64) |

Hardware constraint: a warp can only access the 32 TMEM lanes of its lane quad, so warps $4+w$
and $8+w$ share lanes and split the *columns*. On the aliased layout P's 64 columns are S's
first 64 columns. Overlay the two:

```
  TMEM columns of S:   0        16       32       48       64       96      128
                       ├────────┼────────┼────────┼────────┼────────┼────────┤
  lanes [32w,32w+32)
  wg0 (warp 4+w) reads │◄──── S stage 0 ───────►│                 │◄ S st.1 ►│
  wg1 (warp 8+w) reads │                        │◄──── S stage 0 ──►│        │◄ S st.1 ►
  wg0 writes P         │◄ P st.0 ►│             │◄ P st.1 ►│
  wg1 writes P                    │◄ P st.0 ►│             │◄ P st.1 ►│
                                  ▲▲▲▲▲▲▲▲▲▲    ▲▲▲▲▲▲▲▲▲▲
                       wg1's first P store lands   wg0's second P store lands
                       on columns wg0 is reading   on columns wg1 is reading
```

That is a **write-after-read between two different warps in the same lanes**. `sync_warp`
orders a warp against itself, which the hardware already guarantees; it does nothing for the
pair. The dS-over-dP alias has the identical structure. Hence:

- B and D are load-bearing on the aliased layout. "B alone bit-exact" and "D alone bit-exact"
  were *timing*: all eight warps are woken by the same mbarrier flip and issue their S loads
  within a few cycles, and the first P store comes a full `exp2` stage later. As soon as C stops
  re-converging the warps, a fast warp's dS store can precede a slow warp's dP load — and does,
  on every config with at least one loop iteration (`artifacts/sweep_variants_output.txt`:
  `BCDE` wrong on 11/12 configs plain and under GEMM contention; `CE` and `CE+pair` bit-exact
  12/12).
- The only conflicting pair is $(4+w, 8+w)$. So the *minimal* correct join at B/D is not the
  256-thread barrier but a **64-thread barrier per lane quad**
  (`NamedBarrierBwdSm100.ComputePair0..3`, selected by `warp_idx % 4`; `:3416-3421`,
  `:3484-3489`; env `FA_PAIR_BARRIER_BD=1`). It lets the four quads drift independently.

### 2.4 What ships (3 min)

Defaults in the constructor (`:142-224`):

```python
if _sites is None:
    self.ws_sites = set("BCDE") if self.split_P_dS else set("CE")
...
if self.warp_sync and not self.split_P_dS and not self.pair_barrier_bd:
    if self.ws_sites & set("BD"):
        assert os.environ.get("FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC") == "1", (...)
```

`warp_sync` is on whenever the shape is eligible (1-CTA, 128×128, hdim 64). On the dealiased
layout all four sites are per-warp (B and D no longer exist as alias guards — see §3). On the
aliased layout only C and E are; B and D keep a real join, and weakening them is refused.

Preview of the numbers (full tables in §3.5): under sustained load, sync-only on the aliased
layout (`CE`/`CEpair`) gives **+5.2/+5.9 %** on dense non-causal MHA against **+6.9 %** for the
full PR — most of the dense win with zero TMEM cost — but only **+0.9–1.3 %** on causal, where
the PR gives +7 %. The per-warp idea transfers directly to shapes with no spare TMEM
(hdim 128); the method is: classify each barrier site as *mbarrier-fronted* (per-warp is fine)
or *alias guard* (needs a join that covers the conflicting warps — and check that set against
the TMEM partition, as above).

<details><summary><b>Checkpoints §2</b></summary>

1. *State the one-sentence legality condition for replacing a CTA barrier by `sync_warp`.*
   The event signalled immediately after it is an mbarrier that expects one arrival per
   compute warp, so the mbarrier performs the cross-warp join.
2. *Why did "D alone" pass the bit-exact test if D is a real guard?* Timing, not ordering: the
   CTA barrier at C re-converged the warps every iteration, so D's window never opened; weaken
   C and it does.
3. *Why a 64-thread pair barrier and not, say, a 128-thread warpgroup barrier?* The conflicting
   warps are the two that share a lane quad, which are in *different* warpgroups; a warpgroup
   barrier would join the wrong set.
</details>

---

## 3. Optimization: TMEM dealiasing — `split_P_dS` (20 min)

### 3.1 What the aliasing costs (4 min)

In the baseline the compute warps must not store P until every warp has finished loading S
(site B), and must not store a dS stage until every warp has loaded that dP stage (site D) —
three CTA-wide rendezvous per iteration that exist *only because* P lives on top of S and dS on
top of dP. There is also a subtler coupling: the MMA's "may I overwrite S with the next QK"
and "is P ready for PV" are one fused event on `pipeline_S_P`, arrived at site C after the P
store, with a trailing parity-keeper arrive after the loop (`:2880-2893`).

If P and dS had their own columns, B and D would disappear outright, and "S read" could be
signalled right after the `tcgen05.ld` instead of after the whole softmax.

### 3.2 The new TMEM map (4 min)

hdim 64 only uses columns [0, 384). Put P and dS in the spare 128 (`:288-293`):

```python
if self.split_P_dS:
    # P/dS are packed 16-bit over tile_m columns -> tile_m // 2 fp32 columns
    self.tmem_P_offset  = self.tmem_dK_offset + self.tile_hdim      # 384
    self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2     # 448
    assert self.tmem_dS_offset + self.tile_m // 2 <= self.tmem_alloc_cols
```

```
column:  0        128      192          320      384      448      512
         ├────────┼────────┼────────────┼────────┼────────┼────────┤
baseline │ S  P░░ │   dV   │ dP dS░ dQ▒ │   dK   │      free       │  overlaps: S×P dP×dS dP×dQ dQ×dS
         ├────────┼────────┼────────────┼────────┼────────┼────────┤
 split   │   S    │   dV   │ dP     dQ▒ │   dK   │   P    │   dS   │  overlaps: dP×dQ only
         └────────┴────────┴────────────┴────────┴────────┴────────┘  high-water 512/512
```

Three of four overlap pairs are gone and none are added; the remaining dP×dQ overlap is
pre-existing and untouched (dQ is consumed by the reduce warps and released before the next
dP is issued, `:2859`). Budget note: 512/512, zero slack — nothing else can ever move into
TMEM on this path, and hdim 128 has no spare columns at all, which is why only §2's idea
transfers there. dQ keeps its alias because the budget fits two slots and de-aliasing dS
retires a barrier while de-aliasing dQ would only reorder an already-cheap wait.

Eligibility: 1-CTA, 128×128, hdim = hdim_v = 64 (`:144-151`). The TMEM tensors for P and dS
are the S/dP partitions with the iterator rebased by the column offset (`:3127-3143`), and
the MMA A-operand addresses are passed explicitly (`tA_addr=`, `:2471`, `:2499`).

### 3.3 The unfused handshake (5 min)

With P out of S's way, the fused event splits into two pipelines:

- `pipeline_S_P` now carries only **"S read"**. The compute warps release it right after the
  TMEM load (`:3321-3330`), before the softmax:

  ```python
  if const_expr(self.split_P_dS):
      # Release S right after the loads (before exp/P) so the next QK can issue
      cute.arch.fence_view_async_tmem_load()
      if const_expr(self.warp_sync):
          cute.arch.sync_warp()
      else:
          self.compute_sync_barrier.arrive_and_wait()
      with cute.arch.elect_one():
          pipeline_S_P.consumer_release(consumer_state_S)
      consumer_state_S.advance()
  ```
  The MMA waits on it with its own phase bit `producer_phase_S` before every QK
  (`:2772-2779`, `:2824-2832`).
- A new one-stage `pipeline_P` (compute → MMA, 8 arrivals, `:1323-1330`) carries **"P
  written"**: `producer_acquire` before the first P store (`:3407-3409`, the slot must be free
  of the previous PV), `producer_commit` at site C (`:3434-3442`); the MMA `consumer_wait`s it
  before PV and `consumer_release`s after (`:2790-2794`, `:2865-2869`).

Retired by this: the B and D joins (no alias left to guard), the parity-keeper arrive. Kept:
the `pipeline_dS` commit-based release that already protected dS/`sdS` reuse across
iterations (`:3548`).

```mermaid
sequenceDiagram
    participant M as MMA warp
    participant SP as mbar S_P
    participant P as mbar P
    participant C as compute warp (x8)
    M->>SP: QK(t+1) issued, commit -> S full
    SP-->>C: S full
    C->>C: tcgen05.ld S, fence
    C->>SP: elect_one: consumer_release ("S read", 8 arrivals)
    C->>C: exp2 ... cvt
    C->>P: producer_acquire (slot free of PV(t))
    C->>C: tcgen05.st P, fence
    C->>P: elect_one: producer_commit ("P written", 8 arrivals)
    SP-->>M: "S(t+1) read" -> QK(t+2) issued (shipped order: before the PV wait)
    P-->>M: P full
    M->>P: PV(t+1) issued, consumer_release on commit
    M->>M: dK(t+1), dQ(t+1), dP(t+2)
```

**The part the PR got wrong, and the fix.** The PR text said the early "S read" release
lets the MMA "issue the next QK a whole softmax earlier". In the *original* loop order that
was not true: step (5) waited for $P_{t+1}$ and only *then* did the next trip issue
$QK_{t+2}$, so the "S read" wait in front of QK was always already satisfied and QK was
issued at the same moment on both layouts. What the dealiasing changed in that version was
only (i) sites B and D disappear, (ii) a one-stage P pipeline adds an acquire/commit pair —
and the measurements agreed: dealiasing **alone** was worth ≈ 0 (+1.7 % in the 2x2 harness,
−1.3 % on dense MHA sustained), while `both` beat `CE` by retiring B and D on top of per-warp
C/E (+1.0 point dense, +5.7 points causal).

What the dealiasing *enables* — and what ships now as `mma_qk_first` (§1.6) — is to issue
$QK_{t+1}$ **before** the PV$_t$ wait. That is legal only when P does not alias S (otherwise
$QK_{t+1}$ would overwrite $P_t$ underneath PV$_t$), which is why the aliased layout keeps the
original order. Trip $t$ becomes `[QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}]`; the prologue
issues only `QK_0`, `dP_0`; the last PV moves to the tail; `Q_stage = 2` holds because
`Q_{t+2}` loads after `dK_t` releases `Q_t`; dV takes a dynamic `zero_init` like dK.
`FA_MMA_QK_FIRST=0` restores the original order. Bit-exact vs the original order on 9
configs (incl. `main_loop_iters == 0`); sustained **+0.7 % on top of `both`**, +0.8 % dense
(s32k 1.077x → 1.088x), neutral on causal, and **+2.0 % on deterministic MHA**, where the
old `both` regressed (0.987x → 1.009x at s16k dense) — exactly where the compute warps used
to stall on S-full. Table A′ below has the 124-config picture.

**About the acquire.** `pipeline_P.producer_acquire` looks redundant: $QK_{t+1}$ is issued
before $PV_t$ and same-warp MMAs complete in order, so by the time compute sees $S_{t+1}$ full,
$PV_t$ has necessarily consumed $P_t$. Ledger theory T7 confirmed this empirically (stalling
the MMA 45× between "P ready" and PV changes nothing; deleting the acquire buys no time). Keep
it anyway: it is what makes the design safe if the MMA body's QK/PV order changes — and with
`mma_qk_first` it now has a job in the tail, where the last PV follows no QK.

### 3.4 Which configuration is the default, and why (3 min)

The shipped policy (`:142-224`):

```python
if split_P_dS is None:
    self.split_P_dS = split_P_dS_eligible and not (deterministic and is_causal)
...
if warp_sync is None:
    self.warp_sync = split_P_dS_eligible
...
self.mma_qk_first = self.split_P_dS and os.environ.get("FA_MMA_QK_FIRST", "1") == "1"
```

i.e. per-warp signalling whenever the shape is eligible; the dealiased layout with the
reordered MMA loop everywhere except **deterministic causal**, which runs the aliased layout
with `sync_warp` at C/E. How the data got there, in two steps:

1. *Before the loop reorder*, `both` was the best arm in 77 of 124 cells but the only arm with
   regression cells — six below 0.99×, worst 0.974×, all deterministic dense MHA/MQA ≥ 4k —
   while sync-only was never below 0.995× and ≥ `both` on 50/62 deterministic cells. Rule
   scoring against the per-cell oracle (1.052×): `both` everywhere 1.048×;
   `deterministic → sync-only, else both` 1.049× with no cell below 0.99×. That became the
   interim default (`split_P_dS = eligible and not deterministic`).
2. *With the reorder* (§3.3) the dealiased arm wins the deterministic slice too (1.017× vs
   1.011× for sync-only; the dense-det regression cells flip to gains) — except on long
   deterministic **causal** sequences, where sync-only stays 1–2 % ahead (6 cells, worst
   0.983×). Rescoring (`artifacts/score_policies.py`, oracle 1.061×): `both_qkfirst`
   everywhere 1.056× with one cell at 0.983×; **`det & causal → sync-only, else
   both_qkfirst` 1.054× with no cell below 0.994×**. A seqlen-gated variant scores 1.056×
   but is a noise-level heuristic and was not adopted. `test_default_policy` pins the rule.

Mechanism, as far as it is established: in deterministic mode the reduce warps serialize the
dQ reduce-add behind a per-m-block semaphore, so the kernel is paced by that chain; the
reorder still helps there by removing the S-full stall, but on long causal tiles the
aliased/sync-only arm's cheaper handshake wins by a point or two. (The deterministic slice is
also the least reproducible day to day on this box — do not quote a deterministic speed-up
for the PR without re-measuring.)

### 3.5 Verification, and the evidence (4 min)

How the change was shown race-free (`AI/RACE_AUDIT_HD64_SPLIT_PDS.md`):

- **Static, by construction**: the TMEM region map above (overlap set shrinks, nothing added);
  every weakened barrier fronts an 8-arrival mbarrier; textual tripwires on each site.
- **Differential bit-exactness** with `deterministic=True` (a pure function of its inputs, so
  any differing bit is a defect): `split` vs `baseline` across `main_loop_iters` 0..64, both
  parities, ragged/multi-tile seqlens, causal/local, GQA/MQA, fp16/bf16, varlen; under SM
  contention and across an occupancy sweep.
- **Sabotage mutants**: re-aliasing P onto S or dS onto dP while keeping the weakened barriers
  is caught in < 15 s (M7/M8/M9); a semantically neutral edit passes (control).
- **Tool limits to say out loud**: `racecheck` instruments shared memory only — it cannot see a
  TMEM race; `synccheck` aborts in the warp-specialized prologue. The weight is carried by
  the static argument and the bit-exact oracle, not by the sanitizers.

**Table A — 2x2(+1) ablation, 124 configs** (`artifacts/bench_2x2_table_default_2026-08-21.md`;
`triton.testing.do_bench` warmup=5/rep=10 ms, 5 rotating rounds; geomean speed-up vs baseline;
0 exclusions — every arm bit-exact vs baseline on all 62 deterministic configs):

| slice | n | dealias | warpsync (C/E) | warpsync_pair | both | default |
|---|--:|--:|--:|--:|--:|--:|
| all | 124 | 1.008x | 1.028x | 1.031x | 1.051x | 1.047x |
| non-det | 62 | 1.017x | 1.044x | 1.054x | 1.095x | 1.086x |
| deterministic | 62 | 0.999x | 1.011x | 1.009x | 1.009x | 1.009x |
| non-det dense MHA/GQA/MQA | 26 | 1.003x | 1.063x | 1.069x | 1.085x | 1.079x |
| non-det causal | 24 | 1.029x | 1.028x | 1.044x | 1.111x | 1.096x |
| non-det MHA 32:32 dense | 10 | 0.987x | 1.090x | 1.087x | 1.094x | 1.087x |
| non-det MHA 32:32 causal | 10 | 1.016x | 1.029x | 1.026x | 1.107x | 1.091x |
| varlen | 12 | 1.008x | 1.040x | 1.039x | 1.052x | 1.049x |
| local | 12 | 1.015x | 1.008x | 1.010x | 1.043x | 1.037x |
| fp16 | 12 | 0.996x | 1.041x | 1.038x | 1.057x | 1.055x |

(`default` resolves to `both` for non-deterministic and `warpsync` for deterministic; its
sweep-level gap to `both` is a positional artifact of the short `do_bench` windows — a
sustained alternating A/B on the worst cell puts them 0.04 % apart,
`artifacts/default_vs_both_ab.txt`.)

**Table A′ — the same harness with the reordered loop added** (`both_qkfirst`;
`artifacts/bench_2x2_table_qkfirst_2026-08-21.md`; `default` here is still the pre-reorder
policy):

| slice | n | dealias | warpsync | warpsync_pair | both | both_qkfirst |
|---|--:|--:|--:|--:|--:|--:|
| all | 124 | 1.009x | 1.028x | 1.033x | 1.052x | **1.056x** |
| non-det | 62 | 1.017x | 1.046x | 1.056x | 1.096x | 1.096x |
| deterministic | 62 | 1.000x | 1.011x | 1.009x | 1.010x | **1.017x** |
| non-det dense MHA/GQA/MQA | 26 | 1.003x | 1.063x | 1.071x | 1.086x | 1.088x |
| non-det causal | 24 | 1.029x | 1.031x | 1.048x | 1.112x | 1.103x |
| varlen | 12 | 1.008x | 1.043x | 1.040x | 1.053x | 1.062x |
| local | 12 | 1.015x | 1.009x | 1.010x | 1.043x | 1.052x |
| fp16 | 12 | 0.998x | 1.041x | 1.039x | 1.059x | 1.068x |

Sustained 22-config check of the reorder alone (`artifacts/bench_arms_qkfirst_output.txt`):
`both` 1.057x → `both + qkfirst` 1.064x overall; dense 1.068x → 1.076x; causal 1.071x →
1.072x; deterministic MHA 1.002x → 1.022x.

**Table B — six arms under sustained load, 22 configs** (`artifacts/bench_arms_output.txt`;
per-iteration CUDA events over back-to-back trains, 4 interleaved rounds, median; TF/s for
baseline, speed-up for the rest). `BCDE` is `sync_warp` at all four sites on the aliased
layout — **it produces wrong gradients** and is shown only as the upper bound of "what would
B/D be worth if they were free".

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

How to read the two tables together: the per-warp signalling is the larger and more robust
share of the win; dealiasing alone does nothing measurable; the combination is what pays on
causal and GQA; and the unsafe `BCDE` bound is only ~3 points above the safe `CEpair`, so the
B/D barriers themselves are not a large prize — the remaining headroom is in the MMA loop
order (§3.3), not in more barrier surgery.

<details><summary><b>Checkpoints §3</b></summary>

1. *What is the minimum the compute warps must have done before S may be overwritten?* Only
   the `tcgen05.ld` of S into registers plus `fence_view_async_tmem_load` — which is exactly
   where the dealiased path releases it.
2. *Why does `pipeline_P` need only one stage?* $PV_t$ is issued before $QK_{t+1}$ in the MMA
   warp and same-thread MMAs complete in order; compute cannot start iteration $t+1$ until
   $QK_{t+1}$ has completed, so its P store can never overtake $PV_t$.
3. *Given the original MMA loop, does releasing S early let the next QK issue earlier?* No —
   $QK_{t+2}$ sits behind the blocking $P_{t+1}$ wait in program order. It does once QK is
   hoisted above that wait (`mma_qk_first`), which only the dealiased layout makes legal.
4. *A green `racecheck` on this kernel tells you what about TMEM?* Nothing.
5. *Which arm would you ship for hdim 128 tomorrow, and why?* Sync-only at the
   mbarrier-fronted sites (`CE`/`CEpair`): most of the dense win with no TMEM cost — after
   re-deriving the sites and arrival counts for that kernel's pipelines (2-CTA, `pipeline_dS`
   doubling as the S-read signal, different column budget).
</details>

---

## Lecturer's sidebar: pitfalls

- **TMEM ≠ SMEM.** 128 lanes × 512 columns, (lane, column) addressing, `tcgen05.ld/st`, warp
  confined to its lane quad, invisible to `racecheck`. Say "TMEM hazard", not "shared-memory
  race".
- **`sync_warp` does not replace the cross-warp join — the 8-arrival mbarrier does.** Never
  present `BCDE` on the aliased layout as a valid arm; it is in the tables as an upper bound
  and is flagged as wrong by the benchmark's own bit-exact check.
- **The "deadlock" is retracted.** Say "ablation-knob bug, missing mbarrier arrive", cite the
  fixed-knob bisection, and do not reconstruct it from parity/cohort hypotheses.
- **The early-S-release story was not a critical-path change under the original MMA loop
  order** (§3.3); it became one only with the `mma_qk_first` reorder. Teach the sequence:
  dealias alone ≈ 0 → value from retiring B/D with per-warp C/E → reorder unlocks the QK
  overlap (+0.7 % overall, +2 % deterministic).
- **`do_bench(warmup, rep)` takes milliseconds, not iteration counts**; the repo's
  `benchmark_attn.py` defaults (5/10) time about one iteration of this kernel. Short windows
  put the GPU in a burst regime that inflates ratios (up to ~1.23× at s32k in an earlier
  campaign) and cannot resolve ≤ 1 % differences between adjacent arms. Quote sustained
  numbers (table B) for sub-percent claims, and never blend the two regimes.
- **The deterministic slice is flat and did not reproduce across days** (stored 1.056×, today
  1.003×). Do not quote "+4–7 % deterministic"; the PR's own regression cells live there.
- **512/512 TMEM high-water.** No slack; nothing else can move into TMEM on this path; hdim
  128 has no spare columns, so only the per-warp method transfers.
- **Keep the "redundant" guards.** `pipeline_P.producer_acquire` is unobservable in this
  schedule (T7) but is the thing that keeps the design safe under a reorder; the `tcgen05.wait`
  fences whose removal the mutation suite could not detect (M1/M5) are real hardware waits and
  stay.
- **Unlocked clocks, one box, one day** — bracket any geomean at about ±1 point.

## Appendix: where things are

| item | path |
|---|---|
| kernel | `flash_attn/cute/flash_bwd_sm100.py` (ctor defaults `:142-224`, TMEM map `:279-296`, pipelines `:1266-1406`, MMA loop `:2764-2893`, compute loop `:3291-3598`, reduce `:3961-3969`) |
| TMEM copy partition | `flash_attn/cute/copy_utils.py:52-62`; trace `agent_space/artifacts/tmem_layout_trace.{py,txt}` |
| investigation write-up | `agent_space/sync_warp_independence.md` |
| race audit + addendum | `AI/RACE_AUDIT_HD64_SPLIT_PDS.md`; ledger `agent_space/ledger_hd64_split_pds_race.md` |
| bisection | `agent_space/artifacts/bisect_matrix_fixedknob.txt`, `bisect_run3.sh`, `bisect_sites.py` |
| variant sweep | `agent_space/artifacts/sweep_variants.py`, `sweep_variants_output.txt` |
| benchmarks | `agent_space/artifacts/bench_2x2_table_default_2026-08-21.md` (+ json/log), `bench_arms_output.txt` (+ `bench_arms.py`, `bench_arms.json`), `default_vs_both_ab.txt` |
| static tests | `tests/cute/test_hd64_split_pds_race.py` (`TestStaticInvariants`, incl. `test_default_policy`) |
