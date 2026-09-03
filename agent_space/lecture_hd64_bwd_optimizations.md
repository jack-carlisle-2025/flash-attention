# Two optimizations to the FA4 Blackwell hdim-64 backward

Lecture notes for `flash_attn/cute/flash_bwd_sm100.py` (line numbers refer to the
shipped file). The two optimizations are `split_P_dS` (dedicated TMEM slots for P and
dS) and `warp_sync` (per-warp signalling). Each is one constructor knob; both default on
for the shapes where they apply.

> **Superseded 2026-09-03.** The deterministic-causal carve-out described here was
> retired: the shipped default is now `split_P_dS = split_P_dS_eligible`, both knobs
> on wherever they are legal. A remeasurement on a newer toolchain puts the dealiased
> layout at 1.050x baseline on the 30 deterministic causal cells of the 124-config
> sweep against 1.015x for the aliased one (worst cell 1.003x); the carve-out was
> costing ~3.5% geomean. See `blog/hd64_bwd_barriers/` and
> `agent_space/artifacts/remeasure_2026-09-03/`. Numbers below are the older
> environment's and are kept as recorded.


## 0. The math

Per head, with $L$ the row log-sum-exp saved by the forward. Constant scalings (softmax
scale and the like) are omitted for brevity.

Forward:

$$
S = Q K^\top,\qquad P = \mathrm{softmax}(S) = \exp(S - L),\qquad O = P V .
$$

Backward, given $dO$:

$$
\begin{aligned}
dV &= P^\top dO, \\
dP &= dO\, V^\top, \\
D  &= \mathrm{rowsum}(dO \circ O) \;=\; \mathrm{rowsum}(P \circ dP), \\
dS &= P \circ (dP - D), \\
dQ &= dS\, K, \\
dK &= dS^\top Q .
\end{aligned}
$$

The kernel computes these in the recompute form: it never stores $P$; it recomputes $S$
from $Q$ and $K$ and forms $P$ from $S$ and the saved $L$. $D$ is computed ahead of the
main kernel by the preprocess (`flash_bwd_preprocess.py`, $D_i = \sum_d dO_{id} O_{id}$).

**How the kernel tiles it.** One CTA owns one KV tile (128 rows of $K$, $V$; it
accumulates $dK$, $dV$ for that tile) and loops over the Q tiles (128 rows of $Q$, $dO$)
that attend to it. Everything is stored KV-major, i.e. transposed relative to the
formulas above, so no transposes are ever materialised:

$$
\begin{aligned}
S^\top &= K Q^\top &&\text{(TMEM, fp32)} \\
P^\top &= \exp(S^\top - L) &&\text{(registers, then bf16 to TMEM)} \\
dP^\top &= V\, dO^\top &&\text{(TMEM, fp32)} \\
dS^\top &= P^\top \circ (dP^\top - D) &&\text{(registers, then bf16 to TMEM and to smem)} \\
dV &\mathrel{+}= P^\top dO &&\text{(TMEM, accumulated over Q tiles)} \\
dK &\mathrel{+}= dS^\top Q &&\text{(TMEM, accumulated over Q tiles)} \\
dQ_{\text{partial}} &= dS\, K &&\text{(TMEM; reduce-added into } dQ_{\text{accum}} \text{ across KV tiles)}
\end{aligned}
$$

The first four lines are the element-wise work of the compute warps between GEMMs; the
last three are the accumulations the MMA warp issues. $dQ$ is the only quantity that
every KV-tile CTA contributes to for the same rows, which is why it leaves the CTA as a
partial sum — and why its reduction order is what `deterministic=True` has to pin down
(§8.2).

## 1. The setting

One CTA is 16 warps with fixed roles (`:193-196`):

```python
self.reduce_warp_ids = (0, 1, 2, 3)              # dQ partial -> dq_accum
self.compute_warp_ids = (4, 5, 6, 7, 8, 9, 10, 11)   # softmax, dS (256 threads)
self.mma_warp_id = 12                            # issues every tcgen05.mma
self.load_warp_id = 13                           # TMA
```

Per KV tile the MMA warp issues five GEMMs; the compute warps do the element-wise work
between them. Accumulators live in TMEM (512 columns):

| GEMM | A | B | accumulator |
|---|---|---|---|
| S = K Qᵀ (`mma_qk_fn`) | K smem | Q smem | S, TMEM |
| dP = V dOᵀ (`mma_dov_fn`) | V smem | dO smem | dP, TMEM |
| dV += Pᵀ dO (`mma_pdo_fn`) | **P, TMEM** | dO smem | dV, TMEM |
| dK += dSᵀ Q (`mma_dsq_fn`) | **dS, TMEM** | Q smem | dK, TMEM |
| dQ = dS K (`mma_dsk_fn`) | dS smem | K smem | dQ, TMEM |

P and dS are bf16 packed two per 32-bit column, so a 128-wide tile takes 64 TMEM
columns. Every hand-off between roles is an mbarrier wrapped in a pipeline object, and
the one fact to memorize is the arrival count of the pipelines the compute warps signal
(`:1274-1280`):

```python
pipeline_PdS_producer_group = cutlass.pipeline.CooperativeGroup(
    cutlass.pipeline.Agent.Thread,
    len(self.compute_warp_ids) * self.cta_group_size,   # 8: one elected lane per warp
)  # Compute
pipeline_PdS_consumer_group = cutlass.pipeline.CooperativeGroup(
    cutlass.pipeline.Agent.Thread, len([self.mma_warp_id])
)  # MMA
```

`pipeline_S_P`, `pipeline_dP`, `pipeline_dS`, `pipeline_P`, `pipeline_LSE` and
`pipeline_dPsum` all expect **eight arrivals, one per compute warp**. The mbarrier
itself performs the cross-warp AND of "every compute warp is done with X".

## 2. Before

The baseline TMEM map for hdim 64 (the `else` branches at `:245-262`):

One character ≈ 8 of the 512 fp32 columns; 128 lanes deep.

```
column   0              64             128             192             256             320             384             448             512
         ├───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
accum    │               S               │      dV       │              dP               │      dK       │             (free)            │
         │            [0,128)            │   [128,192)   │           [192,320)           │   [320,384)   │           [384,512)           │
         ├───────────────┬───────────────┼───────────────┼───────────────┬───────────────┼───────────────┼───────────────────────────────┤
aliased  │   P  [0,64)   │               │               │ dS [192,256)  │               │               │                               │
over     │   over S      │               │               │ dQ [192,256)  │               │               │                               │
         │               │               │               │  both over dP │               │               │                               │
         └───────────────┴───────────────┴───────────────┴───────────────┴───────────────┴───────────────┴───────────────────────────────┘
```

```python
self.tmem_P_offset = self.tmem_S_offset  # overlap with S
self.tmem_dS_offset = self.tmem_dP_offset  # overlap with dP
```

P is written over S and dS over dP. That costs two things.

**Four CTA-wide barriers per tile among the compute warps.** Two are *alias guards*:
every warp must finish *reading* S (dP) from TMEM before any warp *writes* P (dS) over
it (`:3363-3367`, `:3409-3412`):

```python
cute.arch.fence_view_async_tmem_load()
# P overwrites S, and warp w's P columns sit under warp w+4's S
# lanes: every warp must have loaded S before any warp stores P.
# A cross-warp join, so this stays a CTA-wide barrier.
self.compute_sync_barrier.arrive_and_wait()
```

```python
cute.arch.fence_view_async_tmem_load()
if const_expr(not self.split_P_dS):
    # dS overwrites dP, with the same cross-warp lane sharing as P over S:
    # every warp must have loaded its dP stage before any warp stores dS.
    self.compute_sync_barrier.arrive_and_wait()
```

The other two are *convergence points* before a signal — after the P store, before
releasing S/P and LSE; and after the dS store, before committing dS and releasing dPsum
(the `else` arms at `:3377-3380` and `:3506-3509`):

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
self.compute_sync_barrier.arrive_and_wait()
with cute.arch.elect_one():
    pipeline_S_P.consumer_release(consumer_state_S_P_dP)   # "S read and P written"
pipeline_LSE.consumer_release(consumer_state_LSE)
```

**A fixed MMA order.** The MMA warp's loop body (the `not self.split_P_dS` arms at
`:2781-2830`) is `QK_{t+1}, dK_t, dQ_t, dP_{t+1}, PV_t`, and QK_{t+1} waits on the fused
`pipeline_S_P` handshake, which the compute warps only signal after the P store:

```python
for _ in cutlass.range(main_loop_iters, unroll=1):
    # (1) S.T = K @ Q.T
    handle_Q_next = pipeline_Q_consumer.wait_and_advance()
    mma_qk_fn(B_idx=handle_Q_next.index)        # issued only after PV_t released S/P
    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
    ...
    # (5) dV += P.T @ dO
    producer_phase_acc ^= 1
    pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)   # "P written"
    mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)
```

QK_{t+1} writes S, which *is* P, so it cannot issue until PV_t has consumed P — i.e.
until the compute warps have finished the entire softmax of tile t. Per tile the MMA
warp idles for a softmax, and the eight compute warps lock-step through the
latency-bound softmax/dS section.

## 3. After, knob 1: `split_P_dS` — dedicated TMEM slots

hdim 64 only uses columns [0, 384). P and dS take the two spare slots (`:255-259`):

```python
if self.split_P_dS:
    # P/dS are packed 16-bit over tile_m columns -> tile_m // 2 fp32 columns
    self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim        # [384, 448)
    self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2       # [448, 512)
    assert self.tmem_dS_offset + self.tile_m // 2 <= self.tmem_alloc_cols
```

```
column   0              64             128             192             256             320             384             448             512
         ├───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
accum    │               S               │      dV       │              dP               │      dK       │       P       │      dS       │
         │            [0,128)            │   [128,192)   │           [192,320)           │   [320,384)   │   [384,448)   │   [448,512)   │
         ├───────────────────────────────┼───────────────┼───────────────┬───────────────┼───────────────┼───────────────┴───────────────┤
aliased  │                               │               │ dQ [192,256)  │               │               │         (dedicated slots)     │
over     │                               │               │   over dP     │               │               │                               │
         └───────────────────────────────┴───────────────┴───────────────┴───────────────┴───────────────┴───────────────────────────────┘
```

dQ keeps its pre-existing dP alias: the budget fits exactly two slots, and de-aliasing
dS retires a barrier whereas de-aliasing dQ would only reorder an already-cheap wait.
Three things follow once nothing aliases.

**The alias guards go away.** Both `compute_sync_barrier` calls above are inside
`if const_expr(not self.split_P_dS)` / `else` and are simply not emitted.

**S is released right after it is loaded, and P gets its own pipeline.** The fused
"S read and P written" handshake splits in two: `pipeline_S_P` now means "S read" only,
and a one-stage `pipeline_P` (`:1288-1296`) carries "P written":

```python
# Split S/P: P gets its own pipeline so S can be released as soon as compute has read it
if const_expr(self.split_P_dS):
    pipeline_P = cutlass.pipeline.PipelineAsyncUmma.create(
        num_stages=1,
        producer_group=pipeline_PdS_producer_group,
        consumer_group=pipeline_PdS_consumer_group,
        barrier_storage=storage.P_mbar_ptr.data_ptr(),
        cta_layout_vmnk=cluster_layout_vmnk,
    )
```

On the compute side, S is released the moment the TMEM loads have landed
(`:3272-3282`), the P slot is acquired before the first P store (`:3359-3361`) and
committed after the last (`:3381-3384`):

```python
cute.copy(thr_copy_t2r, tStS_t2r, tSrS_t2r)          # S -> registers
if const_expr(self.split_P_dS):
    # S is in registers: release it now, before the softmax, so the MMA
    # warp can issue the next QK into the slot
    cute.arch.fence_view_async_tmem_load()
    if const_expr(self.warp_sync):
        cute.arch.sync_warp()
    else:
        self.compute_sync_barrier.arrive_and_wait()
    with cute.arch.elect_one():
        pipeline_S_P.consumer_release(consumer_state_S)
    consumer_state_S.advance()
```

```python
if const_expr(stage == 0):
    if const_expr(self.split_P_dS):
        # wait until the previous pdo UMMA has consumed the P slot
        pipeline_P.producer_acquire(producer_state_P)
```

```python
if const_expr(self.split_P_dS):
    with cute.arch.elect_one():
        pipeline_P.producer_commit(producer_state_P)
    producer_state_P.advance()
```

**The MMA warp issues QK_{t+1} before it waits for PV_t.** With P off S this is legal
(QK_{t+1} writes S while PV_t reads P), so the body becomes
`QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}` (`:2781-2843`). The prologue issues QK_0 and dP_0
only; PV_0 moves into the first trip and the last PV into the tail:

```python
for _ in cutlass.range(main_loop_iters, unroll=1):
    # (1) S.T = K @ Q.T
    handle_Q_next = pipeline_Q_consumer.wait_and_advance()
    if const_expr(self.split_P_dS):
        # Gated on "S_t read" only, so this QK overlaps the softmax of
        # tile t. Legal because it writes S while PV_t (below) reads P.
        pipeline_S_P.sync_object_empty.wait(0, producer_phase_S)
    mma_qk_fn(B_idx=handle_Q_next.index)
    pipeline_S_P.sync_object_full.arrive(0, pipeline_S_P.producer_mask, cta_group)
    if const_expr(self.split_P_dS):
        producer_phase_S ^= 1
        # (1b) dV += P_t.T @ dO_t: the previous tile's PV, issued after
        # QK_{t+1} so that the QK never waits behind P.
        pipeline_P.consumer_wait(consumer_state_P)
        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
        accumulate_dV = True
        pipeline_P.consumer_release(consumer_state_P)
        consumer_state_P.advance()
        pipeline_dO.consumer_release(consumer_state_dO)
        consumer_state_dO.advance()

    # (2) dK += dS.T @ Q ... (3) dQ = dS @ K ... (4) dP.T = V @ dO.T   (unchanged)

    # (5) dV += P.T @ dO   (split_P_dS: done at (1b) of the next trip)
    producer_phase_acc ^= 1
    if const_expr(not self.split_P_dS):
        pipeline_S_P.sync_object_empty.wait(0, producer_phase_acc)
        mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)
        ...

if const_expr(self.split_P_dS):
    # the last tile's dV += P.T @ dO; there is no further QK to overlap
    pipeline_P.consumer_wait(consumer_state_P)
    mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=not accumulate_dV)
    ...
```

`Q_stage = 2` still holds: Q_t and Q_{t+1} are the two live Q tiles at the QK, and
Q_{t+2} loads only after dK_t releases Q_t. The next S tile is now computed under the
current softmax instead of after it.

Cost: a second handshake per tile (S release + P acquire/commit instead of one fused
mbarrier). On its own that roughly cancels what the earlier QK buys — see §5.

## 4. After, knob 2: `warp_sync` — per-warp signalling

At every site where the compute warps *signal* a pipeline, the CTA-wide barrier is
replaced by `sync_warp`. There are three such sites, and the thing to hold onto is that
they do not all have the same *scope of validity*. Two of them are correct at any head dim
and any cluster size; the third is correct at 1-CTA only. One flag drives all three, so the
flag inherits the narrower constraint — that is the whole reason `warp_sync` is gated at
all, and §8.1 and §8.3 are the two questions that fall out of it.

**Group 1 — legal everywhere.** The P-commit / S_P-release + LSE release (`:3374-3392`),
and the S release of §3 (`:3272-3282`) wherever the dealiased layout puts one there:

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
# The P (or S_P) and LSE mbarriers expect one arrival per compute warp
if const_expr(self.warp_sync):
    cute.arch.sync_warp()
else:
    self.compute_sync_barrier.arrive_and_wait()
if const_expr(self.split_P_dS):
    with cute.arch.elect_one():
        pipeline_P.producer_commit(producer_state_P)
    producer_state_P.advance()
elif const_expr(not self.tile_hdim == 192):
    with cute.arch.elect_one():
        pipeline_S_P.consumer_release(consumer_state_S_P_dP)
pipeline_LSE.consumer_release(consumer_state_LSE)
```

**Group 2 — legal at 1-CTA only.** The dS commit + dPsum release (`:3504-3518`):

```python
cute.arch.fence_view_async_shared()
# The dS and dPsum mbarriers expect one arrival per compute warp
if const_expr(self.warp_sync):
    cute.arch.sync_warp()
else:
    self.compute_sync_barrier.arrive_and_wait()
pipeline_dPsum.consumer_release(consumer_state_dPsum)
consumer_state_dPsum.advance()
if const_expr(not (self.use_2cta_instrs and self.tile_hdim == 128)):
    with cute.arch.elect_one():
        pipeline_dS.producer_commit(producer_state_dS)
    producer_state_dS.advance()
```

Why any of this is legal: each of those mbarriers expects one arrival per compute warp
(§1), so the mbarrier *is* the cross-warp join. The barrier in front of it added nothing
except forcing all eight warps to wait for the slowest before every signal. What
`sync_warp` must still provide is per-warp: the warp's own stores are fenced and complete
before its elected lane arrives. (`pipeline_LSE` / `pipeline_dPsum` elect internally in
the DSL; the race test pins that.)

Why group 1 carries that argument to **any** configuration: the arrive counts are
`len(compute_warp_ids) * cta_group_size` (§1), so "one arrival per compute warp" survives
2-CTA rather than being an hdim-64 accident; the memory ordering comes from the explicit
`fence_view_async_tmem_store` / `fence_view_async_shared` sitting in front, not from the
barrier's implied CTA-scope fence; and the elected arrive is issued in both arms. Dropping
the barrier there is a pure removal that cannot under-signal, at any head dim, at either
cluster size.

Why group 2 does **not** carry it past 1-CTA: at 2-CTA the dS tile also has to reach the
peer CTA, and it gets there by one thread bulk-copying the whole `sdS_xchg` buffer — which
all 256 compute threads wrote — into the peer's shared memory. A single-thread copy of
data written by the other seven warps needs every warp's stores fenced *before that thread
issues it*, which is a CTA-wide join by construction; `sync_warp` in warp 4 says nothing
about warp 9's stores. §8.1 works through the mechanism. At 1-CTA there is no such copy —
the consumer is the MMA warp via `pipeline_dS`, one arrival per warp like the rest — so the
site is per-warp safe exactly when the cluster is one CTA.

So the flag is asserted off at 2-CTA (`:186-190`), and the assert tests **cluster size,
not shape** — the actual constraint. Widening it within 1-CTA is a performance question
(§8.3, and the answer there is no longer uniformly "no"); enabling it at 2-CTA would be a
correctness bug. The default arm resolves to `split_P_dS_eligible`, so in practice both
groups are on together for 1-CTA hdim-64 128×128 and off everywhere else.

Why the alias guards are *not* such a site: `make_tmem_copy` gives warp w lanes
[32w, 32w+32) in both warpgroups, so warp w's P (dS) store lands under warp w+4's S (dP)
read. That hazard is between two different warps, and `sync_warp` in warp w says nothing
about warp w+4. So on the aliased layout the two alias guards stay CTA-wide and only the
two signalling sites that exist there — one from each group — become per-warp; on the
dealiased layout the guards do not exist, the S release of group 1 appears as the third
site, and the main loop runs with **no CTA-wide barrier at all**.

## 5. Ablation

The 2×2 over 124 configs is the last table in these notes (§9); the headline numbers from
it: dealias alone 1.005x, warp_sync alone 1.027x, both 1.059x, the shipped policy 1.057x
(1.102x non-deterministic, 1.013x deterministic, no cell worse than ≈0.99x). §9.2 also
carries the noise floor those figures have to clear, and flags the one column in it that
is a reconstruction rather than a measurement.

Same arms under sustained load — back-to-back call trains, per-iteration CUDA events,
22 configs at 64k tokens (`agent_space/bench_hd64_sustained.py`,
`artifacts/bench_sustained_clean.txt`):

| slice | n | dealias only | warp_sync only | both | default |
|---|--:|--:|--:|--:|--:|
| all | 22 | 0.992x | 1.027x | 1.064x | **1.063x** |
| non-det MHA dense, s1k–s32k | 6 | 0.973x | 1.057x | 1.074x | 1.074x |
| non-det MHA causal, s1k–s32k | 6 | 0.998x | 1.008x | 1.065x | 1.065x |
| GQA 32:8 | 4 | 1.010x | 1.019x | 1.084x | 1.086x |
| deterministic MHA | 4 | 0.997x | 1.012x | 1.022x | 1.014x |

Reading:

- **Dealiasing alone is roughly neutral**, slightly negative on dense MHA (the extra
  handshake costs about what the earlier QK buys) and 3–5% down on small grids.
- **Signalling alone is ≈1.04x**: most of the dense-MHA win, almost none of the causal
  win — on the aliased layout the two alias guards inside the per-stage softmax/dS loops
  have to stay, and short tile loops (causal, local, small grids) are where they hurt.
- **Together ≈1.10x non-deterministic.** The dealiasing's value is that it makes the
  signalling complete: it retires the two barriers signalling cannot.

Re-run twice against the shipped kernel on 2026-09-01 (`artifacts/remeasure_2026-09-01/`):
every slice above lands within 1 pp of the recorded value — all-22 geomean 1.065x and
1.066x against the 1.063x in the table, and the dealias-only row at 0.990x twice against
0.992x. The first bullet is the one that needs the noise floor in §9.2 to be read at all:
1.005x in the 2×2 and 0.99x here are both inside it.

## 6. Default policy

`:141-184`:

```python
split_P_dS_eligible = (
    not self.use_2cta_instrs
    and self.tile_m == 128
    and self.tile_n == 128
    and self.tile_hdim == 64
    and self.tile_hdimv == 64
    and not self.use_smem_dS_for_mma_dK
)
if split_P_dS is None:
    # Deterministic causal runs are paced by the semaphore-serialized dQ reduce,
    # where the shorter MMA-side critical path does not pay for the extra P
    # pipeline; they keep the aliased layout (per-warp signalling still applies).
    self.split_P_dS = split_P_dS_eligible and not (deterministic and is_causal)
...
if warp_sync is None:
    self.warp_sync = split_P_dS_eligible
```

Both knobs on whenever the shape is eligible, except deterministic causal, which uses
the aliased layout with per-warp signalling: there the two arms are within 2% of each
other and of baseline, and across three independent sweeps the aliased one has 0–1 cells
below 0.995x where the dealiased one has 4–5, at 0.984–0.993x — every one of them
long-sequence GQA or MQA (`h32:8`, `h32:1`), none of them varlen. Under this rule the
worst of the 124 cells is 0.990x, 0.990x and 0.996x on the three sweeps; a min over 124
cells is the least stable statistic here, so read it as "no cell worse than about 0.99x"
rather than as a guarantee at three digits. Both knobs are in the JIT cache key
(`interface.py`), so any arm can be selected for an A/B.

## 7. Correctness

Neither knob changes arithmetic or reduction order, so with `deterministic=True` the
gradients are bit-identical to baseline under every knob combination. That is enforced
as a gate in the benchmark sweep and by `tests/cute/test_hd64_split_pds_race.py`
(method in `AI/RACE_AUDIT_HD64_SPLIT_PDS.md`):

- **by construction** — enumerating every TMEM region shows the overlap set shrinks from
  {S×P, dP×dS, dQ×dS, dP×dQ} to {dP×dQ}, and every per-warp site fronts an 8-arrival
  mbarrier; the two alias guards are pinned as CTA-wide barriers;
- **dynamically** — bit-exact vs baseline across `main_loop_iters` 0–64, both iteration
  parities, ragged and varlen seqlens, an occupancy sweep, under SM contention and under
  a liveness watchdog;
- **sensitivity is measured, and it is not total** — `agent_space/race_hd64_verify.py
  mutate` re-aliases P or dS with the barriers removed and checks the suite catches it;
  a semantically neutral edit must pass. It detects 4 of 10 injected races. The six it
  misses (M1–M6) each delete a single fence or `sync_warp` without re-aliasing, and are
  recorded as coverage gaps rather than swept up — see
  `AI/RACE_AUDIT_HD64_SPLIT_PDS.md:290`. The three re-aliasing mutants, the amplified
  WAR-guard mutant, and the neutral control all behave as intended.

Re-run on 2026-09-01: 405 passed / 48 skipped, and the mutant sensitivity reproduces at
4/10 with the same six gaps.

## 8. Three questions that come up

### 8.1 Why not `warp_sync` on the 2-CTA kernels?

Two reasons, one per knob.

**There is no TMEM to dealias in the 2-CTA shapes that exist.** Backward 2-CTA is
selected only at `head_dim >= 128` (`interface.py`), and those maps are full: hdim 128 is
S [0,128), dV [128,256), dP [256,384), dK [384,512), with dQ aliased onto the second half
of S (`:249-253`, `tmem_dQ_offset = tmem_S_offset + tile_hdim // 2` when
`use_2cta_instrs`), and hdim 192 likewise fills all 512 columns (`:235-244`). So P stays
on S and dS on dP, both alias guards stay, and only the two signalling sites are even
candidates.

Note this is a property of *those maps*, not of 2-CTA as such: the argument is "the
columns are already spoken for", and it has to be re-derived for any 2-CTA shape whose
map is not full. A hypothetical 2-CTA hdim-64 backward would have a free tail and the
dealias question would reopen for it -- the reason `warp_sync` is off there too is the
signalling one below, not this one.

```
column   0              64             128             192             256             320             384             448             512
         ├───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┼───────────────┤
accum    │               S               │              dV               │              dP               │              dK               │
         │            [0,128)            │           [128,256)           │           [256,384)           │           [384,512)           │
         ├───────────────┬───────────────┼───────────────────────────────┼───────────────┬───────────────┼───────────────────────────────┤
aliased  │   P  [0,64)   │  dQ [64,128)  │                               │ dS [256,320)  │               │                               │
over     │   over S      │  over S       │                               │  over dP      │               │                               │
         └───────────────┴───────────────┴───────────────────────────────┴───────────────┴───────────────┴───────────────────────────────┘
```

(Each CTA of the pair holds 64 of dQ's 128 columns: the 2-CTA `dS K` GEMM splits its N
across the pair, `mma_tiler_dsk = (128, 128, 256)`.)

**The dS signalling site is not per-warp in 2-CTA, because of the DSMEM exchange.** In
1-CTA the consumer of the dS smem tile is the MMA warp, via `pipeline_dS` (8 arrivals), so
each warp can fence its own slice and commit for itself. In 2-CTA the peer CTA also needs
the tile, and it gets it by one thread bulk-copying the *whole* `sdS_xchg` buffer — written
by all 256 compute threads — into the peer's smem (`:3521-3539`):

```python
# 2-CTA: DSMEM copy from sdS_xchg to peer's sdS buffer
if const_expr(self.use_2cta_instrs):
    stage_copy_bytes = const_expr(self.tma_copy_bytes["dS"] // 2)
    ...
    if tidx == 0:
        peer_cta_rank_in_cluster = cta_rank_in_cluster ^ 1
        smem_src_ptr = sdS_xchg.iterator
        smem_dst_ptr = sdS.iterator + cta_rank_in_cluster * stage_copy_elems
        cute.arch.mbarrier_arrive_and_expect_tx(
            dS_cluster_full_mbar_ptr, stage_copy_bytes,
            peer_cta_rank_in_cluster=peer_cta_rank_in_cluster,
        )
        copy_utils.cpasync_bulk_s2cluster(
            smem_src_ptr, smem_dst_ptr, dS_cluster_full_mbar_ptr, stage_copy_bytes,
            peer_cta_rank_in_cluster=peer_cta_rank_in_cluster,
        )
```

A bulk copy issued by thread 0 of data written by the other seven warps needs every
warp's stores complete and fenced *before thread 0 issues it*. That is a CTA-wide join,
and the `fence_view_async_shared` + `compute_sync_barrier` at the dS site are what provide
it; `sync_warp` in warp 4 says nothing about warp 9's stores. (On the receiving side the
peer's relay warp waits on `dS_cluster_full_mbar_ptr` and arrives on the MMA leader,
`:1750-1757`; the leader's dQ GEMM waits on that, `:2587-2588`.) The same site also
carries the "S read" release on 2-CTA hdim 128, because dQ overlaps S there
(`:3289-3296`), so the handshake is fused differently to begin with.

That leaves the post-P-store site. Its mbarrier takes 16 arrivals (8 warps × 2 CTAs),
one per warp, so per-warp signalling there is legal in principle — and on an aliased
layout with the alias guards in place it is one barrier out of four, the smallest share
of the 1-CTA sync-only win. Measured (§8.3, with the two predicates temporarily split so
the site can be driven alone) it is worth about +0.7% on the causal 2-CTA shapes and
nothing reliable on the dense ones. Capturing that would mean shipping the split
permanently — two predicates, one gated on cluster size — to buy an effect near the
measurement floor, so the single flag stays gated on 1-CTA.

### 8.2 Why do the optimizations barely register with `deterministic=True`?

Because in deterministic mode the kernel is paced by something the optimizations do not
touch: the order of the dQ reduction. Every KV-tile CTA adds its partial dQ for Q block
`m` into `dq_accum` with a `cp.reduce.async.bulk` add. Non-deterministically those adds
land in whatever order the CTAs reach them. Deterministically they must land in a fixed
order, so the reduce warps of the CTA on KV tile `n` wait for the CTA on tile `n-1` to
have finished its add for the same `m`, add, then release (`:3909-3928`, `:3963-3976`):

```python
# semaphore acquire
if const_expr(self.deterministic and stage == 0):
    if not m_block_oob_upper:
        lock_value = self._dq_semaphore_lock_value(...)      # == n_block (reversed for causal)
        barrier.wait_eq(mdQ_semaphore_cur[(m_block, None)].iterator, tidx,
                        cta_rank_in_cluster, lock_value)
self.reduce_sync_barrier.arrive_and_wait()
if is_tma_warp and not m_block_oob_upper:
    with cute.arch.elect_one():
        copy_utils.cpasync_reduce_bulk_add_f32(...)         # dq_accum[m] += dQ partial
...
# semaphore release
barrier.arrive_inc(mdQ_semaphore_cur[m_block, None].iterator, tidx, cta_rank_in_cluster,
                   dq_sem_release_inc)
```

So for each Q block there is a serial chain through all the KV-tile CTAs, and the chain
runs at the speed of one reduce step per link. Inside a CTA the wait propagates
backwards: while the reduce warps sit in `wait_eq`, the single dQ TMEM slot is not
released, so the MMA warp blocks in `pipeline_dQ.sync_object_empty.wait` before it can
issue the next dP (`:2818`), and the compute warps then block on dP-full. The tile loop
therefore advances at the pace of the semaphore chain, not at the pace of the
compute/MMA path.

Both optimizations shorten the compute/MMA path — the early QK, the removed barriers.
Shortening a path that is not the critical one only recovers whatever slack there was,
which is the +1–2% in the tables. (The deterministic scheduler is also different,
`SingleTileLPTBwdScheduler`, and for causal/local the chain runs in reverse,
`lock_value = n_block_max - 1 - n_block`, but neither changes this picture.)

It also explains the one policy exception. With the chain pacing the kernel the
dealiased layout's earlier QK buys nothing, while its extra per-tile handshake (S
release + P acquire/commit instead of one fused mbarrier) is a small fixed cost. The two
arms measure within 2% of each other on deterministic cells; on deterministic causal the
aliased layout has 0–1 cells below 0.995x across three sweeps while the dealiased one has
4–5, at 0.984–0.993x, every one of them long-sequence GQA or MQA — many Q blocks per CTA
and few heads, i.e. long chains and few of them — so that is where the default keeps the
aliased layout and takes only the per-warp signalling.

### 8.3 Should `warp_sync` widen to the other head dims?

`warp_sync`'s two uses are not equally general. The dS/dPsum site is 1-CTA only for the
structural reason in §8.1. The P/LSE site, though, is correct at *any* shape and cluster
size: the mbarriers it signals each take one arrival per compute warp (the arrive counts
are `len(compute_warp_ids) * cta_group_size`, so the property survives 2-CTA), the memory
ordering comes from the explicit `fence_view_async_tmem_store` / `fence_view_async_shared`
in front rather than from the barrier's implied CTA-scope fence, and the elected arrive is
issued in both arms — so dropping the barrier is a pure removal that cannot under-signal.

So the question for the other head dims is performance, not legality. Measured: paired
per-round ratios, 15 rounds x 10 iters, main kernel only, B200 bf16 (`sweep_warpsync.py`).
Six independent runs at 1-CTA and four at 2-CTA — the two originally recorded
(`artifacts/sweep_warpsync_paired{,2}.json`) and four taken on 2026-09-01
(`artifacts/remeasure_2026-09-01/`) — pooled below as 90 and 60 paired rounds per cell.
The 2-CTA rows require a temporary second predicate so the P/LSE site can be driven on its
own, since the shipped flag asserts off at 2-CTA; that patch is applied and reverted by the
benchmark run and is never committed. Gradients were checked at the bf16 floor at every
shape. `p` is a two-sided sign test on the rounds against the 50/50 null the "chance
baseline of 7.5 wins in 15" appeals to.

| shape | mode | pooled | rounds won | p | per-run medians |
|---|---|--:|--:|--:|---|
| hdim64 1-CTA | dense | **1.132x** | **90/90** | 2e-27 | 1.135 1.131 1.135 1.133 1.129 1.132 |
| hdim64 1-CTA | causal | **1.021x** | **88/90** | 7e-24 | 1.021 ×6 |
| hdim96 1-CTA | dense | **1.014x** | 62/90 | 4e-04 | 1.023 1.021 1.013 1.019 1.028 1.022 |
| hdim96 1-CTA | causal | **1.031x** | 76/90 | 2e-11 | 1.042 1.031 1.035 1.046 1.020 1.034 |
| hdim128 1-CTA | dense | 0.995x | 40/90 | 1.0 | 0.995 0.995 0.995 0.998 0.997 0.995 |
| hdim128 1-CTA | causal | 0.998x | 51/90 | 0.25 | 1.012 1.004 1.000 1.007 1.008 0.999 |
| hdim128 2-CTA | dense | 0.995x | 29/60 | 1.0 | 0.987 0.999 1.018 1.002 |
| hdim128 2-CTA | causal | 1.007x | 40/60 | 0.013 | 1.015 0.998 1.010 1.008 |
| hdim192 2-CTA | dense | 1.006x | 38/60 | 0.052 | 1.008 0.999 1.017 1.009 |
| hdim192 2-CTA | causal | 1.007x | 46/60 | 4e-05 | 1.012 1.012 1.006 1.015 |

hdim64 wins essentially every round in every run and both modes; that is the shipped case
and it is not in doubt. The rest splits three ways, and the earlier two-run reading of it
was wrong in one place and poorly evidenced in another.

**hdim128 dense is genuinely noise**, at either cluster size: 40/90 and 29/60, both below
chance, with the per-run medians straddling 1.0. hdim128 1-CTA causal is the same story at
51/90, p=0.25. This is the case the original "that is noise" verdict was built on, and it
survives quadrupling the sample. The poorly evidenced part is the example that verdict
chose to illustrate itself — "the sign flips between runs at the same shape (hdim128 2-CTA
causal: 1.015x then 0.998x)". Over four runs that cell reads 1.015, 0.998, 1.010, 1.008:
positive three times out of four, and the weakest available illustration of a coin flip.

**hdim96 is not noise.** Both modes are positive in all six runs, at +1.4% dense and
+3.1% causal, and both clear the ~0.65% harness floor of §9.2 by a wide margin. Two runs
could not separate this from drift; six can. It was previously filed as "the only
suggestive non-hdim64 cell, left as follow-up" — on this evidence it is a real if smaller
win, and since the gate tests cluster size rather than shape, widening the default to
hdim96 needs no kernel change, only a policy edit. That is the open item these notes now
carry.

**The 2-CTA causal cells are small and positive** — hdim128 at 1.007x, 40/60, and hdim192
at 1.007x, 46/60. That is the +0.7% quoted in §8.1: real enough to see at this sample size,
and only just clear of the harness floor, so nowhere near enough to justify shipping a
permanent two-predicate split for it.

The mechanism still fits the shape of the table: at hdim64 the per-tile MMA critical path
is shortest, so a CTA-wide barrier is the largest fraction of the loop; larger head_dim
amortises it away, and hdim96 sits in between exactly as that story predicts.

**Method.** These effects (~1%) are far under the per-round spread (~10%), so the arms
have to be compared as a *paired* per-round ratio; that is what interleaving them buys.
Median-of-per-arm-medians does not cancel clock drift and reports a reproducible-looking
0.983x "regression" at hdim128 1-CTA causal that is not there. The same discipline is why
the hdim96 result only became legible at six runs: a per-cell effect of +3% with a ~10%
per-round spread needs either many rounds or many runs, and two runs of 15 gave neither.

## 9. The numbers

### 9.1 Before and after on saturating shapes

hdim 64, 32 query heads, 64k tokens per call, B200 at unlocked clocks, sustained load
(back-to-back call trains, per-iteration CUDA events, rotating arm order, median;
`agent_space/bench_hd64_sustained.py`, `artifacts/bench_sustained_clean.json`). "Before"
is both knobs off (the original kernel); "after" is the shipped default. TFLOP/s count the
backward as 2.5× the forward's attended-area FLOPs (causal counts the attended half),
so the bf16 dense rows sit at roughly 36–38% of the 2250 TFLOP/s dense peak.

| shape (64k tokens) | mode | before, TFLOP/s | after, TFLOP/s | speed-up |
|---|---|--:|--:|--:|
| b8 s8k h32:32 bf16 | dense | 747 | 808 | 1.082x |
| b4 s16k h32:32 bf16 | dense | 768 | 833 | 1.085x |
| b2 s32k h32:32 bf16 | dense | 778 | 847 | 1.088x |
| b8 s8k h32:32 bf16 | causal | 690 | 735 | 1.065x |
| b4 s16k h32:32 bf16 | causal | 727 | 782 | 1.075x |
| b2 s32k h32:32 bf16 | causal | 750 | 809 | 1.079x |
| b8 s8k h32:32 fp16 | dense | 731 | 788 | 1.078x |
| b8 s8k h32:32 fp16 | causal | 669 | 721 | 1.077x |
| b4 s16k h32:8 bf16 | dense | 842 | 913 | 1.085x |
| b4 s16k h32:8 bf16 | causal | 759 | 835 | 1.100x |
| b4 s16k h32:32 bf16 | dense, deterministic | 758 | 765 | 1.009x |
| b4 s16k h32:32 bf16 | causal, deterministic | 702 | 715 | 1.019x |

The long-sequence dense and GQA rows are the headline numbers quoted in the PR; the two
deterministic rows are the §8.2 story in numbers.

Re-run twice on 2026-09-01 against the shipped kernel: **every speed-up in the table
reproduces within about 1 pp** (1.082x → 1.086x/1.086x, 1.085x → 1.087x/1.093x, 1.100x →
1.091x/1.095x, and the deterministic 1.009x → 1.009x/1.009x). The **absolute** TFLOP/s do
not: both new runs land about 3% below the figures above (747 → 723/723, 842 → 818/818),
identically for the before and after arms. That is between-session machine state on an
unlocked-clock part, not a kernel change — which is exactly why the paired ratio is the
quantity these notes argue from, and why the absolute column should be read as "roughly
this, on one machine on one day" rather than as a reproducible constant.

### 9.2 The 2×2 ablation

2×2 over the two knobs on 124 hdim-64 configs (s512–s32k; MHA/GQA/MQA;
dense/causal/local/varlen; bf16/fp16; deterministic and not), `do_bench` 5/10 ms, five
interleaved rounds with rotating arm order, every arm gated bit-exact vs baseline on the
62 deterministic configs (0 exclusions). B200, unlocked clocks. Geomean vs baseline
(`agent_space/bench_hd64_2x2.py`, `artifacts/bench_2x2_table_clean.md`); the `default`
column is the policy **resolved per cell** — for each config, the arm the policy would
pick (`both`, or `warp_sync` when deterministic and causal). It is therefore a
reconstruction from the other arms, not a measurement of the shipped configuration; the
paragraph after the table gives the directly measured `default` arm, which is lower:

| slice | n | dealias only | warp_sync only | both | default (policy-resolved) |
|---|--:|--:|--:|--:|--:|
| all | 124 | 1.005x | 1.027x | 1.059x | **1.057x** |
| non-deterministic | 62 | 1.010x | 1.043x | 1.102x | **1.102x** |
| deterministic | 62 | 0.999x | 1.011x | 1.017x | **1.013x** |
| non-det MHA dense | 10 | 0.977x | 1.082x | 1.097x | 1.097x |
| non-det MHA causal | 10 | 1.017x | 1.030x | 1.115x | 1.115x |
| non-det GQA/MQA dense | 14 | 1.018x | 1.040x | 1.086x | 1.086x |
| non-det GQA/MQA causal | 14 | 1.024x | 1.027x | 1.111x | 1.111x |
| varlen / local / fp16 | 12 each | 0.997x / 1.017x / 0.997x | 1.037x / 1.008x / 1.037x | 1.061x / 1.052x / 1.073x | 1.062x / 1.048x / 1.065x |
| worst cell | | 0.946x | 0.995x | 0.985x | **0.990x** |

**The policy-resolved column and the measured `default` arm disagree, and the gap is the
noise floor.** The same sweep also times `default` directly (`split_P_dS=None,
warp_sync=None`, i.e. the kernel choosing for itself). Over three independent sweeps —
the one above plus two on 2026-09-01 — the two read:

| slice | policy-resolved | measured `default` arm |
|---|--:|--:|
| all (124) | 1.057x / 1.060x / 1.060x | 1.052x / 1.054x / 1.054x |
| non-deterministic (62) | 1.102x / 1.108x / 1.107x | 1.094x / 1.097x / 1.096x |
| deterministic (62) | 1.013x / 1.013x / 1.015x | 1.012x / 1.013x / 1.013x |
| worst cell | 0.990x / 0.990x / 0.996x | 0.994x / 0.988x / 0.990x |

On the 94 cells where the policy resolves to `both`, the `default` and `both` arms compile
to *identical code* — so those two columns are an accidental A/A replicate, the same kernel
timed twice in the same sweep. They differ by **0.9948x, 0.9933x and 0.9935x** across the
three runs, with per-cell excursions to 0.95x. That ~0.65% geomean is this harness's noise
floor, and it is the number every sub-2% claim in these notes has to be read against: it is
why "dealias alone, 1.005x" (§5) is reported as *neutral* rather than as a win, why the
deterministic rows at 1.013x are called +1–2% slack (§8.2) rather than a result, and why
the hdim96 effect in §8.3, at two to five times the floor, is not in the same category.

The rest of the table replicates closely: across the three sweeps the arms read
1.005/1.006/1.005 (dealias), 1.027/1.029/1.029 (warp_sync), 1.059/1.062/1.062 (both), with
0 bit-exactness exclusions every time. The one unstable entry is `worst cell`, a min over
124 cells, which moves by half a point between runs in either column.

## 10. Reproducing the numbers

Every table above was re-measured on 2026-09-01 against the shipped kernel at `b32fcc6`,
on an idle B200 at unlocked clocks, torch 2.13.0+cu130. Raw JSON, logs and the comparison
script are in `agent_space/artifacts/remeasure_2026-09-01/` (`RESULTS.txt` is the summary;
`analyze.py` regenerates it and also diffs against the originally recorded artifacts).

```bash
# from anywhere except the repo root -- the top-level flash_attn/__init__.py is FA2 and
# shadows the editable flash_attn.cute install
python agent_space/bench_hd64_2x2.py --sweep all --rounds 5 --out 2x2.json   # 9.2, 5
BENCH_OUT=sustained.json python agent_space/bench_hd64_sustained.py all      # 9.1, 5
python agent_space/sweep_warpsync.py --rounds 15 --iters 10 --out sweep.json # 8.3
pytest tests/cute/test_hd64_split_pds_race.py                                # 7
python agent_space/race_hd64_verify.py mutate                                # 7
```

Two things to know before trusting a re-run:

- **Do not enable the disk JIT cache when the kernel is patched.** `split_P_dS` and
  `warp_sync` are both in the compile key, so caching is safe for the arms above; a
  temporary predicate added by hand is *not* in the key, and with
  `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` every variant would load the first
  variant's cubin and the results would look perfectly consistent and mean nothing. This
  has cost one invalid run already (`WIP_next_steps.md`). The 2-CTA rows of §8.3 are
  exactly this case.
- **The 2-CTA rows of §8.3 do not run against the shipped kernel at all.** `warp_sync`
  asserts off at 2-CTA, so `sweep_warpsync.py` reports them as `SKIP AssertionError` and
  taking them requires the temporary second predicate described in §8.3 and §8.1.

**Open item.** §8.3 finds hdim96 1-CTA to be a real win (+1.4% dense, +3.1% causal over
six runs) that the default policy does not currently take. The gate tests cluster size,
not shape, so this is a one-line policy change plus a correctness pass — not a kernel
change. It has not been made.
