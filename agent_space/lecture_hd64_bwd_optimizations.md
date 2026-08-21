# Two optimizations to the FA4 Blackwell hdim-64 backward

Lecture notes for `flash_attn/cute/flash_bwd_sm100.py` (line numbers refer to the
shipped file). The two optimizations are `split_P_dS` (dedicated TMEM slots for P and
dS) and `warp_sync` (per-warp signalling). Each is one constructor knob; both default on
for the shapes where they apply.

## 0. The setting

One CTA is 16 warps with fixed roles (`:185-188`):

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
(`:1266-1272`):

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

## 1. Before

The baseline TMEM map for hdim 64 (the `else` branches at `:237-254`):

```
column:  0        128      192          320      384              512
         ├────────┼────────┼────────────┼────────┼────────────────┤
         │   S    │   dV   │     dP     │   dK   │     (free)     │
         │ P ░░░░ │        │ dS ░░░░░░  │        │                │   P over S[0,64)
         │        │        │ dQ ▒▒▒▒▒▒  │        │                │   dS, dQ over dP[0,64)
```

```python
self.tmem_P_offset = self.tmem_S_offset  # overlap with S
self.tmem_dS_offset = self.tmem_dP_offset  # overlap with dP
```

P is written over S and dS over dP. That costs two things.

**Four CTA-wide barriers per tile among the compute warps.** Two are *alias guards*:
every warp must finish *reading* S (dP) from TMEM before any warp *writes* P (dS) over
it (`:3355-3359`, `:3401-3404`):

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
(the `else` arms at `:3369-3372` and `:3498-3501`):

```python
cute.arch.fence_view_async_tmem_store()
cute.arch.fence_view_async_shared()
self.compute_sync_barrier.arrive_and_wait()
with cute.arch.elect_one():
    pipeline_S_P.consumer_release(consumer_state_S_P_dP)   # "S read and P written"
pipeline_LSE.consumer_release(consumer_state_LSE)
```

**A fixed MMA order.** The MMA warp's loop body (the `not self.split_P_dS` arms at
`:2773-2822`) is `QK_{t+1}, dK_t, dQ_t, dP_{t+1}, PV_t`, and QK_{t+1} waits on the fused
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

## 2. After, knob 1: `split_P_dS` — dedicated TMEM slots

hdim 64 only uses columns [0, 384). P and dS take the two spare slots (`:247-251`):

```python
if self.split_P_dS:
    # P/dS are packed 16-bit over tile_m columns -> tile_m // 2 fp32 columns
    self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim        # [384, 448)
    self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2       # [448, 512)
    assert self.tmem_dS_offset + self.tile_m // 2 <= self.tmem_alloc_cols
```

```
column:  0        128      192          320      384     448     512
         ├────────┼────────┼────────────┼────────┼───────┼───────┤
         │   S    │   dV   │     dP     │   dK   │   P   │  dS   │
         │        │        │ dQ ▒▒▒▒▒▒  │        │       │       │   dQ keeps its dP alias
```

dQ keeps its pre-existing dP alias: the budget fits exactly two slots, and de-aliasing
dS retires a barrier whereas de-aliasing dQ would only reorder an already-cheap wait.
Three things follow once nothing aliases.

**The alias guards go away.** Both `compute_sync_barrier` calls above are inside
`if const_expr(not self.split_P_dS)` / `else` and are simply not emitted.

**S is released right after it is loaded, and P gets its own pipeline.** The fused
"S read and P written" handshake splits in two: `pipeline_S_P` now means "S read" only,
and a one-stage `pipeline_P` (`:1280-1288`) carries "P written":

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
(`:3264-3274`), the P slot is acquired before the first P store (`:3351-3353`) and
committed after the last (`:3373-3376`):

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
`QK_{t+1}, PV_t, dK_t, dQ_t, dP_{t+1}` (`:2773-2835`). The prologue issues QK_0 and dP_0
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

    # (2) dK += dS.T @ Q ... (3) dQ = dS @ K ... (4) dP = V @ dO.T   (unchanged)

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
mbarrier). On its own that roughly cancels what the earlier QK buys — see §4.

## 3. After, knob 2: `warp_sync` — per-warp signalling

At every site where the compute warps *signal* a pipeline, the CTA-wide barrier is
replaced by `sync_warp`. There are three such sites: the S release above, the P-commit /
S_P-release + LSE release (`:3366-3384`), and the dS commit + dPsum release
(`:3496-3510`):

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

Why this is legal: each of those mbarriers expects one arrival per compute warp (§0), so
the mbarrier *is* the cross-warp join. The barrier in front of it added nothing except
forcing all eight warps to wait for the slowest before every signal. What `sync_warp`
must still provide is per-warp: the warp's own stores are fenced and complete before its
elected lane arrives. (`pipeline_LSE` / `pipeline_dPsum` elect internally in the DSL;
the race test pins that.)

Why the alias guards are *not* such a site: `make_tmem_copy` gives warp w lanes
[32w, 32w+32) in both warpgroups, so warp w's P (dS) store lands under warp w+4's S (dP)
read. That hazard is between two different warps, and `sync_warp` in warp w says nothing
about warp w+4. So on the aliased layout the two alias guards stay CTA-wide and only
the two signalling barriers become per-warp; on the dealiased layout the guards do not
exist and the main loop runs with **no CTA-wide barrier at all**.

## 4. Ablation

2×2 over the two knobs on 124 hdim-64 configs (s512–s32k; MHA/GQA/MQA;
dense/causal/local/varlen; bf16/fp16; deterministic and not), `do_bench` 5/10 ms, five
interleaved rounds with rotating arm order, every arm gated bit-exact vs baseline on the
62 deterministic configs (0 exclusions). B200, unlocked clocks. Geomean vs baseline
(`agent_space/bench_hd64_2x2.py`, `artifacts/bench_2x2_table_clean.md`); the `default`
column is the policy resolved per cell (`both`, or `warp_sync` when deterministic and
causal), i.e. what the kernel ships:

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

## 5. Default policy

`:141-183`:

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
other and of baseline, and the aliased one has no cell below 0.995x in the sweep where
the dealiased one has four at 0.985–0.99x (long-sequence MQA/GQA/varlen). Under this
rule the worst of the 124 cells is 0.990x (deterministic dense MQA at s32k). Both knobs are in the JIT cache key
(`interface.py`), so any arm can be selected for an A/B.

## 6. Correctness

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
- **sensitivity is measured** — `agent_space/race_hd64_verify.py mutate` re-aliases P
  or dS with the barriers removed and checks the suite catches it; a semantically
  neutral edit must pass.
