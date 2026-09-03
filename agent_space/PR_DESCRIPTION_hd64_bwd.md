[CuTe] Speed up SM100 hdim-64 bwd: dedicated P/dS TMEM slots + per-warp signalling

hdim-64 SM100 backward: +4.9% to +10.0% on every non-deterministic config measured (B200, bf16, sustained load; geomean +7.4%), +1–2% with `deterministic=True`, no config slower. MHA dense s16k 768 → 833 TF/s, s32k 778 → 847; GQA 32:8 causal s16k +10.0%. Bit-identical gradients in deterministic mode. hdim 128 and every other path (2CTA, hdim 192/256, SM80/90/120) untouched.

Before. In the hdim-64 1-CTA SM100 backward, P aliases S and dS aliases dP in TMEM,
and the eight compute warps meet at a CTA-wide barrier four times per KV tile: twice to
order the overwrites (every warp must finish reading S / dP before any warp writes P /
dS over it) and twice to converge before signalling the MMA and load warps. The alias
also fixes the MMA warp's order: QK_{t+1} writes S, which *is* P, so it cannot issue
until PV_t has consumed P — i.e. until the compute warps have finished the whole softmax
of tile t. Per tile, the MMA warp idles for a softmax and the compute warps lock-step
through the latency-bound softmax / dS section.

After. hdim 64 only uses TMEM columns [0, 384), so P and dS get the two spare
64-column slots ([384, 448) and [448, 512)). With nothing aliased, the two alias-guard
barriers have nothing to guard and go away; the compute warps release S right after
loading it; and the MMA warp issues QK_{t+1} *before* waiting for PV_t, so the next S
tile is computed under the current softmax. The two remaining convergence points become
per-warp: each warp fences its own stores, `sync_warp`s, and has one elected lane arrive
on the pipeline mbarrier — which already expects one arrival per compute warp. The main
loop runs with no CTA-wide barrier at all.

Why it works. Two independent mechanisms, each behind its own knob (both in the JIT
cache key, so the baseline stays selectable for A/B; measured separately in the ablation
at the end):

1. `split_P_dS` — dedicated TMEM slots for P and dS. Removes the alias guards and the
   QK-after-PV serialisation, at the cost of a second handshake (an S-read release plus
   a P pipeline in place of the single fused S/P mbarrier). dQ keeps its pre-existing dP
   alias: the column budget fits exactly two slots, and de-aliasing dS retires a barrier
   whereas de-aliasing dQ would only reorder an already-cheap wait.
2. `warp_sync` — per-warp signalling. A CTA-wide barrier in front of a per-warp mbarrier
   arrive is redundant convergence: the mbarrier is the cross-warp join, and the barrier
   only forces the eight warps to wait for the slowest one before each signal. It is
   legal at every *signalling* site on either layout. The two *alias guards* of the
   aliased layout are a different kind of barrier: the t2r/r2t partition puts warp w's
   P (dS) columns under warp w+4's S (dP) lanes, so those hazards are cross-warp and the
   guards must stay CTA-wide. Hence on the aliased layout only two of the four barriers
   can go per-warp; on the dealiased layout all four can.

Default policy. Both knobs default on whenever the shape is eligible (1-CTA, 128×128
tiles, hdim 64), except deterministic causal, which uses the aliased layout with
per-warp signalling. There the semaphore-serialised dQ reduce paces the kernel, the two
arms are within 2% of each other and of baseline, and the aliased layout has no cell
below 0.995x in the 124-config sweep (below) while the dealiased one has four at 0.985–0.99x (long-sequence
MQA/GQA/varlen). Under this rule the worst of the 124 cells is 0.990x (deterministic
dense MQA at s32k) and every non-deterministic cell is at least 1.026x.

Correctness. Neither knob changes arithmetic or reduction order, so with
`deterministic=True` dq/dk/dv are bit-identical to baseline under every knob
combination — checked on every deterministic cell of the 124-config sweep below, and by a
separate race audit of the change (not part of this PR). Its static half: enumerating
every TMEM accumulator region shows the dealiasing shrinks the set of overlapping pairs
from four to the one pre-existing dP×dQ pair, and every site weakened to `sync_warp`
fronts an mbarrier whose arrival count is one per compute warp. Its dynamic half: bit-exact
vs baseline across `main_loop_iters` 0–64, both iteration parities, ragged and varlen
seqlens, an occupancy sweep, under SM contention and under a liveness watchdog; a
differential `compute-sanitizer` pass (all four tools, both knob settings) reports no new
signature in the kernel; and the suite's sensitivity was measured with sabotage mutants —
re-aliasing P or dS with the barriers removed is caught within seconds, while a
semantically neutral edit passes. The d=64 subsets of
`test_flash_attn_output` and `test_varlen` pass (4410/4416 runnable cases), and so does
the hdim 128/192/256 subset of `test_flash_attn_output` (6390/6396), confirming the other
head dims are untouched. The 12 failures are all the bf16 learnable-sink `dSink`
tolerance check and fail identically on `main` at 0251105, so they are pre-existing.

---

Performance. Sustained-load CUDA-event medians, B200, bf16 unless stated, 64k tokens,
32 q heads, unlocked clocks; speed-up of the default configuration over baseline:

| slice (sustained, 22 configs) | speed-up |
|---|---|
| MHA dense, s1k → s32k | +5.0% → +8.8% |
| MHA causal, s1k → s32k | +4.9% → +7.9% |
| GQA 32:8 dense / causal, s4k–s16k | +7.6–8.5% / +8.1–10.0% |
| fp16 s8k dense / causal | +7.8% / +7.7% |
| deterministic MHA dense / causal, s4k–s16k | +0.9–1.3% / +1.4–1.9% |

Ablation. 2×2 over the two knobs, 124 hdim-64 configs (s512–s32k; MHA/GQA/MQA;
dense/causal/local/varlen; bf16/fp16; deterministic and not), `do_bench` 5/10 ms, five
interleaved rounds with rotating arm order, every arm gated bit-exact vs baseline on the
62 deterministic configs (0 exclusions). Geomean speed-up vs baseline; the `default`
column is the policy resolved per cell (`both`, or `warp_sync` when deterministic and
causal), which is what the kernel shipped when these numbers were taken. That
deterministic-causal carve-out was retired on 2026-09-03 (see
`blog/hd64_bwd_barriers/`); the default is now `both` wherever the shape is eligible:

| slice | n | dealias only | warp_sync only | both | default (policy-resolved) |
|---|--:|--:|--:|--:|--:|
| all | 124 | 1.005x | 1.027x | 1.059x | 1.057x |
| non-deterministic | 62 | 1.010x | 1.043x | 1.102x | 1.102x |
| deterministic | 62 | 0.999x | 1.011x | 1.017x | 1.013x |
| non-det MHA dense | 10 | 0.977x | 1.082x | 1.097x | 1.097x |
| non-det MHA causal | 10 | 1.017x | 1.030x | 1.115x | 1.115x |
| non-det GQA/MQA dense | 14 | 1.018x | 1.040x | 1.086x | 1.086x |
| non-det GQA/MQA causal | 14 | 1.024x | 1.027x | 1.111x | 1.111x |
| varlen / local / fp16 | 12 each | 0.997x / 1.017x / 0.997x | 1.037x / 1.008x / 1.037x | 1.061x / 1.052x / 1.073x | 1.062x / 1.048x / 1.065x |
| worst cell | | 0.946x | 0.995x | 0.985x | 0.990x |

The same four arms under sustained load (22 configs): dealias 0.992x, warp_sync 1.027x,
both 1.064x, default 1.063x. Reading:

- Dealiasing alone is neutral to slightly negative: the extra handshake costs about what
  the earlier QK buys, and on small grids (b1, 4 heads) it loses 3–5%.
- Per-warp signalling alone captures most of the dense-MHA win (1.082x vs 1.097x) but
  almost none of the causal win (1.030x vs 1.115x), because on the aliased layout the two
  alias guards — which sit inside the per-stage softmax / dS loops — have to stay.
- Together they are worth more than the sum of their parts. The dealiasing's value is
  that it makes the signalling *complete*: it retires the two barriers the signalling
  cannot, and those are the ones that matter once the tile loop is short (causal, local,
  small grids).

Measurement. Back-to-back call trains with per-iteration CUDA events, arms
interleaved with rotating order, first iteration per train dropped, median — the
training-representative regime on a power-capped part. Bursty timing (≥ 100 ms idle
between launches, e.g. `do_bench` defaults in a fresh process) credits this kernel with
extra boost headroom and inflates its ratio to as much as 1.2x at long seqlen; such
numbers are not quoted here.
