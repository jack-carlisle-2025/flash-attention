[CuTe] Speed up SM100 hdim-64 bwd: dedicated P/dS TMEM slots + per-warp signaling

This PR contains two coupled optimizations to the hdim-64 SM100 backward. Combined,
they remove every CTA-wide compute barrier from the main loop. They are coupled:
the full per-warp signaling is only safe on the dealiased layout — on the aliased
layout two of the four barriers are genuine cross-warp alias guards (see Ablation) —
so both ship behind one knob.

Results on B200 (bf16, 64k tokens, nheads 32, sustained-load CUDA-event medians —
see Measurement): +4% to +13% across all 30 measured configs, mean +8.5% (MHA
non-causal s16k: 745 -> 835 TF/s, s32k: 754 -> 849). Causal, GQA, deterministic MHA,
local, varlen, fp16, and small grids all improve. One regression slice, found outside
the original grid: deterministic dense MQA/GQA at s >= 8k is -1.0% to -1.6% (real,
bounded; caused by the handshake restructure, not the signaling — see Ablation).
hdim-128 and all other paths are unchanged (2CTA, hdim 192/256, SM80/90/120).

| slice | delta (sustained) |
|---|---|
| MHA non-causal, s1k -> s32k | +6.8% -> +12.6% |
| MHA causal, s1k -> s32k | +6.4% -> +9.9% |
| GQA 32:8 non-causal / causal | +4.2-6.7% / +6.0-11.5% |
| deterministic MHA, s4k / s16k | +4.4-5.5% / +5.4-6.8% |
| fp16 s8k, non-causal / causal | +11.7% / +9.2% |
| local window w=1024, s8k / s16k | +8.0% / +8.2% |
| small grid (b1, 8 heads) s16k, non-causal / causal | +11.4% / +9.9% |
| varlen (mixed <= 8k), non-causal / causal | +10.8% / +8.6% |
| deterministic dense MQA/GQA, s >= 8k | **-1.0% to -1.6%** |

1. Dedicated TMEM slots for P and dS. The hdim-64 backward only uses TMEM
columns [0, 384); P and dS move into the two spare 64-column slots instead of
aliasing S and dP:

P at cols [384,448): the compute warps release "S read" right after their
TMEM loads instead of after the full softmax + P store, so the MMA warp
issues the next QK a whole softmax earlier; a new P pipeline gates the pdo
UMMA (its consumer_release is commit-based, so P reuse stays safe). This also
retires the S/P alias barrier and the fused handshake's parity-keeper arrive.
dS at cols [448,512): the per-stage barriers between "all warps read their dP
fragment" and "any warp overwrites it with dS" have no alias left to guard.
dS/sdS reuse across iterations was already protected by the commit-based
pipeline_dS release.
dQ keeps its baseline dP alias and reducer gate: the column budget only fits
two slots, and de-aliasing dS (which kills a barrier) is worth more than
de-aliasing dQ (which only reorders an already-cheap wait).

2. Per-warp pipeline signaling. With P and dS dealiased, the CTA-wide barriers
before the compute-side pipeline signals are replaced with sync_warp: the remaining
signal mbarriers already expect one arrival per warp (elect_one elects a lane per
warp), so those barriers were redundant convergence. Each warp fences its own stores
and signals for itself; the mbarrier performs the cross-warp AND, and the 8 compute
warps no longer lock-step through the latency-bound softmax/dS section. Replacing all
four is valid only on the dealiased layout: with P aliasing S and dS aliasing dP, the
two barriers in front of the first P store and the first dS store are load-bearing
cross-warp alias guards (the r2t partition puts warp w's P/dS columns under warp
w+4's S/dP reads), and weakening them produces wrong gradients (measured). The other
two sites — the S_P/LSE and dS/dPsum signals — front 8-arrival mbarriers and are
safe per-warp on either layout.

Ablation (2x2, dealias x signaling): dealias alone is +2.5-4.8% non-deterministic
(~+1.3% deterministic MHA); the per-warp signaling adds +7-8% marginal on top — the
larger share of the win. Signaling alone on the aliased layout is possible only at the
two mbarrier-fronted sites (the alias guards must stay); that half-strength variant
is measured separately in agent_space/sync_warp_independence.md. (An earlier version
of this description said "signaling alone deadlocks"; that hang was a missing mbarrier
arrive in the ablation harness, not a property of the kernel.) The
deterministic dense MQA/GQA regression tracks the dealias arm (dealias ~= both
there), i.e. the handshake restructure rather than the signaling.

Measurement. Median of per-iteration CUDA events over back-to-back call trains
(144-1344 iterations per arm, arms interleaved with rotating order, first iteration
per block dropped; IQ bands < +/-0.5%), cross-checked against well-conditioned
do_bench(warmup=200, rep=400) — the two methods agree to <0.3% on every baseline.
Clocks were unlocked on the bench box, so sustained trains ride the 1000 W power
cap; that is the training-representative regime. Caveat: bursty execution (>= 100 ms
idle between iterations — e.g. do_bench's default 5/10 ms windows in a fresh
process, or any compile-per-cell sweep) inflates this kernel's ratio to as much as
1.23x at long seqlen (s32k non-causal: 965 vs 782 TF/s), because the compute-dense
optimized kernel has more boost headroom than the stall-bound baseline. Earlier
drafts quoted "+8% to +29%"; those were burst-regime measurements and do not
reproduce under any single sustained regime, so burst numbers are reported
separately here and never blended.

Defaults. Both knobs are part of the JIT cache key, so the baseline stays
selectable for A/B testing. warp_sync defaults to on whenever the shape is
eligible (1-CTA, 128x128 tiles, hdim 64), on either layout. split_P_dS defaults
to on when eligible except for deterministic causal runs, which use the aliased layout with
per-warp signalling only (there the semaphore-serialized dQ reduce paces the kernel and the
dealiased arm measures 1-2% slower at long seqlen). On the dealiased layout the MMA warp
also issues QK_{t+1} before the wait for P_t / PV_t (mma_qk_first, legal only
with P off S): bit-exact, +0.7% sustained on top of the two optimizations above, +0.8% on
long dense sequences and +2% on deterministic MHA, which turns that slice's regression
cells into gains. Under the resulting policy no cell of the 124-config ablation is below
0.994x (agent_space/sync_warp_independence.md, sections 8-10).

Correctness: neither optimization alters arithmetic or reduction order, so with
deterministic=True dq/dk/dv are bit-identical to baseline — verified across 14
configs (bf16/fp16, causal, GQA, odd/cross seqlens, local window, and
learnable_sink incl. dsink). On the nondeterministic path, max error vs an fp32
reference matches baseline everywhere. The d=64 subset of test_flash_attn_output
/ test_flash_attn_varlen_output (2190 tests) passes with no new failures.

Race audit: the dealiasing is verified by construction — enumerating every TMEM
accumulator region under both settings shows the overlapping-pair set shrinks from
four (SxP, dPxdQ, dPxdS, dQxdS) to one (dPxdQ, pre-existing), so no new address
conflict is possible — and the sync_warp substitution is safe because each mbarrier
behind the removed barriers expects one arrival per compute warp (8), making the
mbarrier the cross-warp join. Bit-exact vs baseline across main_loop_iters 0-64,
both iteration parities, ragged seqlens, an occupancy sweep, and under SM
contention; differential compute-sanitizer reports no new signature attributable to
the change. Suite sensitivity is measured, not assumed: sabotage mutants that
re-alias the TMEM regions while keeping the barriers removed are each caught in
under 15 s, and a semantically-neutral perturbation control passes.
