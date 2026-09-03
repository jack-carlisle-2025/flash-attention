# Measurement record — blog_hd64_bwd.md

**Status: all published numbers measured.** This file was originally a request for the
one missing table (hdim-128 baseline, Table 1). That measurement was taken on
2026-09-03, at the same time as a full re-measurement of Tables 2, 3 and 4, and the
spec below is kept as the definition of the protocol rather than as an open request.

## What is published, and where it comes from

| table | data file | arms | script |
|---|---|---|---|
| 1 — hdim 128 baseline | `data/bench_hd128_run{1,2}.json` | baseline only | `bench_hd128_sustained.py` |
| 2 — hdim 64 baseline | `data/bench_sustained_run{1,2}.json` | baseline column | `bench_hd64_sustained.py` |
| 3 — hdim 64 before/after | `data/bench_sustained_run{1,2}.json` | baseline vs default | `bench_hd64_sustained.py` |
| 4 — ablation | `data/bench_sustained_run{1,2}.json` | all five | `bench_hd64_sustained.py` |

The post quotes run 1 throughout; run 2 is an independent repeat and agrees to within 1%
on every cell. The hdim-64 runs in `data/` are the post-policy ones
(`bench_sustained_newdefault_run{1,2}.json` in the artifacts directory): the
deterministic-causal default flipped to `split_P_dS=True` as a result of this
measurement, which changes the `default` arm the before/after table reports. Raw logs, driver script and environment block:
`agent_space/artifacts/remeasure_2026-09-03/`.

## Environment

- NVIDIA **B200**, unlocked clocks (no `nvidia-smi -lgc`), 1000 W cap, sole process on the GPU.
- Driver 595.71.05, ptxas 13.1.115, torch 2.13.0+cu130, `nvidia-cutlass-dsl` 4.6.2,
  `quack-kernels` 0.6.4, Python 3.11.15.
- Repo at `20ddb55`, whose `flash_attn/` tree is byte-identical to the spec commit
  `b32fcc60`; bf16 inputs unless a row says fp16.
- Timing only the backward call path via `flash_attn.cute.interface._flash_attn_bwd`
  (the forward runs once outside the timed region to produce `out`/`lse`).

## Method (sustained-load protocol — Appendix B of the post)

Back-to-back call trains of ~1 s with per-iteration CUDA events, the first iteration of
each train dropped, 4 rounds with a rotating arm order, **median** of all kept iteration
times. Deliberately *not* bursty `do_bench`-style 5/10 ms windows: on a power-capped part
those credit boost headroom unevenly between arms.

Inputs: `torch.randn`, seed 3, `(b, s, h, D)` layout, contiguous. Every configuration is
64k tokens per call with 32 query heads. Deterministic configurations are gated
bit-exact against baseline before they are timed.

Table 1's eight configurations are MHA bf16, dense and causal, at
`(s, b) = (4096,16), (8192,8), (16384,4), (32768,2)` — deliberately the same shapes as
Tables 2/3 so the intro's hdim-128-vs-64 comparison is apples-to-apples. At hdim 128 the
`split_P_dS` / `warp_sync` knobs are inert (2-CTA path), so every arm compiles the same
kernel; the run uses the `baseline` arm to keep the JSON schema consistent.

## FLOP convention

```
FLOPs = 2.5 x 2 * b * h_q * s * s_attended * (2*D)
s_attended = s        (dense)
           = s / 2    (causal -- the s/2 approximation)
```

i.e. the backward counted as 2.5x the forward's attended-area FLOPs. **% of peak** is
against **2250 TFLOP/s** (B200 bf16 dense, no sparsity) everywhere in the post, including
the hdim-128 rows.

## Sanity checks applied to the hdim-128 numbers

All four passed on both runs:

- Every hdim-128 cell is well above its hdim-64 counterpart (1.52x-1.69x).
- Causal is below dense in TFLOP/s at the same shape, under this FLOP convention.
- Dense TFLOP/s increases monotonically with sequence length (1086 -> 1166 -> 1210 -> 1237).
- Run 1 and run 2 agree to within 0.5%.

The original spec guessed the hdim-128 result would land at 1300-1800 TFLOP/s; it came in
at 1086-1237 dense. The guess was not a measurement, and the checks above are the ones
that matter.
