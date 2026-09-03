# Measurement spec — remaining data for blog_hd64_bwd.md

Everything in the blog post is already measured **except the hdim-128 baseline numbers**
(Table 1 in `blog_tables.md`, and one sentence in the intro that quotes its best cell).
This file specifies exactly what to run and what to report back.

## What is needed

FA4 backward **main kernel** throughput at **head dimension 128** (the shipped 2-CTA
kernel, unmodified — no knobs), to fill this table:

| # | shape (b, s, h_q:h_kv) | mask | dtype | deterministic |
|--:|---|---|---|---|
| 1 | b16 s4096 h32:32 | dense (non-causal) | bf16 | no |
| 2 | b16 s4096 h32:32 | causal | bf16 | no |
| 3 | b8 s8192 h32:32 | dense | bf16 | no |
| 4 | b8 s8192 h32:32 | causal | bf16 | no |
| 5 | b4 s16384 h32:32 | dense | bf16 | no |
| 6 | b4 s16384 h32:32 | causal | bf16 | no |
| 7 | b2 s32768 h32:32 | dense | bf16 | no |
| 8 | b2 s32768 h32:32 | causal | bf16 | no |

Every config is 64k tokens per call, 32 query heads, head_dim=128, standard (non-varlen)
layout, no windowing/softcap/score_mod. These are deliberately the same shapes as the
hdim-64 Tables 2/3 so the intro's hdim-128-vs-64 comparison is apples-to-apples.

## Environment (must match the rest of the blog's numbers)

- NVIDIA **B200**, unlocked clocks (do not `nvidia-smi -lgc`).
- Repo at commit **b32fcc60** (branch `hd64-bwd-split-tmem-audit`); bf16 inputs.
- Timing only the backward main+pre/postprocess call path via
  `flash_attn.cute.interface._flash_attn_bwd` (forward run once outside the timed region
  to produce `out`/`lse`), exactly as in `bench_hd64_sustained.py` (in this directory).
- Please record alongside the results: GPU name from `nvidia-smi`, driver version,
  power cap, torch version, `nvidia-cutlass-dsl` version, and the commit hash actually
  benchmarked.

## Method (sustained-load protocol — Appendix B of the post)

Use `bench_hd64_sustained.py` (in this directory) with two edits:

1. `D = 64` → `D = 128` (line 25).
2. Replace the `CFG` block with only the 8 configs above, i.e. keep just the MHA/bf16
   loop restricted to `[(4096,16),(8192,8),(16384,4),(32768,2)]`.

Run the **baseline arm only** (`python bench_hd64_sustained.py baseline`). At hdim 128
the `split_P_dS`/`warp_sync` knobs are inert (2-CTA path), so any arm compiles the same
kernel; "baseline" keeps the JSON schema consistent.

Protocol the script implements (for reference / if reimplementing elsewhere):
back-to-back call trains of ~1 s with per-iteration CUDA events, first iteration of each
train dropped, 4 rounds, **median** of all kept iteration times. Do **not** use bursty
`do_bench`-style 5/10 ms windows — on a power-capped part they credit boost headroom
unevenly, and all existing table numbers used the sustained protocol.

Inputs: `torch.randn`, seed 3, `(b, s, h, 128)` layout, contiguous, as in the script.

## FLOP convention (must match, or the tables will disagree)

TFLOP/s = FLOPs / median_time, with

```
FLOPs = 2.5 × 2 · b · h_q · s · s_attended · (2·D)     # D = 128
s_attended = s        (dense)
           = s / 2    (causal — the s/2 approximation, same as all existing numbers)
```

i.e. backward counted as 2.5× the forward's attended-area FLOPs. **% of peak** is
against the same **2250 TFLOP/s** bf16 dense reference used everywhere in the post
(do not switch to a causal-adjusted or hdim-specific peak).

## What to report back

For each of the 8 rows: **median ms per call** and **TFLOP/s** (1 decimal or integer,
either fine — the tables round to integers). Ideally just send the JSON the script
writes (`BENCH_OUT=... python ...`), plus the environment block above. I will fill in:

- `blog_tables.md` Table 1 (TFLOP/s + % of 2250 peak per row), and
- the intro sentence "At head dimension 128, FA4 backward is highly performant,
  achieving **X TFLOP/s (Y% of peak)**" — this uses the **b2 s32k dense** cell
  (row 7), the same shape the hdim-64 headline numbers quote.

## Sanity checks before accepting the numbers

- The first call of each config compiles; make sure compile time is outside the timed
  region (the script's warm-up handles this).
- No other process on the GPU (`nvidia-smi`); pick a free device with
  `CUDA_VISIBLE_DEVICES` if needed.
- Expected ballpark: well above the hdim-64 baseline (752 TFLOP/s at b2 s32k dense, run 1 of 2026-09-01) —
  plausibly 1300–1800 TFLOP/s dense. If a dense cell comes back *below* its hdim-64
  counterpart, something is off (wrong kernel path, locked clocks, contention) — flag
  it rather than report it.
- Causal should be lower in TFLOP/s than dense for the same shape under this FLOP
  convention; dense TFLOP/s should increase monotonically with s. Deviations worth a
  re-run.
