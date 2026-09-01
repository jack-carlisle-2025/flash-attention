# hdim-64 SM100 backward: 2x2 ablation of TMEM dealiasing x per-warp signalling

Device **NVIDIA B200** (peak 2250 TFLOP/s BF16 dense) - driver 595.84, CUDA 13.1, torch 2.13.0+cu130, nvidia-cutlass-dsl 4.6.2.

`triton.testing.do_bench` (default `return_mode="mean"`; note its `warmup`/`rep` are milliseconds, not iteration counts), warmup=5 rep=10, **5 interleaved rounds with a rotating arm order**, 45 s thermal soak before the first measurement. BWD FLOPs = 2.5x the forward count (`benchmarks/benchmark_attn.py:516`). hdim=64 throughout - the only shape `split_P_dS` supports. 124 configs, 4 min.

> **Clocks are not locked.** `nvidia-smi -lgc` is refused in this container ("current user does not have permission"), unlike the merged perf PRs that lock at 1755 MHz. The mitigations are the thermal soak and the paired interleaved design: all arms are timed inside the same round and the starting arm rotates, so drift is shared rather than landing on whichever arm ran last. The bracketed interval is a paired 95% CI over per-round geomeans - it reports **timing repeatability across rounds**, not sampling error over shapes.

## The grid

| | sync_warp OFF | sync_warp ON |
|---|---|---|
| **dealias OFF** | `baseline` - pre-PR main | `warpsync` - ~~DEADLOCKS~~ **see erratum** |
| **dealias ON** | `dealias` - optimization 1 alone | `both` - what the PR ships |

### Erratum (2026-08-21): the empty cell was a harness bug, not a kernel property

The `warpsync` arm hung because the ablation knob's `sync_warp` branch at the
post-P-store site omitted the `pipeline_S_P.consumer_release` arrive, so the MMA warp's
pre-PV wait could never complete. With that arrive restored, no barrier subset hangs.
What is true is weaker: `sync_warp` is safe at the two mbarrier-fronted sites (C, E) and
**unsafe** (wrong gradients, not a hang) at the two alias-guard sites (B, D), because the
r2t partition makes the P-over-S and dS-over-dP aliases cross-warp. The cell is now
measured: under sustained load as arms `CE` / `CEpair` / `BCDE` in
`agent_space/sync_warp_independence.md`, section 5, and in this harness's own regime
(arms `warpsync` / `warpsync_pair`, 124 configs) in
`artifacts/bench_2x2_all_2026-08-21.json` / `bench_2x2_run_2026-08-21.log`, rendered in
section 8 of the same document. The paragraph below is kept as originally written for
the record.

`warp_sync` without the dealiasing **hangs** (see erratum above). With P aliased onto S and dS onto dP the CTA-wide barriers are load-bearing, and removing them lets the compute warps drift far enough apart to miss a 1-stage mbarrier phase; the launch never returns. Probed out of process under a timeout: **no completion in 240 s**, forward reached, backward never returned (`agent_space/artifacts/bench_2x2_run.log`). The race audit independently caught this as mutant M9. The kernel now refuses the combination unless `FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC=1` is set, so it cannot be reached by accident.

**Consequence (as originally stated): the two optimizations are not independent knobs.** Optimization 2 is only safe *given* optimization 1. ~~There is no ship-sync-only option.~~ Erratum: there is a half-strength sync-only option (C/E per-warp, B/D joined); see above.

## Headline

| slice | arm | cells | geomean [paired 95% CI] | time-weighted | min | max | W/N/L |
|---|---|--:|---|--:|--:|--:|--:|
| non-deterministic | `dealias` | 62 | **1.041x** [1.029, 1.044] | 1.033x | 0.998x | 1.108x | 48/14/0 |
| non-deterministic | `both` | 62 | **1.106x** [1.092, 1.117] | 1.107x | 1.026x | 1.222x | 62/0/0 |
| deterministic | `dealias` | 62 | **1.014x** [1.010, 1.016] | 1.009x | 0.986x | 1.068x | 19/43/0 |
| deterministic | `both` | 62 | **1.034x** [1.030, 1.038] | 1.031x | 0.985x | 1.116x | 37/25/0 |

W/N/L uses a +/-2% neutral band.

### Which optimization is doing the work

Marginal effect of `sync_warp` on top of the dealiasing (`both` / `dealias`, per cell):

| slice | geomean | min | max |
|---|--:|--:|--:|
| non-deterministic | **1.063x** | 1.015x | 1.149x |
| deterministic | **1.020x** | 0.993x | 1.083x |

The per-warp signalling contributes **more than the dealiasing does** in the non-deterministic slice (+6.3% vs +4.1%). Since the *full* sync change cannot ship without the dealiasing (only the dealiasing retires the two alias-guard barriers), part of the dealiasing's value is that it *enables* the rest of the sync change. In the deterministic slice both effects shrink, and for MQA/GQA neither does much (see the breakdown).

## Breakdown

### By GQA ratio (non-deterministic)

| bucket | cells | `dealias` | `both` | `both` min | losses >2% |
|---|--:|--:|--:|--:|--:|
| 32:1 | 14 | 1.036x | **1.093x** | 1.029x | 0 |
| 32:32 | 32 | 1.047x | **1.117x** | 1.051x | 0 |
| 32:8 | 14 | 1.031x | **1.086x** | 1.026x | 0 |
| 4:4 | 2 | 1.054x | **1.182x** | 1.144x | 0 |

### By GQA ratio (deterministic)

| bucket | cells | `dealias` | `both` | `both` min | losses >2% |
|---|--:|--:|--:|--:|--:|
| 32:1 | 14 | 1.002x | **1.006x** | 0.985x | 0 |
| 32:32 | 32 | 1.024x | **1.055x** | 1.003x | 0 |
| 32:8 | 14 | 1.003x | **1.013x** | 0.993x | 0 |
| 4:4 | 2 | 1.013x | **1.070x** | 1.035x | 0 |

### By masking

| bucket | cells | `dealias` | `both` | `both` min | losses >2% |
|---|--:|--:|--:|--:|--:|
| deterministic, causal | 30 | 1.020x | **1.041x** | 1.002x | 0 |
| deterministic, dense | 32 | 1.008x | **1.028x** | 0.985x | 0 |
| non-deterministic, causal | 30 | 1.052x | **1.110x** | 1.039x | 0 |
| non-deterministic, dense | 32 | 1.030x | **1.103x** | 1.026x | 0 |

### By seqlen

| bucket | cells | `dealias` | `both` | `both` min | losses >2% |
|---|--:|--:|--:|--:|--:|
| 1024 | 12 | 1.021x | **1.051x** | 1.013x | 0 |
| 16384 | 14 | 1.026x | **1.076x** | 0.985x | 0 |
| 2048 | 24 | 1.035x | **1.080x** | 1.003x | 0 |
| 32768 | 24 | 1.018x | **1.061x** | 0.992x | 0 |
| 4096 | 14 | 1.035x | **1.085x** | 0.990x | 0 |
| 512 | 12 | 1.014x | **1.034x** | 1.015x | 0 |
| 8192 | 24 | 1.035x | **1.084x** | 0.988x | 0 |

### By variant

| bucket | cells | `dealias` | `both` | `both` min | losses >2% |
|---|--:|--:|--:|--:|--:|
| dense bf16 | 88 | 1.025x | **1.066x** | 0.985x | 0 |
| fp16 | 12 | 1.039x | **1.103x** | 1.051x | 0 |
| local | 12 | 1.022x | **1.044x** | 1.003x | 0 |
| varlen | 12 | 1.040x | **1.093x** | 1.040x | 0 |

## The deterministic slice is much weaker, and has a small regression band

8 of 62 deterministic cells are below 1.000x for `both`. The worst:

| config | baseline TFLOP/s | `dealias` | `both` |
|---|--:|--:|--:|
| `s16384_b2_h32:1_bf16_det` | 808 | 0.988x | 0.985x |
| `s8192_b4_h32:1_bf16_det` | 769 | 0.995x | 0.988x |
| `s4096_b8_h32:1_bf16_det` | 677 | 0.994x | 0.990x |
| `s32768_b1_h32:1_bf16_det` | 821 | 0.986x | 0.992x |
| `s8192_b4_h32:8_bf16_det` | 778 | 0.992x | 0.993x |
| `s32768_b1_h32:8_bf16_det` | 818 | 0.992x | 0.993x |
| `s4096_b8_h32:8_bf16_det` | 722 | 0.993x | 0.995x |
| `s16384_b2_h32:8_bf16_det` | 807 | 0.989x | 0.996x |

All are **MQA/GQA, dense (non-causal), seqlen >= 4k** - and the loss is at most 1.5%, inside the run-to-run band for an unlocked-clock machine. Deterministic MHA and all deterministic causal shapes are wins.

## Per-config detail

<details><summary><b>deterministic=False</b> (62 configs)</summary>

| config | baseline TFLOP/s | `dealias` | `both` | `both` MFU |
|---|--:|--:|--:|--:|
| `s512_b64_h32:1_bf16` | 429 | 1.005x | 1.029x | 19.6% |
| `s1024_b32_h32:1_bf16` | 603 | 1.009x | 1.051x | 28.2% |
| `s2048_b16_h32:1_bf16` | 701 | 1.013x | 1.087x | 33.9% |
| `s4096_b8_h32:1_bf16` | 778 | 1.010x | 1.090x | 37.7% |
| `s8192_b4_h32:1_bf16` | 835 | 1.006x | 1.092x | 40.5% |
| `s16384_b2_h32:1_bf16` | 868 | 0.998x | 1.052x | 40.5% |
| `s32768_b1_h32:1_bf16` | 876 | 0.998x | 1.063x | 41.4% |
| `s4096_b1_h4:4_bf16` | 520 | 1.045x | 1.144x | 26.4% |
| `s16384_b1_h4:4_bf16` | 664 | 1.063x | 1.222x | 36.0% |
| `s512_b64_h32:8_bf16` | 406 | 1.006x | 1.026x | 18.5% |
| `s1024_b32_h32:8_bf16` | 574 | 1.007x | 1.048x | 26.7% |
| `s2048_b16_h32:8_bf16` | 693 | 1.002x | 1.076x | 33.1% |
| `s4096_b8_h32:8_bf16` | 766 | 1.018x | 1.081x | 36.8% |
| `s8192_b4_h32:8_bf16` | 821 | 1.005x | 1.065x | 38.8% |
| `s16384_b2_h32:8_bf16` | 856 | 1.003x | 1.057x | 40.2% |
| `s32768_b1_h32:8_bf16` | 872 | 1.001x | 1.071x | 41.5% |
| `s512_b64_h32:32_bf16` | 425 | 1.022x | 1.065x | 20.1% |
| `s1024_b32_h32:32_bf16` | 556 | 1.042x | 1.112x | 27.5% |
| `s2048_b16_h32:32_bf16` | 626 | 1.079x | 1.186x | 33.0% |
| `s4096_b8_h32:32_bf16` | 685 | 1.080x | 1.195x | 36.4% |
| `s8192_b4_h32:32_bf16` | 719 | 1.044x | 1.160x | 37.1% |
| `s16384_b2_h32:32_bf16` | 749 | 1.025x | 1.111x | 37.0% |
| `s32768_b1_h32:32_bf16` | 756 | 1.033x | 1.127x | 37.8% |
| `s512_b64_h32:1_bf16_causal` | 249 | 1.025x | 1.041x | 11.5% |
| `s1024_b32_h32:1_bf16_causal` | 390 | 1.039x | 1.076x | 18.6% |
| `s2048_b16_h32:1_bf16_causal` | 536 | 1.069x | 1.122x | 26.7% |
| `s4096_b8_h32:1_bf16_causal` | 647 | 1.082x | 1.164x | 33.5% |
| `s8192_b4_h32:1_bf16_causal` | 698 | 1.108x | 1.176x | 36.5% |
| `s16384_b2_h32:1_bf16_causal` | 735 | 1.099x | 1.172x | 38.3% |
| `s32768_b1_h32:1_bf16_causal` | 806 | 1.046x | 1.100x | 39.4% |
| `s512_b64_h32:8_bf16_causal` | 234 | 1.023x | 1.039x | 10.8% |
| `s1024_b32_h32:8_bf16_causal` | 372 | 1.038x | 1.071x | 17.7% |
| `s2048_b16_h32:8_bf16_causal` | 506 | 1.059x | 1.113x | 25.0% |
| `s4096_b8_h32:8_bf16_causal` | 616 | 1.082x | 1.144x | 31.3% |
| `s8192_b4_h32:8_bf16_causal` | 696 | 1.082x | 1.166x | 36.1% |
| `s16384_b2_h32:8_bf16_causal` | 750 | 1.072x | 1.150x | 38.3% |
| `s32768_b1_h32:8_bf16_causal` | 803 | 1.040x | 1.106x | 39.5% |
| `s512_b64_h32:32_bf16_causal` | 259 | 1.021x | 1.051x | 12.1% |
| `s1024_b32_h32:32_bf16_causal` | 388 | 1.033x | 1.085x | 18.7% |
| `s2048_b16_h32:32_bf16_causal` | 511 | 1.047x | 1.125x | 25.5% |
| `s4096_b8_h32:32_bf16_causal` | 599 | 1.072x | 1.169x | 31.1% |
| `s8192_b4_h32:32_bf16_causal` | 650 | 1.071x | 1.153x | 33.3% |
| `s16384_b2_h32:32_bf16_causal` | 708 | 1.039x | 1.111x | 35.0% |
| `s32768_b1_h32:32_bf16_causal` | 733 | 1.030x | 1.086x | 35.4% |
| `s2048_b16_h32:32_bf16_local` | 358 | 1.038x | 1.087x | 17.3% |
| `s8192_b4_h32:32_bf16_local` | 362 | 1.039x | 1.088x | 17.5% |
| `s32768_b1_h32:32_bf16_local` | 360 | 1.038x | 1.086x | 17.4% |
| `s2048_b16_h32:32_bf16_causal_local` | 230 | 1.025x | 1.056x | 10.8% |
| `s8192_b4_h32:32_bf16_causal_local` | 235 | 1.026x | 1.056x | 11.0% |
| `s32768_b1_h32:32_bf16_causal_local` | 234 | 1.025x | 1.055x | 11.0% |
| `s2048_b16_h32:32_fp16` | 616 | 1.077x | 1.177x | 32.2% |
| `s8192_b4_h32:32_fp16` | 695 | 1.044x | 1.136x | 35.1% |
| `s32768_b1_h32:32_fp16` | 740 | 1.027x | 1.129x | 37.1% |
| `s2048_b16_h32:32_fp16_causal` | 506 | 1.053x | 1.130x | 25.4% |
| `s8192_b4_h32:32_fp16_causal` | 633 | 1.067x | 1.140x | 32.1% |
| `s32768_b1_h32:32_fp16_causal` | 718 | 1.021x | 1.088x | 34.7% |
| `s2048_b16_h32:32_bf16_varlen` | 613 | 1.080x | 1.150x | 31.3% |
| `s8192_b4_h32:32_bf16_varlen` | 708 | 1.065x | 1.152x | 36.3% |
| `s32768_b1_h32:32_bf16_varlen` | 753 | 1.048x | 1.129x | 37.8% |
| `s2048_b16_h32:32_bf16_causal_varlen` | 479 | 1.053x | 1.112x | 23.7% |
| `s8192_b4_h32:32_bf16_causal_varlen` | 638 | 1.090x | 1.155x | 32.7% |
| `s32768_b1_h32:32_bf16_causal_varlen` | 729 | 1.043x | 1.098x | 35.6% |

</details>

<details><summary><b>deterministic=True</b> (62 configs)</summary>

| config | baseline TFLOP/s | `dealias` | `both` | `both` MFU |
|---|--:|--:|--:|--:|
| `s512_b64_h32:1_bf16` | 143 | 1.004x | 1.019x | 6.5% |
| `s1024_b32_h32:1_bf16` | 252 | 1.006x | 1.014x | 11.3% |
| `s2048_b16_h32:1_bf16` | 408 | 1.003x | 1.006x | 18.2% |
| `s4096_b8_h32:1_bf16` | 677 | 0.994x | 0.990x | 29.8% |
| `s8192_b4_h32:1_bf16` | 769 | 0.995x | 0.988x | 33.8% |
| `s16384_b2_h32:1_bf16` | 808 | 0.988x | 0.985x | 35.4% |
| `s32768_b1_h32:1_bf16` | 821 | 0.986x | 0.992x | 36.2% |
| `s4096_b1_h4:4_bf16` | 224 | 1.006x | 1.035x | 10.3% |
| `s16384_b1_h4:4_bf16` | 622 | 1.020x | 1.105x | 30.5% |
| `s512_b64_h32:8_bf16` | 311 | 0.999x | 1.023x | 14.2% |
| `s1024_b32_h32:8_bf16` | 467 | 1.003x | 1.013x | 21.0% |
| `s2048_b16_h32:8_bf16` | 625 | 0.998x | 1.003x | 27.9% |
| `s4096_b8_h32:8_bf16` | 722 | 0.993x | 0.995x | 31.9% |
| `s8192_b4_h32:8_bf16` | 778 | 0.992x | 0.993x | 34.3% |
| `s16384_b2_h32:8_bf16` | 807 | 0.989x | 0.996x | 35.7% |
| `s32768_b1_h32:8_bf16` | 818 | 0.992x | 0.993x | 36.1% |
| `s512_b64_h32:32_bf16` | 391 | 1.024x | 1.037x | 18.0% |
| `s1024_b32_h32:32_bf16` | 522 | 1.024x | 1.050x | 24.4% |
| `s2048_b16_h32:32_bf16` | 627 | 1.024x | 1.067x | 29.8% |
| `s4096_b8_h32:32_bf16` | 674 | 1.027x | 1.062x | 31.8% |
| `s8192_b4_h32:32_bf16` | 712 | 1.014x | 1.063x | 33.7% |
| `s16384_b2_h32:32_bf16` | 736 | 1.011x | 1.045x | 34.2% |
| `s32768_b1_h32:32_bf16` | 740 | 1.012x | 1.056x | 34.7% |
| `s512_b64_h32:1_bf16_causal` | 74 | 1.007x | 1.015x | 3.4% |
| `s1024_b32_h32:1_bf16_causal` | 139 | 1.007x | 1.017x | 6.3% |
| `s2048_b16_h32:1_bf16_causal` | 245 | 1.009x | 1.018x | 11.1% |
| `s4096_b8_h32:1_bf16_causal` | 487 | 1.014x | 1.023x | 22.1% |
| `s8192_b4_h32:1_bf16_causal` | 686 | 0.999x | 1.007x | 30.7% |
| `s16384_b2_h32:1_bf16_causal` | 749 | 1.014x | 1.007x | 33.5% |
| `s32768_b1_h32:1_bf16_causal` | 787 | 0.996x | 1.002x | 35.0% |
| `s512_b64_h32:8_bf16_causal` | 173 | 1.010x | 1.029x | 7.9% |
| `s1024_b32_h32:8_bf16_causal` | 292 | 1.014x | 1.031x | 13.4% |
| `s2048_b16_h32:8_bf16_causal` | 444 | 1.016x | 1.029x | 20.3% |
| `s4096_b8_h32:8_bf16_causal` | 599 | 1.016x | 1.026x | 27.3% |
| `s8192_b4_h32:8_bf16_causal` | 685 | 1.008x | 1.023x | 31.1% |
| `s16384_b2_h32:8_bf16_causal` | 745 | 1.005x | 1.012x | 33.5% |
| `s32768_b1_h32:8_bf16_causal` | 778 | 1.011x | 1.016x | 35.1% |
| `s512_b64_h32:32_bf16_causal` | 237 | 1.020x | 1.035x | 10.9% |
| `s1024_b32_h32:32_bf16_causal` | 359 | 1.029x | 1.053x | 16.8% |
| `s2048_b16_h32:32_bf16_causal` | 486 | 1.038x | 1.075x | 23.2% |
| `s4096_b8_h32:32_bf16_causal` | 578 | 1.051x | 1.093x | 28.1% |
| `s8192_b4_h32:32_bf16_causal` | 641 | 1.055x | 1.116x | 31.8% |
| `s16384_b2_h32:32_bf16_causal` | 685 | 1.046x | 1.073x | 32.7% |
| `s32768_b1_h32:32_bf16_causal` | 704 | 1.029x | 1.059x | 33.1% |
| `s2048_b16_h32:32_bf16_local` | 330 | 1.033x | 1.051x | 15.4% |
| `s8192_b4_h32:32_bf16_local` | 246 | 1.007x | 1.009x | 11.0% |
| `s32768_b1_h32:32_bf16_local` | 87 | 1.002x | 1.003x | 3.9% |
| `s2048_b16_h32:32_bf16_causal_local` | 209 | 1.022x | 1.032x | 9.6% |
| `s8192_b4_h32:32_bf16_causal_local` | 134 | 1.003x | 1.004x | 6.0% |
| `s32768_b1_h32:32_bf16_causal_local` | 45 | 1.002x | 1.003x | 2.0% |
| `s2048_b16_h32:32_fp16` | 614 | 1.027x | 1.069x | 29.2% |
| `s8192_b4_h32:32_fp16` | 696 | 1.015x | 1.063x | 32.9% |
| `s32768_b1_h32:32_fp16` | 724 | 1.010x | 1.051x | 33.8% |
| `s2048_b16_h32:32_fp16_causal` | 486 | 1.038x | 1.075x | 23.2% |
| `s8192_b4_h32:32_fp16_causal` | 629 | 1.068x | 1.114x | 31.1% |
| `s32768_b1_h32:32_fp16_causal` | 687 | 1.028x | 1.068x | 32.6% |
| `s2048_b16_h32:32_bf16_varlen` | 594 | 1.021x | 1.040x | 27.4% |
| `s8192_b4_h32:32_bf16_varlen` | 703 | 1.017x | 1.053x | 32.9% |
| `s32768_b1_h32:32_bf16_varlen` | 737 | 1.009x | 1.049x | 34.4% |
| `s2048_b16_h32:32_bf16_causal_varlen` | 447 | 1.016x | 1.054x | 20.9% |
| `s8192_b4_h32:32_bf16_causal_varlen` | 629 | 1.033x | 1.089x | 30.5% |
| `s32768_b1_h32:32_bf16_causal_varlen` | 699 | 1.013x | 1.046x | 32.5% |

</details>

## Note on the existing commit message

`d17d5ba` claims *"+8% to +29% on B200 across dense/GQA/causal/deterministic/local/varlen configs, no regression slice."* This sweep does not reproduce that range:

- observed span for `both`: **0.985x to 1.222x** (geomean 1.070x over all 124 cells)
- the top of the claimed range (+29%) is not seen anywhere; the best cell is 1.222x (low-occupancy, 4 heads, 16k, non-deterministic)
- "no regression slice" does not hold: deterministic MQA/GQA dense >=4k is mildly negative (worst 0.985x)
- deterministic overall is +3.4%, not +8% or better

Possible causes of the gap: different `nheads` (this sweep uses the repo default 32 for hdim<=64; a sweep at 16 would report different numbers), different batch/total-token convention, locked vs unlocked clocks, or a different `do_bench` configuration. The underlying timings are in `agent_space/artifacts/bench_2x2_all.json` if you want to re-derive under other conventions. **The commit message's numbers should be replaced with measured ones before merge.**

## What this implies for the default

> **Superseded 2026-08-21.** With the `warpsync` arm measurable (erratum above) the
> default became: `warp_sync` on whenever eligible; `split_P_dS` on only when
> `deterministic=False`. Basis and numbers: `agent_space/sync_warp_independence.md`,
> sections 8-9. Items 1 and 4 below are therefore out of date.

1. **Keep both on together.** `both` >= `dealias` in every cell measured; `dealias` alone never wins. `sync_warp` alone at all four sites is not an option (wrong gradients on the aliased layout — erratum: not a deadlock); the half-strength C/E-only variant is a third shippable state, measured in `sync_warp_independence.md`.
2. **The auto-on gate is right as written.** `split_P_dS` auto-enables on eligible shapes and `warp_sync` follows it, which is exactly the both-on arm.
3. **Consider gating nothing on determinism.** The deterministic slice is a smaller win (+3.4%) with a <=1.5% regression band on MQA/GQA dense >=4k. Gating that out would be overfitting to noise on an unlocked-clock machine; a re-run with locked clocks should settle whether the band is real.
4. `warp_sync` is exposed only so this ablation is reproducible. It should stay undocumented in the public API, and the aliased-layout combination stays behind `FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC` (it is ablation-only; with all four sites per-warp it is wrong, with C/E only it is correct but unreviewed for shipping).

Reproduce:

```bash
cd /tmp   # not the repo root
python <repo>/agent_space/bench_hd64_2x2.py --probe-invalid
FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 python <repo>/agent_space/bench_hd64_2x2.py \
    --sweep all --rounds 5 --soak 45 --out results.json
python <repo>/agent_space/bench_hd64_2x2.py --report results.json
```

---

# Appendix: reproducing the original tables

The PR's original tables were re-run on their exact grid (`--sweep repro`): MHA 32 heads
and GQA 32:8 at `total_seqlen=64k` (b64/b32/b16/b8/b4/b2 — twice the repo's 32k default,
which was the reason an earlier attempt disagreed), plus the deterministic, fp16,
small-grid and mixed-varlen slices.

## What reproduces and what does not

| | original | repo-default `do_bench(5,10)` | well-conditioned `do_bench(200,400)` |
|---|--:|--:|--:|
| mean delta over 30 comparable cells | **+16.1%** | **+11.3%** | **+8.5%** |
| mean abs. difference vs original | — | 5.4 pp | 7.6 pp |

**Baselines reproduce.** At s1k–s4k every baseline lands within a few percent
(562/553/556, 626/634/642, 674/684/696, 395/392/394). At s8k–s32k the original baseline
is **4–7% slower** than either of ours and is essentially flat — 697 / 705 / 705 TF/s for
s8k / s16k / s32k — while both of our regimes keep scaling to 731 / 750 / 755.

**The "after" numbers reproduce too**, within ~5–7% everywhere (s8k 853 vs 811–831,
s16k 886 vs 835–851, s32k 911 vs 849–855).

**So the delta gap is mostly a baseline gap, concentrated at long seqlen.** The original
+29.3% at s32k is +12.4% / +12.6% here, and the difference is almost entirely that the
original baseline saturates at 705 TF/s where ours reaches ~755.

## Measurement regime matters, and it is not symmetric

`triton.testing.do_bench`'s `warmup` and `rep` are **milliseconds of wall time, not
iteration counts**. The repo's benchmark passes `warmup=5, rep=10`
(`benchmarks/benchmark_attn.py:335-337`), which for a ~7 ms backward is roughly 0.7 warmup
iterations and 1.3 timed iterations. Measured at s4k b16 non-causal, process-isolated,
6 samples per arm:

| setting | baseline | `both` | speedup |
|---|--:|--:|--:|
| `do_bench(5, 10)` — repo default | 724 TF/s (7.596–7.602 ms) | 844 TF/s (**6.341–6.579 ms**) | **1.166x** |
| `do_bench(200, 400)` | 707 TF/s (7.694–7.790 ms) | 781 TF/s (6.976–7.055 ms) | **1.105x** |

The baseline is insensitive to the window (1–2%); the optimized arm swings 11%. The
degenerate window therefore inflates the *ratio* even though both arms are measured
identically. Anything reported at the repo default on a multi-millisecond kernel is
biased optimistic.

## Alternatives that were tested and ruled out

Each was a falsifiable prediction, checked before being believed:

| hypothesis | prediction | result |
|---|---|---|
| power/thermal throttling compresses the ratio | speedup falls as the rep window grows | **falsified** — flat 1.10x from rep=10 to rep=1600 ms, clocks hold 1965 MHz |
| cold vs hot GPU | soaked measurement shows a smaller speedup | **falsified** — 1.118x cold vs 1.126x hot, same process |
| the arms contaminate each other in one process | process isolation changes the answer | **falsified** — 1.104x process-isolated with 5 alternating launches |
| insufficient warmup alone | speedup decays as warmup grows | **falsified** — flat 1.100–1.113x for warmup 0→400 ms at rep=400 |
| insufficient rep alone | speedup decays as rep grows | **falsified** — flat 1.093–1.107x for rep 10→640 ms at warmup=200 |
| **both windows degenerate together** | 1.19x only at warmup≈0 *and* ~1 timed iteration | **confirmed** — 1.166x at (5,10), 1.105x at (200,400), reproducible |

Scripts for all six are in `agent_space/artifacts/` (`repscale`-style scans, `thermal.py`,
`procab.py`, `warmscan.py`, `repscan2.py`, `corner.py`).

## Recommended numbers for the PR

Use the well-conditioned measurement and state the settings. On the original grid that is
**+8.5% mean**; on the broader 124-config sweep, **+10.6% geomean non-deterministic
(62 cells, no cell below 1.026x)** and **+3.4% geomean deterministic**. Do not quote
"+8% to +29%": the top of that range is not reproducible in any regime tested, and the
range's own low end is contradicted by the deterministic MQA/GQA cells that come in
slightly negative.

---

# Final verdict (independent confirmation pass)

Everything above was re-checked with a method that shares nothing with `do_bench`:
raw per-iteration CUDA events around back-to-back call trains, 6 rotating rounds,
144–1344 timed iterations per arm, first iteration of each block dropped, medians with
interquartile bands (`agent_space/artifacts/true_perf.py`, output in
`true_perf_output.txt`). Cross-validation: every baseline agrees with the
well-conditioned `do_bench` numbers to <0.3% (697/727/754/731/765 vs 696/727/754/730/765).

## The two regimes are both real; they answer different questions

| regime | s32k b2 MHA nc | mechanism |
|---|--:|---|
| **sustained** (back-to-back, training-like) | baseline 58.0 ms / both 51.7 ms → **1.121x** | GPU rides its 1000 W power cap (920–985 W measured during trains); the compute-dense optimized kernel is clocked back harder than the stall-bound baseline |
| **bursty** (100–500 ms idle between iterations) | baseline 56.2 ms / both 45.6 ms (965 TF/s) → **1.233x** | boost headroom; the optimized kernel uses it, the baseline mostly cannot |

Same process, same tensors, same events — only the duty cycle differs
(`dutycycle.py`). A 100 ms gap is already enough to enter the burst regime. This
supersedes the "degenerate do_bench window" explanation earlier in this appendix: the
window is a *proxy* for duty cycle (a fresh process + `do_bench(5,10)` on a 7 ms kernel
times its single iteration ~60 ms into GPU activity, inside the boost honeymoon; at
s32k the estimation loop alone is ~290 ms of load, which is why fresh-process
`do_bench(5,10)` at s32k reads only ~1.13x). The earlier cold/hot and window-scan
"falsifications" measured sustained trains in every condition, so they could not see
this variable.

**For a training kernel the sustained number is the honest one.** The original tables'
"after" column (886–911 TF/s at long seqlen) is reproducible only in the burst regime
(a per-cell-JIT-compiling sweep is naturally bursty); their "before" column (flat 705)
is below anything this machine produces under any regime (754 sustained, 782 burst) and
likely reflects a hotter/busier GPU or different session. The +29.3% headline mixes
those two conditions and is not reproducible under any single consistent regime tested.

## Confirmed ablation (sustained regime, medians, IQ bands < ±0.5%)

| cell | baseline TF/s | `dealias` | `both` |
|---|--:|--:|--:|
| s4k b16 MHA nc | 697 | 1.025x | **1.104x** |
| s8k b8 MHA nc | 727 | 1.027x | **1.113x** |
| s32k b2 MHA nc | 754 | 1.028x | **1.125x** |
| s32k b2 MHA causal | 731 | 1.030x | **1.099x** |
| s16k b4 GQA32:8 causal | 765 | 1.048x | **1.117x** |
| s16k b4 MHA nc det | 732 | 1.013x | **1.055x** |
| s16k b2 MQA nc det | 809 | 0.987x | **0.984x** |
| s8k b4 MQA nc det | 769 | 0.990x | **0.990x** |

- The **deterministic dense MQA/GQA regression is real**, not noise: 0.984x with
  interquartile bands that do not overlap baseline over 720+ iterations. It is caused
  by the **dealiasing/handshake restructure itself** (`dealias` ≈ `both` in those
  cells), not by the sync weakening.
- Attribution elsewhere: dealias alone +2.5–4.8%; per-warp signalling contributes the
  larger share (+7–8% marginal) but only exists on top of the dealiasing —
  `(dealias off, sync on)` at all four sites is wrong (erratum: not a deadlock;
  the C/E-only subset is correct and is measured in `sync_warp_independence.md`).

## Numbers recommended for the PR

Sustained regime, stated as such: **+10–12.5% non-deterministic (MHA and GQA, dense and
causal, s4k–s32k), +5.5% deterministic MHA, −1.0 to −1.6% deterministic dense MQA/GQA at
long seqlen** (real, small, caused by the dealias restructure; keep auto-on regardless —
every other slice wins and the loss is bounded — or gate
`deterministic and qhead_per_kvhead > 1 and not causal` off if that slice matters).
Optionally note burst-regime single-shot numbers (up to 1.23x at long seqlen) as a
separate line, never blended.
