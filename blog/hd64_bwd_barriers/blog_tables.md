### Table 1 — hdim 128 backward, baseline (B200, bf16, 64k tokens/call)

<!-- TODO: measure on B200. Run bench_hd64_sustained.py with D=128 (2-CTA kernel), same shapes as Table 2, baseline arm only. -->

| shape | mode | TFLOP/s | % of 2250 peak |
|---|---|--:|--:|
| b16 s4k h32:32 | dense | TODO | TODO |
| b16 s4k h32:32 | causal | TODO | TODO |
| b8 s8k h32:32 | dense | TODO | TODO |
| b8 s8k h32:32 | causal | TODO | TODO |
| b4 s16k h32:32 | dense | TODO | TODO |
| b4 s16k h32:32 | causal | TODO | TODO |
| b2 s32k h32:32 | dense | TODO | TODO |
| b2 s32k h32:32 | causal | TODO | TODO |

### Table 2 — hdim 64 backward, baseline (B200, bf16, 64k tokens/call)

| shape | mode | TFLOP/s | % of 2250 peak |
|---|---|--:|--:|
| b16 s4k h32:32 | dense | 691 | 31% |
| b16 s4k h32:32 | causal | 600 | 27% |
| b8 s8k h32:32 | dense | 723 | 32% |
| b8 s8k h32:32 | causal | 660 | 29% |
| b4 s16k h32:32 | dense | 742 | 33% |
| b4 s16k h32:32 | causal | 699 | 31% |
| b2 s32k h32:32 | dense | 752 | 33% |
| b2 s32k h32:32 | causal | 722 | 32% |

### Table 3 — hdim 64 backward, before vs after (B200, 64k tokens/call, sustained load)

| shape | mode | dtype | before, TFLOP/s | after, TFLOP/s | speed-up | after, % of peak |
|---|---|---|--:|--:|--:|--:|
| b64 s1k h32:32 | dense | bfloat16 | 545 | 575 | 1.056x | 26% |
| b64 s1k h32:32 | causal | bfloat16 | 387 | 408 | 1.054x | 18% |
| b32 s2k h32:32 | dense | bfloat16 | 634 | 672 | 1.060x | 30% |
| b32 s2k h32:32 | causal | bfloat16 | 506 | 541 | 1.069x | 24% |
| b16 s4k h32:32 | dense | bfloat16 | 691 | 742 | 1.074x | 33% |
| b16 s4k h32:32 | causal | bfloat16 | 600 | 644 | 1.073x | 29% |
| b8 s8k h32:32 | dense | bfloat16 | 723 | 785 | 1.086x | 35% |
| b8 s8k h32:32 | causal | bfloat16 | 660 | 714 | 1.081x | 32% |
| b4 s16k h32:32 | dense | bfloat16 | 742 | 806 | 1.087x | 36% |
| b4 s16k h32:32 | causal | bfloat16 | 699 | 759 | 1.086x | 34% |
| b2 s32k h32:32 | dense | bfloat16 | 752 | 820 | 1.091x | 36% |
| b2 s32k h32:32 | causal | bfloat16 | 722 | 784 | 1.086x | 35% |
| b16 s4k h32:8 | dense | bfloat16 | 744 | 795 | 1.069x | 35% |
| b16 s4k h32:8 | causal | bfloat16 | 614 | 662 | 1.079x | 29% |
| b4 s16k h32:8 | dense | bfloat16 | 818 | 882 | 1.079x | 39% |
| b4 s16k h32:8 | causal | bfloat16 | 738 | 805 | 1.091x | 36% |
| b16 s4k h32:32 | dense, det | bfloat16 | 675 | 686 | 1.017x | 30% |
| b16 s4k h32:32 | causal, det | bfloat16 | 579 | 587 | 1.015x | 26% |
| b4 s16k h32:32 | dense, det | bfloat16 | 734 | 741 | 1.009x | 33% |
| b4 s16k h32:32 | causal, det | bfloat16 | 673 | 687 | 1.021x | 31% |
| b8 s8k h32:32 | dense | float16 | 710 | 764 | 1.076x | 34% |
| b8 s8k h32:32 | causal | float16 | 649 | 698 | 1.076x | 31% |

### Table 4 — ablation of the two changes, hdim 64 MHA bf16 (speed-up vs baseline)

| shape | mode | TMEM dealias only | per-warp signalling only | both (shipped) |
|---|---|--:|--:|--:|
| b16 s4k h32:32 | dense | 0.967x | 1.057x | 1.074x |
| b16 s4k h32:32 | causal | 0.996x | 1.011x | 1.065x |
| b8 s8k h32:32 | dense | 0.964x | 1.065x | 1.086x |
| b8 s8k h32:32 | causal | 1.000x | 1.013x | 1.081x |
| b4 s16k h32:32 | dense | 0.961x | 1.066x | 1.090x |
| b4 s16k h32:32 | causal | 0.993x | 1.012x | 1.085x |
| b2 s32k h32:32 | dense | 0.959x | 1.066x | 1.090x |
| b2 s32k h32:32 | causal | 0.995x | 1.012x | 1.083x |
