### Table 1 — hdim 128 backward, baseline (B200, bf16, 64k tokens/call)

| shape | mode | TFLOP/s | % of 2250 peak |
|---|---|--:|--:|
| b16 s4k h32:32 | dense | 1086 | 48% |
| b16 s4k h32:32 | causal | 895 | 40% |
| b8 s8k h32:32 | dense | 1166 | 52% |
| b8 s8k h32:32 | causal | 1037 | 46% |
| b4 s16k h32:32 | dense | 1210 | 54% |
| b4 s16k h32:32 | causal | 1123 | 50% |
| b2 s32k h32:32 | dense | 1237 | 55% |
| b2 s32k h32:32 | causal | 1179 | 52% |

### Table 2 — hdim 64 backward, baseline (B200, bf16, 64k tokens/call)

| shape | mode | TFLOP/s | % of 2250 peak |
|---|---|--:|--:|
| b16 s4k h32:32 | dense | 674 | 30% |
| b16 s4k h32:32 | causal | 590 | 26% |
| b8 s8k h32:32 | dense | 705 | 31% |
| b8 s8k h32:32 | causal | 645 | 29% |
| b4 s16k h32:32 | dense | 722 | 32% |
| b4 s16k h32:32 | causal | 686 | 30% |
| b2 s32k h32:32 | dense | 731 | 32% |
| b2 s32k h32:32 | causal | 705 | 31% |

### Table 3 — hdim 64 backward, before vs after (B200, 64k tokens/call, sustained load)

| shape | mode | dtype | before, TFLOP/s | after, TFLOP/s | speed-up | after, % of peak |
|---|---|---|--:|--:|--:|--:|
| b64 s1k h32:32 | dense | bfloat16 | 542 | 582 | 1.074x | 26% |
| b64 s1k h32:32 | causal | bfloat16 | 387 | 410 | 1.059x | 18% |
| b32 s2k h32:32 | dense | bfloat16 | 621 | 688 | 1.109x | 31% |
| b32 s2k h32:32 | causal | bfloat16 | 501 | 545 | 1.088x | 24% |
| b16 s4k h32:32 | dense | bfloat16 | 674 | 759 | 1.127x | 34% |
| b16 s4k h32:32 | causal | bfloat16 | 590 | 653 | 1.106x | 29% |
| b8 s8k h32:32 | dense | bfloat16 | 705 | 798 | 1.132x | 35% |
| b8 s8k h32:32 | causal | bfloat16 | 645 | 727 | 1.128x | 32% |
| b4 s16k h32:32 | dense | bfloat16 | 722 | 828 | 1.146x | 37% |
| b4 s16k h32:32 | causal | bfloat16 | 686 | 780 | 1.137x | 35% |
| b2 s32k h32:32 | dense | bfloat16 | 731 | 841 | 1.150x | 37% |
| b2 s32k h32:32 | causal | bfloat16 | 705 | 808 | 1.147x | 36% |
| b16 s4k h32:8 | dense | bfloat16 | 763 | 813 | 1.066x | 36% |
| b16 s4k h32:8 | causal | bfloat16 | 621 | 680 | 1.095x | 30% |
| b4 s16k h32:8 | dense | bfloat16 | 840 | 903 | 1.075x | 40% |
| b4 s16k h32:8 | causal | bfloat16 | 750 | 842 | 1.123x | 37% |
| b16 s4k h32:32 | dense, det | bfloat16 | 660 | 713 | 1.081x | 32% |
| b16 s4k h32:32 | causal, det | bfloat16 | 572 | 613 | 1.071x | 27% |
| b4 s16k h32:32 | dense, det | bfloat16 | 709 | 774 | 1.091x | 34% |
| b4 s16k h32:32 | causal, det | bfloat16 | 664 | 725 | 1.093x | 32% |
| b8 s8k h32:32 | dense | float16 | 692 | 782 | 1.131x | 35% |
| b8 s8k h32:32 | causal | float16 | 637 | 718 | 1.127x | 32% |

### Table 4 — ablation of the two changes, hdim 64 MHA bf16 (speed-up vs baseline)

| shape | mode | TMEM dealias only | per-warp signalling only | both (shipped) |
|---|---|--:|--:|--:|
| b16 s4k h32:32 | dense | 1.019x | 1.083x | 1.127x |
| b16 s4k h32:32 | causal | 1.031x | 1.000x | 1.106x |
| b8 s8k h32:32 | dense | 1.016x | 1.080x | 1.132x |
| b8 s8k h32:32 | causal | 1.039x | 1.011x | 1.128x |
| b4 s16k h32:32 | dense | 1.016x | 1.086x | 1.146x |
| b4 s16k h32:32 | causal | 1.033x | 1.004x | 1.137x |
| b2 s32k h32:32 | dense | 1.016x | 1.094x | 1.150x |
| b2 s32k h32:32 | causal | 1.041x | 1.010x | 1.145x |
