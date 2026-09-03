#!/bin/bash
# Remeasure all published blog numbers (Tables 1-4) on the shipped kernel, no patches.
# Sequential -- one GPU, no concurrent benchmarks.
set -u
PY=/root/.venv/bin/python
BLOG=/workspace/flash-attention/blog/hd64_bwd_barriers
OUT=/workspace/flash-attention/agent_space/artifacts/remeasure_2026-09-03
cd /tmp || exit 1                       # never run from the repo root (FA2 shadows flash_attn.cute)
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0
export CUDA_VISIBLE_DEVICES=0

step () { echo "=== $(date -Is) START $1 ==="; }
done_ () { echo "=== $(date -Is) END $1 (rc=$2) ==="; }

for R in 1 2; do
  # Table 1: hdim-128 baseline (2-CTA kernel; knobs inert), 8 MHA bf16 configs.
  step "hd128 baseline run$R"
  BENCH_OUT=$OUT/bench_hd128_run$R.json $PY $OUT/bench_hd128_sustained.py baseline \
      > $OUT/bench_hd128_run$R.log 2>&1
  done_ "hd128 baseline run$R" $?

  # Tables 2/3/4: hdim-64, all five arms, 22 configs.
  step "hd64 sustained run$R"
  BENCH_OUT=$OUT/bench_sustained_run$R.json $PY $BLOG/bench_hd64_sustained.py all \
      > $OUT/bench_sustained_run$R.log 2>&1
  done_ "hd64 sustained run$R" $?
done

echo "=== $(date -Is) REMEASURE COMPLETE ==="
