#!/bin/bash
# Phase 3: re-measure the sustained benchmark after the deterministic-causal default
# flipped to split_P_dS=True. Only the `default` arm changes; the four explicit arms
# are re-run with it so the table is one consistent measurement.
set -u
PY=/root/.venv/bin/python
BLOG=/workspace/flash-attention/blog/hd64_bwd_barriers
OUT=/workspace/flash-attention/agent_space/artifacts/remeasure_2026-09-03
cd /tmp || exit 1
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0
export CUDA_VISIBLE_DEVICES=0
step () { echo "=== $(date -Is) START $1 ==="; }
done_ () { echo "=== $(date -Is) END $1 (rc=$2) ==="; }
for R in 1 2; do
  step "hd64 sustained (new default) run$R"
  BENCH_OUT=$OUT/bench_sustained_newdefault_run$R.json $PY $BLOG/bench_hd64_sustained.py all \
      > $OUT/bench_sustained_newdefault_run$R.log 2>&1
  done_ "hd64 sustained (new default) run$R" $?
done
echo "=== $(date -Is) POST-POLICY REMEASURE COMPLETE ==="
