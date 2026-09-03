#!/bin/bash
# Phase 2: the 124-configuration 2x2 sweep behind the blog's
# "geometric-mean 1.108x non-deterministic, worst cell 0.990x" sentence.
set -u
PY=/root/.venv/bin/python
AS=/workspace/flash-attention/agent_space
OUT=$AS/artifacts/remeasure_2026-09-03
cd /tmp || exit 1
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0
export CUDA_VISIBLE_DEVICES=0

step () { echo "=== $(date -Is) START $1 ==="; }
done_ () { echo "=== $(date -Is) END $1 (rc=$2) ==="; }

for R in 1 2; do
  step "2x2 run$R"
  $PY $AS/bench_hd64_2x2.py --sweep all --rounds 5 --out $OUT/bench_2x2_run$R.json \
      > $OUT/bench_2x2_run$R.log 2>&1
  done_ "2x2 run$R" $?
done
echo "=== $(date -Is) SWEEP COMPLETE ==="
