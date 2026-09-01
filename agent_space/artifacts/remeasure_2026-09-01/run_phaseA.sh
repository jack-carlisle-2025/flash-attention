#!/bin/bash
# Phase A: remeasure every published number against the SHIPPED kernel (no patches).
# Sequential -- one GPU, no concurrent benchmarks.
set -u
PY=/root/.venv/bin/python
AS=/workspace/flash-attention/agent_space
OUT=$AS/artifacts/remeasure_2026-09-01
cd /tmp || exit 1                       # never run from the repo root (FA2 shadows flash_attn.cute)
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0   # no disk cache: phase B patches the kernel
export CUDA_VISIBLE_DEVICES=0

step () { echo "=== $(date -Is) START $1 ==="; }
done_ () { echo "=== $(date -Is) END $1 (rc=$2) ==="; }

for R in 1 2; do
  step "2x2 run$R"
  $PY $AS/bench_hd64_2x2.py --sweep all --rounds 5 --out $OUT/bench_2x2_run$R.json \
      > $OUT/bench_2x2_run$R.log 2>&1
  done_ "2x2 run$R" $?

  step "sustained run$R"
  BENCH_OUT=$OUT/bench_sustained_run$R.json $PY $AS/bench_hd64_sustained.py all \
      > $OUT/bench_sustained_run$R.log 2>&1
  done_ "sustained run$R" $?

  step "warpsync sweep run$R (1-CTA rows; 2-CTA expected to SKIP on the assert)"
  $PY $AS/sweep_warpsync.py --rounds 15 --iters 10 --out $OUT/sweep_warpsync_run$R.json \
      > $OUT/sweep_warpsync_run$R.log 2>&1
  done_ "warpsync sweep run$R" $?
done

step "race suite"
$PY -m pytest /workspace/flash-attention/tests/cute/test_hd64_split_pds_race.py -q \
    > $OUT/race_suite.log 2>&1
done_ "race suite" $?

step "mutants"
cd /tmp && $PY $AS/race_hd64_verify.py mutate > $OUT/race_mutate.log 2>&1
done_ "mutants" $?

echo "=== $(date -Is) PHASE A COMPLETE ==="
