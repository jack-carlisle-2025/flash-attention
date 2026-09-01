#!/bin/bash
# Phase B: the 4 two-CTA rows of lecture notes 8.3, which need the TEMPORARY second
# predicate (warp_sync drives P/LSE at any cluster size; warp_sync_dS drives dS/dPsum
# and is forced off at 2-CTA). The patch is applied, measured, and reverted here --
# it must never be committed.
set -u
PY=/root/.venv/bin/python
AS=/workspace/flash-attention/agent_space
OUT=$AS/artifacts/remeasure_2026-09-01
PATCHER=/tmp/claude-0/-workspace-flash-attention/f4f5ac8e-02f5-4e6b-8f2e-c1193b57ba37/scratchpad/phaseB_temp_predicate.py
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0   # patch is NOT in the JIT key: cache would serve stale cubins
export CUDA_VISIBLE_DEVICES=0
cd /tmp || exit 1

echo "=== $(date -Is) applying temp predicate ==="
$PY $PATCHER apply || exit 1
$PY $PATCHER check

for R in 1 2; do
  echo "=== $(date -Is) START 2cta sweep run$R ==="
  $PY $AS/sweep_warpsync.py --rounds 15 --iters 10 --out $OUT/sweep_warpsync_2cta_run$R.json \
      > $OUT/sweep_warpsync_2cta_run$R.log 2>&1
  echo "=== $(date -Is) END 2cta sweep run$R (rc=$?) ==="
done

echo "=== $(date -Is) reverting temp predicate ==="
$PY $PATCHER revert || { echo "REVERT FAILED -- kernel is still patched"; exit 1; }
git -C /workspace/flash-attention diff --quiet -- flash_attn/cute/flash_bwd_sm100.py \
  && echo "KERNEL VERIFIED CLEAN" || echo "KERNEL STILL DIRTY -- INVESTIGATE"
echo "=== $(date -Is) PHASE B COMPLETE ==="
