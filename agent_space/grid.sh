#!/bin/bash
# Correctness grid for the SM100 hdim64 2-CTA backward opt-in.
#
# Every command runs from /tmp with an absolute test path: from the repo root
# `import flash_attn` resolves to the FA2 top-level package and collection dies.
#
# Selectors are anchored on the full seqlen-pair + head-dim prefix of the test id
# (test_flash_attn.py id = [seqlen_q-seqlen_k-d-causal-local-softcap-deterministic-
# ...-...-{mha|mqa|gqa}-dtypeN]); a bare -k "64" would also match seqlens.
# Varlen ids are ordered [mha_type-dtype-softmax_scale-causal-max_seq_len-
# min_seq_len-D-H-B], so D=64 is anchored as "-<min_seq_len>-64-".
#
# usage:  bash grid.sh <grid> [extra pytest args]
#         bash grid.sh --collect-only        # collection counts for every grid
#
# tile_n * cluster = 256, so 256-256 and 1024-1024 are divisible and
# 113-203 / 1023-1024 are not.

PY=/root/.venv/bin/python3
T=/root/repos/flash-attention/tests/cute
FT=$T/test_flash_attn.py
VT=$T/test_flash_attn_varlen.py

# dense d=64: 4 seqlen pairs x (causal x local x softcap x deterministic x sink x
# mha/mqa/gqa) = 768 tests. 256-256 / 1024-1024 are divisible by tile_n*cluster=256,
# 113-203 / 1023-1024 are not.
K_D64='test_flash_attn_output and (256-256-64- or 1024-1024-64- or 113-203-64- or 1023-1024-64-)'
# same axes at d=128, the pre-existing 2-CTA path (regression guard) = 384 tests
K_D128='test_flash_attn_output and (256-256-128- or 113-203-128-)'
# varlen at d=64 through the same file (cu_seqlens -> non-TMA epilogue_dKV) = 192 tests.
# id order: [unpad_q-unpad_kv-zeroq-zerok-varlen_mode-sq-sk-d-...]
K_VARLEN64='test_flash_attn_varlen_output and (True-True-False-False-random-256-256-64- or True-True-False-False-random-113-203-64-)'
# block sparse / mask_mod / score_mod, head_dim 64 only
K_MODS='64'

grid_a() {  # ON: hdim64 2-CTA, the feature (dtype x causal x local x softcap x
            #     deterministic x mha/mqa/gqa come from the existing parametrization)
  echo "FA_BWD_2CTA_HDIM64=1  $FT  -k '$K_D64'"; }
grid_b() {  # ON: varlen at d=64 (non-TMA epilogue_dKV path)
  echo "FA_BWD_2CTA_HDIM64=1  $FT  -k '$K_VARLEN64'"; }
grid_c1() { # OFF: hdim64 1-CTA baseline, same shapes
  echo "FA_BWD_2CTA_HDIM64=0  $FT  -k '$K_D64'"; }
grid_c2() { # OFF/default: hdim128, the pre-existing 2-CTA path
  echo "FA_BWD_2CTA_HDIM64=0  $FT  -k '$K_D128'"; }
grid_d() {  # ON: block sparsity / mask_mod / score_mod
  echo "FA_BWD_2CTA_HDIM64=1  $T/test_block_sparsity.py $T/test_mask_mod.py $T/test_score_mod.py  -k '$K_MODS'"; }

run_grid() {  # $1 = grid fn, $2 = pass (compile|exec|collect), rest = extra args
  local spec; spec=$($1)
  local knob; knob=${spec%%  *}; local rest=${spec#*  }
  local files; files=${rest%%  -k *}; local kexpr; kexpr=${rest#*-k \'}; kexpr=${kexpr%\'}
  cd /tmp || exit 1
  case "$2" in
    collect) env $knob $PY -m pytest --collect-only -q $files ${kexpr:+-k "$kexpr"} 2>&1 | tail -2 ;;
    compile) env $knob FLASH_ATTENTION_FAKE_TENSOR=1 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
               $PY -m pytest -n 64 -q $files ${kexpr:+-k "$kexpr"} "${@:3}" ;;
    # no -x: we want the full failure inventory so ON vs OFF failure sets can be diffed
    # (test_flash_attn.py has pre-existing failures on main at these shapes)
    exec)    env $knob FLASH_ATTENTION_FAKE_TENSOR=0 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 \
               $PY -m pytest -q $files ${kexpr:+-k "$kexpr"} "${@:3}" ;;
  esac
}

if [ "$1" = "--collect-only" ]; then
  for g in grid_a grid_b grid_c1 grid_c2 grid_d; do
    echo "=== $g : $($g)"; run_grid $g collect
  done
  exit 0
fi
run_grid "$@"
