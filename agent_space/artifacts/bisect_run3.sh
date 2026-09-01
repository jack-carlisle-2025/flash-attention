#!/bin/bash
# Full 16-subset bisection on the ALIASED layout with the fixed knob (site C now arrives
# on pipeline_S_P in its sync_warp arm). Disk JIT cache stays UNSET on purpose.
set -u
SP=${SP:-/tmp/bisect}   # dir holding bisect_sites.py; receives the .pt outputs
PY=/workspace/fa4env/bin/python
export BS_S=${BS_S:-1024} BS_B=${BS_B:-2} BS_H=${BS_H:-8}
EXTRA_ENV=${EXTRA_ENV:-}
run() {
  (cd /workspace && env -u FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED $EXTRA_ENV \
      FA_WARPSYNC_SITES="$1" FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC=1 \
      BS_S=$BS_S BS_B=$BS_B BS_H=$BS_H PYTHONWARNINGS=ignore \
      timeout ${TMO:-240} $PY $SP/bisect_sites.py "$SP/n_$1.pt" >$SP/no_$1 2>&1)
  echo $?
}
echo "config: s=$BS_S b=$BS_B h=$BS_H (deterministic, aliased layout) extra_env='$EXTRA_ENV'"
rc=$(run NONE); [ "$rc" = 0 ] || { echo "reference FAILED rc=$rc"; tail -3 $SP/no_NONE; exit 1; }
echo "reference (all CTA barriers): OK"
for S in ${SITES:-C E CE B D BD BE DE BC CD BCD BCE BDE CDE BCDE}; do
  rc=$(run "$S")
  if [ "$rc" = 124 ]; then v="HANG"
  elif [ "$rc" != 0 ]; then v="ERROR $(grep -oE '[A-Za-z]+Error[^\"]*' $SP/no_$S | head -1 | cut -c1-80)"
  else v=$($PY -c "
import torch
a=torch.load('$SP/n_NONE.pt'); b=torch.load('$SP/n_$S.pt')
eq=all(torch.equal(x,y) for x,y in zip(a,b))
n=sum(int((x!=y).sum()) for x,y in zip(a,b))
md=max((x.float()-y.float()).abs().max().item() for x,y in zip(a,b))
print('OK (bit-exact)' if eq else f'WRONG ({n} elems, max {md:.4g})')")
  fi
  printf "  sync_warp at %-5s -> %s\n" "$S" "$v"
done
