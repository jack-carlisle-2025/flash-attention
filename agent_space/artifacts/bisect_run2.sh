set -u
# NOTE: disk JIT cache deliberately UNSET -- ws_sites is not in the compile key, so an
# enabled cache would serve one cubin for every variant (this invalidated a first attempt).
run() {
  env -u FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED \
      FA_WARPSYNC_SITES="$1" FLASH_ATTENTION_ALLOW_INVALID_WARP_SYNC=1 \
      BS_S=$BS_S BS_B=$BS_B BS_H=$BS_H PYTHONWARNINGS=ignore \
      timeout 200 /workspace/fa4env/bin/python /tmp/bisect_sites.py "/tmp/n_$1.pt" >/tmp/no_$1 2>&1
  echo $?
}
export BS_S=${BS_S:-1024} BS_B=${BS_B:-2} BS_H=${BS_H:-8}
echo "config: s=$BS_S b=$BS_B h=$BS_H (deterministic, aliased layout)"
rc=$(run NONE); [ "$rc" = 0 ] || { echo "reference FAILED rc=$rc"; tail -3 /tmp/no_NONE; exit 1; }
echo "reference (all CTA barriers): OK"
for S in BCDE B C D E BC BD BE CD CE DE BCD BCE BDE CDE; do
  rc=$(run "$S")
  if [ "$rc" = 124 ]; then v="HANG"
  elif [ "$rc" != 0 ]; then v="ERROR $(grep -oE '[A-Za-z]+Error[^\"]*' /tmp/no_$S | head -1 | cut -c1-60)"
  else v=$(/workspace/fa4env/bin/python -c "
import torch
a=torch.load('/tmp/n_NONE.pt'); b=torch.load('/tmp/n_$S.pt')
eq=all(torch.equal(x,y) for x,y in zip(a,b))
n=sum(int((x!=y).sum()) for x,y in zip(a,b))
md=max((x.float()-y.float()).abs().max().item() for x,y in zip(a,b))
print('OK (bit-exact)' if eq else f'WRONG ({n} elems, max {md:.4g})')")
  fi
  printf "  sync_warp at %-5s -> %s\n" "$S" "$v"
done
