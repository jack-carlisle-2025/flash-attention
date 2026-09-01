"""Invariants for the single warp_sync flag with its two uses.

warp_sync drives two signalling sites:
  use 1  P/LSE     -- correct at every shape and cluster size
  use 2  dS/dPsum  -- correct ONLY at 1-CTA (the sdS_xchg -> peer DSMEM copy needs the
                      CTA-wide barrier to order the compute warps' writes)
One flag, so the gate must satisfy use 2. What must hold:

  1. default resolution is split_P_dS_eligible (unchanged from before the rework)
  2. warp_sync is NEVER true at 2-CTA, however it was requested -- this is the
     correctness invariant; violating it races the DSMEM copy
  3. an explicit request is honoured at 1-CTA shapes outside hdim64, so the gate can
     be widened within 1-CTA (e.g. hdim96) without touching the kernel
"""
import itertools, warnings
warnings.filterwarnings("ignore")
from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100 as K

fails, honoured_1cta = [], 0
for hdim, twocta, det, causal, ws, spds in itertools.product(
        (64, 96, 128, 192), (False, True), (False, True), (False, True),
        (None, True, False), (None, True, False)):
    tag = dict(hdim=hdim, twocta=twocta, det=det, causal=causal, ws=ws, spds=spds)
    try:
        k = K(head_dim=hdim, head_dim_v=hdim, is_causal=causal, deterministic=det,
              cluster_size=2 if twocta else 1, use_2cta_instrs=twocta,
              split_P_dS=spds, warp_sync=ws)
    except AssertionError as e:
        msg = str(e)
        # Classify by the assert text, not by guessing: the kernel also rejects shapes
        # for reasons that have nothing to do with these two knobs (e.g. hdim192 1-CTA).
        if "warp_sync" in msg:
            if not (ws is True and twocta):
                fails.append(("warp_sync rejected outside 2-CTA", tag, msg[:70]))
        elif "split_P_dS" in msg:
            if not (spds is True and not ((not twocta) and hdim == 64)):
                fails.append(("split_P_dS rejected on an eligible shape", tag, msg[:70]))
        # else: unrelated shape constraint, not this rework's business
        continue
    eligible = (not twocta) and hdim == 64
    if ws is None and k.warp_sync != eligible:
        fails.append(("1: default drifted", tag, k.warp_sync, eligible))
    if k.warp_sync and twocta:
        fails.append(("2: warp_sync TRUE at 2-CTA -- races the DSMEM copy", tag))
    if ws is True and not twocta:
        honoured_1cta += 1
        if not k.warp_sync:
            fails.append(("3: explicit 1-CTA request not honoured", tag))

print(f"violations: {len(fails)}   explicit 1-CTA requests honoured: {honoured_1cta}")
for f in fails[:10]:
    print("  ", f)
print("PASS" if not fails else "FAIL")
