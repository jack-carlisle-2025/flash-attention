#!/usr/bin/env python
"""Apply / revert the TEMPORARY second predicate needed to measure the 2-CTA rows of
lecture notes 8.3.

warp_sync ships as one knob driving two signalling sites, asserted off at 2-CTA because
the dS/dPsum site races the sdS_xchg -> peer DSMEM copy there. To measure the P/LSE site
alone at 2-CTA -- exactly what the recorded sweep did -- we temporarily split the flag:
warp_sync drives P/LSE at any cluster size, warp_sync_dS drives dS/dPsum and is forced
off at 2-CTA. NEVER COMMIT THIS.

    python phaseB_temp_predicate.py apply | revert | check
"""
import subprocess, sys

F = "/workspace/flash-attention/flash_attn/cute/flash_bwd_sm100.py"

OLD_ASSERT = '''        else:
            assert not warp_sync or not self.use_2cta_instrs, (
                "warp_sync must not be enabled at 2-CTA: the dS/dPsum site's CTA-wide "
                "barrier orders the compute warps' sdS_xchg writes before the "
                "single-thread DSMEM copy to the peer CTA"
            )
            self.warp_sync = warp_sync
'''
NEW_ASSERT = '''        else:
            self.warp_sync = warp_sync
        # TEMP BENCHMARK PATCH -- DO NOT COMMIT (lecture notes 8.3, 2-CTA rows).
        # Split the shipped single knob into its two predicates: warp_sync drives the
        # P/LSE site (correct at any cluster size), warp_sync_dS drives the dS/dPsum
        # site and is forced off at 2-CTA, where the CTA-wide barrier is what orders
        # the compute warps' sdS_xchg writes before the single-thread DSMEM copy.
        self.warp_sync_dS = self.warp_sync and not self.use_2cta_instrs
'''
# the dS/dPsum signalling site (the third and last use of self.warp_sync)
OLD_SITE = '''                cute.arch.fence_view_async_shared()
                # The dS and dPsum mbarriers expect one arrival per compute warp
                if const_expr(self.warp_sync):
'''
NEW_SITE = '''                cute.arch.fence_view_async_shared()
                # The dS and dPsum mbarriers expect one arrival per compute warp
                if const_expr(self.warp_sync_dS):  # TEMP BENCHMARK PATCH -- DO NOT COMMIT
'''

def rw(pairs):
    s = open(F).read()
    for old, new in pairs:
        assert s.count(old) == 1, f"expected exactly 1 match, got {s.count(old)}:\n{old[:80]}"
        s = s.replace(old, new)
    open(F, "w").write(s)

mode = sys.argv[1]
if mode == "apply":
    rw([(OLD_ASSERT, NEW_ASSERT), (OLD_SITE, NEW_SITE)])
    print("applied; kernel is now PATCHED (benchmark only)")
elif mode == "revert":
    rw([(NEW_ASSERT, OLD_ASSERT), (NEW_SITE, OLD_SITE)])
    print("reverted")
elif mode == "check":
    pass
d = subprocess.run(["git", "-C", "/workspace/flash-attention", "diff", "--stat", "--",
                    "flash_attn/cute/flash_bwd_sm100.py"], capture_output=True, text=True)
print("git diff on kernel:", d.stdout.strip() or "(clean)")
