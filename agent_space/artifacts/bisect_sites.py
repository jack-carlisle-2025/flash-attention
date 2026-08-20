"""Which of the four compute-barrier sites is load-bearing on the ALIASED layout?

split_P_dS=False (P aliases S, dS aliases dP), warp_sync=True, but only the sites in
FA_WARPSYNC_SITES actually use sync_warp; the rest keep the CTA-wide barrier.
Reports OK / WRONG (bit mismatch vs all-barriers reference) / HANG.
"""
import sys, torch
from flash_attn.cute.interface import flash_attn_func, _flash_attn_bwd
import os
s = int(os.environ.get('BS_S',1024)); b = int(os.environ.get('BS_B',2)); h = int(os.environ.get('BS_H',8))
g = torch.Generator(device="cuda").manual_seed(11)
mk = lambda *sh: torch.randn(*sh, device="cuda", dtype=torch.bfloat16, generator=g)
q,k,v,do_ = mk(b,s,h,64), mk(b,s,h,64), mk(b,s,h,64), mk(b,s,h,64)
out,lse,*_ = flash_attn_func(q,k,v,return_lse=True)
gr = _flash_attn_bwd(q,k,v,out,do_,lse,deterministic=True,
                     split_P_dS=False, warp_sync=True)[:3]
torch.cuda.synchronize()
torch.save([t.cpu() for t in gr], sys.argv[1])
print("RAN_OK")
