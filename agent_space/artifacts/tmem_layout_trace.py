"""Host-side trace: which (lane, col) of the 128x128 S accumulator does each compute
warp read (t2r, Ld32x32b x32) and which (lane, col) of the 64-col P tile does it write
(r2t, St32x32b x16)?  Pure layout algebra, no GPU launch."""
import cutlass, cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
from flash_attn.cute import copy_utils

@cute.jit
def trace():
    ld = cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), cutlass.Float32)
    st = cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), cutlass.Float32)
    tc_ld = copy_utils.make_tmem_copy(ld, 2)
    tc_st = copy_utils.make_tmem_copy(st, 2)
    S = cute.make_identity_tensor(((128, 128), 1, 1))   # (lane, col) of S
    P = cute.make_identity_tensor(((128, 64), 1, 1))    # (lane, col) of P (16-bit packed)
    for t in [0, 32, 64, 96, 128, 160, 192, 224]:
        pS = tc_ld.get_slice(t).partition_S(S)
        pP = tc_st.get_slice(t).partition_D(P)
        cute.printf("tidx {} warp {} wg {}", t, t // 32, t // 128)
        print("  S read  (tidx=%d):" % t, pS)
        print("  P write (tidx=%d):" % t, pP)
trace()
