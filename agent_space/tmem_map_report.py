"""Traced TMEM column map + P/dS TMEM operand extents for the SM100 backward.

Runs the real _setup_attributes/_get_tiled_mma/_setup_smem_layout inside a
@cute.jit trace (host-side construction needs an MLIR context), then prints the
column intervals of every TMEM region and flags a dQ-vs-P collision.

P is the A operand of dV = P.T @ dO, held in TMEM as bf16 with K = tile_m
elements per row -> tile_m/2 32-bit TMEM columns starting at tmem_P_offset.
"""
import cutlass
import cutlass.cute as cute
from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100


def cols_of(layout, dtype_bits):
    n = cute.size(layout.outer) if hasattr(layout, "outer") else cute.size(layout)
    return n * dtype_bits // 8 // 128 // 4


@cute.jit
def report(name: cutlass.Constexpr, hdim: cutlass.Constexpr, twocta: cutlass.Constexpr,
           qhead_per_kvhead: cutlass.Constexpr):
    k = FlashAttentionBackwardSm100(
        head_dim=hdim, head_dim_v=hdim, is_causal=False,
        qhead_per_kvhead=qhead_per_kvhead,
        cluster_size=2 if twocta else 1, use_2cta_instrs=twocta)
    for a in ("q_dtype", "k_dtype", "v_dtype", "do_dtype", "ds_dtype"):
        setattr(k, a, cutlass.BFloat16)
    k.dKV_postprocess = k.qhead_per_kvhead > 1
    # dK/dV are fp32 accumulators exactly when dKV_postprocess (GQA/MQA), else input dtype
    dkv_dt = cutlass.Float32 if k.dKV_postprocess else cutlass.BFloat16
    k.dk_dtype = dkv_dt
    k.dv_dtype = dkv_dt
    k._setup_attributes()
    (k.tiled_mma_S, k.tiled_mma_dP, k.tiled_mma_dK, k.tiled_mma_dV,
     k.tiled_mma_dQ) = k._get_tiled_mma()
    k._setup_smem_layout()
    # ground truth: the TMEM accumulator fragment for each MMA, per CTA
    for nm2, mma, tiler in (("S ", k.tiled_mma_S, k.mma_tiler_kq),
                            ("dV", k.tiled_mma_dV, k.mma_tiler_pdo),
                            ("dP", k.tiled_mma_dP, k.mma_tiler_vdo),
                            ("dK", k.tiled_mma_dK, k.mma_tiler_dsq),
                            ("dQ", k.tiled_mma_dQ, k.mma_tiler_dsk)):
        thr = mma.get_slice(0)
        shp = thr.partition_shape_C(tiler[:2])
        frag = thr.make_fragment_C(shp)
        print(f"   acc {nm2}: tiler={tiler} partition_shape_C={shp} frag_layout={frag.layout}")
    tm = k.tile_m
    P_cols = cols_of(k.tP_layout, 16)
    dS_cols = cols_of(k.tdS_layout, 16)
    dq_w = k.tile_hdim // k.cta_group_size
    print(f"== {name} (tile_m={tm} tile_n={k.tile_n} cta_group={k.cta_group_size} "
          f"qhead_per_kvhead={qhead_per_kvhead}) ==")
    print(f"   S  [{k.tmem_S_offset:4d}, {k.tmem_S_offset + tm:4d})  fp32, tile_m cols")
    print(f"   P  [{k.tmem_P_offset:4d}, {k.tmem_P_offset + P_cols:4d})  bf16 A-operand, {P_cols} cols")
    print(f"   dV [{k.tmem_dV_offset:4d}, {k.tmem_dV_offset + k.tile_hdimv:4d})")
    print(f"   dP [{k.tmem_dP_offset:4d}, {k.tmem_dP_offset + tm:4d})")
    print(f"   dS [{k.tmem_dS_offset:4d}, {k.tmem_dS_offset + dS_cols:4d})  {dS_cols} cols")
    print(f"   dK [{k.tmem_dK_offset:4d}, {k.tmem_dK_offset + k.tile_hdim:4d})")
    print(f"   dQ [{k.tmem_dQ_offset:4d}, {k.tmem_dQ_offset + dq_w:4d})  width={dq_w}")
    ov = max(0, min(k.tmem_dQ_offset + dq_w, k.tmem_P_offset + P_cols)
             - max(k.tmem_dQ_offset, k.tmem_P_offset))
    print(f"   >>> dQ n P overlap = {ov} cols  {'*** COLLISION ***' if ov > 0 else 'ok'}")
    end = max(k.tmem_S_offset + tm, k.tmem_dK_offset + k.tile_hdim, k.tmem_dQ_offset + dq_w)
    print(f"   tmem end = {end} / {k.tmem_alloc_cols}")


for nm, hd, tc, qk in (("hdim64  2CTA", 64, True, 1),
                       ("hdim128 2CTA", 128, True, 1),
                       ("hdim64  1CTA", 64, False, 1),
                       ("hdim192 2CTA", 192, True, 1)):
    try:
        cute.compile(report, nm, hd, tc, qk)
    except Exception as e:
        print(f"== {nm} == FAILED: {type(e).__name__}: {e}")
