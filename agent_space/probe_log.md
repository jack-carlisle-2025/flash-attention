# Baseline probe log — hdim64 backward, 1-CTA vs forced 2-CTA (iteration 0, DESIGN)

Script: `agent_space/probe_2cta_hdim64.py`
Config: bf16, b=1, seqlen_q=seqlen_k=256, h=1 (MHA), d=dv=64, non-causal,
backward via `torch.autograd.grad`, reference = fp32 `scaled_dot_product_attention`.
GPU: device 0 (B200, sm_100a), verified idle before each run
(`nvidia-smi --query-compute-apps` → empty).

All commands were run from `/tmp` (running from the repo root makes `import
flash_attn` resolve to the FA2 `flash_attn/__init__.py`, which raises
`ModuleNotFoundError: No module named 'flash_attn_2_cuda'`; the editable install
maps only `flash_attn.cute`).

---

## (a) knob OFF — 1-CTA baseline. RESULT: PASS

```
cd /tmp && CUDA_VISIBLE_DEVICES=0 timeout 600 /root/.venv/bin/python3 \
    /workspace/flash-attention/agent_space/probe_2cta_hdim64.py
```
exit status 0. Verbatim stdout (UserWarning about `aux_data` elided — it is
emitted on the forward in both runs and is pre-existing):

```
knob FA_BWD_2CTA_HDIM64=0 -> _get_force_bwd_2cta_hdim64()=False
config: b=1 s=256 h=1 d=64 causal=False dtype=torch.bfloat16
launching flash_attn_func fwd...
fwd done, max|out-ref| = 0.0013889074325561523
launching backward...
bwd done
  max|dq - ref| = 0.003906 (ref absmax 0.7969)
  max|dk - ref| = 0.003906 (ref absmax 0.7617)
  max|dv - ref| = 0.003906 (ref absmax 0.6406)
PROBE COMPLETE
```

Artifact: `agent_space/probe_off.log`.

## (b) knob ON — forced 2-CTA at hdim64. RESULT: HANG (timeout-killed)

```
cd /tmp && CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 300 \
    /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py
```
exit status **124** (= `timeout` killed it). Verbatim stdout:

```
knob FA_BWD_2CTA_HDIM64=1 -> _get_force_bwd_2cta_hdim64()=True
config: b=1 s=256 h=1 d=64 causal=False dtype=torch.bfloat16
launching flash_attn_func fwd...
fwd done, max|out-ref| = 0.0013889074325561523
launching backward...
```

Symptom classification:
- **No trace/compile error.** No assertion from `flash_bwd_sm100.py:84`,
  `:90`, `:257`, no smem-overflow diagnostic, no TMA-atom construction error.
  The hdim64 2-CTA kernel **compiles and launches**.
- The forward is byte-identical to the knob-OFF run
  (`max|out-ref| = 0.0013889074325561523` both runs), confirming the knob
  touches only the backward gate.
- Execution never returns from the backward launch → **device-side deadlock**.

Artifact: `agent_space/probe_on.log`.

## (c) knob ON under `compute-sanitizer --tool=memcheck`. RESULT: HANG, zero device errors

```
cd /tmp && CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 420 \
    /usr/local/cuda/bin/compute-sanitizer --tool=memcheck --launch-timeout 60 \
    /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py
```
exit status **124**. Tail of stdout is the same as (b): `launching backward...`
then nothing.

Error census over the sanitizer log:

```
$ grep -o "Program hit [A-Za-z_]*" agent_space/probe_on_memcheck.log | sort | uniq -c
     13 Program hit CUDA_ERROR_INVALID_VALUE
```

All 13 are the benign host-side
`CUDA_ERROR_INVALID_VALUE ... on CUDA API call to cuGetProcAddress_v2`
noise from the cuda-python driver shim (it also appears before the backward is
reached). **Zero `Invalid __global__ read/write`, zero misaligned-address, zero
`Invalid __shared__` reports.**

Artifact: `agent_space/probe_on_memcheck.log`.

---

## Conclusion (evidence only, no fix attempted this iteration)

hdim64 + 2-CTA in the SM100 backward is a **pure synchronization deadlock**, not
an addressing/sizing failure:
- every host-side structural assert passes → the TMEM map, smem budget,
  `dQ_reduce_ncol` divisibility and register split are all *arithmetically*
  admissible at hdim64/2-CTA (independently re-derived in
  `agent_space/2cta_hdim64_design.md`);
- memcheck is clean → no out-of-range TMA descriptor or smem overrun;
- the kernel never retires → a producer/consumer mbarrier edge is
  mis-counted, i.e. `AI/DEBUG_2CTA.md` symptom class "hang".

This is exactly what the `tile_hdim == 128` vs `tile_hdim <= 128` asymmetry at
`flash_bwd_sm100.py:3145 / :3351 / :3379` predicts. See the falsifiable
prediction in `agent_space/2cta_hdim64_design.md` §4.
