# REPORT — iteration 0, phase DESIGN

Working tree: `/root/repos/flash-attention` (symlink → `/workspace/flash-attention`),
branch `2cta-hdim64-bwd`, one commit `f0b1861`.

## Status
DONE

---

## Per-step results

### Step 1 — Branch + fact re-verification

```
$ git checkout -b 2cta-hdim64-bwd && git branch --show-current
2cta-hdim64-bwd
```
Wrote `agent_space/audit_raw.txt` (162 lines): 28 `tile_hdim` comparison sites,
93 `use_2cta_instrs`/`cta_group_size` sites, and `interface.py:1941-1966`.

All starting facts in the task spec re-verified at HEAD. **One correction:** the
spec says the gate is at `interface.py:1948`; it is at **1948–1952** and the
audit found the site list is slightly different from the spec's — see
Observations.

### Step 2 — Force-ON mechanism (plumbing only)

Files changed: `flash_attn/cute/utils.py` (+9), `flash_attn/cute/interface.py` (+9/−1).

- `utils.py`: `_fa_force_bwd_2cta_hdim64 = os.environ.get("FA_BWD_2CTA_HDIM64","0")=="1"`
  + `_get_force_bwd_2cta_hdim64()`, mirroring `_fa_disable_2cta_enabled` /
  `_get_disable_2cta_default`.
- `interface.py` SM100 bwd gate: `(head_dim >= 128 or force_2cta_hdim64)` where
  `force_2cta_hdim64 = utils._get_force_bwd_2cta_hdim64() and head_dim == 64 and head_dim_v == 64`;
  `requested_disable_2cta` precedence and the `block_sparse_bwd_supports_2cta`
  conjunct preserved, with a justification comment.

Verification:
```
$ cd /tmp && /root/.venv/bin/python3 -c "import flash_attn.cute.utils as u; print('knob', u._get_force_bwd_2cta_hdim64())"
knob False
$ cd /tmp && FA_BWD_2CTA_HDIM64=1 /root/.venv/bin/python3 -c "import flash_attn.cute.utils as u; print('knob ON ->', u._get_force_bwd_2cta_hdim64())"
knob ON -> True
$ git diff -- flash_attn/cute/flash_bwd_sm100.py | wc -l    # at that point
0
```

### Step 3 — Baseline probe (evidence only)

Scripts: `agent_space/probe_2cta_hdim64.py` (MHA), `agent_space/probe_2cta_hdim64_gqa.py`
(added, see Deviations). Full transcript in `agent_space/probe_log.md`.

**(a) knob OFF, 1-CTA baseline — PASS (exit 0):**
```
knob FA_BWD_2CTA_HDIM64=0 -> _get_force_bwd_2cta_hdim64()=False
config: b=1 s=256 h=1 d=64 causal=False dtype=torch.bfloat16
fwd done, max|out-ref| = 0.0013889074325561523
bwd done
  max|dq - ref| = 0.003906 (ref absmax 0.7969)
  max|dk - ref| = 0.003906 (ref absmax 0.7617)
  max|dv - ref| = 0.003906 (ref absmax 0.6406)
PROBE COMPLETE
```

**(b) `FA_BWD_2CTA_HDIM64=1` — HANG, `timeout 300` killed it (exit 124):**
```
knob FA_BWD_2CTA_HDIM64=1 -> _get_force_bwd_2cta_hdim64()=True
config: b=1 s=256 h=1 d=64 causal=False dtype=torch.bfloat16
launching flash_attn_func fwd...
fwd done, max|out-ref| = 0.0013889074325561523
launching backward...
                       <- nothing further; process killed at 300 s
```
No trace/compile error, no assert, no smem diagnostic → the hdim64 2-CTA kernel
**compiles and launches**, then deadlocks. Forward output is bit-identical to (a),
confirming the knob touches only the backward gate.

**(c) same under memcheck — also hangs (exit 124), zero device errors:**
```
$ grep -o "Program hit [A-Za-z_]*" agent_space/probe_on_memcheck.log | sort | uniq -c
     13 Program hit CUDA_ERROR_INVALID_VALUE
```
All 13 are the benign host-side `cuGetProcAddress_v2` shim noise (they also appear
before the backward is reached). Zero `Invalid __global__`/`__shared__`/misaligned
reports → not an addressing or sizing fault. Pure synchronization deadlock.

**(d) EXTRA — GQA probe, fails at trace time (exit 1):**
```
  File ".../flash_bwd_sm100.py", line 764, in __call__
    assert sdV_bytes <= sV_bytes, "sdV doesn't fit in sV storage allocation (2-CTA)"
AssertionError: sdV doesn't fit in sV storage allocation (2-CTA)
```

### Step 4 — Audit + feasibility arithmetic

`agent_space/2cta_hdim64_design.md` (467 lines). Contains:

- **§3.1** a row per `tile_hdim` comparison site (28 sites) with verdict.
- **§3.2** a row per 2-CTA-only site without an hdim guard (incl. the
  plan-flagged `sdS_xchg` sizing, `num_unroll_groups=2` at l.2364, the reduce
  stage split at l.3591–3599, and `interface.py:2024`).
- **§2** six arithmetic derivations, all **measured** by instantiating the class
  and calling `_setup_attributes()`/`_get_tiled_mma()`/`_setup_smem_layout()`
  inside a `@cute.jit` trace (`/tmp/smem_calc2.py`, `/tmp/tx_calc.py`).

Key measured numbers (hdim64/2-CTA unless noted):

| quantity | value | budget |
|---|---|---|
| TMEM: S/P `[0,128)`, dV `[128,192)`, dP/dS `[192,320)`, **dQ `[32,64)` ⊂ S**, dK `[320,384)` | end **384** | ≤ 512 ✓ |
| smem total | **145.00 KB** (hdim128 2-CTA: 225.00; hdim64 1-CTA: 145.50) | ≤ 227 KB ✓ |
| tx: Q/dO 16384, K/V 32768, dQ 4096, dS 32768, sdS_xchg 16384 | `cosize(sdS_xchg)×2 = 16384` matches `dS/2` exactly | ✓ |
| dQ divisibility | `32 % 8 = 0`, `32 % 16 = 0`; `t2r_stage//cg = 2//2 = 1` | ✓ |
| epilogue | `sdK_epi_tile = (128,32)`, `num_epi_stages = 1` | ✓ |
| registers | `136 + 2×136 + max(104,104) = 512` | ≤ 512 ✓ |

Verbatim trace output for hdim64/2-CTA:
```
=== hdim=64 2cta=True det=False gqa=1 ===
  Q_stage=1 dO_stage=1 sdQaccum_stage=4 dQ_reduce_ncol=8 ncol_t2r=32
  dQaccum_reduce_stage=8 t2r=2 per-cta=4
  epi: sdK_epi_tile=(128, 32) num_epi_stages=1 ... dK_reduce_ncol=32
  mma_tilers: kq=(256, 128, 64) vdo=(256, 128, 64) pdo=(256, 64, 128) dsq=(256, 64, 128) dsk=(128, 64, 256)
  TMEM: S=0 dV=128 dP/dS=192 dQ=32 dK=320 (+64) -> end=384
  regs: reduce=136 compute=136x2 load=104 mma=104 sum=512
  ... TOTAL(no alias)    145.00 KB
```

**Two MUST-CHANGEs identified:**

1. **`pipeline_dS` commit accounting (the hang).** `pipeline_dS.producer_commit`
   doubles as the "S has been drained from TMEM" signal wherever dQ TMEM overlaps
   S — enabled at l.3145 by `use_2cta_instrs and tile_hdim <= 128`. The two
   companion guards use `== 128` instead: l.3351 (in-loop commit, must be *off*)
   and l.3379 (post-loop final commit, must be *on*). For `N` mainloop
   iterations on a 1-stage pipeline:

   | | acquires | l.3145 | l.3351 | l.3379 | commits | MMA waits |
   |---|---|---|---|---|---|---|
   | hdim128 2-CTA | N | N−1 | 0 | 1 | **N** | N |
   | hdim64 2-CTA (today) | N | N−1 | **N** | **0** | **2N−1** | N |

   Fix: `== 128` → `<= 128` at both sites (2-token diff).
   **Falsifiable prediction recorded** (design doc §3.3): after that change alone
   the step-3 probe completes and reports the same 0.003906 error level as the
   1-CTA baseline; if it still hangs, the S↔dQ cycle is not the (only) defect and
   the next move is `AI/DEBUG_2CTA.md` step 2, not more `const_expr` patching.

2. **GQA/MQA smem aliasing (found by arithmetic, confirmed by traceback).**
   With `qhead_per_kvhead > 1`, `dKV_postprocess` forces fp32 dK/dV, so
   `sdK_layout = (tile_n × dK_reduce_ncol, 2)` = 32768 B **independent of hdim**;
   the 2-CTA branch aliases it onto `sK` = `tile_n × tile_hdim × 2` = 32768 B at
   hdim128 (exact fit) but only 16384 B at hdim64. Two candidate fixes with
   costed arithmetic are in design doc §3.4 (recommended: size the 2-CTA
   `sK`/`sV` MemRanges as `max(...)` like the 1-CTA `sQ_alloc_bytes` pattern →
   177 KB ≤ 227 KB, zero change at hdim128).

Everything else is **OK** or **VERIFY-IN-BUILD** (block-sparse group arithmetic,
`num_unroll_groups`, the varlen non-TMA `epilogue_dKV`). No new role, pipeline,
TMEM-map, tiler, register-split or tx-count change is required.

### Step 5 — Design block + harness spec + commit

Design block appended as `flash_bwd_sm100.py:2-81`, **comment-only**:
```
$ git diff main..HEAD -- flash_attn/cute/flash_bwd_sm100.py | grep -E "^[+-]" | grep -vE "^(\+\+\+|---)" | grep -vE "^\+\s*#"
+           <- a single blank line, nothing else
```
(0 removed lines, 0 added non-comment/non-blank lines.)

Harness spec: design doc §6 — two-pass fake-tensor flow, 7 required grids
(G1 feature · G2 non-divisible seqlens · G3 varlen · G4 hdim64 knob-off ·
G5 hdim128/192/256 default · G6 block-sparse/mask-mod/score-mod · G7
deterministic), memcheck+racecheck commands with the §6.3 caveat, and the
`benchmark.py` bwd sweep for PERF — all with the measured cwd/test-id caveats
below.

Commit:
```
$ git log --oneline -1
f0b1861 bwd sm100: 2CTA design block + hdim64 opt-in knob (FA_BWD_2CTA_HDIM64), design-phase audit
 agent_space/2cta_hdim64_design.md    | 467 +++
 agent_space/audit_raw.txt            | 162 +++
 agent_space/probe_2cta_hdim64.py     |  63 +++
 agent_space/probe_2cta_hdim64_gqa.py |  26 ++
 agent_space/probe_gqa_on.log         |  31 +++
 agent_space/probe_log.md             | 108 ++++
 agent_space/probe_off.log            |  14 ++
 agent_space/probe_on.log             |   9 +
 agent_space/probe_on_memcheck.log    | 413 +++
 flash_attn/cute/flash_bwd_sm100.py   |  80 ++++
 flash_attn/cute/interface.py         |   9 +-
 flash_attn/cute/utils.py             |   9 +
 12 files changed, 1390 insertions(+), 1 deletion(-)
```

### Extra verification — no-regression proof for the plumbing (knob unset)

```
$ cd /tmp && CUDA_VISIBLE_DEVICES=0 /root/.venv/bin/python3 -m pytest -q \
    /workspace/flash-attention/tests/cute/test_flash_attn.py \
    -k "test_flash_attn_output and (256-256-64- or 203-203-64-)"
120 passed, 72 skipped, 415626 deselected, 4656 warnings in 819.13s (0:13:39)
```
(These parametrizations include the backward — the collected ids cover
mha/mqa/gqa × causal × deterministic × both dtypes at d=64.)

Lint: `ruff check` reports exactly one error (`F541` at `interface.py:2692`),
which is **pre-existing on `main`** — verified by running ruff on
`git show main:flash_attn/cute/interface.py`.

---

## Evidence — commands for the judge to re-run

| # | command | expected |
|---|---|---|
| E1 | `git -C /root/repos/flash-attention branch --show-current` | `2cta-hdim64-bwd` |
| E2 | `git -C /root/repos/flash-attention diff main..HEAD -- flash_attn/cute/flash_bwd_sm100.py \| grep -E "^[+-]" \| grep -vE "^(\+\+\+\|---)" \| grep -vE "^\+\s*#"` | one blank `+` line only |
| E3 | `cd /tmp && FA_BWD_2CTA_HDIM64=1 /root/.venv/bin/python3 -c "import flash_attn.cute.utils as u; print(u._get_force_bwd_2cta_hdim64())"` | `True` (and `False` unset) |
| E4 | `cd /tmp && CUDA_VISIBLE_DEVICES=0 timeout 600 /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py` | exit 0, dq/dk/dv err 0.003906 |
| E5 | `cd /tmp && CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 300 /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64.py` | **exit 124** (hang) — the recorded baseline failure |
| E6 | `cd /tmp && CUDA_VISIBLE_DEVICES=0 FA_BWD_2CTA_HDIM64=1 timeout 240 /root/.venv/bin/python3 /workspace/flash-attention/agent_space/probe_2cta_hdim64_gqa.py` | exit 1, `AssertionError: sdV doesn't fit in sV storage allocation (2-CTA)` |
| E7 | `cd /tmp && CUDA_VISIBLE_DEVICES=0 /root/.venv/bin/python3 -m pytest -q /workspace/flash-attention/tests/cute/test_flash_attn.py -k "test_flash_attn_output and (256-256-64- or 203-203-64-)"` | `120 passed, 72 skipped` (~14 min) |

**Artifacts** (all committed with `git add -f`, since `agent_space/` is in `.gitignore`):
- `agent_space/2cta_hdim64_design.md` — the design deliverable.
- `agent_space/probe_log.md` — probe transcript + conclusion.
- `agent_space/audit_raw.txt` — raw site enumeration.
- `agent_space/probe_off.log`, `probe_on.log`, `probe_on_memcheck.log`, `probe_gqa_on.log`.
- `agent_space/probe_2cta_hdim64.py`, `probe_2cta_hdim64_gqa.py`.
- Arithmetic scripts live at `/tmp/smem_calc2.py`, `/tmp/tx_calc.py` (not committed
  — they are throwaway; their output is quoted in the design doc and above).

No perf work, no ncu, no benchmarking was performed [§1].

---

## Deviations

1. **Added a second probe script** (`agent_space/probe_2cta_hdim64_gqa.py`, GQA
   variant) not in the plan. Reason: the step-4 smem arithmetic predicted a
   host-side assert failure for `qhead_per_kvhead > 1` at hdim64/2-CTA; the plan's
   risk list explicitly asks for a full traceback when a site fails at trace time,
   so I captured one. This is evidence gathering, not a fix.
2. **Probe (b) memcheck run used `timeout 420` and `--launch-timeout 60`** rather
   than the plan's `timeout 300`. Reason: memcheck adds startup overhead and the
   plan's "only if it does not exceed the timeout" is unknowable in advance; the
   longer budget made the "hang, zero device errors" conclusion sound. Result was
   still a timeout (exit 124), which is the recorded evidence.
3. **All commands must be run from a cwd outside the repo.** From
   `/root/repos/flash-attention`, `import flash_attn` resolves to the FA2
   `flash_attn/__init__.py` in the tree and everything (including `pytest`) dies
   with `ModuleNotFoundError: No module named 'flash_attn_2_cuda'`. The plan
   assumed pytest could be run from the repo root. Recorded in design doc §6.
4. **Ran an extra 14-minute pytest slice** (knob unset) beyond the plan, to have a
   real no-regression measurement for the interface/utils plumbing rather than
   only an import smoke test.
5. `git config user.email/user.name` had to be set in the repo to commit.

---

## Observations for the planner

1. **The hang mechanism is fully characterised and the fix is 2 tokens.** The
   `pipeline_dS`-doubles-as-S-drain protocol (design doc §3.3, and now the design
   block in the kernel) is the whole story: hdim64 currently issues `2N−1` commits
   against `N` acquires on a 1-stage pipeline. BUILD should apply *only* the
   l.3351/l.3379 change first and re-run E5 — that single experiment confirms or
   refutes the hypothesis.
2. **There is a second, independent defect the task spec did not anticipate:**
   GQA/MQA at hdim64/2-CTA fails a *host-side* assert before any kernel launch
   (design doc §3.4). Because it is trace-time it will surface immediately in the
   grid; it needs its own fix and its own commit.
3. **hdim64/2-CTA uses only 145 KB of 227 KB smem** vs 225 KB at hdim128, and only
   384 of 512 TMEM columns. `Q_stage = 1` is inherited from the 2-CTA branch, not
   forced by capacity. This is very likely the dominant perf lever for the PERF
   phase — but it is a §4.4 stage-count change with pipeline-phase consequences,
   so it must not be smuggled into BUILD.
4. `dQ_reduce_ncol` at 2-CTA is 8 (non-det), giving a **4 KB** dQ TMA-reduce vs
   16 KB in the 1-CTA hdim64 path, i.e. 4× more `cp.async.bulk` reduce ops for the
   same bytes. If 2-CTA hdim64 measures slower than 1-CTA, this is the first
   mechanism to test (design doc §2(iii)), and it is cheap to sweep because
   `dQ_reduce_ncol ∈ {8, 16, 32}` all satisfy `32 % ncol == 0`.
5. `cluster_reduce_dQ` is hard-`False` (l.259), so `dQ_cluster_full/empty_mbar`
   (`dQaccum_reduce_stage // 2` × 2 Int64s) is dead storage in every config.
   Harmless; noted so it is not mistaken for a live 2-CTA sync edge.
6. `dQaccum_empty_mbar` is initialized *and* used only at `tile_hdim == 192`
   (l.1139 / l.3338 / l.3789) — the guards are consistent, so hdim64 correctly
   never touches an uninitialized mbarrier. This was the second-most likely hang
   candidate and it is **cleared**.
7. **hdim96 must not be added to the gate casually**: l.257 would pass
   (`48 % 8 = 48 % 16 = 0`) but `dQaccum_reduce_stage_t2r // cta_group_size =
   (96//32)//2 = 3//2` is non-integral and would trip the l.3591 assert. Out of
   scope here, recorded in design doc §7.
8. The measured 1-CTA hdim64 error floor is **0.003906** for all three grads at
   b=1,s=256,h=1,bf16 — use that as the pass bar for the post-fix probe.
