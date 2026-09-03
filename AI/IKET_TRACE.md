# In-kernel timeline tracing ("iket trace")

Use this when the question is **when** a warp did something relative to another warp
inside a single kernel launch: whether a UMMA issue really overlaps a softmax, whether
warps that used to meet at a barrier now slip apart, whether a pipeline stage is
starved. `ncu` counters are denied in this container and `nsys` only resolves whole
kernel launches, so neither can answer a question about intra-kernel warp phasing.

The kernel answers it itself: each traced site stores one `clock64()` sample into a
fixed per-`(cta, warp, iter, event)` slot of a gmem buffer.

## Parts

| file | role |
|---|---|
| `flash_attn/cute/trace.py` | buffer geometry, event ids, device `emit` helpers |
| `agent_space/trace/run_trace.py` | capture: runs an arm, returns decoded JSON |
| `agent_space/trace/analyze_trace.py` | the overlap questions, as numbers |
| `agent_space/trace/build_lanes.py` | raw events -> per-lane spans |
| `agent_space/trace/render_trace.py` | spans -> a self-contained HTML timeline |
| `agent_space/trace/export_perfetto.py` | spans -> Chrome Trace JSON for the Perfetto UI |
| `agent_space/trace/validate_trace.py` | correctness + perturbation gates |

## Capture

```bash
cd /tmp && CUDA_VISIBLE_DEVICES=0 /root/.venv/bin/python3 \
  /root/repos/flash-attention/agent_space/trace/run_trace.py \
  --arms baseline,dealias,warpsync,both \
  --out /root/repos/flash-attention/agent_space/trace/out

cd /root/repos/flash-attention
/root/.venv/bin/python3 agent_space/trace/analyze_trace.py agent_space/trace/out/trace_*.json
/root/.venv/bin/python3 agent_space/trace/render_trace.py \
  agent_space/trace/out agent_space/trace/iket_trace.html
/root/.venv/bin/python3 agent_space/trace/export_perfetto.py agent_space/trace/out
```

## Viewing in Perfetto

`export_perfetto.py` writes Chrome Trace Event JSON into
`agent_space/trace/out/perfetto/`. Open a file at <https://ui.perfetto.dev> with
*Open trace file*; the UI parses it locally in the browser and uploads nothing.

| file | contents |
|---|---|
| `iket_<arm>.json` | every traced CTA of one arm, on one common time axis |
| `iket_arms.json` | CTA 0 of all four arms stacked, each rebased to its own start |

`iket_arms.json` is the one to open first: the four arms become four process groups,
so `neither` and `both` sit directly above each other on a shared ruler.

Mapping onto Perfetto's model:

- **process** = one CTA (named with its `n_block` and the SM it landed on),
- **thread** = one warp, sorted so the MMA warp is the top track and the eight compute
  warps follow in order,
- **slice** (`ph:"X"`) = a phase: `softmax`, `dS`, `load S`, `signal P`, or a `wait *`,
  coloured so work is green and waiting is grey,
- **instant** (`ph:"i"`) = a UMMA issue on the MMA lane; the QK instants are named
  `QK -> tile N` after the tile they produce,
- **flow** (`ph:"s"`/`"f"`) = an arrow from each QK to the moment the compute warps
  observe S for that tile. This is the causal edge `dealias_P_dS` moves: with neither
  knob the arrow leaves *after* the previous tile's softmax has finished, with the knob
  it leaves from inside it.

**Time base.** `clock64()` is SM-local, so raw cycles from two CTAs are not on the same
axis. Each CTA's `(clock64, %globaltimer)` entry pair supplies the affine map:

```
ns(event) = (gt_entry[cta] - gt_ref) + (clk(event) - clk_entry[cta]) / ghz[cta]
```

That the calibration works is checkable in the output: the 8 CTAs of one arm start
within 0.08-0.15 us of each other rather than all at exactly 0, which is what you would
see if the offsets were being ignored. Pass `--time cycles` to put raw cycles on the
ruler instead (labelled as nanoseconds -- the unit lies, the numbers are cycles). Either
way every slice carries `cycles`, `start_cycle` and `end_cycle` in `args`, so the detail
pane always shows the exact untransformed values.

**Reading it.** Pin the MMA track, select a `softmax` slice, and look at where the
`QK -> tile N+1` instant sits. Marquee-select across the eight compute tracks to read
the warp slip directly as the spread of `softmax` end times.

## Design notes, and why each choice was forced

**Fixed slots, no atomics.** The slot index is computed from `(cta, warp, iter, event)`,
so warps never contend for a cursor and a traced site costs one SR read plus one 8-byte
store. Measured cost is **30-50 cycles per stamp**.

**`clock64()`, not `%globaltimer`.** `%globaltimer` is chip-wide (identical across CTAs,
verified) but ticks at **32 ns** granularity, which is coarser than the phases being
measured. `clock64()` is an SM-local cycle counter, so its samples are comparable only
within a CTA -- sufficient here, since a CTA's MMA warp and its compute warps share an
SM. Each CTA additionally writes a `(clock64, %globaltimer)` pair at entry and at exit,
which gives the decoder an affine map onto a common ns axis and, as a by-product, the
clock rate (~1.87 GHz on this B200).

**Off by default, and in the compile key.** `trace=True` is a ctor arg on
`FlashAttentionBackwardSm100` and is part of the JIT compile key, so a traced and an
untraced build never share a cubin, and with tracing off every `emit` is a `const_expr`
no-op.

**One tile per CTA.** Slots are keyed by `blockIdx.x`, so a CTA that processes several
tiles would overwrite its own slots. Trace shapes where the scheduler hands each CTA one
tile; the per-CTA header records `n_block`, `head`, `batch` and the trip count so the
decoder can check that assumption instead of assuming it.

## Alias-guard events (added after the first capture)

`CMP_ALIAS_P`, `CMP_ALIAS_DS0`, `CMP_ALIAS_DS1` are emitted by each compute warp just
before it arrives at an alias guard, so `max` over the eight warps is when that barrier
opens. They fire only on the aliased layout (`split_P_dS=False`). The blog renderer
(`blog/hd64_bwd_barriers/render_trace_figs.py` on `hd64-bwd-split-tmem-audit`) draws one
dashed line per compute-wide barrier from these plus `CMP_S_LOADED`, `CMP_SOFTMAX_END` and
`CMP_DS_END`, and skips any event absent from a capture. To regenerate the blog figures:

```bash
python agent_space/trace/run_trace.py            # recapture the four arms into agent_space/trace/out/
cp agent_space/trace/out/trace_*.json <audit-branch>/blog/hd64_bwd_barriers/data/trace/
```

## Adding an event

1. Add the id to `trace.py` in the range for the warp role that emits it (the decoder
   reads a slot without knowing which warp wrote it, so the ranges must stay disjoint),
   and give it a name in `EVENT_NAMES`.
2. Call `tracing.emit(mTrace, trace_slot, warp_idx, iter_idx, tracing.<ID>)` at the
   site, wrapped in `if const_expr(self.trace):`.
3. **Watch the indent.** Inserting a guard at the wrong indent silently closes an
   enclosing `if const_expr(...)` block and moves real work out of its arm. This
   happened once and showed up as `'NoneType' object has no attribute
   'consumer_release'` -- `pipeline_P` is `None` when `split_P_dS` is off, and the emit
   had lifted the `pipeline_P` calls out of their `const_expr` guard. Always re-read the
   patched region.
4. Re-run `validate_trace.py` (below) before trusting any number.

## Gates -- run these before believing a trace

`agent_space/trace/validate_trace.py` checks the two things that make a trace worthless
if they fail:

- **Did the instrumentation change behaviour?** Gradients from a traced build must match
  an untraced build to within the kernel's own run-to-run nondeterminism. Measured:
  traced-vs-untraced `3.8e-6`, against an untraced run-to-run spread of `1.22e-4` (the
  dQ atomics do not accumulate in a fixed order). If the traced delta ever exceeds the
  untraced spread, an emit has moved a barrier or a commit.
- **Did the untraced path regress?** `bash agent_space/grid.sh grid_c1 compile && bash
  agent_space/grid.sh grid_c1 exec` -- the hdim-64 1-CTA grid, i.e. the path carrying the
  emits. Result: **478 passed, 2 failed, 288 skipped**, and the two failures are
  byte-identical to the pre-existing pair recorded in `agent_space/perf/correctness_gate.log`
  (`1024-1024-64 + causal + learnable_sink + mqa`, both deterministic settings), which fail
  on `main` as well. A static check backs this up: strip every `if const_expr(self.trace):`
  block from the patched kernel and diff against `63a57fc` -- the residue is 15 lines, all
  comments or blank lines, no executable statement.
- **How much does tracing distort timing?** 4.5-14.2% of main-kernel time on the small
  capture shape, and unevenly across arms. **Trip lengths read off a trace are not
  speedup numbers** -- they are for reading mechanism. Speedups come from the
  uninstrumented benchmark on realistic shapes (`agent_space/perf/bench_4arm.py`).

## What it showed for the hdim-64 backward

Both overlaps that `dealias_P_dS` and `warp_sync` were supposed to create are directly
visible, and the ablation separates them cleanly (b1 h1 s1024 d64 bf16, 8 CTAs, 56
trips):

| optimizations | QK inside softmax | QK issue position | warp slip | trip |
|---|--:|--:|--:|--:|
| neither | 0/56 | 1.63 | 73 cyc | 3783 cyc |
| dealias only | 56/56 | 0.62 | 452 cyc | 3680 cyc |
| warp_sync only | 0/56 | 1.62 | 68 cyc | 3736 cyc |
| both | 56/56 | 0.79 | 1032 cyc | 3088 cyc |

*QK issue position* is where `QK_{t+1}` falls on softmax_t's own span (0 = its start,
1 = its end). *Warp slip* is the spread of softmax-end across the 8 compute warps.

Reading:

- **The QK/softmax overlap is created by dealiasing, not by signalling.** `warp_sync`
  alone leaves the QK issuing 62% of a softmax-length *after* the softmax ended, exactly
  as with neither knob -- the gate is the P-over-S TMEM alias, not the barrier.
- **The warp slip needs both.** `warp_sync` alone moves it 68 vs 73 cycles, i.e. not at
  all, because on the aliased layout the two cross-warp alias guards inside the
  softmax/dS loops stay CTA-wide and re-lock-step the warps. This is the trace-level
  confirmation of the ablation reading in
  `agent_space/lecture_hd64_bwd_optimizations.md` §5: dealiasing's value is that it
  makes the per-warp signalling complete.
