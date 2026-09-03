# Optimization Diaries #1 — hdim-64 FA4 backward without compute-wide barriers

Source for the blog post and everything needed to regenerate its numbers.

- `blog_hd64_bwd.md` — the post.
- `blog_tables.md` — result tables (all four measured).
- `data/bench_sustained_run{1,2}.json` — hdim-64 sustained-load benchmark, all five arms.
  Taken after the deterministic-causal default flipped to `split_P_dS=True`, so the
  `default` arm is the shipped policy.
- `data/bench_hd128_run{1,2}.json` — hdim-128 baseline, for Table 1.
- `data/bench_2x2_run{1,2}.json` — the 124-configuration sweep quoted in Results
  (`agent_space/bench_hd64_2x2.py --sweep all --rounds 5`); summarise with
  `agent_space/artifacts/remeasure_2026-09-03/sweep_summary.py`.
  All four: B200, 2026-09-03, kernel of commit b32fcc60; driver 595.71.05, torch
  2.13.0+cu130, nvidia-cutlass-dsl 4.6.2, quack-kernels 0.6.4. The post uses run 1.
- `bench_hd64_sustained.py` — the benchmark that produced the hdim-64 data (copy of
  `agent_space/bench_hd64_sustained.py`).
- `bench_hd128_sustained.py` — the same benchmark at `D = 128` for Table 1.
- `render_blog_tables.py` / `render_blog_figures.py` — regenerate `blog_tables.md` and `figures/results_*` from the data.
- `render_tmem_figs.py` / `render_loop_figs.py` — schematic figures (TMEM layouts).
- `render_trace_figs.py` — measured main-loop timelines (`figures/trace_*`) from the in-kernel
  traces in `data/trace/` (captured 2026-09-03 with the `trace=True` kernel build on branch
  `hd64-bwd-iket-trace`, commit f1354aa1, which also emits an event at each alias guard so
  every compute-wide barrier is drawn; see `AI/IKET_TRACE.md` there).
- `figures/` — rendered SVG/PNG; `figures/manim/` holds the manim versions of the TMEM figures.

Regenerate:

```bash
cd blog/hd64_bwd_barriers
python render_blog_tables.py > blog_tables.md
python render_blog_figures.py
```

Re-measure (one GPU, sequential — see
`agent_space/artifacts/remeasure_2026-09-03/run_remeasure.sh`):

```bash
cd /tmp    # never the repo root: FA2 shadows flash_attn.cute
BENCH_OUT=.../bench_hd128_run1.json python .../bench_hd128_sustained.py baseline
BENCH_OUT=.../bench_sustained_run1.json python .../bench_hd64_sustained.py all
```
