# Optimization Diaries #1 — hdim-64 FA4 backward without CTA-wide barriers

Source for the blog post and everything needed to regenerate its numbers.

- `blog_hd64_bwd.md` — the post.
- `blog_tables.md` — result tables (Table 1, hdim 128, is still unmeasured; see `MEASUREMENT_SPEC_blog.md`).
- `data/bench_sustained_run{1,2}.json` — sustained-load benchmark, B200, 2026-09-01, commit b32fcc60. The post uses run 1.
- `bench_hd64_sustained.py` — the benchmark that produced the data (copy of `agent_space/bench_hd64_sustained.py`).
- `render_blog_tables.py` / `render_blog_figures.py` — regenerate `blog_tables.md` and `figures/results_*` from the data.
- `render_tmem_figs.py` / `render_loop_figs.py` — schematic figures (TMEM layouts, main-loop timelines).
- `figures/` — rendered SVG/PNG; `figures/manim/` holds the manim versions of the TMEM figures.

Regenerate:

```bash
cd blog/hd64_bwd_barriers
python render_blog_tables.py > blog_tables.md
python render_blog_figures.py
```
