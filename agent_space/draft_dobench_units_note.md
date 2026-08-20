Subject: Possible units bug in benchmarks/benchmark_attn.py — sanity check before we raise it upstream?

While benchmarking our hdim-64 backward PR we hit something in the flash-attention
benchmark harness that looks like a units mismatch. We want a second pair of eyes
before saying anything upstream, in case we're misreading the intent.

The apparent mismatch. benchmark_attn.py documents its timing flags as iteration
counts:

    parser.add_argument('--warmup', type=int, default=5,
                        help='Warmup iterations (default: 5)')
    parser.add_argument('--rep', type=int, default=10,
                        help='Repetitions per benchmark (default: 10)')

but passes them straight into triton.testing.do_bench(fn, warmup=warmup, rep=rep),
whose parameters are — per its docstring and source — milliseconds of wall time,
converted internally:

    n_warmup = max(1, int(warmup / estimate_ms))
    n_repeat = max(1, int(rep / estimate_ms))

If that reading is right, then on any kernel slower than ~1 ms the defaults give
roughly 1 warmup iteration and 1 timed iteration, not 5 and 10.

Evidence 1 — call counting. We wrapped a GPU sleep of measured duration (6.93 ms)
in a counter and ran do_bench at three settings (triton 3.7.1):

    warmup, rep   observed calls   ms-semantics predicts   iterations-semantics predicts
    5, 10         8                8                       21
    25, 100       23               23                      131
    200, 400      91               91                      606

Exact match with the milliseconds model at every setting. (The 8 calls decompose as
1 initial + 5 estimation-loop + 1 warmup + 1 timed.)

Evidence 2 — it can matter, at least on our machine. Beyond being a single-sample
measurement, the one timed iteration runs early in the GPU's activity, and on our
(unlocked-clock, power-capped) B200 that measurably biases A/B ratios: kernels that
are more compute-dense benefit more from boost-window clocks than stall-bound
baselines do. On our kernel pair, the same config grid reads +11.3% mean at the
script defaults vs +8.5% with wide windows (warmup=200, rep=400), and up to 1.17x
vs 1.10x on individual cells. Big caveat: this second effect is machine-dependent
and should be much smaller on locked-clock setups — the units mismatch is the solid
part, the bias magnitude is "measured once, here."

What we might be missing: maybe the low defaults are deliberate for fast relative
sweeps over big grids, and the help text is just stale; maybe everyone doing
careful perf work already bypasses this (the merged perf PRs we looked at each used
custom timing — locked clocks, "median of 300 iters"); or maybe there's a triton
version where these were iteration counts and the script predates the change. If
anyone knows the history here, please say so.

If it's confirmed, the fix seems small: correct the help text to say milliseconds
and raise the defaults (e.g. 100/500), or convert the flags to true iteration
counts. Repro for both pieces of evidence: agent_space/artifacts/dobench_check.py
(call counting) and agent_space/bench_report_hd64_2x2.md appendix (regime
comparison), branch hd64-bwd-split-tmem-audit.

Does this hold up, or are we misunderstanding something about how the harness is
meant to be used?
