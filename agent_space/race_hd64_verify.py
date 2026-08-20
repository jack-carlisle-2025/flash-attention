#!/usr/bin/env python
"""Race-verification driver for `split_P_dS` (hd64-bwd-split-tmem).

Three modes, none of which the pytest suite can host itself:

  sanitize   compute-sanitizer under all four tools, run for BOTH values of
             split_P_dS and reported *differentially*. Raw racecheck output on
             this kernel is Tier 3 evidence -- it has known false positives on
             the LSE/dPsum `cp.async.bulk` path (AI/RACECHECK_TMA_HAZARD.md).
             Only a signature that appears with the split path and NOT with the
             baseline is admissible. Note also that racecheck instruments shared
             memory only: it cannot see TMEM (tcgen05.ld/st) conflicts at all,
             which is why the TMEM claims rest on the static region map and the
             bit-exact differential instead.

  mutate     Sabotage controls. Applies N known-bad edits to the kernel and
             re-runs the bit-exact suite against each. This measures the suite's
             sensitivity instead of assuming it: a race suite that has never been
             shown to fail proves nothing. Mutants that are MISSED are reported
             as coverage gaps, not swept up.

  stress     Long soak: RACE_SOAK=1 (20x repeat counts) over the whole dynamic
             suite, re-run for a wall-clock budget.

Usage:
    python agent_space/race_hd64_verify.py sanitize
    python agent_space/race_hd64_verify.py mutate
    python agent_space/race_hd64_verify.py stress --minutes 30
    python agent_space/race_hd64_verify.py all

Must be run from the repo root of the worktree under test. Writes artifacts to
agent_space/artifacts/.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KERNEL = REPO / "flash_attn" / "cute" / "flash_bwd_sm100.py"
TESTS = REPO / "tests" / "cute" / "test_hd64_split_pds_race.py"
WORKLOAD = REPO / "agent_space" / "race_hd64_workload.py"
ARTIFACTS = REPO / "agent_space" / "artifacts"
PY = os.environ.get("RACE_PYTHON", sys.executable)

# Run from a directory that is NOT the repo root: the repo's top-level
# `flash_attn/__init__.py` is FA2 and needs a compiled extension, so it shadows
# the `flash_attn.cute` editable install when cwd == repo root.
RUNDIR = Path(os.environ.get("RACE_RUNDIR", "/tmp")) / "race_hd64_rundir"


def _env():
    e = dict(os.environ)
    # Never let a stale cubin answer for a mutated kernel (AI/DEBUG_METHODOLOGY.md).
    e.pop("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", None)
    e["PYTHONWARNINGS"] = "ignore"
    return e


def run(cmd, timeout=None, **kw):
    RUNDIR.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        cmd, cwd=RUNDIR, env=_env(), capture_output=True, text=True, timeout=timeout, **kw
    )


# ==========================================================================
# sanitize
# ==========================================================================

TOOLS = {
    # tool: extra args
    "racecheck": ["--racecheck-detect-level", "info", "--racecheck-report", "all"],
    "synccheck": [],
    "initcheck": [],
    "memcheck": ["--leak-check", "no"],
}

# A hazard signature must be stable across runs, so it is built from the *source
# locations* of the conflicting accesses, never from the shared-memory address or
# the hazard count (racecheck reports one error per byte, so a single logical
# hazard shows up thousands of times at consecutive addresses).
#
# racecheck block shape:
#   ========= Error: Potential WAR hazard detected at __shared__ 0x1cc00 in block (3,0,0) :
#   =========     Read Thread (287,0,0) at kernel_...+0x5d80 in flash_bwd_sm100.py:3368
#   =========     Write Thread (416,0,0) at kernel_...+0x1a50 in flash_bwd_sm100.py:2190
#
# The other three tools print a one-line error followed by frames; for those the
# signature is the message kind plus the first device frame's file:line.

_HAZARD_RE = re.compile(r"Potential (\w+) hazard detected at __shared__")
_UNINIT_RE = re.compile(r"(Uninitialized \S+ memory read of size \d+ bytes)")
_APIERR_RE = re.compile(r"Program hit (\S+) .*? on CUDA API call to (\S+?)\.")
_AT_SYMBOL_RE = re.compile(r"=========\s+at (?:void )?(\S+?)[\(+<]")
_ACCESS_RE = re.compile(r"(Read|Write) Thread \([\d,]+\) at \S+ in (\S+:\d+)")
_GENERIC_ERR_RE = re.compile(
    r"=========\s+(?:Error:\s+)?(.*?(?:error|hazard|violation)[^:]*)", re.I
)
_FRAME_RE = re.compile(r"=========\s+(?:Read|Write)?\s*\S* at \S+ in (\S+:\d+)")


def _signatures(text):
    """Set of stable hazard signatures. One entry per logical hazard, not per byte."""
    sigs = set()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = _HAZARD_RE.search(line)
        if m:
            kind = m.group(1)
            accesses = {}
            for nxt in lines[i + 1 : i + 6]:
                a = _ACCESS_RE.search(nxt)
                if a:
                    accesses[a.group(1)] = a.group(2)
            if accesses:
                where = " ".join(f"{k}@{v}" for k, v in sorted(accesses.items()))
                sigs.add(f"{kind} hazard: {where}")
            continue
        m = _UNINIT_RE.search(line)
        if m:
            sym = ""
            for nxt in lines[i + 1 : i + 3]:
                a = _AT_SYMBOL_RE.search(nxt)
                if a:
                    sym = a.group(1)
                    break
                f = _FRAME_RE.search(nxt)
                if f:
                    sym = f.group(1)
                    break
            sigs.add(f"{m.group(1)} @ {sym or '<unknown>'}")
            continue
        m = _APIERR_RE.search(line)
        if m:
            sigs.add(f"host API error {m.group(1)} on {m.group(2)}")
            continue
        # Non-racecheck tools.
        if "Error:" in line or "error detected" in line.lower():
            if _HAZARD_RE.search(line):
                continue
            g = _GENERIC_ERR_RE.search(line)
            if not g:
                continue
            kind = g.group(1).strip()[:80]
            loc = ""
            for nxt in lines[i + 1 : i + 4]:
                f = _FRAME_RE.search(nxt)
                if f:
                    loc = f.group(1)
                    break
            sigs.add(f"{kind}{' @ ' + loc if loc else ''}")
    return sigs


def _error_count(text):
    m = re.search(r"RACECHECK SUMMARY: \d+ hazards displayed \((\d+) errors", text)
    if m:
        return int(m.group(1))
    m = re.search(r"ERROR SUMMARY: (\d+) error", text)
    return int(m.group(1)) if m else None


def mode_sanitize(args):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print("compute-sanitizer, differential (split_P_dS=1 vs =0)")
    print("racecheck sees SHARED MEMORY ONLY -- it cannot observe TMEM conflicts.")
    print("=" * 78)
    # Run the forward OUTSIDE the sanitizer and cache its result. The SM100
    # forward trips synccheck ("Barrier error / Divergent thread(s)" at
    # flash_fwd_sm100.py:1420 -- a pre-existing report on both paths, and the
    # expected shape for a warp-specialized kernel whose NamedBarriers cover
    # subsets of the block) and then dies with an unspecified launch failure, so
    # without this the backward under audit never even runs.
    RUNDIR.mkdir(parents=True, exist_ok=True)
    fwd_cache = str(RUNDIR / "fwd_bundle.pt")
    p = run([PY, str(WORKLOAD), "--seqlen", str(args.seqlen), "--save-fwd", fwd_cache],
            timeout=args.timeout)
    if "FORWARD SAVED" not in p.stdout:
        raise SystemExit(f"ABORT: could not cache the forward:\n{p.stdout}\n{p.stderr}")
    print(f"\nforward cached outside the sanitizer -> {fwd_cache}")
    print("each pass below therefore instruments the BACKWARD kernel only.\n")

    verdicts = {}
    for tool, extra in TOOLS.items():
        results = {}
        for split in (0, 1):
            cmd = [
                "compute-sanitizer", f"--tool={tool}", *extra, "--target-processes", "all",
                PY, str(WORKLOAD), "--split", str(split),
                "--iters", str(args.iters), "--seqlen", str(args.seqlen),
                "--load-fwd", fwd_cache,
            ]
            t0 = time.time()
            try:
                p = run(cmd, timeout=args.timeout)
                out = p.stdout + p.stderr
                rc = p.returncode
            except subprocess.TimeoutExpired as e:
                out = (e.stdout or "") + (e.stderr or "") + "\n<TIMEOUT>"
                rc = -9
            dt = time.time() - t0
            path = ARTIFACTS / f"sanitizer_{tool}_split{split}.txt"
            path.write_text(out)
            results[split] = dict(
                sigs=_signatures(out), errors=_error_count(out), rc=rc,
                ok="WORKLOAD OK" in out, secs=dt, path=path,
            )
            print(f"  {tool:<10} split={split}  errors={results[split]['errors']}  "
                  f"rc={rc}  workload_ok={results[split]['ok']}  {dt:.0f}s  -> {path.name}")

        new = results[1]["sigs"] - results[0]["sigs"]
        gone = results[0]["sigs"] - results[1]["sigs"]
        shared = results[0]["sigs"] & results[1]["sigs"]
        # Only signatures inside the kernel under audit can possibly be about
        # this PR. Everything else (PyTorch elementwise kernels from the harness
        # itself, CUDA driver API noise) is reported separately so an empty
        # finding list is visibly empty-because-attributed, not empty-because-unparsed.
        ours = lambda sg: "flash_bwd_sm100" in sg
        verdicts[tool] = {sg for sg in new if ours(sg)}
        print(f"    pre-existing (both paths, inadmissible): {len(shared)}")
        for s in sorted(shared):
            print(f"      = {s}" + ("" if ours(s) else "   [not in the audited kernel]"))
        if gone:
            print(f"    only on baseline (removed by the PR): {len(gone)}")
            for s in sorted(gone):
                print(f"      - {s}")
        if new:
            print(f"    NEW on the split path: {len(new)}")
            for s in sorted(new):
                tag = "  *** ADMISSIBLE FINDING ***" if ours(s) else "  [not in the audited kernel]"
                print(f"      + {s}{tag}")
        else:
            print("    NEW on the split path: none")
    print()
    total_new = sum(len(v) for v in verdicts.values())
    print(f"SANITIZE VERDICT: {total_new} new signature(s) attributable to split_P_dS")
    return 1 if total_new else 0


# ==========================================================================
# mutate  --  sabotage controls that measure the suite's sensitivity
# ==========================================================================

# Each mutant: (id, what race it creates, [(find, replace), ...])
# NOTE: several `find` strings below exceed the line-length guideline because they
# are verbatim copies of kernel source and must match byte for byte.
# `find` strings are matched verbatim and must be unique in the file; the driver
# aborts if a mutant no longer applies, so a refactor cannot silently reduce
# coverage to zero.
# Shared patch fragments, so a mutant and its amplified twin cannot drift apart.
AMP_FIND = """                        if const_expr(self.split_P_dS):
                            pipeline_P.consumer_wait(consumer_state_P)
                            mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)"""
AMP_REPL = """                        if const_expr(self.split_P_dS):
                            pipeline_P.consumer_wait(consumer_state_P)
                            # AMPLIFIER: stall the MMA warp between "P is ready" and the
                            # PV that reads P, widening the window in which the compute
                            # warps could overwrite the single P slot.
                            cute.arch.inline_ptx(
                                "nanosleep.u32 {$r0};", read_only_args=[Int32(100000)]
                            )
                            mma_pdo_fn(B_idx=consumer_state_dO.index, zero_init=False)"""
M3_FIND = """                            # wait until the previous pdo UMMA has consumed the P slot
                            pipeline_P.producer_acquire(producer_state_P)"""
M3_REPL = """                            # MUTANT: WAR guard removed
                            pass"""

MUTANTS = [
    (
        "M1_drop_S_load_fence",
        "Early S release without fence_view_async_tmem_load: the elected thread "
        "can signal 'S read' before its warp's tcgen05.ld results have landed, so "
        "the next QK overwrites S under the load.",
        [("""                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S)""",
          """                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S)""")],
    ),
    (
        "M2_drop_S_sync_warp",
        "Early S release without sync_warp: lane 0 signals 'S read' while lanes "
        "1-31 of its own warp are still reading S from TMEM.",
        [("""                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S)""",
          """                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        pipeline_S_P.consumer_release(consumer_state_S)""")],
    ),
    (
        "M3_drop_P_acquire",
        "P slot written with no WAR guard: compute warps overwrite P while the "
        "previous iteration's PV UMMA is still reading it.",
        [(M3_FIND, M3_REPL)],
    ),
    (
        "M4_drop_P_commit_sync_warp",
        "P commit without sync_warp: lane 0 signals 'P ready' while its warp-mates "
        "are still storing P to TMEM.",
        [("""                    # The P and LSE mbarriers expect one arrival per warp: no CTA-wide barrier needed
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        pipeline_P.producer_commit(producer_state_P)""",
          """                    # MUTANT M4: sync_warp removed
                    with cute.arch.elect_one():
                        pipeline_P.producer_commit(producer_state_P)""")],
    ),
    (
        "M5_drop_P_store_fence",
        "P commit without fence_view_async_tmem_store: 'P ready' is visible before "
        "the async TMEM stores complete.",
        [("""                cute.arch.fence_view_async_tmem_store()
                cute.arch.fence_view_async_shared()
                if const_expr(self.split_P_dS):""",
          """                cute.arch.fence_view_async_shared()
                if const_expr(self.split_P_dS):""")],
    ),
    (
        "M6_drop_dS_sync_warp",
        "dS commit / dPsum release without sync_warp: lane 0 signals while its "
        "warp-mates are still writing dS and reading dPsum.",
        [("""                    # The dS and dPsum mbarriers expect one arrival per warp
                    cute.arch.sync_warp()""",
          """                    # MUTANT M6: sync_warp removed
                    pass""")],
    ),
    (
        "M7_realias_dS_onto_dP",
        "Restores the baseline dS/dP TMEM alias while keeping the barrier deleted. "
        "This recreates *exactly* the hazard the removed dP->dS "
        "compute_sync_barrier used to prevent -- the most targeted control here.",
        [("""                self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2""",
          """                self.tmem_dS_offset = self.tmem_dP_offset  # MUTANT M7: re-alias""")],
    ),
    (
        "M8_realias_P_onto_S",
        "Restores the baseline P/S TMEM alias while keeping the barrier deleted. "
        "Recreates the hazard described by the deleted comment 'we could have 1 "
        "warp writing to P in tmem while another warp is still reading S'.",
        [("""                self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim""",
          """                self.tmem_P_offset = self.tmem_S_offset  # MUTANT M8: re-alias""")],
    ),
    (
        "M9_sync_weakening_on_aliased_layout",
        "Both re-aliases at once: baseline TMEM layout WITH the barriers deleted. "
        "This is the combination the PR could never ship, and it is the direct "
        "test of whether the deleted barriers were load-bearing *in the layout "
        "they were written for*. If the suite misses this, it misses the whole "
        "point of the audit.",
        [("""                self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim""",
          """                self.tmem_P_offset = self.tmem_S_offset  # MUTANT M9"""),
         ("""                self.tmem_dS_offset = self.tmem_P_offset + self.tile_m // 2""",
          """                self.tmem_dS_offset = self.tmem_dP_offset  # MUTANT M9""")],
    ),
    (
        "ISO_dealias_only",
        "ISOLATION VARIANT, not a race: keeps optimization 1 (dealiased TMEM) but "
        "reverts optimization 2 (restores all four CTA-wide compute barriers). "
        "EXPECTED TO PASS -- and if it passes while the shipped code also passes, "
        "the two optimizations are independently sound rather than mutually "
        "compensating. If ISO passes and the shipped code fails, the sync change "
        "is the culprit; the reverse indicts the dealiasing.",
        [("""                    # Release S right after the loads (before exp/P) so the next QK can issue
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()""",
          """                    # ISO: CTA-wide barrier restored
                    cute.arch.fence_view_async_tmem_load()
                    self.compute_sync_barrier.arrive_and_wait()"""),
         ("""                    # The P and LSE mbarriers expect one arrival per warp: no CTA-wide barrier needed
                    cute.arch.sync_warp()""",
          """                    # ISO: CTA-wide barrier restored
                    self.compute_sync_barrier.arrive_and_wait()"""),
         ("""                    # The dS and dPsum mbarriers expect one arrival per warp
                    cute.arch.sync_warp()""",
          """                    # ISO: CTA-wide barrier restored
                    self.compute_sync_barrier.arrive_and_wait()"""),
         ("""                    if const_expr(not self.split_P_dS):
                        # All warps must load their dP stage before any warp overwrites it with dS
                        self.compute_sync_barrier.arrive_and_wait()""",
          """                    # ISO: dP->dS barrier restored unconditionally
                    self.compute_sync_barrier.arrive_and_wait()""")],
    ),
    (
        "AMP_only_delay_MMA_before_PV",
        "AMPLIFIER ALONE, not a race: stalls the MMA warp ~100us between "
        "`pipeline_P.consumer_wait` and the PV that reads P. EXPECTED TO PASS -- "
        "with the WAR guard in place the compute warps simply block on "
        "`producer_acquire`, so a stalled consumer cannot corrupt anything. This "
        "run exists to prove the amplifier itself is harmless, so that the paired "
        "result below is attributable to the missing guard and not to the stall.",
        [(AMP_FIND, AMP_REPL)],
    ),
    (
        "AMP_M3_no_P_acquire",
        "AMPLIFIED M3: the same MMA stall, with the P WAR guard removed. The "
        "compute warps now have ~100us to overwrite P while PV_{i-1} has not yet "
        "read it. Bare M3 is MISSED because the softmax latency happens to cover "
        "the window; this widens it. EXPECTED TO BE DETECTED -- and it is what "
        "turns 'M3 missed' from 'the suite is blind' into 'the window is narrow "
        "but the guard is real and the oracle can see it'.",
        [(AMP_FIND, AMP_REPL), (M3_FIND, M3_REPL)],
    ),
    (
        "CONTROL_neutral_edit",
        "PERTURBATION CONTROL, not a race: a semantically neutral edit of similar "
        "size. Per AI/DEBUG_METHODOLOGY.md, if this 'fails' too then the suite is "
        "reacting to codegen churn rather than to races, and every green result "
        "above is worthless. This mutant is EXPECTED TO PASS.",
        [("""                self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim""",
          """                _mutant_dead_local = self.tile_m + self.tile_n  # noqa: F841
                self.tmem_P_offset = self.tmem_dK_offset + self.tile_hdim""")],
    ),
]

# The mutation runs use a trimmed, race-sensitive slice of the suite -- the full
# matrix per mutant would take hours and adds little: a mutant that survives
# these configs is a genuine gap regardless.
MUTATE_SELECTION = (
    "test_split_matches_baseline and ("
    "b4_sq128_sk128 or b2_sq384 or b2_sq1024_sk1024_h8x2 or b1_sq4224 or b8_sq512)"
    " or test_split_is_self_consistent and (b2_sq384 or b8_sq512)"
    " or test_varlen_split_matches_baseline"
)


def _git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)


def _apply(patches):
    src = KERNEL.read_text()
    for find, repl in patches:
        n = src.count(find)
        if n != 1:
            raise SystemExit(
                f"ABORT: mutant anchor matched {n} times, expected 1. The kernel has "
                f"been refactored and this mutant no longer tests anything.\n"
                f"anchor:\n{find}"
            )
        src = src.replace(find, repl)
    KERNEL.write_text(src)


def _restore():
    r = _git("checkout", "--", str(KERNEL.relative_to(REPO)))
    if r.returncode != 0:
        raise SystemExit(f"FATAL: could not restore {KERNEL}: {r.stderr}")


def mode_mutate(args):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    dirty = _git("status", "--porcelain", str(KERNEL.relative_to(REPO))).stdout.strip()
    if dirty:
        raise SystemExit(f"ABORT: {KERNEL} has uncommitted changes; refusing to mutate.\n{dirty}")

    print("=" * 78)
    print("Sabotage controls: measuring what the bit-exact suite actually catches")
    print("=" * 78)

    # Baseline: the unmutated kernel must pass the selection, or the sensitivity
    # numbers below are meaningless.
    print("\n[baseline] unmutated kernel on the mutation selection ...")
    p = run([PY, "-m", "pytest", str(TESTS), "-q", "-x", "-k", MUTATE_SELECTION,
             "-W", "ignore"], timeout=args.timeout)
    (ARTIFACTS / "mutate_baseline.txt").write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        print(p.stdout[-3000:])
        raise SystemExit("ABORT: the unmutated kernel fails its own selection.")
    print("[baseline] PASS")

    selected = MUTANTS
    if getattr(args, "only", None):
        want = [w.strip() for w in args.only.split(",") if w.strip()]
        selected = [m for m in MUTANTS if any(w in m[0] for w in want)]
        if not selected:
            raise SystemExit(f"--only {args.only!r} matched no mutant")
        print(f"\n(--only) running {len(selected)}/{len(MUTANTS)} mutants")

    rows = []
    for mid, why, patches in selected:
        expect_pass = mid.startswith(("CONTROL", "ISO", "AMP_only"))
        print(f"\n[{mid}] {why}")
        _apply(patches)
        try:
            t0 = time.time()
            try:
                p = run([PY, "-m", "pytest", str(TESTS), "-q", "-x", "-k", MUTATE_SELECTION,
                         "-W", "ignore"], timeout=args.timeout)
                out, rc = p.stdout + p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                out = (e.stdout or "") + (e.stderr or "") + "\n<TIMEOUT>"
                rc = -9
            dt = time.time() - t0
        finally:
            _restore()
        (ARTIFACTS / f"mutate_{mid}.txt").write_text(out)

        if rc == -9:
            outcome = "DETECTED (hang / watchdog)"
        elif "differs in" in out or "AssertionError" in out:
            outcome = "DETECTED (bit mismatch)"
        elif "CUDA error" in out or "illegal" in out or "unspecified launch failure" in out:
            outcome = "DETECTED (CUDA fault)"
        elif rc != 0:
            outcome = "DETECTED (nonzero exit)"
        else:
            outcome = "MISSED (suite passed)"
        detected = not outcome.startswith("MISSED")
        verdict = "as expected" if detected != expect_pass else "*** UNEXPECTED ***"
        rows.append((mid, outcome, verdict, dt))
        print(f"  -> {outcome}  [{verdict}]  {dt:.0f}s")

    print("\n" + "=" * 78)
    print(f"{'mutant':<28} {'outcome':<28} {'verdict':<18} secs")
    print("-" * 78)
    for mid, outcome, verdict, dt in rows:
        print(f"{mid:<28} {outcome:<28} {verdict:<18} {dt:.0f}")
    missed = [m for m, o, v, _ in rows
              if o.startswith("MISSED") and not m.startswith(("CONTROL", "ISO", "AMP_only"))]
    control_bad = [m for m, o, v, _ in rows
                   if m.startswith(("CONTROL", "ISO", "AMP_only"))
                   and not o.startswith("MISSED")]
    print("-" * 78)
    real = [m for m, *_ in rows if not m.startswith(("CONTROL", "ISO", "AMP_only"))]
    print(f"sensitivity: {len(real) - len(missed)}/{len(real)} injected races detected")
    if missed:
        print(f"COVERAGE GAP -- these race classes are NOT detected: {', '.join(missed)}")
    if control_bad:
        print(f"INVALID: a control/isolation variant failed ({', '.join(control_bad)}). "
              "A failing CONTROL means the suite reacts to codegen churn, not races; "
              "a failing ISO means the two optimizations are not independently sound.")
    return 1 if (missed or control_bad) else 0


# ==========================================================================
# codegen  --  does a mutant change the binary at all?
# ==========================================================================

# A MISSED mutant means one of two very different things, and they must not be
# conflated (AI/DEBUG_METHODOLOGY.md, "Disassemble the fix before explaining it"):
#
#   INERT  the mutated source compiles to the same instruction stream, so the
#          mutant never tested anything. Says nothing about the suite.
#   GAP    the instruction stream really changed and the suite still passed. A
#          real hole in coverage, or a race the hardware masks on this part.
#
# This mode dumps PTX for the backward kernel with and without each mutant and
# reports the opcode histogram delta. Register numbers and labels shift on any
# edit, so raw text diffs are useless; opcode counts are stable and are exactly
# what matters here (bar.sync, bar.warp.sync, tcgen05.wait, fence.*, mbarrier.*).

_SYNC_OPCODES = ("bar.sync", "bar.warp.sync", "barrier.", "tcgen05.wait", "tcgen05.fence",
                 "fence.", "mbarrier.", "tcgen05.ld", "tcgen05.st", "tcgen05.cp")


def _ptx_histogram(ptx_dir, pattern="FlashAttentionBackwardSm100"):
    """Opcode histogram for the backward kernel's PTX."""
    files = [p for p in Path(ptx_dir).glob("*.ptx") if pattern in p.name]
    if not files:
        return None, None
    text = max(files, key=lambda p: p.stat().st_size).read_text()
    hist = {}
    n = 0
    for raw in text.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith((".", "$", "{", "}", "@%", "//")):
            continue
        # Strip a leading predicate guard, then take the opcode.
        if line.startswith("@"):
            line = line.split(None, 1)[-1]
        op = line.split()[0].rstrip(";")
        hist[op] = hist.get(op, 0) + 1
        n += 1
    return hist, n


def _dump_ptx(tag, args):
    out = ARTIFACTS / "ptx" / tag
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    e = _env()
    e["CUTE_DSL_KEEP_PTX"] = "1"
    p = subprocess.run(
        [PY, str(WORKLOAD), "--split", "1", "--seqlen", str(args.seqlen)],
        cwd=out, env=e, capture_output=True, text=True, timeout=args.timeout,
    )
    if "WORKLOAD OK" not in (p.stdout + p.stderr):
        return None, None, p.stdout + p.stderr
    h, n = _ptx_histogram(out)
    return h, n, None


def mode_codegen(args):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    dirty = _git("status", "--porcelain", str(KERNEL.relative_to(REPO))).stdout.strip()
    if dirty:
        raise SystemExit(f"ABORT: {KERNEL} has uncommitted changes; refusing to mutate.")

    print("=" * 78)
    print("Codegen delta per mutant: INERT (same instruction stream) vs real change")
    print("=" * 78)
    base_h, base_n, err = _dump_ptx("baseline", args)
    if base_h is None:
        raise SystemExit(f"ABORT: baseline PTX dump failed:\n{err}")
    print(f"\nbaseline backward PTX: {base_n} instructions")
    for op in _SYNC_OPCODES:
        c = sum(v for k, v in base_h.items() if k.startswith(op))
        if c:
            print(f"    {op:<16} {c}")

    selected = MUTANTS
    if getattr(args, "only", None):
        want = [w.strip() for w in args.only.split(",") if w.strip()]
        selected = [m for m in MUTANTS if any(w in m[0] for w in want)]

    rows = []
    for mid, _why, patches in selected:
        _apply(patches)
        try:
            h, n, err = _dump_ptx(mid, args)
        finally:
            _restore()
        if h is None:
            rows.append((mid, "COMPILE/RUN FAIL", ""))
            print(f"\n[{mid}] PTX dump failed")
            continue
        keys = set(base_h) | set(h)
        delta = {k: h.get(k, 0) - base_h.get(k, 0) for k in keys if h.get(k, 0) != base_h.get(k, 0)}
        verdict = (
            "INERT (identical opcode histogram)"
            if not delta
            else f"CHANGED ({n - base_n:+d} instrs)"
        )
        interesting = {k: v for k, v in delta.items() if k.startswith(_SYNC_OPCODES)}
        rows.append((mid, verdict, interesting))
        print(f"\n[{mid}] {verdict}")
        for k, v in sorted(interesting.items(), key=lambda kv: -abs(kv[1])):
            print(f"    {k:<40} {v:+d}")
        others = {k: v for k, v in delta.items() if k not in interesting}
        if others:
            top = sorted(others.items(), key=lambda kv: -abs(kv[1]))[:6]
            print("    other: " + ", ".join(f"{k}{v:+d}" for k, v in top))

    print("\n" + "=" * 78)
    print(f"{'mutant':<36} verdict")
    print("-" * 78)
    for mid, verdict, _ in rows:
        print(f"{mid:<36} {verdict}")
    inert = [m for m, v, _ in rows if v.startswith("INERT")]
    if inert:
        print("-" * 78)
        print("INERT mutants test nothing; a MISSED result for them is not a suite gap: "
              + ", ".join(inert))
    return 0


# ==========================================================================
# stress
# ==========================================================================


def mode_stress(args):
    print("=" * 78)
    print(f"Soak: {args.minutes} min, RACE_SOAK=1, contention + occupancy sweep")
    print("=" * 78)
    e = _env()
    e["RACE_SOAK"] = "1"
    deadline = time.time() + args.minutes * 60
    rounds = fails = 0
    RUNDIR.mkdir(parents=True, exist_ok=True)
    while time.time() < deadline:
        rounds += 1
        p = subprocess.run(
            [PY, "-m", "pytest", str(TESTS), "-q", "-k", "Differential or Timing or Liveness",
             "-W", "ignore"],
            cwd=RUNDIR, env=e, capture_output=True, text=True,
        )
        ok = p.returncode == 0
        fails += 0 if ok else 1
        print(f"  round {rounds}: {'PASS' if ok else 'FAIL'}  "
              f"({(deadline - time.time()) / 60:.0f} min left)")
        if not ok:
            (ARTIFACTS / f"stress_fail_round{rounds}.txt").write_text(p.stdout + p.stderr)
            print(p.stdout[-4000:])
    print(f"\nSTRESS VERDICT: {rounds - fails}/{rounds} rounds passed")
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sanitize", "mutate", "codegen", "stress", "all"])
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--minutes", type=int, default=20)
    ap.add_argument("--only", default=None,
                    help="mutate: comma-separated substrings; run only matching mutants")
    args = ap.parse_args()

    if not shutil.which("compute-sanitizer") and args.mode in ("sanitize", "all"):
        print("compute-sanitizer not on PATH", file=sys.stderr)
        return 2
    rc = 0
    if args.mode in ("sanitize", "all"):
        rc |= mode_sanitize(args)
    if args.mode in ("mutate", "all"):
        rc |= mode_mutate(args)
    if args.mode in ("codegen", "all"):
        rc |= mode_codegen(args)
    if args.mode in ("stress", "all"):
        rc |= mode_stress(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())
