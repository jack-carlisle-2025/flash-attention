"""Process-isolated A/B with adequate warmup, repeated in alternating order.

Combines the two things the earlier experiments varied one at a time:
  * each arm measured in its own process (no cross-kernel contamination)
  * long warmup + rep windows (statistically stable)
  * alternating launch order across rounds (cancels drift)
"""
import re, statistics, subprocess, sys

PY = "/workspace/fa4env/bin/python"
ROUNDS = 5
WARMUP, REP = 200, 400

def run(de, ws):
    p = subprocess.run([PY, "/tmp/coldarm.py", str(de), str(ws), str(WARMUP), str(REP)],
                       capture_output=True, text=True, cwd="/tmp",
                       env={"PATH": "/usr/bin:/bin", "PYTHONWARNINGS": "ignore",
                            "HOME": "/root",
                            "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1"})
    m = re.search(r"ms=([\d.]+) TF=(\d+)", p.stdout)
    if not m:
        print(p.stdout[-500:], p.stderr[-500:]); sys.exit(1)
    return float(m.group(1)), int(m.group(2))

base, both = [], []
for r in range(ROUNDS):
    order = [(0,0),(1,1)] if r % 2 == 0 else [(1,1),(0,0)]
    for de, ws in order:
        ms, tf = run(de, ws)
        (base if de == 0 else both).append((ms, tf))
        print(f"  round {r} arm={'both' if de else 'baseline':8s} {ms:7.3f} ms  {tf:4d} TF/s", flush=True)

mb = statistics.median(x[0] for x in base)
mo = statistics.median(x[0] for x in both)
tb = statistics.median(x[1] for x in base)
to = statistics.median(x[1] for x in both)
print(f"\nprocess-isolated, warmup={WARMUP}ms rep={REP}ms, {ROUNDS} alternating rounds")
print(f"  baseline  median {mb:.3f} ms  {tb:.0f} TF/s")
print(f"  both      median {mo:.3f} ms  {to:.0f} TF/s")
print(f"  speedup   {mb/mo:.3f}x")
print(f"  (original table for s4k b16 non-causal: 674 -> 808 TF/s, +19.8%)")
