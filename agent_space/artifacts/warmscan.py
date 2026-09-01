"""Process-isolated, rep fixed, warmup swept.

Prediction if insufficient warmup is the cause: the optimized arm's measured time
RISES with warmup while baseline stays flat, so the apparent speedup decays from ~1.19x
to a ~1.10x plateau. Falsified if both arms move together (then warmup is not it).
"""
import re, subprocess
PY="/workspace/fa4env/bin/python"
ENV={"PATH":"/usr/bin:/bin","PYTHONWARNINGS":"ignore","HOME":"/root",
     "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED":"1"}
def run(de,ws,warmup,rep):
    p=subprocess.run([PY,"/tmp/coldarm.py",str(de),str(ws),str(warmup),str(rep)],
                     capture_output=True,text=True,cwd="/tmp",env=ENV)
    return float(re.search(r"ms=([\d.]+)",p.stdout).group(1))
print(f"{'warmup(ms)':>11} {'~warm iters':>12} {'base ms':>9} {'both ms':>9} {'speedup':>9}")
for wu in (0, 5, 10, 25, 50, 100, 200, 400):
    b=run(0,0,wu,400); o=run(1,1,wu,400)
    print(f"{wu:>11} {wu/7.5:>12.1f} {b:>9.3f} {o:>9.3f} {b/o:>8.3f}x", flush=True)
