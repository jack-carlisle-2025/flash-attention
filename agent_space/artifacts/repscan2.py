"""Process-isolated, warmup held generous, rep swept. The last free variable."""
import re, subprocess, statistics
PY="/workspace/fa4env/bin/python"
ENV={"PATH":"/usr/bin:/bin","PYTHONWARNINGS":"ignore","HOME":"/root",
     "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED":"1"}
def run(de,ws,warmup,rep):
    p=subprocess.run([PY,"/tmp/coldarm.py",str(de),str(ws),str(warmup),str(rep)],
                     capture_output=True,text=True,cwd="/tmp",env=ENV)
    return float(re.search(r"ms=([\d.]+)",p.stdout).group(1))
print(f"{'rep(ms)':>8} {'~timed iters':>13} {'base ms':>9} {'both ms':>9} {'speedup':>9}")
for rep in (10, 20, 40, 80, 160, 320, 640):
    bs=[run(0,0,200,rep) for _ in range(3)]
    os_=[run(1,1,200,rep) for _ in range(3)]
    b,o=statistics.median(bs),statistics.median(os_)
    print(f"{rep:>8} {rep/7.5:>13.1f} {b:>9.3f} {o:>9.3f} {b/o:>8.3f}x", flush=True)
