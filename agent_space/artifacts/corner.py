"""The degenerate corner: warmup=5ms, rep=10ms -- the repo's do_bench defaults -- on a
kernel that takes ~7ms. That is ~0.7 warmup iterations and ~1.3 timed iterations.
Process-isolated, 6 samples per arm, alternating."""
import re, subprocess, statistics
PY="/workspace/fa4env/bin/python"
ENV={"PATH":"/usr/bin:/bin","PYTHONWARNINGS":"ignore","HOME":"/root",
     "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED":"1"}
def run(de,ws,warmup,rep):
    p=subprocess.run([PY,"/tmp/coldarm.py",str(de),str(ws),str(warmup),str(rep)],
                     capture_output=True,text=True,cwd="/tmp",env=ENV)
    return float(re.search(r"ms=([\d.]+)",p.stdout).group(1))
for label,(wu,rp) in [("repo default (5/10)",(5,10)), ("well-conditioned (200/400)",(200,400))]:
    b,o=[],[]
    for i in range(6):
        if i%2==0: b.append(run(0,0,wu,rp)); o.append(run(1,1,wu,rp))
        else:      o.append(run(1,1,wu,rp)); b.append(run(0,0,wu,rp))
    mb,mo=statistics.median(b),statistics.median(o)
    nf=2.5*16*32*2*4096*4096*128
    print(f"{label:<28} base={mb:.3f}ms ({nf/(mb*1e-3)*1e-12:.0f} TF)  "
          f"both={mo:.3f}ms ({nf/(mo*1e-3)*1e-12:.0f} TF)  speedup={mb/mo:.3f}x")
    print(f"{'':<28} base spread {min(b):.3f}-{max(b):.3f}  both spread {min(o):.3f}-{max(o):.3f}", flush=True)
