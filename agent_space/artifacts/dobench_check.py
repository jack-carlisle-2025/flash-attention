"""Empirically determine do_bench's warmup/rep semantics.

fn = a GPU sleep of measured duration T, wrapped in a call counter.
If warmup/rep are MILLISECONDS:  calls = 1 (initial) + 5 (estimate loop)
                                 + max(1,int(warmup/T)) + max(1,int(rep/T))
If they are ITERATION COUNTS:    calls = 1 + 5 + warmup + rep
"""
import torch, triton
from triton.testing import do_bench

# calibrate a ~7 ms GPU sleep
cycles = 10_000_000
e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
torch.cuda._sleep(cycles); torch.cuda.synchronize()
e0.record(); torch.cuda._sleep(cycles); e1.record(); torch.cuda.synchronize()
T = e0.elapsed_time(e1)
cycles = int(cycles * 7.0 / T)
e0.record(); torch.cuda._sleep(cycles); e1.record(); torch.cuda.synchronize()
T = e0.elapsed_time(e1)
print(f"triton {triton.__version__}; sleep kernel duration T = {T:.2f} ms")

calls = 0
def fn():
    global calls
    calls += 1
    torch.cuda._sleep(cycles)

for warmup, rep in [(5, 10), (25, 100), (200, 400)]:
    calls = 0
    ms = do_bench(fn, warmup=warmup, rep=rep)
    ms_pred  = 1 + 5 + max(1, int(warmup / T)) + max(1, int(rep / T))
    it_pred  = 1 + 5 + warmup + rep
    print(f"warmup={warmup:>3} rep={rep:>3}: observed calls={calls:>4}  "
          f"ms-semantics predicts {ms_pred:>3}  iteration-semantics predicts {it_pred:>4}  "
          f"(reported {ms:.2f} ms)")
