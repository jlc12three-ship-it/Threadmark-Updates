import sys,tempfile,time,os
from pathlib import Path
app=Path(sys.argv[1]).resolve();sys.path[:0]=[str(app),str(app/'engine')]
from model_cache import installed
from desktop_check import run_demo
# Fresh install needs no external model; fail if either expected model is missing.
os.environ['HF_HUB_OFFLINE']='1'
for model in ('rapid','turbo-int8'):
 assert installed(app/'models',model)==app/'default_models'/model
 with tempfile.TemporaryDirectory() as t:
  now=time.perf_counter();sample=run_demo(Path(t),'balanced',model,app/'default_models')
  print('PASS offline bundled model',model,len(sample['segments']),'segments',round(time.perf_counter()-now,1),'s',flush=True)
