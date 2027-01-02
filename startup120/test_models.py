import sys,tempfile,time,os,subprocess
from pathlib import Path
app=Path(sys.argv[1]).resolve();sys.path[:0]=[str(app),str(app/'engine')]
from model_cache import installed
from desktop_check import run_demo
from unittest.mock import patch
original_run=subprocess.run
def diagnostic_run(*args, **kwargs):
 # This qualification uses only the bundled synthetic demo. Keep its failure
 # output available rather than hiding the engine error.
 kwargs.update(stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 try:return original_run(*args,**kwargs)
 except subprocess.CalledProcessError as error:
  print("SYNTHETIC WORKER ERROR:",error.stdout[-4000:].decode("utf8","replace"),flush=True)
  raise
# Fresh install needs no external model; fail if either expected model is missing.
os.environ['HF_HUB_OFFLINE']='1'
os.environ['FFMPEG']=str(next((app/'runtime/site/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')))
assert Path(os.environ['FFMPEG']).is_file()
for model in ('rapid','turbo-int8'):
 assert installed(app/'models',model)==app/'default_models'/model
 with tempfile.TemporaryDirectory() as t:
  now=time.perf_counter()
  with patch('desktop_check.subprocess.run',side_effect=diagnostic_run):
   sample=run_demo(Path(t).resolve(),'balanced',model,Path(t).resolve()/'models')
  print('PASS offline bundled model',model,len(sample['segments']),'segments',round(time.perf_counter()-now,1),'s',flush=True)
