"""Measure time to responsive local UI/API with a simulated 3s update feed delay."""
import os, subprocess, sys, tempfile, time, urllib.request, json, statistics
from pathlib import Path
def one(app):
 with tempfile.TemporaryDirectory() as t:
  data=Path(t).resolve()
  env=dict(os.environ,THREADMARK_HOME=str(data),ODDWORKS_ACTION='auto',HF_HUB_OFFLINE='1')
  for key in ('THREADMARK_MANAGED_ROOT','THREADMARK_MANAGED_DATA','THREADMARK_LAUNCH_ROOT','ODDWORKS_UI'):
   env.pop(key,None)
  code="import gate,desktop_updates,time,runpy,sys; gate.remote=desktop_updates.remote=lambda *a,**k:time.sleep(3); sys.argv=['server.py','--no-open']; runpy.run_path('server.py',run_name='__main__')"
  started=time.perf_counter()
  p=subprocess.Popen([app/'runtime/python.exe','-B','-X','utf8','-c',code],cwd=app,env=env,stdout=subprocess.DEVNULL)
  try:
   while time.perf_counter()-started<45:
    if p.poll() is not None:raise RuntimeError('Early server exit')
    try:
     with (data/'session').open('rb') as f:f.seek(1);url=f.read(512).decode('ascii').strip()
     if url.startswith('http://127.0.0.1:'):
      with urllib.request.urlopen(url,timeout=2) as r:assert r.status==200
      elapsed=time.perf_counter()-started
      with urllib.request.urlopen(urllib.request.Request(url+'api/quit',data=b'{}',headers={'X-Threadmark':'1','Content-Type':'application/json'}),timeout=4):pass
      p.wait(timeout=30)
      return elapsed
    except (OSError,ValueError):pass
    time.sleep(.1)
   raise RuntimeError('Local UI did not start')
  finally:
   if p.poll() is None:p.kill();p.wait()
a,b=map(lambda x:Path(x).resolve(),sys.argv[1:]);old=[];new=[]
for _ in range(3):old.append(one(a));new.append(one(b))
print('STARTUP UI seconds, controlled three-second feed delay:',json.dumps({'12.0':old,'12.0.1':new,'medianBefore':statistics.median(old),'medianAfter':statistics.median(new)}),flush=True)
assert statistics.median(new)<statistics.median(old)
