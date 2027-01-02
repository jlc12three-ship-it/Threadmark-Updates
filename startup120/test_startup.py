import json, os, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
app=Path(sys.argv[1]).resolve();sys.path[:0]=[str(app),str(app/'engine')]
from engine.model_policy import choose
from engine.speech_language import LANGUAGES,validate
for language in LANGUAGES:
 for cache in [[],['turbo-int8']]:
  selected=choose(language,cache);validate(language,selected)
  assert selected==('rapid' if language=='en' else 'turbo-int8' if cache else 'turbo')
print('PASS automatic model routes for every supported language')
import gate
from desktop_updates import Updates
with tempfile.TemporaryDirectory() as tmp:
 manager=Updates(Path(tmp).resolve(),app)
 assert manager.usable,manager.error
 os.environ.pop('ODDWORKS_ACTION',None)
 with patch.object(gate,'remote',side_effect=AssertionError('ordinary launch blocked on network')):
  t=time.perf_counter();assert gate.before(manager)=='12.0.1';print('PASS disconnected launch path',round((time.perf_counter()-t)*1000,2),'ms (gate only)')
 os.environ['ODDWORKS_ACTION']='check'
 with patch.object(gate,'remote',return_value=None) as remote:
  assert gate.before(manager)=='12.0.1' and remote.call_count==1
 print('PASS explicit update check retains network verification')
 os.environ.pop('ODDWORKS_ACTION',None)
 # Signed automatic update is downloaded in background; no forced restart.
 with patch('desktop_updates.remote',return_value={'version':'12.1','size':10,'sha256':'0'*64}):
  from threading import Event
  staged=Event()
  with patch.object(manager,'download',side_effect=lambda target: staged.set() if target=='12.1' else None):
   manager.check(startup=True);assert staged.wait(4)
 print('PASS background staging without blocking app launch')
 # Windows keeps log files exclusively open until the handler is closed.
 for handler in list(gate.LOG.handlers):
  gate.LOG.removeHandler(handler);handler.close()
