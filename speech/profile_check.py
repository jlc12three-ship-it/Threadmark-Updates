"""QA-only alternatives on a disposable copy. No settings are persisted."""
from measure import run, APP
from pathlib import Path
import os
profile=os.environ['PROFILE']
f=APP/'engine/transcription_overlap.py'
s=f.read_text(encoding='utf8')
if profile=='native':
    s=s.replace('if beam == 3 and efficient(model):','if False:  # control: native decoder')
elif profile=='text':
    s=s.replace('without_timestamps=False, **options','without_timestamps=True, **options')
elif profile!='aligned':
    raise ValueError(profile)
f.write_text(s,encoding='utf8')
doc,score=run(profile,flags=('--detail','efficient'))
print('STATS',profile,'time gaps',sum('Possible gap' in seg['flags'] for seg in doc['segments']),
      'low confidence',sum(w['probability']<.35 for seg in doc['segments'] for w in seg['words']))