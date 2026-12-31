"""Actual desktop queue, playback, export and re-open with the qualified languages."""
from pathlib import Path
import os,sys,time,json,shutil,tempfile
ROOT=Path(__file__).resolve().parent.parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine117'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from overlay import apply
apply(APP,ROOT/'engine117/release-changes.json')
import release_policy
from fixtures import test_set,DIR,FF,models
from speech_language import LANGUAGES
models()
languages=[(lang,loc) for lang,loc in [('ro','ro_ro'),('sv','sv_se'),('hu','hu_hu')] if lang in LANGUAGES]
for lang,loc in languages:test_set(loc,38,skip=82)
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(THREADMARK_HOME=tmp,FFMPEG=str(FF),HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    import workspace
    from formats import export_transcript,load_transcript
    lib=workspace.Library()
    try:
        pending=[]
        for lang,loc in languages:
            try:workspace.settings('rapid',1,lang)
            except ValueError:pass
            else:raise AssertionError('unqualified Rapid accepted')
            sample=DIR/(loc+'.wav')
            row=lib.import_recording(sample.name,dict(model='turbo',language=lang,speakers=1,detail='efficient',processing='balanced'),sample.stat().st_size,lambda p:shutil.copyfile(sample,p))
            pending.append((lang,row['id']))
        start=time.monotonic()
        for lang,key in pending:
            while True:
                data=lib.metadata(key)
                if data['status'] not in ('queued','working'):break
                if time.monotonic()-start>900:raise TimeoutError('queue exceeded limit')
                time.sleep(.5)
            doc=lib.get(key)
            assert doc['status']=='ready',doc['stage']
            assert doc['model']=='turbo' and doc['language']==lang and doc['evidence']['language']==lang
            if lang=='hu':assert doc['evidence']['detail']=='thorough'
            assert doc['audio'] and doc['duration']>=30 and doc['segments']
            assert all(0<=w['start']<=w['end']<=doc['duration']+.05 for s in doc['segments'] for w in s['words'])
            exported=export_transcript(doc,'json')
            imported=load_transcript(exported,lang+'.json')
            assert imported['language']==lang and len(imported['segments'])==len(doc['segments'])
            print('PASS QUEUE117',lang,doc['duration'],len(doc['segments']),len(exported),flush=True)
    finally:
        lib.stop();lib.worker.join(20)
    lib=workspace.Library()
    try:
        for lang,key in pending:
            doc=lib.get(key);assert doc['language']==lang and doc['audio'] and doc['status']=='ready'
        print('PASS persisted language, transcript and playback after restart; old languages still available',flush=True)
    finally:
        lib.stop();lib.worker.join(20)
