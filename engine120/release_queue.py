"""Final actual Windows queue, playback/export, data retention and language-policy regression."""
from pathlib import Path
import os,sys,time,json,shutil,tempfile
ROOT=Path(__file__).resolve().parent.parent;APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from overlay import apply
apply(APP,ROOT/'engine120/release-changes.json')
from rapid_qa import ready
from fixtures import test_set,DIR,FF
from speech_language import LANGUAGES
from release import VERSION
assert VERSION=="12.0" and len(LANGUAGES)==12
from meeting_fast import prepare
prepare('ES2004a',DIR,'balanced')
test_set('it_it',40,skip=29)
ready()
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(THREADMARK_HOME=tmp,FFMPEG=str(FF),HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    import workspace
    from formats import export_transcript,load_transcript
    lib=workspace.Library()
    try:
        pending=[]
        for lang,loc,model in [('en','meeting','rapid'),('it','it_it','turbo')]:
            sample=DIR/(loc+'.wav')
            row=lib.import_recording(sample.name,dict(model=model,language=lang,speakers=0 if lang=='en' else 1,detail='efficient',processing='balanced'),sample.stat().st_size,lambda p:shutil.copyfile(sample,p))
            pending.append((lang,model,row['id']))
        start=time.monotonic()
        for lang,model,key in pending:
            while True:
                data=lib.metadata(key)
                if data['status'] not in ('queued','working'):break
                if time.monotonic()-start>900:raise TimeoutError('queue exceeded limit')
                time.sleep(.5)
            doc=lib.get(key)
            assert doc['status']=='ready',doc['stage']
            assert doc['model']==model and doc['language']==lang and doc['evidence']['language']==lang
            assert doc['audio'] and doc['duration']>=30 and doc['segments']
            timings=doc['evidence']['timings']
            if lang=='en':
                assert timings['seam_comparisons']>=timings['seam_agreements']+timings['seam_conflicts']
                assert timings.get('prefetchedVoice') in (0,1)
            else:assert 'seam_comparisons' not in timings
            assert all(0<=w['start']<=w['end']<=doc['duration']+.05 for s in doc['segments'] for w in s['words'])
            exported=export_transcript(doc,'json');imported=load_transcript(exported,lang+'.json')
            assert imported['language']==lang and len(imported['segments'])==len(doc['segments'])
            print('PASS QUEUE120',lang,doc['duration'],len(doc['segments']),len(exported),flush=True)
    finally:
        lib.stop();lib.worker.join(20)
    lib=workspace.Library()
    try:
        for lang,model,key in pending:
            doc=lib.get(key);assert doc['language']==lang and doc['audio'] and doc['status']=='ready'
        print('PASS preserved English and Italian projects, playback and export after restart',flush=True)
    finally:
        lib.stop();lib.worker.join(20)
