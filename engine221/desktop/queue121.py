"""Actual desktop queue with a fixed AMI clip; no hypotheses published."""
from pathlib import Path
import json,os,shutil,sys,tempfile,time
ROOT=Path(__file__).resolve().parents[2];APP=Path.cwd()
sys.path[:0]=[str(APP),str(APP/'engine'),str(ROOT/'engine120'),str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech')]
from preview_component import read_spec,extract
from release import VERSION
assert VERSION=='12.1'
from meeting_fixed import prepare
from fixtures import DIR,FF
from formats import export_transcript,load_transcript
# This is a functional integration test, not sufficient to qualify final
# accuracy. The frozen configuration is used on all recordings.
prepare('ES2014a',DIR,600,180)
with tempfile.TemporaryDirectory(prefix='tm221-queue-') as t:
    home=Path(t);os.environ.update(THREADMARK_HOME=t,FFMPEG=str(FF),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import workspace
    sample=DIR/'meeting.wav';spec=read_spec();cache=home/'models/overlap-221-component';cache.mkdir(parents=True)
    extract(ROOT/'out/Threadmark-22.1-Overlap-Component.zip',cache/spec['sha256'],spec)
    lib=workspace.Library()
    try:
        def queue(model,speakers):
            row=lib.import_recording(sample.name,dict(model=model,language='en',speakers=speakers,detail='efficient',processing='balanced'),sample.stat().st_size,lambda p:shutil.copyfile(sample,p))
            start=time.monotonic()
            while True:
                doc=lib.metadata(row['id'])
                if doc['status'] not in ('queued','working'):break
                if time.monotonic()-start>3300:raise TimeoutError('Actual queue test timed out')
                time.sleep(1)
            doc=lib.get(row['id']);assert doc['status']=='ready',doc['stage']
            assert doc['model']==model and doc['language']=='en' and doc['segments'] and doc['audio']
            assert all(0<=w['start']<=w['end']<=doc['duration']+.05 for s in doc['segments'] for w in s['words'])
            restored=load_transcript(export_transcript(doc,'json'),'preview.json')
            assert len(restored['segments'])==len(doc['segments'])
            return doc
        doc=queue('overlap-221',0)
        e=doc['evidence'];assert e.get('backend')=='22.1-preview',e.get('experimentalEngine')
        assert e['experimentalEngine']['fallback'] is not True if 'fallback' in e['experimentalEngine'] else True
        labels={s['speaker'] for s in doc['segments'] if s['speaker'].startswith('Speaker ')}
        assert len(labels)>=2 and e['overlaps'],'Expected real multi-speaker preview with detected overlap'
        print('PASS actual preview queue',doc['duration'],'seconds',len(labels),'speakers',len(doc['segments']),'segments',e.get('processingSeconds'),flush=True)
        fallback=queue('overlap-221',1);assert fallback['evidence']['experimentalEngine']['fallback'] is True
        assert fallback['evidence']['backend']!='22.1-preview'
        keys=[doc['id'],fallback['id']]
        print('PASS explicit speaker count falls back to existing Rapid',flush=True)
    finally:lib.stop();lib.worker.join(30)
    lib=workspace.Library()
    try:
        assert all(lib.get(k)['status']=='ready' and lib.get(k)['audio'] for k in keys)
        print('PASS preview and fallback transcripts retained across restart',flush=True)
    finally:lib.stop();lib.worker.join(30)
