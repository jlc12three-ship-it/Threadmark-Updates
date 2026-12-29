"""Real end-to-end queue benchmark. Includes import, playback, speech, voices and commit."""
import os,sys,time,json,tempfile,shutil,subprocess,hashlib
from pathlib import Path
app=Path.cwd()
sys.path[:0]=[str(app),str(app/'engine'),str(app.parent.parent/'speech')]
from measure import tokens,edits,DIR,FF
model=sys.argv[1]
corpus=sys.argv[2] if len(sys.argv)>2 else 'en_us'
file=DIR/(corpus+'.wav')
ref=tokens((DIR/(corpus+'.txt')).read_text(encoding='utf8'))
lang=corpus.split('_')[0]
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update(THREADMARK_HOME=tmp,FFMPEG=str(FF),HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    import workspace
    library=workspace.Library()
    try:
        opts=dict(model=model,language=lang,speakers=0,detail='efficient',processing='balanced')
        library.preferences(opts)
        start=time.perf_counter()
        item=library.import_recording(file.name,opts,file.stat().st_size,lambda p:shutil.copyfile(file,p))
        last=0
        while True:
            data=library.metadata(item['id'])
            now=time.perf_counter()
            if data['status'] not in ('queued','working'):break
            if now-last>60:
                print('CHECK',model,'elapsed',round(now-start,1),'s',data['stage'],flush=True)
                last=now
            if now-start>2100:raise TimeoutError('Long run did not finish')
            time.sleep(.4)
        doc=library.get(item['id'])
        elapsed=time.perf_counter()-start
        assert doc['status']=='ready',doc['stage']
        assert doc['audio'] and doc['evidence']['language']==lang
        assert doc['model']==model and doc['evidence']['detail']=='efficient'
        assert all(0<=w['start']<=w['end']<=doc['duration']+.05 for s in doc['segments'] for w in s['words'])
        words=tokens(' '.join(s['text'] for s in doc['segments']))
        score=edits(ref,words)
        result=dict(model=model,language=lang,audio=doc['duration'],seconds=round(elapsed,3),speed=round(doc['duration']/elapsed,3),
                    wer=round(100*score/len(ref),3),reference=len(ref),words=len(words),edits=score,segments=len(doc['segments']),
                    voiceLabels=len(set(s['speaker'] for s in doc['segments'])),gaps=sum('Possible gap' in s['flags'] for s in doc['segments']),
                    backend=doc['evidence']['backend'],timings=doc['evidence']['timings'])
        from release import VERSION
        result['version'] = VERSION
        result['wordDigest'] = hashlib.sha256(' '.join(words).encode('utf8')).hexdigest()
        result['alignmentDigest'] = hashlib.sha256(json.dumps(
            [(s['speaker'],w['text'],w['start'],w['end']) for s in doc['segments'] for w in s['words']],
            ensure_ascii=False).encode('utf8')).hexdigest()
        print('BENCHMARK',json.dumps(result),flush=True)
        assert result['wer']<16 and len(words)>.92*len(ref)
    finally:
        library.stop()
        library.worker.join(20)