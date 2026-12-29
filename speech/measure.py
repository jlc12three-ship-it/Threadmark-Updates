"""Offline CPU regression harness, no user data. Print aggregate scores only."""
import json,os,time,sys,subprocess,tempfile,hashlib,re,wave
from pathlib import Path
from fixtures import DIR,APP,FF

def tokens(text):
    return re.findall(r"[^\W_]+",text.casefold())
def edits(a,b):
    cost=list(range(1+len(b)))
    for i,w in enumerate(a,1):
        curr=[i]
        for j,v in enumerate(b,1):
            curr.append(min(curr[-1]+1,cost[j]+1,cost[j-1]+int(w!=v)))
        cost=curr
    return cost[-1]
def run(label,loc='en_us',lang='en',model='turbo',mode='balanced',n=0,flags=(),cache=None,timeout=1100):
    path=DIR/(loc+'.wav')
    reference=tokens((DIR/(loc+'.txt')).read_text(encoding='utf8'))
    with tempfile.TemporaryDirectory() as d:
        dest=Path(d)/'result.json'
        env=dict(os.environ,THREADMARK_HOME=d,FFMPEG=str(FF),THREADMARK_ACCELERATOR='cpu',
                 THREADMARK_MODEL_ID=model,THREADMARK_CPU_MODE=mode,THREADMARK_CHECKPOINT_DIR=cache or d,
                 HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1')
        cmd=[APP/'runtime/python.exe','-B','-X','utf8','-u',APP/'engine/run.py','--audio',path,'--output',dest,'--models',APP/'models','--model',model,'--speakers',str(n),*flags]
        if lang!='en':cmd+=['--language',lang]
        started=time.perf_counter()
        r=subprocess.run(cmd,cwd=APP,env=env,timeout=timeout,capture_output=True)
        wall=time.perf_counter()-started
        if r.returncode:
            print('Worker failed',r.returncode,r.stdout.decode(errors='ignore')[-350:],flush=True)
            raise RuntimeError('No transcript')
        events=[json.loads(t) for t in r.stdout.decode().splitlines() if t.startswith('{')]
        doc=json.loads(dest.read_bytes())
        segments=doc['segments']
        words=[w for s in segments for w in s['words']]
        assert words and all(0<=w['start']<=w['end']<=doc['duration']+.002 for w in words)
        assert events[-1]['progress']==100
        candidate=tokens(' '.join(s['text'] for s in segments))
        score=edits(reference,candidate)
        result=dict(run=label,loc=loc,model=model,backend=doc['evidence']['backend'],audio=doc['duration'],
                    seconds=round(wall,3),speed=round(doc['duration']/wall,3),
                    words=len(candidate),reference=len(reference),edits=score,wer=round(100*score/len(reference),2),
                    segments=len(segments),speakers=len(set(s['speaker'] for s in segments)),
                    digest=hashlib.sha256(json.dumps(segments,sort_keys=True).encode()).hexdigest()[:20],
                    timings=doc['evidence'].get('timings'))
        print('BENCHMARK',json.dumps(result),flush=True)
        return doc,result
if __name__=='__main__': run('11.0.1')