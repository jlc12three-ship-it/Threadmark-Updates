import os,sys,json,time,shutil,re
from pathlib import Path
app=Path.cwd();sys.path[:0]=[str(app),str(app/'engine'),str(Path(__file__).resolve().parent)]
from fixtures import DIR
def tokens(t):return re.findall(r"[^\W_]+",t.casefold())
def edits(a,b):
    cost=list(range(1+len(b)))
    for i,w in enumerate(a,1):
        curr=[i]
        for j,v in enumerate(b,1):curr.append(min(curr[-1]+1,cost[j]+1,cost[j-1]+int(w!=v)))
        cost=curr
    return cost[-1]
import workspace
v,model=sys.argv[1:];file=DIR/'en_us.wav'
ref=tokens((DIR/'en_us.txt').read_text(encoding='utf8'))
library=workspace.Library()
try:
    opts=dict(model=model,language='en',speakers=0,detail='efficient',processing='balanced')
    library.preferences(opts)
    start=time.perf_counter()
    item=library.import_recording(file.name,opts,file.stat().st_size,lambda p:shutil.copyfile(file,p))
    while True:
        data=library.metadata(item['id']);now=time.perf_counter()
        if data['status'] not in ('queued','working'):break
        if now-start>1000:raise TimeoutError('queue exceeded limit')
        time.sleep(.4)
    doc=library.get(item['id']);wall=time.perf_counter()-start
    assert doc['status']=='ready' and doc['model']==model and doc['audio']
    hyp=tokens(' '.join(s['text'] for s in doc['segments']))
    print('QUEUE_BENCHMARK',json.dumps(dict(version=v,model=model,audio=doc['duration'],seconds=round(wall,3),speed=round(doc['duration']/wall,3),wer=round(100*edits(ref,hyp)/len(ref),2),reference=len(ref),words=len(hyp),backend=doc['evidence']['backend'])),flush=True)
finally:
    library.stop();library.worker.join(20)
