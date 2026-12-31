"""English neural separation holdouts: independent source ground truth, no user speech."""
from pathlib import Path
import os,sys,tarfile,subprocess,urllib.request,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import URL,FF
from model_cache import prepare
from deep_separator import load,separate
from hybrid_voice import model_for
from refine_short_turns import embedding
from overlap_review import tracks,voice_hints,ReviewError
from audit_speech import detect_speech
from residual_lab import refine,scores
import voice_runtime

def pair(skip,cache):
    prefix=URL+'en_us/'
    with urllib.request.urlopen(prefix+'dev.tsv',timeout=100) as r:
        rows={a[1]:a for line in r if len(a:=line.decode('utf8').strip().split('\t'))==7}
    assert rows
    seen=set();best=None
    with voice_runtime.session():
        cam=voice_runtime.extractor(str(model_for(cache,None)))
        with urllib.request.urlopen(prefix+'audio/dev.tar.gz',timeout=120) as r,tarfile.open(fileobj=r,mode='r|gz') as z:
            for m in z:
                row=rows.get(m.name.rsplit('/',1)[-1])
                if not row or row[0] in seen or not m.isfile() or not 0<m.size<3000000:continue
                seen.add(row[0])
                if len(seen)<=skip:continue
                pcm=subprocess.check_output([FF,'-nostdin','-v','error','-protocol_whitelist','pipe','-f','wav','-i','pipe:0','-map','0:a:0','-ar','16000','-ac','1','-f','s16le','-'],input=z.extractfile(m).read(),timeout=25)
                x=np.frombuffer(pcm,dtype='<i2').astype('f4')/32768
                speech=detect_speech(x,padding=0)
                if not speech:continue
                a,b=round(speech[0][0]*16000),round(speech[-1][1]*16000)
                x=x[a:b]
                if len(x)<int(10.5*16000) or sum(b-a for a,b in speech)<6:continue
                x=x[:int(10*16000)]
                v=embedding(cam,x[:6*16000])
                if v is None:continue
                if best is None:best=(x,v);continue
                sim=float(v@best[1])
                if sim<=.40:
                    print('PAIR118',json.dumps({'skip':skip,'similarity':round(sim,3),'seconds':[len(best[0])/16000,len(x)/16000]}),flush=True)
                    return best[0],x
    raise ValueError('No independently distinct English pair')

def mix(v,duration,relative_db,offset):
    n=round(duration*16000);lag=round(offset*16000)
    a,b=[x[:n].copy() for x in v]
    b=np.pad(b[:n-lag],(lag,0))
    ref=np.stack([a/max(1e-6,np.std(a)),b/max(1e-6,np.std(b))*10**(relative_db/20)]).astype('f4')
    ref*=.80/max(1e-8,float(np.max(np.abs(ref.sum(axis=0)))))
    return ref.sum(axis=0),ref

def gate(x,y):
    try:
        with voice_runtime.session():
            s,sp=tracks(x,y);voice_hints({'cache':cache},s,sp)
        return True,s
    except ReviewError:return False,y

cache=APP/'models'
skip=int(os.environ['QA_SKIP'])
v=pair(skip,cache)
folder=prepare(cache,'deep-separator',1,lambda *_:None)['deep-separator']
model=load(folder/'mossformer2_ss_16k.onnx')
for duration,level,delay in [(6.8,0,.25),(9.5,-8,.35)]:
    x,ref=mix(v,duration,level,delay)
    t=time.monotonic();old=separate(model,x);seconds=time.monotonic()-t
    t=time.monotonic();new=refine(x,old);additional=time.monotonic()-t
    a,ao=gate(x,old);b,bo=gate(x,new)
    result=dict(skip=skip,seconds=duration,relative_db=level,model_seconds=round(seconds,3),
        added_seconds=round(additional,4),accepted=[a,b],baseline=scores(ref,ao),candidate=scores(ref,bo),
        mixture=scores(ref,np.stack((x,x))),residual=[float(np.linalg.norm(x-y.sum(axis=0))) for y in (old,new)])
    print('DEEP118',json.dumps(result),flush=True)
# Same reader alone: must never pass two-voice safety gate.
for solo in (v[0][:int(6.8*16000)],v[1][:int(9.5*16000)]):
    try:
        old=separate(model,solo);new=refine(solo,old)
        a,_=gate(solo,old);b,_=gate(solo,new)
    except ValueError:a=b=False
    print('SOLO118',json.dumps(dict(skip=skip,length=len(solo),baseline=a,candidate=b)),flush=True)
