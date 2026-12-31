"""Actual alternative recognition of verified isolated overlap streams.
Native Parakeet and local English Distil-Whisper CTranslate2 are paired
on identical waveforms. Packs contain time guards; never emit a word
from guard/synthetic samples. No prior text prompt or reference enters ASR.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib,urllib.request
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter,defaultdict
from pair_plan176 import plan_grouped
from pair_trial176 import load_model,infer,match_gain
from hybrid_trial181 import provision
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from shared166 import acoustic,select
from budget169 import verify
from lattice import key,mid
from local_overlap_fusion import overlap
from overlap_metrics124 import overlap_metrics
SR=16000
REPO='Systran/faster-distil-whisper-small.en';REV='1b9aec79c17dee268f28f4de59b9fc0a7ee9ef1d'
MODEL_SHA='1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7'
FILES=('model.bin','config.json','tokenizer.json','preprocessor_config.json','vocabulary.json')
def provision_whisper(folder):
    folder.mkdir()
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r:meta=json.load(r)
    assert meta['sha']==REV
    entries={a['rfilename']:a for a in meta['siblings']}
    for name in FILES:
        row=entries[name];n=int(row['size'])
        assert 0<n<=350_000_000 if name=='model.bin' else 0<n<=5_000_000
        expected=row.get('lfs',{}).get('sha256')
        if name=='model.bin':assert expected==MODEL_SHA
        h=hashlib.sha256() if expected else hashlib.sha1()
        if not expected:
            expected=row['blobId'];assert len(expected)==40
            h.update(f'blob {n}\0'.encode())
        got=0
        with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}',timeout=180) as r,(folder/name).open('wb') as f:
            while chunk:=r.read(1024*1024):
                got+=len(chunk)
                if got>n:raise ValueError('unexpected model file size')
                h.update(chunk);f.write(chunk)
        assert got==n and h.hexdigest()==expected
        print('ALT183_MODEL_VERIFIED',name,n,flush=True)
    # Upstream corrected config refers to the retained decoder layers,
    # not original 12-layer small.en alignment heads. Validate before use.
    cfg=json.loads((folder/'config.json').read_text(encoding='utf8'))
    heads=cfg['alignment_heads']
    assert heads and all(len(q)==2 and all(isinstance(x,int) for x in q) and 0<=q[0]<4 and 0<=q[1]<12 for q in heads)
    print('ALT194_ALIGNMENT_HEADS_VERIFIED',len(heads),flush=True)
def extract(name,path,model,profiles,labels,m,audio,turns,chosen,folder):
    from overlap124 import identity
    from short_residual import residual_identity
    tick=time.monotonic();s=load_model(path);stats=Counter();items=[]
    for q in chosen:
        l,r=q['l'],q['r'];pair=q['labels'];x=audio[l:r]
        if not all(w in profiles for w in pair):stats['noProfiles']+=1;continue
        y=infer(s,x);stats['attempted']+=1;stats['sourceSamples']+=len(x)
        z=match_gain(x,y)
        if z is None:stats['gainRejected']+=1;continue
        local=mask_section(m,l,r);mapping,sim=identity(model,z,local,labels,pair,profiles);method='both'
        if mapping is None:
            rescue=residual_identity(z,local,labels,pair,sim)
            if rescue is None:stats['identityRejected']+=1;continue
            mapping,_=rescue;method='short'
        assert sorted(mapping)==[0,1]
        stats['accepted']+=1;stats['rescued']+=int(method=='short')
        for index,who in enumerate(pair):
            cores=[(a/SR,b/SR) for a,b,w in q['cores'] if w==who]
            if not cores:continue
            src=z[mapping[index]].copy();peak=float(np.max(np.abs(src)))
            if peak<1.e-5:stats['silent']+=1;continue
            src*=min(8.,.5/peak);p=folder/(name+'-'+str(len(items))+'.pcm');src.astype('<f4').tofile(p)
            items.append(dict(path=str(p),start=l/SR,end=r/SR,speaker=who,margin=method,cores=cores))
    del s;extraction=time.monotonic()-tick
    return items,dict(stats,extractionSeconds=extraction)

def packs(items,limit=26.,guard=.60):
    by=defaultdict(list)
    for q in items:by[q['speaker']].append(q)
    result=[];g=int(guard*SR);cap=int(limit*SR)
    for who,rows in sorted(by.items()):
        data=[];spans=[];pos=0
        def flush():
            if not data:return
            x=np.concatenate(data)
            assert len(x)==pos and len(x)<=cap
            result.append(dict(audio=x,spans=list(spans)))
        for q in sorted(rows,key=lambda a:a['start']):
            # File is actual previously verified separated audio.
            x=np.fromfile(q['path'],dtype='<f4')
            assert len(x)==round((q['end']-q['start'])*SR) and 0<len(x)<=cap and np.isfinite(x).all()
            if data and pos+g+len(x)>cap:
                flush();data=[];spans=[];pos=0
            if data:data.append(np.zeros(g,np.float32));pos+=g
            spans.append((pos,pos+len(x),q));data.append(x);pos+=len(x)
        flush()
    return result
def unmap(p,w):
    a=float(w['start'])*SR;b=float(w['end'])*SR
    if not np.isfinite([a,b]).all() or not 0<=a<=b<=len(p['audio'])+.5*SR:return None
    for lo,hi,q in p['spans']:
        if lo+.10*SR<=a and b<=hi-.10*SR:
            t0=q['start']+(a-lo)/SR;t1=q['start']+(b-lo)/SR
            if not any(u<=.5*(t0+t1)<v for u,v in q['cores']):return None
            return dict(w,start=t0,end=t1,speaker=q['speaker'],margin=q['margin'])
    return None
def whisper_read(path,items):
    if not items:return [],0.,dict(packs=0,packedSeconds=0.)
    import subprocess
    t=time.monotonic();p=packs(items)
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);files=[]
        for i,q in enumerate(p):
            f=folder/(str(i)+'.pcm');q['audio'].astype('<f4').tofile(f);files.append(str(f))
        result=folder/'words.json'
        env=dict(os.environ)
        env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        proc=subprocess.run([sys.executable,'-X','faulthandler',str(ROOT/'engine123'/'whisper_worker1832.py'),str(path),str(result),*files],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=300,text=True,encoding='utf8',errors='replace')
        # Output only known diagnostic markers and the numeric exit code.
        marks=[l for l in proc.stdout.splitlines() if l in ('ALT1832_IMPORT_OK','ALT1832_LOAD_OK','ALT1832_INFERENCE_OK')]
        print('ALT1832_WORKER',proc.returncode,marks,flush=True)
        if proc.returncode or not result.is_file():
            err=proc.stderr
            flags=[v for v in ('access violation','Illegal instruction','Fatal Python error','OMP: Error','MemoryError','ImportError','RuntimeError') if v.lower() in err.lower()]
            raise RuntimeError('isolated whisper worker failed: '+str(proc.returncode)+' '+','.join(flags))
        data=json.loads(result.read_text(encoding='utf8'));assert len(data['words'])==len(p)
        out=[]
        for q,rows in zip(p,data['words']):
            for w in rows:
                word=unmap(q,w)
                if word is not None and key(word):out.append(word)
    return out,time.monotonic()-t,dict(packs=len(p),packedSeconds=sum(len(q['audio']) for q in p)/SR,modelAndPackingSeconds=data['modelLoadSeconds'])
def packed_native(model,items,folder):
    if not items:return [],0.,dict(packs=0,packedSeconds=0.)
    import subprocess
    t=time.monotonic();p=packs(items,18.,.60);paths=[]
    for i,q in enumerate(p):
        f=folder/('packed-'+str(i)+'.pcm');q['audio'].astype('<f4').tofile(f);paths.append(f)
    exe=ROOT/'engine123/hybrid/target/release/voice_reads.exe';out=folder/'packed.json'
    r=subprocess.run([exe,model,out,*paths],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if r.returncode:raise RuntimeError('packed native reader failed '+str(r.returncode))
    rows=json.loads(out.read_text(encoding='utf8'))['results'];assert len(rows)==len(p);words=[]
    for q,row in zip(p,rows):
        assert sum(len(key(w)) for w in row['words'])==len(key(dict(text=row['text'])))
        for w in row['words']:
            w=unmap(q,w)
            if w is not None and key(w):words.append(w)
    return words,time.monotonic()-t,dict(packs=len(p),packedSeconds=sum(len(q['audio']) for q in p)/SR)
def filter_words(words,items,turns):
    out=[]
    for w in words:
        if not key(w) or not overlap(w,turns):continue
        if any(w['speaker']==q['speaker'] and any(a<=mid(w)<b for a,b in q['cores']) for q in items):
            out.append({k:v for k,v in w.items() if k!='margin'})
    return out
def union(a,b):
    out=list(a);added=0
    for w in b:
        # Genuine alternative acoustic observations only. Do not count
        # the same lexical event twice in one speaker's timeline.
        if w.get('asrProbability',0.)<.60:continue
        if any(w['speaker']==q['speaker'] and key(w)==key(q) and abs(mid(w)-mid(q))<=.28 for q in out):continue
        out.append(w);added+=1
    return out,added
def test():
    with tempfile.TemporaryDirectory() as d:
        a=Path(d)/'a.pcm';b=Path(d)/'b.pcm';np.ones(2*SR,np.float32).tofile(a);np.ones(2*SR,np.float32).tofile(b)
        rows=[dict(path=a,start=10.,end=12.,speaker=1,margin='both',cores=[(10.,12.)]),dict(path=b,start=30.,end=32.,speaker=1,margin='both',cores=[(30.,32.)])]
        p=packs(rows)[0];assert len(p['audio'])==int(4.6*SR)
        assert unmap(p,dict(text='word',start=.2,end=.5))['start']==10.2
        assert unmap(p,dict(text='word',start=2.2,end=2.4)) is None
        assert unmap(p,dict(text='word',start=1.8,end=2.3)) is None
        assert abs(unmap(p,dict(text='word',start=2.8,end=3.0))['start']-30.2)<1.e-7
        assert len(packs(rows,3.))==2
    print('ALT194_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    from overlap124 import anchors
    from vox_trial import native_read
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('ALT194_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,ps=plan_grouped(audio,turns,primary,raw,.24,False,selection='optimal',pair_only=True)
        labels,m,enrolled=enrollment(audio,turns,primary,raw);model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
        items,stats=extract('noisy',modeldir/'noisy.onnx',model,profiles,labels,m,audio,turns,chosen,folder)
        extraction=time.monotonic()-t;draft=APP/'models'/('ultra-draft-u8' if fmt=='unsigned' else 'ultra-draft-lab')
        routes=['native','packed-native','whisper'];routes=routes[index%3:]+routes[:index%3];reads={}
        for route in routes:
            t=time.monotonic()
            if route=='native':w,_=native_read(draft,items,folder);s={}
            elif route=='packed-native':w,_,s=packed_native(draft,items,folder)
            else:w,_,s=whisper_read(modeldir/'distil',items)
            reads[route]=(filter_words(w,items,turns),time.monotonic()-t,s)
        cores=[(a,b) for q in items for a,b in q['cores']]
        n,nt,ns=reads['native'];pn,pnt,pns=reads['packed-native'];w,wt,ws=reads['whisper']
        t=time.monotonic();u,novel=union(n,w);ut=time.monotonic()-t
        for variant,words,readtime,rs in [('native-verified',n,nt,ns),('packed-native-verified',pn,pnt,pns),('whisper-open',w,wt,ws),('whisper-confidence',[q for q in w if q['asrProbability']>=.60],wt,ws),('native-whisper-union',u,nt+wt+ut,dict(novel=novel))]:
            t=time.monotonic();out,detail=verify(primary,words,turns,cores,views,cv,scv)
            score(variant,out,basecost+extraction+readtime+time.monotonic()-t,dict(detail,plan=ps,separation=stats,extractionSeconds=extraction,readSeconds=readtime,reader=rs,candidateWords=len(words),speakerStreams=len(items)))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    from overlap124 import embedding_model
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        modeldir=Path(d);provision(modeldir);provision_whisper(modeldir/'distil');e=embedding_model(modeldir);del e
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('ALT194_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')

