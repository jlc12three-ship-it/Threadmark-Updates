"""Compare exact released App binaries and scripts; aggregate metrics only."""
import hashlib, json, os, re, subprocess, sys, tempfile, time, urllib.request, shutil, zipfile, wave, itertools
from pathlib import Path, PurePosixPath
ROOT=Path(__file__).resolve().parent.parent
VERSIONS=['11.0.1','11.1','11.2','11.3','11.4','11.5']
HASHES=['bb8586c52c25c2760293628976f016def34c6cbeed07fc352d7d7d3e527bd8b2','3e361320e584eecb0660f1baf23687c6e72fd22851774dd8a6765afd0251b2e1','47c8666017f185e84eb77849cbb915a6f153528d157bad61381c1192c58f2c63','3abbb7ff50f8a93847b35f859a0b2ef1b620cc081b2223d9228754b21db932d5','b022ecabe31aa8eadfeabc2b0b085580a8f520abe58b14ea7e40459905619925','edae4fd52cc4434cae9692004d69eebab052195173f6bac25750636ab102e0a5']
BASE=ROOT/'baseline'
APP=BASE/'App'
CACHE=ROOT/'benchmark-home'
MODELS=CACHE/'models'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def output(tag,row):print(tag,json.dumps(row,ensure_ascii=True,sort_keys=True),flush=True)
def install():
    assert not BASE.exists()
    setup=ROOT/'benchmark-setup.exe'
    url='https://github.com/jlc12three-ship-it/Threadmark-Updates/releases/download/v11.0.1/Threadmark-11.0.1-Setup.exe'
    with urllib.request.urlopen(url,timeout=180) as r,setup.open('wb') as f:shutil.copyfileobj(r,f)
    assert sha(setup)==HASHES[0]
    with zipfile.ZipFile(setup) as z:z.extractall(BASE)
    setup.unlink()
def advance(i):
    version=VERSIONS[i]
    if i:
        package=ROOT/f'Threadmark-{version}-Update-from-{VERSIONS[i-1]}.zip'
        assert sha(package)==HASHES[i]
        with zipfile.ZipFile(package) as z:
            m=json.loads(z.read('manifest.json'))
            assert (m['product'],m['base'],m['version'])==('Threadmark/windows-x64/preview-v1',VERSIONS[i-1],version)
            declared=set()
            for name,size,digest,changed in m['files']:
                path=PurePosixPath(name)
                assert not path.is_absolute() and '..' not in path.parts and ':' not in name and '\\' not in name
                p=APP.joinpath(*path.parts)
                assert name not in declared;declared.add(name)
                if changed:
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(z.read('changes/'+name))
                assert p.is_file() and p.stat().st_size==size and sha(p)==digest,(version,name)
            # Exclude obsolete software paths if a historical delta removed them.
            for p in APP.rglob('*'):
                if p.is_file() and p.relative_to(APP).as_posix() not in declared:p.unlink()
    actual=re.search(r'VERSION\s*=\s*"([^"]+)"',(APP/'release.py').read_text(encoding='utf8')).group(1)
    assert actual==version,(actual,version)
    output('VERSION_VERIFIED',dict(version=version,package=HASHES[i]))
def env(model='turbo',home=None):
    return dict(os.environ,THREADMARK_HOME=str(home or CACHE),FFMPEG=str(FF),THREADMARK_ACCELERATOR='cpu',
        THREADMARK_MODEL_ID=model,THREADMARK_CPU_MODE='balanced',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
def prep(model='turbo'):
    MODELS.mkdir(parents=True,exist_ok=True)
    cmd=[APP/'runtime/python.exe','-B','-X','utf8','-c',
        "import sys;from pathlib import Path;sys.path.insert(0,'engine');from model_cache import prepare;prepare(Path(sys.argv[1]),sys.argv[2],0,lambda *_:None)",str(MODELS),model]
    subprocess.run(cmd,cwd=APP,env=env(model),check=True,timeout=900)
def tokens(t):return re.findall(r"[^\W_]+",t.casefold())
def edits(a,b):
    cost=list(range(1+len(b)))
    for i,w in enumerate(a,1):
        curr=[i]
        for j,v in enumerate(b,1):curr.append(min(curr[-1]+1,cost[j]+1,cost[j-1]+int(w!=v)))
        cost=curr
    return cost[-1]
def score(doc,words):
    ref=[(token,t,ch) for t,e,w,ch in words for token in tokens(w)]
    hyp=[(token,w['start'],s['speaker']) for s in doc['segments'] for w in s['words'] for token in tokens(w['text'])]
    n,m=len(ref),len(hyp);old=[(0,0.)]*(m+1);trace=[]
    for token,t,_ in ref:
        cur=[(0,0.)];line=bytearray(m+1)
        for j,(u,v,_) in enumerate(hyp,1):
            best=old[j];route=1
            if cur[j-1]>best:best=cur[j-1];route=2
            if token==u and abs(t-v)<=.6:
                match=(old[j-1][0]+1,old[j-1][1]-abs(t-v))
                if match>best:best=match;route=3
            cur.append(best);line[j]=route
        trace.append(line);old=cur
    i,j=n,m;pairs=[]
    while i and j:
        route=trace[i-1][j]
        if route==3:pairs.append((ref[i-1][2],hyp[j-1][2]));i-=1;j-=1
        elif route==1:i-=1
        else:j-=1
    labels=sorted({x[2] for x in hyp if x[2].startswith('Speaker ')})
    actual=sorted({x[2] for x in ref})
    from collections import Counter
    votes=Counter(pairs);k=max(len(labels),len(actual));a=actual+[None]*(k-len(actual));b=labels+[None]*(k-len(labels))
    # At most six predicted clusters, four actual speakers.
    good=max((sum(votes[(x,y)] for x,y in zip(a,perm) if x is not None and y is not None) for perm in itertools.permutations(b)),default=0)
    dt=.05;frames=round(doc['duration']/dt);tracks={c:set() for c in actual}
    for start,end,_,c in words:tracks[c].update(range(max(0,round(start/dt)),min(frames,max(round(start/dt)+1,round(end/dt)))))
    truth={f for f in range(frames) if sum(f in tr for tr in tracks.values())>=2}
    predicted=set()
    for start,end in doc.get('evidence',{}).get('overlaps',[]):predicted.update(range(max(0,round(start/dt)),min(frames,round(end/dt))))
    tp=len(truth&predicted)
    return dict(reference=n,matched=len(pairs),correct=good,attribution=round(100*good/max(1,len(pairs)),2),
        correctlyAttributedReference=round(100*good/max(1,n),2),speakerLabels=len(labels),
        overlapF1=round(2*tp/max(1,len(truth)+len(predicted)),3),overlapPrecision=round(tp/max(1,len(predicted)),3),
        overlapRecall=round(tp/max(1,len(truth)),3),referenceOverlapSeconds=round(len(truth)*dt,2))
def worker(version,locale,model='turbo',n=0,meeting=None):
    path=DIR/(locale+'.wav');ref=tokens((DIR/(locale+'.txt')).read_text(encoding='utf8'))
    lang='en' if locale=='meeting' else locale.split('_')[0]
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'result.json'
        e=env(model,Path(tmp));e.update(HF_HUB_OFFLINE='1',THREADMARK_CHECKPOINT_DIR=tmp)
        args=[APP/'runtime/python.exe','-B','-X','utf8','-u',APP/'engine/run.py','--audio',path,'--output',dest,'--models',MODELS,'--model',model,'--speakers',str(n)]
        code=(APP/'engine/run.py').read_text(encoding='utf8')
        detail='efficient' if '"--detail"' in code else 'default'
        if detail=='efficient':args+=['--detail','efficient']
        if lang!='en':args+=['--language',lang]
        start=time.perf_counter()
        p=subprocess.run(args,cwd=APP,env=e,timeout=900,capture_output=True)
        wall=time.perf_counter()-start
        if p.returncode:raise RuntimeError(f'Worker {version} {model} exited {p.returncode}; {p.stderr.decode(errors="ignore")[-350:]}')
        doc=json.loads(dest.read_bytes())
        hyp=tokens(' '.join(s['text'] for s in doc['segments']))
        words=[w for s in doc['segments'] for w in s['words']]
        assert words and all(0<=w['start']<=w['end']<=doc['duration']+.05 for w in words)
        row=dict(version=version,model=model,detail=detail,locale=locale,seconds=round(wall,3),speed=round(doc['duration']/wall,3),
            audio=doc['duration'],reference=len(ref),words=len(hyp),wer=round(100*edits(ref,hyp)/len(ref),2),
            labels=len({s['speaker'] for s in doc['segments']}),backend=doc.get('evidence',{}).get('backend'))
        if meeting is not None:row.update(score(doc,meeting))
        output('VERSION_BENCHMARK',row)
def queue(version,model):
    e=env(model);e['HF_HUB_OFFLINE']='1'
    p=subprocess.run([APP/'runtime/python.exe','-B','-X','utf8','-u',ROOT/'benchmark/queue.py',version,model],cwd=APP,env=e,timeout=1200)
    assert p.returncode==0
if __name__=='__main__':
    import platform
    mode=sys.argv[1];output('HARDWARE',dict(case=mode,cpu=platform.processor(),logical=os.cpu_count(),os=platform.platform()))
    install();os.chdir(APP)
    from fixtures import DIR,FF,test_set
    from meeting_fixture import prepare
    ref=None
    if mode=='en':test_set('en_us',130,skip=12)
    elif mode=='meeting':ref=prepare('ES2004a',DIR,'balanced')
    elif mode=='queue':test_set('en_us',300,skip=2)
    else:raise ValueError(mode)
    for i,v in enumerate(VERSIONS):
        advance(i)
        if mode=='queue' and v not in {'11.3','11.5'}:continue
        if i==0 or mode=='queue' and v=='11.3':prep('turbo')
        if mode=='en':worker(v,'en_us')
        elif mode=='meeting':worker(v,'meeting',meeting=ref)
        elif mode=='queue':queue(v,'turbo')
        if v=='11.5':
            prep('rapid')
            if mode=='en':worker(v,'en_us','rapid')
            elif mode=='meeting':worker(v,'meeting','rapid',meeting=ref)
            else:queue(v,'rapid')
