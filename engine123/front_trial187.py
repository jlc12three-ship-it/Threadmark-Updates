"""Target-aware acoustic front-end within a single joint CTC read.
Verified recording-adaptive source estimates are blended only during
actual target co-activity, with original exclusive speech bit-preserved.
Every target retains all original conditioning and exact real PCM clock.
No additional ASR pass for enhancement. Compare on identical windows.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,struct,subprocess,hashlib
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='2'
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from collections import Counter
from cover177 import plan_grouped,SR
from select_trial173 import targets
from ctc_trial174 import parse
from shared166 import acoustic,select
from joint_verify168 import verify
from isolator167 import enrollment,mask_section
from isolation170 import get_extractor
from multi_trial186 import identify
from overlap_metrics124 import overlap_metrics
from audit185 import audit
import dict179 as adaptive
def gate(co,fade=320):
    g=np.zeros(len(co),np.float32);edges=np.flatnonzero(np.diff(np.r_[False,co,False]))
    for a,b in zip(edges[::2],edges[1::2]):
        i=np.arange(b-a);g[a:b]=np.minimum(1.,np.minimum(i,b-a-1-i)/max(1,fade))
    return g
def power(x):return float(np.mean(np.asarray(x,dtype=np.float64)**2))+1e-12
def blend(x,y,local,labels,who,alpha):
    own=local[labels.index(who)];total=local.sum(axis=0);co=own&(total>=2);solo=own&(total==1)
    if not co.any():return x.copy(),0.
    # Calibrate gain only from actual nearby exclusive speech. Do not
    # arbitrarily amplify the weak residual during overlapping words.
    gain=1.
    if solo.sum()>=.12*SR:
        gain=float(np.clip(np.sqrt(power(x[solo])/power(y[solo])),.75,1.5))
    g=gate(co)*alpha
    out=x.copy();active=g>0.
    out[active]=np.clip(x[active]+g[active]*(gain*y[active]-x[active]),-1.,1.)
    assert np.array_equal(out[~co],x[~co]) and len(out)==len(x) and np.isfinite(out).all()
    return out,float(np.sum(g>0.)/SR)
def prepare(audio,turns,raw,primary,chosen,modeldir):
    from overlap124 import anchors
    t=time.monotonic();labels,m,enrolled=enrollment(audio,turns,primary,raw)
    model=get_extractor(modeldir);profiles=anchors(model,audio,labels,m,enrolled)
    dic,noise,training=adaptive.enroll(audio,turns,raw,labels);enhanced={};stats=Counter()
    for i,q in enumerate(chosen):
        l,r=q['l'],q['r'];ids=q['labels'];x=audio[l:r]
        if len(ids)>4 or not all(s in dic and s in profiles for s in ids):stats['missingProfile']+=1;continue
        z=adaptive.separate(x,l,ids,raw,dic,noise,'activity');stats['attempted']+=1
        if z is None:continue
        local=mask_section(m,l,r);verified,status=identify(model,z,local,labels,ids,profiles);stats[status]+=1
        for k,method in verified.items():
            who=ids[k]
            if who not in targets(q):continue
            enhanced[(i,who)]=(z[k].copy(),local,labels)
            stats['verifiedTargets']+=1;stats['verifiedMultiTargets']+=int(len(ids)>2)
    return enhanced,dict(stats,trainingFrames=training,seconds=time.monotonic()-t)
def write_plan(path,chosen,audio,enhanced,alpha):
    nchanged=0;active=0.
    with path.open('wb') as f:
        f.write(struct.pack('<II',0x1870a51,len(chosen)))
        for i,q in enumerate(chosen):
            ids=q['labels'];n=len(q['rows'][0]);sel=targets(q)
            assert sel and set(sel)<=set(ids)
            f.write(struct.pack('<IIII',q['l'],q['r'],len(ids),n));f.write(struct.pack('<'+'I'*len(ids),*ids));f.write(np.asarray(q['rows'],dtype='<f4').tobytes());f.write(struct.pack('<I',sum(1<<ids.index(s) for s in sel)))
            for who in sel:
                k=(i,who);flag=bool(alpha>0. and k in enhanced)
                if flag:
                    y,local,labels=enhanced[k];x=audio[q['l']:q['r']];z,sec=blend(x,y,local,labels,who,alpha)
                    flag=bool(sec>0. and not np.array_equal(x,z))
                f.write(struct.pack('<I',int(flag)))
                if flag:
                    f.write(z.astype('<f4').tobytes());nchanged+=1;active+=sec
    return nchanged,active
def read(folder,audio,chosen,turns,enhanced,alpha):
    if not chosen:return [],[[],[]],{},0.,0,0.
    t=time.monotonic();pcm=folder/'front.pcm';plan=folder/'front.plan';out=folder/'front.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    audio.astype('<f4').tofile(pcm);n,sec=write_plan(plan,chosen,audio,enhanced,alpha)
    p=subprocess.run([exe,checkpoint,pcm,plan,out,'0'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if p.returncode:raise RuntimeError('enhanced joint adapter failed '+str(p.returncode))
    a,b,done=parse(out.read_text(encoding='utf8').splitlines(),chosen,turns)
    return a,b,done,time.monotonic()-t,n,sec
def test():
    n=SR;x=np.linspace(-.1,.1,n,dtype=np.float32);y=x*.4
    local=np.array([np.ones(n,bool),(np.arange(n)>=5000)&(np.arange(n)<10000)])
    z,sec=blend(x,y,local,[0,1],0,.65)
    assert np.array_equal(z[:5000],x[:5000]) and np.array_equal(z[10000:],x[10000:]) and sec>0
    assert abs(z[7500])<abs(x[7500]);assert z[5000]==x[5000] and z[9999]==x[9999]
    q=dict(l=0,r=SR,labels=[0,1],cores=[(5000,10000,0)],rows=[[.8]*13,[.7]*13])
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'test';a,b=write_plan(path,[q],x,{(0,0):(y,local,[0,1])},0.)
        assert (a,b)==(0,0.) and struct.unpack('<I',path.read_bytes()[-4:])[0]==0
        a,b=write_plan(path,[q],x,{(0,0):(y,local,[0,1])},.65)
        assert a==1 and b>0 and len(path.read_bytes())>SR*4
    print('FRONT187_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,modeldir,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('FRONT187_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,ps=plan_grouped(audio,turns,primary,raw,.30,False,'optimal',views,selected_only=True);planning=time.monotonic()-t
        enhanced,prep=prepare(audio,turns,raw,primary,chosen,modeldir) if chosen else ({},dict(seconds=0.))
        routes=[('original',0.),('light',.35),('strong',.65)];routes=routes[index%3:]+routes[:index%3]
        cache={}
        for name,alpha in routes:
            # Exact same audio+mask without verified alternatives: reuse
            # actual decode but charge the measured read and prep cost.
            key=alpha if enhanced else 0.
            if key in cache:ja,paths,done,rt,n,sec=cache[key]
            else:ja,paths,done,rt,n,sec=read(folder,audio,chosen,turns,enhanced,alpha);cache[key]=(ja,paths,done,rt,n,sec)
            assert len(done)==len(chosen)
            cores=[(a/SR,b/SR,s) for i in done for a,b,s in chosen[i]['cores']]
            for policy,words in [('greedy-confidence',ja),('recall-open',paths[1])]:
                t=time.monotonic();out,detail=verify(primary,words,turns,[(a,b) for a,b,s in cores],views,cv,scv,'confidence' if policy=='greedy-confidence' else 'open')
                seconds=basecost+planning+rt+(prep['seconds'] if alpha else 0.)+time.monotonic()-t
                diag=audit(ref,out,turns,dict(primary=primary,joint=words),dict(joint=cores))
                score(name+'-'+policy,out,seconds,dict(detail,plan=ps,enhancement=prep if alpha else {},enhancedTargets=n,enhancedSeconds=sec,jointReadSeconds=rt,selectedWords=len(words),diagnostic=diag))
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
        modeldir=Path(d);m=embedding_model(modeldir);del m
        for i,(case,prep) in enumerate(cases):
            try:
                ref=prep()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
                trial(case,fmt,audio,ref,cv[case],scv[case],modeldir,i)
            except Exception as e:failed+=1;print('FRONT187_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
