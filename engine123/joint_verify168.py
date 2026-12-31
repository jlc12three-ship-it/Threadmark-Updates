"""Conservative CTC word-verification ablation. Same targeted joint windows
as 16.4; fresh actual token probability and existing acoustic anchors.
No references in any gate, no generated lexical content or fake probabilities.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from posterior_mask_fast162 import prepare
from lattice import key,mid,word_support
from local_overlap_fusion import local_merge,overlap
from overlap_metrics124 import overlap_metrics
from pand159 import write_plan,mdl
from residual164 import plan_residual,select
import sequence147 as seq
import speaker139 as sp
SR=packing.SR
def read_joint(folder,audio,chosen,turns):
    if not chosen:return [],0.
    pcm=folder/'pand.pcm';path=folder/'pand.plan';out=folder/'pand.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    tick=time.monotonic();audio.astype('<f4').tofile(pcm);write_plan(path,chosen)
    p=subprocess.run([exe,checkpoint,pcm,path,out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if p.returncode:raise RuntimeError('joint native adapter failed '+str(p.returncode))
    words=[]
    for line in out.read_text(encoding='utf8').splitlines():
        i,s,a,b,n,minimum,mean,t=line.split('\t',7);i,s,a,b,n=map(int,(i,s,a,b,n));assert 0<=i<len(chosen)
        q=chosen[i];assert s in q['labels'] and 0<=a<=b<=int((q['r']-q['l'])*1000/SR)
        assert 0<=n<=64
        w=dict(text=t,start=q['l']/SR+a/1000,end=q['l']/SR+b/1000,speaker=s)
        if n:
            minimum=float(minimum);mean=float(mean);assert 0<=minimum<=mean<=1
            w['jointConfidence']=dict(count=n,minP=minimum,meanP=mean)
        if key(w) and overlap(w,turns) and any(x/SR<=mid(w)<y/SR for x,y,z in q['cores'] if z==s):words.append(w)
    return words,time.monotonic()-tick
def signature(w):return w['text'],w['start'],w['end']
def gate(w,primary,ja,views,turns,policy):
    if policy=='open':return True
    who=w['speaker'];t=mid(w);c=w.get('jointConfidence')
    # Independent actual word observation, same voice and close clock.
    votes=any(q.get('speaker')==who and key(q)==key(w) and abs(mid(q)-t)<=.30 for v in views.values() for q in v['words'])
    # Anchor chain: the target joint sequence shares an actual adjacent
    # same-speaker lexical event with the primary output. No inferred text.
    anchors=[]
    for q in ja:
        if q['speaker']!=who or q is w or key(q)==key(w) or abs(mid(q)-t)>.90:continue
        if any(p.get('speaker')==who and key(p)==key(q) and abs(mid(p)-mid(q))<=.27 for p in primary):anchors.append(mid(q))
    bracket=any(x<t-.05 for x in anchors) and any(x>t+.05 for x in anchors)
    support=word_support(w,turns).get(who,0.)
    if policy=='confidence':
        return votes or (c is not None and c['minP']>=.25 and c['meanP']>=.55)
    if policy=='anchored':
        return votes or (c is not None and c['minP']>=.25 and (bracket or (c['meanP']>=.70 and support>=.80 and bool(anchors))))
    raise ValueError('unknown gate')
def verify(primary,ja,turns,jcores,views,cv,scv,policy):
    keep={signature(w) for w in primary}
    merged,_,fs=local_merge(primary,ja,turns,jcores,False)
    allowed=[];removed=0
    for w in merged:
        if signature(w) in keep or gate(w,primary,ja,views,turns,policy):allowed.append(w)
        else:removed+=1
    jview={'joint':dict(family='packed',seconds=0.,words=ja,turns=turns,cores=jcores)}
    acts=seq.candidate_actions(allowed,turns,jview);p=seq.probabilities(mdl(scv),acts)
    blocked=0
    for i,a in enumerate(acts):
        if not gate(a['word'],primary,ja,views,turns,policy):p[i]=0.;blocked+=1
    out,s=seq.apply(allowed,turns,acts,p,.30,.70)
    eligible={i for i,w in enumerate(out) if any(a<=mid(w)<b for a,b in jcores) and any(key(w)==key(q) and abs(mid(w)-mid(q))<=.40 for q in ja)}
    actions=[a for a in sp.candidates(out,turns,dict(views,**jview)) if a['index'] in eligible]
    out,ss=sp.apply(out,actions,mdl(cv),.57,.46,.10)
    return out,dict(fusion=fs,sequence=s,speaker=ss,gatedLocalAdditions=removed,gatedSequenceActions=blocked)
def test():
    t=[dict(start=0.,end=2.,speaker=0),dict(start=0.,end=2.,speaker=1)]
    w=dict(text='yes',start=.5,end=.7,speaker=1,jointConfidence=dict(count=1,minP=.8,meanP=.8))
    assert gate(w,[],[w],{},t,'confidence') and not gate(w,[],[w],{},t,'anchored')
    no=dict(w);no.pop('jointConfidence')
    assert not gate(no,[],[no],{},t,'confidence')
    assert gate(no,[],[no],{'v':dict(words=[dict(no)])},t,'anchored')
    print('JOINT168_TESTS_PASS',flush=True)
def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR
    def score(variant,out,seconds,detail):
        print('JOINT168_RESULT',json.dumps(dict(case=name,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail)),flush=True)
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        score('native',base,bt,{})
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        ms=prepare(raw,len(audio),turns,v,maps);pt=time.monotonic()-tick
        with Worker(fmt,folder,'packed_worker158') as worker:
            tick=time.monotonic();r=worker.read(wav,v,mode='posterior');wd,_=dil.restore(r['words'],maps);expanded,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
        extra+=worker.closeSeconds
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)]),'packed':dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)}
        tick=time.monotonic();primary,stats=select(expanded,turns,views,cv,scv);primarycost=bt+extra+time.monotonic()-tick
        score('posterior-frozen',primary,primarycost,stats)
        tick=time.monotonic();chosen,jstats=plan_residual(audio,turns,primary,raw)
        ja,jread=read_joint(folder,audio,chosen,turns);jcores=[(a/SR,b/SR) for q in chosen for a,b,_ in q['cores']];jointcost=time.monotonic()-tick
        valid=sum('jointConfidence' in w for w in ja)
        print('JOINT168_COVERAGE',json.dumps(dict(case=name,words=len(ja),confidenceWords=valid)),flush=True)
        for mode in ('open','confidence','anchored'):
            tick=time.monotonic();out,s=verify(primary,ja,turns,jcores,views,cv,scv,mode)
            score('joint-'+mode,out,primarycost+jointcost+time.monotonic()-tick,dict(s,joint=jstats,jointReadSeconds=jread,jointCandidateWords=len(ja),confidenceWords=valid))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'] and name not in scv[name]['trainingCases']
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:failed+=1;print('JOINT168_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
