"""Targeted joint-speaker CTC experiment. Public development audio only.
Model trained partly on AMI; no independent qualification claim from AMI.
All inference local, no run payload contains transcripts or raw activity.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,struct,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
SR=packing.SR
from lattice import key,mid,word_support
from local_overlap_fusion import local_merge,overlap
from overlap_metrics124 import overlap_metrics
import sequence147 as seq
import speaker139 as sp
HOP=1280;RAW=160
def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def make_windows(turns,first_plan,audio,raw):
    dur=len(audio);p=np.asarray(raw['rawActivity10ms'],dtype=np.float32)
    assert p.ndim==2 and p.shape[0]>0 and p.shape[1]>=2 and p.shape[1]<=64 and np.isfinite(p).all() and (p>=-1e-6).all() and (p<=1+1e-6).all()
    assert abs(len(p)*RAW-dur)<=int(.5*SR),(p.shape,dur)
    p=np.clip(p,0.,1.)
    proposed=[(a,b,pack['speaker']) for pack in first_plan['packs'] for piece in pack['pieces'] for a,b in piece['cores']]
    pre=packing.join([(max(0,a-int(.80*SR)),min(dur,b+int(.80*SR))) for a,b,s in proposed],gap=0)
    proposals=[]
    for a,b in pre:
        # Bound compute and avoid a 30s window just because two cores touch.
        for l in range(a//HOP*HOP,min(dur,b),14*SR):
            r=min(dur,((min(b,l+14*SR)+HOP-1)//HOP)*HOP)
            if r-l<.32*SR:continue
            cores=[(max(l,x),min(r,y),s) for x,y,s in proposed if min(r,y)>max(l,x)]
            if not cores:continue
            labels=sorted({q['speaker'] for q in turns if min(r/SR,q['end'])-max(l/SR,q['start'])>=.08}|{s for _,_,s in cores})
            if len(labels)<2 or len(labels)>8 or any(s<0 or s>=p.shape[1] for s in labels):continue
            cost=(r-l)*len(labels);risk=sum(y-x for x,y,s in cores)
            proposals.append((risk/max(1,cost),l,r,labels,cores,cost))
    chosen=[];spent=0
    # This initial probe processes at most 25% recording-duration-equivalent
    # speaker samples. Multi-speaker rows are explicitly charged, no hidden pass.
    for _,l,r,labels,cores,cost in sorted(proposals,key=lambda x:(-x[0],x[1])):
        if spent+cost>dur*.25 or any(min(r,x['r'])>max(l,x['l']) for x in chosen):continue
        n=(r-l+HOP-1)//HOP;rows=[]
        for who in labels:
            col=p[:,who];cs=np.r_[0.,np.cumsum(col,dtype=np.float64)]
            def integral(s):
                z=np.clip(s/RAW,0.,len(col));i=min(int(z),len(col)-1);return cs[i]+(z-i)*col[i]
            rows.append([float(np.clip((integral(min(r,v+HOP))-integral(v))/((min(r,v+HOP)-v)/RAW),0.,1.)) for v in range(l,r,HOP)])
        assert all(len(row)==n for row in rows)
        chosen.append(dict(l=l,r=r,labels=labels,cores=cores,rows=rows));spent+=cost
    chosen.sort(key=lambda q:q['l']);return chosen,dict(windows=len(chosen),speakerSeconds=spent/SR,sourceSeconds=sum(q['r']-q['l'] for q in chosen)/SR,proposals=len(proposals))
def write_plan(path,chosen):
    with path.open('wb') as f:
        f.write(struct.pack('<II',0x1590a51,len(chosen)))
        for q in chosen:
            n=len(q['rows'][0]);f.write(struct.pack('<IIII',q['l'],q['r'],len(q['labels']),n));f.write(struct.pack('<'+'I'*len(q['labels']),*q['labels']));f.write(np.asarray(q['rows'],dtype='<f4').tobytes())
def read_joint(folder,audio,chosen,turns):
    if not chosen:return [],0.
    pcm=folder/'pand.pcm';path=folder/'pand.plan';out=folder/'pand.words'
    exe=ROOT/'engine123/pand-build/bin/Release/pand_probe.exe';checkpoint=ROOT/'engine123/pand-model/Pandemonium-Q8_0.gguf'
    tick=time.monotonic();audio.astype('<f4').tofile(pcm);write_plan(path,chosen)
    # Native model output is local temporary data only; neither stdout
    # nor stderr (which can include sample text) is exported to CI logs.
    p=subprocess.run([exe,checkpoint,pcm,path,out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=300)
    if p.returncode:
        log=p.stderr.decode('utf8','replace').splitlines()
        safe=next((l for l in reversed(log) if l.startswith('PAND159_ERROR ')),'no adapter diagnostic')
        raise RuntimeError('joint probe return '+str(p.returncode)+': '+safe[:180])
    words=[]
    for line in out.read_text(encoding='utf8').splitlines():
        i,s,a,b,t=line.split('\t',4);i,s,a,b=map(int,(i,s,a,b));assert 0<=i<len(chosen)
        q=chosen[i];assert s in q['labels'] and 0<=a<=b<=int((q['r']-q['l'])*1000/SR)
        w=dict(text=t,start=q['l']/SR+a/1000,end=q['l']/SR+b/1000,speaker=s)
        if key(w) and overlap(w,turns) and any(x/SR<=mid(w)<y/SR for x,y,z in q['cores'] if z==s):words.append(w)
    return words,time.monotonic()-tick
def test():
    audio=np.zeros(120*SR,np.float32);p=np.full((12000,2),.7,np.float32)
    turns=[dict(start=0.,end=8.,speaker=0),dict(start=1.,end=4.,speaker=1)]
    plan=dict(packs=[dict(speaker=1,pieces=[dict(cores=[[2*SR,3*SR]])])])
    chosen,s=make_windows(turns,plan,audio,dict(rawActivity10ms=p.tolist()));assert len(chosen)==1 and chosen[0]['labels']==[0,1]
    assert s['speakerSeconds']<=30 and abs(chosen[0]['rows'][0][0]-.7)<1e-6
    print('PAND159_TESTS_PASS',flush=True)
def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();prior=os.environ.get('TM_RAW_ACTIVITY');os.environ['TM_RAW_ACTIVITY']='1'
        try:raw,_,_=native_pipeline(fmt,audio,folder,.20)
        finally:
            if prior is None:os.environ.pop('TM_RAW_ACTIVITY',None)
            else:os.environ['TM_RAW_ACTIVITY']=prior
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        res.append(('baseline',base,bt,{}))
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);plan_time=time.monotonic()-tick
        tick=time.monotonic();wav,v,maps,vs=dil.virtual(audio,p);pt=time.monotonic()-tick;cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        native=dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])
        with Worker(fmt,folder) as worker:
            tick=time.monotonic();r=worker.read(wav,v);wd,rejected=dil.restore(r['words'],maps);expanded,_,fs=local_merge(base,wd,turns,cores,False);extra=plan_time+pt+worker.boot+time.monotonic()-tick
        extra+=worker.closeSeconds
        packed=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)
        tick=time.monotonic();chosen,stats=make_windows(turns,p,audio,raw);jt=time.monotonic()-tick
        ja,jread=read_joint(folder,audio,chosen,turns);jcores=[(a/SR,b/SR) for q in chosen for a,b,_ in q['cores']]
        pv=dict(family='packed',seconds=jt+jread,words=ja,turns=turns,cores=jcores)
        assert name not in cv['trainingCases'] and name not in scv['trainingCases']
        for variant,initial,views,init in [('expanded',expanded,{'native':native,'packed':packed},extra),('joint-only',base,{'native':native,'joint':pv},plan_time+jt+jread),('joint-residual',expanded,{'native':native,'packed':packed,'joint':pv},extra+jt+jread)]:
            tick=time.monotonic();out=initial
            if variant!='expanded':out,_,_=local_merge(out,ja,turns,jcores,False)
            a=seq.candidate_actions(out,turns,views);o,ss=seq.apply(out,turns,a,seq.probabilities(mdl(scv),a),.30,.70);ac=sp.candidates(o,turns,views);o,spstats=sp.apply(o,ac,mdl(cv),.57,.46,.10)
            res.append((variant,o,bt+init+time.monotonic()-tick,dict(joint=stats,jointReadSeconds=jread,jointCandidateWords=len(ja),sequence=ss,speaker=spstats)))
        for mode,out,elapsed,details in res:print('PAND159_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=details)),flush=True)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:
            failed+=1;print('PAND159_FAILURE',name,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
