"""Bounded native alternative token paths from reused encoder activations.
Real model near-tie branches, no text generation or reference-driven
selection. Require a following same-speaker acoustic word anchor before
a new overlap word can enter conservative fusion. Benchmark actual cost.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import adaptive_dilation148 as dil
from lattice import key,mid,width
from local_overlap_fusion import local_merge,overlap
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit
import speaker139 as speaker
import sequence147 as seq
SR=packing.SR

def mdl(c):return tuple(np.asarray(c[k]) for k in ('mean','scale','coefficients'))
def restore_alt(words,maps):
    out=[]
    for w in words:
        a,b=w['start']*SR,w['end']*SR;who=w['speaker'];hit=[]
        for q in maps:
            l,r=q['virtual']
            if q['speaker']==who and l<=a<=b<=r:
                x,y=dil.reverse(a-l,q['edges']),dil.reverse(b-l,q['edges'])
                core=any(c<=(x+y)/2<d for c,d in q['cores'])
                hit.append((x/SR,y/SR,core))
        if len(hit)==1:
            x,y,core=hit[0];out.append(dict(w,start=x,end=y,inCore=core))
    return out

def anchored(alts,base,primary,turns):
    by=defaultdict(list)
    for w in alts:
        if key(w):by[w['branchId']].append(w)
    fixed=base+primary;out=[];stats=defaultdict(int)
    def matches(a,b):
        return a['speaker']==b.get('speaker') and key(a)==key(b) and abs(mid(a)-mid(b))<=.30
    for path in by.values():
        anchors=[w for w in path if any(matches(w,p) for p in fixed)]
        for w in path:
            if not w['inCore'] or not .03<=width(w)<=1.6 or not overlap(w,turns) or any(matches(w,p) for p in fixed):continue
            # A complete word and following acoustic match protect against
            # false continuations after an uncertain alternate token.
            if not any(.045<mid(z)-mid(w)<=.95 for z in anchors):stats['noFollowingAnchor']+=1;continue
            if any(key(w)==key(p) and abs(mid(w)-mid(p))<=.25 and p.get('speaker')!=w['speaker'] for p in fixed):stats['echoRejected']+=1;continue
            if any(matches(w,p) for p in out):continue
            out.append({k:w[k] for k in ('text','start','end','speaker')});stats['candidate']+=1
    return out,dict(stats)

def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    b=[dict(text='later',start=1.5,end=1.7,speaker=1)]
    a=[dict(text='yes',start=1.15,end=1.35,speaker=1,branchId=1,inCore=True,gap=.4),dict(b[0],branchId=1,inCore=True,gap=.4)]
    assert anchored(a,b,[],t)[0][0]['text']=='yes'
    assert not anchored(a[:1],b,[],t)[0]
    print('BRANCH156_TESTS_PASS',flush=True)

def trial(name,fmt,audio,ref,cv,scv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();raw,_,_=native_pipeline(fmt,audio,folder,.20);turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-tick
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])};res.append(('baseline',base,bt,{}))
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.36);wav,v,maps,vs=dil.virtual(audio,p);pt=time.monotonic()-tick;cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        greedy=None
        with Worker(fmt,folder,'packed_worker156') as worker:
            for mode in ('soft-primed','branch'):
                tick=time.monotonic();read=worker.read(wav,v,mode=mode);wd,rejected=dil.restore(read['words'],maps);out,_,fs=local_merge(base,wd,turns,cores,False);extra=pt+worker.boot+time.monotonic()-tick
                if greedy is None:greedy=wd
                elif wd!=greedy:raise ValueError('alternate decoder changed primary greedy output')
                detail=dict(plan=vs,decodedSeconds=read['decodedSeconds'],fusion=fs,branches=read.get('branches',0),branchJointSteps=read.get('branchJointSteps',0))
                if mode=='soft-primed':
                    res.append((mode,out,bt+extra,detail));views['packed']=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)
                    v2={'native':views['native'],'packed':views['packed']}
                else:
                    tick=time.monotonic();alt=restore_alt(read.get('alternateWords',[]),maps);safe,stats=anchored(alt,base,wd,turns);out,_,fs=local_merge(out,safe,turns,cores,False);extra+=time.monotonic()-tick
                    detail=dict(detail,alternateWords=len(alt),anchored=stats,fusion=fs)
                    res.append((mode,out,bt+extra,detail))
                    # Full actual alternate acoustic evidence is exported
                    # only with opaque ids for score-only diagnostics.
                    views['branch']=dict(family='packed',seconds=extra,words=[{k:w[k] for k in ('text','start','end','speaker')} for w in alt if w['inCore']],turns=turns,cores=cores)
                    # Runtime selector receives only confirmed branch paths.
                    v2={'native':views['native'],'packed':views['packed'],'branch':dict(family='packed',seconds=0.,words=safe,turns=turns,cores=cores)}
                assert name not in cv['trainingCases'] and name not in scv['trainingCases']
                tick=time.monotonic();a=seq.candidate_actions(out,turns,v2);o,s=seq.apply(out,turns,a,seq.probabilities(mdl(scv),a),.30,.70);ac=speaker.candidates(o,turns,v2);o,ss=speaker.apply(o,ac,mdl(cv),.57,.46,.10);res.append((mode+'-sequence-speaker',o,bt+extra+time.monotonic()-tick,dict(detail,sequence=s,speaker=ss)))
        for mode,out,elapsed,details in res:
            if mode!='baseline':elapsed+=worker.closeSeconds
            print('BRANCH156_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=details)),flush=True)
        for k in views:
            if k!='native':views[k]['seconds']+=worker.closeSeconds
        emit(make(name,ref,base,turns,views,bt,duration))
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
                assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,SR);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref,cv[name],scv[name])
        except Exception as e:
            failed+=1;print('BRANCH156_FAILURE',name,type(e).__name__,str(e)[:500],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
