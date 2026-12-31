"""Pitch-preserving variable expansion only near overlapping target cores.
Clear context and voice primer stay at original speed. Local extra frames
for brief interruptions; exact monotone piecewise source clocks. Reuse a
persistent conditioned decoder across paired benchmark reads, charge each
route its own startup and shutdown. No reference enters planning.
"""
from pathlib import Path
import sys,os,wave,tempfile,time,json,copy
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd();sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import packed_target_plan as packing
import timewarp148 as dil
SR=packing.SR
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit
from speaker139 import candidates,apply

# Rate applies to contiguous target cores plus small acoustic margins only.
def segments(l,r,cores):
    spans=packing.join([(max(l,a-int(.12*SR)),min(r,b+int(.12*SR))) for a,b in cores],gap=int(.08*SR));out=[];pos=l
    for a,b in spans:
        if a>pos:out.append((pos,a,1.))
        # Short interruption <=0.8s including margins: more encoder frames.
        rate=.70 if b-a<=.80*SR else .80
        if b-a<480:rate=1.
        out.append((a,b,rate));pos=b
    if pos<r:out.append((pos,r,1.))
    assert out and out[0][0]==l and out[-1][1]==r and all(x[1]==y[0] for x,y in zip(out,out[1:]))
    return out

def shape(piece):
    return segments(*piece['window'],piece['cores'])

def length(seg):return sum(int(round((b-a)/rate)) for a,b,rate in seg)

def warp(audio,seg):
    out=[];edges=[];pos=0
    for a,b,rate in seg:
        src=audio[a:b];y=dil.stretch(src,rate) if rate<1. else src.copy()
        assert len(y)==round((b-a)/rate);out.append(y);edges.append([a,b,pos,pos+len(y)]);pos+=len(y)
    # Tiny click suppression at boundaries between WSOLA and unchanged
    # context. No samples are removed, shifted, or crossfaded across clocks.
    for i in range(1,len(out)):
        if seg[i-1][2]==seg[i][2]:continue
        n=min(64,len(out[i-1]),len(out[i]))
        if n>1:
            fade=np.linspace(.5,1.,n,dtype=np.float32);out[i-1][-n:]*=fade[::-1];out[i][:n]*=fade
    return np.concatenate(out).astype(np.float32),edges

def forward(p,edges):
    for a,b,l,r in edges:
        if a<=p<=b:return l+(p-a)*(r-l)/(b-a)
    raise ValueError('source point outside clock map')

def reverse(p,edges):
    for a,b,l,r in edges:
        if l<=p<=r:return a+(p-l)*(b-a)/(r-l)
    raise ValueError('virtual point outside clock map')

def virtual(audio,plan,cap=.44):
    n=len(audio);chunks=[];offset=0;maps=[];turns=[];packs=[];reserve=0;proposals=[];G=packing.GUARD;P=packing.PRIME
    for p in plan['packs']:
        cur=[];used=P+G
        for q in p['pieces']:
            z=shape(q);cost=packing.pad(length(z))
            if cost+P+G>packing.MAX_PACK:continue
            if cur and used+cost+G>packing.MAX_PACK:proposals.append((p,cur,used));cur=[];used=P+G
            used+=cost+(G if cur else 0);cur.append((q,z))
        if cur:proposals.append((p,cur,used))
    proposals.sort(key=lambda x:-sum(b-a for p,_ in x[1] for a,b in p['cores'])/x[2])
    def append(q):
        nonlocal offset
        a=offset;chunks.append(q);offset+=len(q);return a,offset
    for p,items,charge in proposals:
        if reserve+charge>n*cap:continue
        who=p['speaker'];new=dict(speaker=who,pieces=[],reservedSamples=charge)
        if p['primer']:
            a,b=p['primer'];l,r=append(audio[a:b].copy());new['primer']=[l,r];turns.append([l,r,who])
        else:new['primer']=None
        for q,z in items:
            a,b=q['window'];y,edges=warp(audio,z);l,r=append(y)
            def f(i):return l+int(round(forward(i,edges)))
            cores=[[f(x),f(y)] for x,y in q['cores'] if f(y)>f(x)]
            if not cores:raise ValueError('no mapped target core')
            new['pieces'].append(dict(window=[l,r],cores=cores));maps.append(dict(source=[a,b],virtual=[l,r],speaker=who,cores=q['cores'],edges=edges))
            for x,y,s in plan['turns']:
                x=max(x,a);y=min(y,b)
                if y>x and f(y)>f(x):turns.append([f(x),f(y),s])
        packs.append(new);reserve+=charge
    pcm=np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0,np.float32);v=dict(turns=turns,packs=packs)
    assert len(pcm)<=180*SR;packing.validate(v,len(pcm),int(n*cap));return pcm,v,maps,dict(packs=len(packs),pieces=len(maps),reservedSeconds=reserve/SR,virtualSeconds=len(pcm)/SR,targetSeconds=sum(b-a for q in maps for a,b in q['cores'])/SR)

def restore(words,maps):
    out=[];discard=0
    for w in words:
        a,b=w['start']*SR,w['end']*SR;who=w['speaker'];match=[]
        for q in maps:
            l,r=q['virtual']
            if q['speaker']==who and l<=a<=b<=r:
                x,y=reverse(a-l,q['edges']),reverse(b-l,q['edges'])
                if any(c<=(x+y)/2<d for c,d in q['cores']):match.append((x/SR,y/SR))
        if len(match)!=1:discard+=1;continue
        x,y=match[0];out.append(dict(w,start=x,end=y))
    return out,discard

def restrict(plan,maps):
    selected={(q['speaker'],tuple(q['source'])) for q in maps};out=[]
    for p in plan['packs']:
        pieces=[q for q in p['pieces'] if (p['speaker'],tuple(q['window'])) in selected]
        if pieces:out.append(dict(p,pieces=pieces,reservedSamples=packing.PRIME+packing.GUARD+sum(packing.pad(q['window'][1]-q['window'][0]) for q in pieces)+packing.GUARD*(len(pieces)-1)))
    return dict(plan,packs=out)

def test():
    n=SR*4;x=np.sin(np.arange(n,dtype=np.float32)*.08)*.1;p=dict(window=[0,n],cores=[[SR,SR+1800],[SR*2,SR*2+4000]])
    seg=shape(p);y,e=warp(x,seg);assert len(y)<len(dil.stretch(x,.8)) and len(y)>n
    for t in np.linspace(0,n,1001):assert abs(reverse(forward(t,e),e)-t)<1e-7
    plan=dict(turns=[[0,n,0],[SR,SR+1800,1]],packs=[dict(speaker=1,primer=None,pieces=[p],reservedSamples=n+packing.PRIME+packing.GUARD)])
    wav,v,mp,stats=virtual(np.tile(x,3),plan,.9);assert stats['pieces']==1
    q=mp[0];a=forward(SR+60,q['edges']);b=forward(SR+600,q['edges']);got,rej=restore([dict(text='yes',start=a/SR,end=b/SR,speaker=1)],mp)
    assert rej==0 and abs(got[0]['start']-(SR+60)/SR)<1e-7
    print('ADAPTIVE148_TESTS_PASS',flush=True)

def trial(name,fmt,audio,ref,cv):
    from vox_trial import native_pipeline
    from rawpair124 import fused
    from risk_recheck144 import Worker
    duration=len(audio)/SR;res=[]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,folder,.20);turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);bt=time.monotonic()-t
        views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,duration)])}
        tick=time.monotonic();p,ps=packing.plan(audio,turns,base,.30);pt=time.monotonic()-tick
        tick=time.monotonic();normal,nv,nm,ns=dil.virtual_plan(audio,p);nt=time.monotonic()-tick
        tick=time.monotonic();same=restrict(p,nm);local,lv,lm,ls=virtual(audio,same);lt=time.monotonic()-tick
        assert {(q['speaker'],tuple(q['source'])) for q in nm}=={(q['speaker'],tuple(q['source'])) for q in lm},'paired cores changed'
        tick=time.monotonic();boost,bps=packing.plan(audio,turns,base,.36);boost,bv,bm,bs=virtual(audio,boost);btime=time.monotonic()-tick
        res.append(('baseline',base,bt,{}))
        with Worker(fmt,folder) as worker:
            for mode,wav,plan,maps,stats,prepare_time,restore_words in [('uniform',normal,nv,nm,ns,pt+nt,dil.restore),('target-only',local,lv,lm,ls,pt+lt,restore),('target-expanded',boost,bv,bm,bs,btime,restore)]:
                rt=time.monotonic();read=worker.read(wav,plan);wd,rejected=restore_words(read['words'],maps);cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']];out,_,fs=local_merge(base,wd,turns,cores,False);extra=prepare_time+worker.boot+time.monotonic()-rt
                res.append((mode,out,bt+extra,dict(plan=stats,fusion=fs,decodedSeconds=read['decodedSeconds'],rejected=rejected)))
                views[mode]=dict(family='packed',seconds=extra,words=wd,turns=turns,cores=cores)
                tick=time.monotonic();a=candidates(out,turns,{'native':views['native'],mode:views[mode]});mdl=(np.array(cv['mean']),np.array(cv['scale']),np.array(cv['coefficients']));o,s=apply(out,a,mdl,.57,.46,.10)
                res.append((mode+'-speaker',o,bt+extra+time.monotonic()-tick,dict(plan=stats,fusion=s)))
        for mode,out,elapsed,stats in res:
            if mode!='baseline':elapsed+=worker.closeSeconds
            print('ADAPTIVE148_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=duration/elapsed,details=stats)),flush=True)
        for k in views:
            if k!='native':views[k]['seconds']+=worker.closeSeconds
        emit(make(name,ref,base,turns,views,bt,duration))

if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    cv=json.loads((ROOT/'engine123'/'speaker143-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for name,prep in cases:
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert name not in cv[name]['trainingCases'];trial(name,fmt,audio,ref,cv[name])
        except Exception as e:
            failed+=1;print('ADAPTIVE148_FAILURE',name,type(e).__name__,str(e)[:500],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
