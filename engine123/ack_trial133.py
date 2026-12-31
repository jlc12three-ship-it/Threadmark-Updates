"""Short interrupt recovery from the native recording, no reference input.
Real mixed-mono qualification DEVELOPMENT clips only. No transcript generation;
only calibrated, same-speaker acoustic examples of observed acknowledgements.
"""
from pathlib import Path
import os,sys,time,json,wave,tempfile
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import ack_templates133 as ack
import overlap124 as core
import adaptive_overlap as adaptive
from vox_trial import SR,FRAME,native_pipeline,enrollment,intervals
from short_residual import residual_identity
from speaker_path import assign
from rawpair124 import fused
from lattice import key,word_support,mid,intersection
from overlap_metrics124 import overlap_metrics
from evidence124 import timed_pairs,exclusive_map,make,emit
from scoring import reference_rows,hypothesis_rows,overlapping
from fusion import doc

# Cheap bounded elastic alignment; same function used for calibration and
# deployment. Three fixed piecewise-linear monotonic time paths per direction.
# No costly Python-loop DTW or training-runtime compiler dependency.
GRID=np.linspace(0.,1.,24,dtype=np.float32)
WARP=np.stack([np.interp(GRID,[0.,.5,1.],[0.,m,1.]) for m in (.32,.40,.50,.60,.68)])
def elastic(a,b):
    n,m=len(a),len(b)
    if min(n,m)<3 or max(n,m)/min(n,m)>2.15:return 1e6
    aa=a[np.rint(GRID*(n-1)).astype(int)]
    bb=b[np.rint(WARP*(m-1)).astype(int)]
    cc=b[np.rint(GRID*(m-1)).astype(int)]
    dd=a[np.rint(WARP*(n-1)).astype(int)]
    return float(min(np.min(np.mean((aa-bb)**2,axis=(1,2))),np.min(np.mean((cc-dd)**2,axis=(1,2)))))

def examples(audio,base,turns):
    out=[];pending=defaultdict(list)
    for w in base:
        who=w.get('speaker');k=key(w);a,b=w['start'],w['end']
        if who is None or len(k)!=1 or not .075<=b-a<=.75:continue
        # Look beyond the word clock to avoid contamination by transitions.
        p=dict(start=max(0.,a-.025),end=min(len(audio)/SR,b+.025),text=w['text'])
        s=word_support(p,turns)
        if s.get(who,0)<.92 or any(v>.05 for j,v in s.items() if j!=who):continue
        label=k[0] if k[0] in ack.ACK else '<other>'
        f=ack.features(audio[max(0,int((a-.01)*SR)):min(len(audio),int((b+.01)*SR))])
        if f is not None:pending[who,label].append(dict(speaker=who,label=label,f=f))
    # Distribute the samples over the recording, instead of preferentially
    # learning the first few words. No reference labels used here.
    for (who,label),v in pending.items():
        n=min(len(v),24 if label=='<other>' else 7)
        out.extend(v[i] for i in np.linspace(0,len(v)-1,n,dtype=int))
    return out

def propose(audio,labels,m,base,trained,allowed,cap=.22):
    n=len(audio);count=m.sum(axis=0);proposals=[]
    for i,who in enumerate(labels):
        if who not in trained or who not in allowed:continue
        for a,b in intervals(m[i]):
            if not 4<=b-a<=42:continue
            st=a*FRAME/SR;en=min(n,b*FRAME)/SR
            if np.any(count[a:b]>2):continue
            opponents=[(int(np.sum(m[j,a:b]&(count[a:b]==2))),j) for j in range(len(labels)) if j!=i and labels[j] in trained]
            if not opponents:continue
            overlap,j=max(opponents)
            if overlap<3 or overlap/(b-a)<.35:continue
            # Require a real, observed other speaker word crossing the
            # interruption. Unknown/same-speaker reads veto added text.
            w0=dict(start=st,end=en)
            near=[w for w in base if key(w) and intersection(w,w0)>.025]
            if any(w.get('speaker') in (who,None) for w in near):continue
            if not any(w.get('speaker')==labels[j] for w in near):continue
            l=max(0,a*FRAME-int(.65*SR));h=min(n,b*FRAME+int(.65*SR));pair=(who,labels[j])
            other=[k for k in range(len(labels)) if k not in (i,j)]
            if other and np.mean(np.any(m[other,l//FRAME:(h+FRAME-1)//FRAME],axis=0))>.10:continue
            proposals.append((overlap/(b-a),overlap,l,h,a*FRAME,min(n,b*FRAME),pair))
    spent=0;chosen=[]
    for _,ov,l,h,a,b,pair in sorted(proposals,key=lambda q:(-q[0],-q[1],q[2])):
        if spent+h-l>n*cap:continue
        chosen.append((l,h,a,b,pair));spent+=h-l
    return chosen,dict(proposals=len(proposals),windows=len(chosen),targetSeconds=spent/SR)

def isolate(model,audio,turns,labels,m,enroll,trained,noise,chosen):
    stats=Counter();pending=defaultdict(list);good=[]
    for l,h,a,b,pair in chosen:
        if any(w not in enroll for w in pair):stats['noAnchor']+=1;continue
        y=adaptive.separate(audio[l:h],pair,turns,l/SR,trained,noise)
        if y is None or not np.isfinite(y).all():stats['separationFailure']+=1;continue
        local=core.sample_mask(m,l,h);mapping,sim=core.identity(model,y,local,labels,pair,enroll)
        if mapping is not None:
            if tuple(mapping)!=(0,1):stats['contradiction']+=1;continue
            method='twoSided'
        else:
            rescue=residual_identity(y,local,labels,pair,sim)
            if rescue is None or tuple(rescue[0])!=(0,1):stats['ambiguous']+=1;continue
            method='residual'
        # Independently pool short residuals before accepting any of them;
        # two-sided identity is already individually verified.
        clip=y[0,max(0,a-l-160):min(h-l,b-l+160)].copy()
        if np.mean(clip*clip)<1e-8:stats['silent']+=1;continue
        rec=(a,b,pair[0],clip,method)
        if method=='twoSided':good.append(rec);stats['twoSided']+=1
        else:pending[pair[0]].append(rec)
    for who,rows in pending.items():
        v=core.embed(model,np.concatenate([r[3] for r in rows])[:4*SR]) if sum(len(r[3]) for r in rows)>=.75*SR else None
        if v is None:stats['poolInsufficient']+=len(rows);continue
        own=float(v@enroll[who]);runner=max((float(v@a) for j,a in enroll.items() if j!=who),default=-1.)
        if own>=.40 and own-runner>=.12:good+=rows;stats['pooled']+=len(rows)
        else:stats['poolRejected']+=len(rows)
    return good,dict(stats)

def enrich(audio,turns,base,model):
    tick=time.monotonic();training=examples(audio,base,turns)
    # Use fast, bounded distance for both training and test; calibrating on
    # clean pseudo-labels isn't proof of overlap precision.
    ack.distance=elastic
    calibrated,stats=ack.calibrate(training);train_time=time.monotonic()-tick
    stats=dict(stats,trainingSeconds=train_time)
    if calibrated is None:return base,[],stats,time.monotonic()-tick
    allowed={who for who,k in calibrated[-1]}
    labels,m,seed=enrollment(audio,turns,base)
    enroll=core.anchors(model,audio,labels,m,seed)
    trained,noise=adaptive.train(audio,turns)
    chosen,plan=propose(audio,labels,m,base,trained,allowed)
    isolated,ident=isolate(model,audio,turns,labels,m,enroll,trained,noise,chosen)
    out=list(base);added=[];veto=Counter()
    for a,b,who,clip,method in sorted(isolated,key=lambda q:q[0]):
        v=ack.classify(clip,who,calibrated)
        if v is None:veto['classifierRejected']+=1;continue
        w=dict(start=a/SR,end=b/SR,text=v['text'],speaker=who)
        if any(key(q)==key(w) and abs(mid(q)-mid(w))<.45 for q in out):veto['echo']+=1;continue
        if any(q.get('speaker') in (who,None) and intersection(q,w)>.025 for q in out if key(q)):veto['conflict']+=1;continue
        out.append(w);added.append(w)
    out.sort(key=lambda w:(w['start'],w['end']))
    return out,added,dict(stats,**plan,identity=ident,veto=dict(veto),added=len(added)),time.monotonic()-tick

def category_score(ref,words,turns):
    rr=sorted(reference_rows(ref),key=lambda q:(q[1],q[3]));hh=sorted(hypothesis_rows(doc(words,turns)),key=lambda q:(q[1],q[3]))
    ov=overlapping(rr);mp=exclusive_map(rr,hh);pairs=timed_pairs(rr,hh);stats={}
    for label,select in [('ack',lambda w:w in ack.ACK),('other',lambda w:w not in ack.ACK)]:
        ix={i for i,x in enumerate(rr) if ov[i] and select(x[0])}
        stats[label]=dict(reference=len(ix),matched=sum(i in ix for i,j in pairs),speakerCorrect=sum(i in ix and mp.get(hh[j][3])==rr[i][3] for i,j in pairs))
    return stats

def run_case(name,fmt,audio,ref,model):
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);base_seconds=time.monotonic()-t
        out,added,stats,extra=enrich(audio,turns,base,model)
        assert all(w in out for w in base),'original words lost'
        length=len(audio)/SR
    # No scoring or reference access before the complete transcript freezes.
    for mode,words,elapsed in [('baseline',base,base_seconds),('ack',out,base_seconds+extra)]:
        print('ACK133_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,words,turns),categories=category_score(ref,words,turns),seconds=elapsed,speed=length/elapsed,stats=stats if mode=='ack' else {})),flush=True)
    emit(make(name,ref,base,turns,{'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,length)]),'ack':dict(family='ack',seconds=extra,words=added,turns=turns,cores=[(w['start'],w['end']) for w in added])},base_seconds,length))

def test():
    ack.distance=elastic;ack.test()
    # Short overlapping, untranscribed second voice; unknown words veto it.
    n=2*SR;labels=[0,1];m=np.zeros((2,n//FRAME),bool);m[0,15:70]=True;m[1,40:54]=True
    base=[dict(start=.70,end=1.12,text='test',speaker=0)]
    assert len(propose(np.zeros(n),labels,m,base,{0:1,1:1},{1},.95)[0])==1
    assert not propose(np.zeros(n),labels,m,base+[dict(start=.8,end=.94,text='test',speaker=None)],{0:1,1:1},{1},.95)[0]
    print('ACK133_TRIAL_TESTS_PASS',flush=True)

if __name__=='__main__':
    if '--test' in sys.argv:test();raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ['QA_CASE'];fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))] if family=='ami' else [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        model=core.embedding_model(Path(d));failed=0
        for name,prepare_case in cases:
            try:
                ref=prepare_case()
                with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
                run_case(name,fmt,audio,ref,model)
            except Exception as e:
                failed+=1;print('ACK133_CASE_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
        if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
