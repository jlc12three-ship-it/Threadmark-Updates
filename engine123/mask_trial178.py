"""Native model clock / diarized activity calibration for joint overlap.
Same real PCM and exact source windows across all paired routes. Only
conditioning activity changes; no output timewarp or reference supervision.
"""
from pathlib import Path
import sys,os,time,json,tempfile,wave,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from optimal175 import plan_grouped,SR,HOP,RAW
from posterior158 import checked
from shared166 import acoustic,select
from optimal_trial175 import read
from joint_verify168 import verify
from overlap_metrics124 import overlap_metrics
def union_intervals(turns,who):
    out=[]
    for a,b in sorted((float(q['start'])*SR,float(q['end'])*SR) for q in turns if q['speaker']==who):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out
def occupancy(edges,intervals):
    n=np.zeros(len(edges)-1,np.float64)
    for l,r in intervals:n+=np.maximum(0.,np.minimum(edges[1:],r)-np.maximum(edges[:-1],l))
    return np.clip(n/np.diff(edges),0.,1.)
def integral_pool(p,edges,lo,hi,shift=0):
    c=np.vstack([np.zeros((1,p.shape[1])),np.cumsum(p,axis=0,dtype=np.float64)])
    z=np.clip(np.clip(edges+shift,lo,hi)/RAW,0,len(p));ix=np.minimum(z.astype(int),len(p)-1)
    u=c[ix]+(z-ix)[:,None]*p[ix]
    return np.clip(np.diff(u,axis=0)/(np.diff(edges)[:,None]/RAW),0.,1.)
def short_peak(p,edges,base,occ,cores,labels):
    out=base.copy()
    for j,who in enumerate(labels):
        short=[(a,b) for a,b,s in cores if s==who and b-a<=.64*SR]
        if not short:continue
        support=occupancy(edges,short)
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            if support[i]<=0 or occ[i,j]<=0:continue
            lo=max(0,int(a//RAW));hi=min(len(p),int(np.ceil(b/RAW)))
            if hi<=lo:continue
            peak=float(p[lo:hi,j].max())
            # Strengthen genuine short target activity without treating
            # an entire native frame as active on a single 10ms spike.
            boosted=.90*peak*(.5+.5*np.sqrt(occ[i,j]))
            out[i,j]=max(base[i,j],boosted)
    return np.clip(out,0.,1.)
def transform(chosen,turns,p,mode):
    out=[]
    for q in chosen:
        edges=np.r_[np.arange(q['l'],q['r'],HOP),q['r']].astype(np.float64)
        labels=q['labels'];cols=p[:,labels]
        base=np.asarray(q['rows'],np.float64).T
        calc=integral_pool(cols,edges,q['l'],q['r'])
        assert np.allclose(calc,base,rtol=0.,atol=1e-8),'source clock mismatch'
        occ=np.stack([occupancy(edges,union_intervals(turns,who)) for who in labels],axis=1)
        if mode=='raw':rows=base
        elif mode=='turn-blend':rows=.55*base+.45*occ
        elif mode=='short-peak':rows=short_peak(cols,edges,base,occ,q['cores'],labels)
        elif mode=='centered':rows=integral_pool(cols,edges,q['l'],q['r'],-HOP//2)
        else:raise ValueError('unknown mask mode')
        assert rows.shape==base.shape and np.isfinite(rows).all() and (rows>=0).all() and (rows<=1).all()
        out.append(dict(q,rows=rows.T.tolist()))
    return out
def scalar(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def test():
    assert json.loads(json.dumps({'cells':np.int64(7),'seconds':np.float32(1.5)},default=scalar))=={'cells':7,'seconds':1.5}
    p=np.zeros((24,2));p[1:3,1]=.9;p[:,0]=.8
    edges=np.array([0.,1280.,2560.,3840.]);base=integral_pool(p,edges,0,3840)
    q=dict(l=0,r=3840,labels=[0,1],rows=base.T.tolist(),cores=[(160,480,1)])
    turns=[dict(start=0.,end=.24,speaker=0),dict(start=.01,end=.03,speaker=1)]
    raw=transform([q],turns,p,'raw')[0];assert raw['rows']==q['rows']
    blend=transform([q],turns,p,'turn-blend')[0];assert abs(blend['rows'][1][0]-(.55*.225+.45*.25))<1e-8
    boosted=transform([q],turns,p,'short-peak')[0]
    assert boosted['rows'][1][0]>raw['rows'][1][0] and boosted['rows'][1][1:]==raw['rows'][1][1:] and boosted['rows'][0]==raw['rows'][0]
    centered=transform([q],turns,p,'centered')[0];assert abs(centered['rows'][0][0]-.4)<1e-8
    assert q['rows']==base.T.tolist()
    assert np.allclose(occupancy(edges,union_intervals([dict(start=0.,end=.07,speaker=0),dict(start=.03,end=.10,speaker=0)],0)),[1.,.25,0.])
    print('MASK178_TESTS_PASS',flush=True)
def trial(case,fmt,audio,ref,cv,scv,index):
    duration=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);row=acoustic(fmt,folder,audio,'shared');select(row,cv,scv)
        primary=row['result'];raw=row['raw'];turns=raw['diarization'];views=row['views'];basecost=row['cost']
        def score(variant,out,seconds,detail):
            print('MASK178_RESULT',json.dumps(dict(case=case,variant=variant,metrics=overlap_metrics(ref,out,turns),seconds=seconds,speed=duration/seconds,details=detail),default=scalar),flush=True)
        score('shared-posterior',primary,basecost,row['detail'])
        t=time.monotonic();chosen,stats=plan_grouped(audio,turns,primary,raw,.25,False,'optimal',views);p=checked(raw,len(audio),turns);common=time.monotonic()-t
        modes=['raw','turn-blend','short-peak','centered'];modes=modes[index%4:]+modes[:index%4]
        cache={}
        for mode in modes:
            t=time.monotonic();adapted=transform(chosen,turns,p,mode)
            changed=int(sum(np.count_nonzero(np.abs(np.asarray(a['rows'])-np.asarray(b['rows']))>1e-6) for a,b in zip(chosen,adapted)));signature=hashlib.sha256(json.dumps(adapted,sort_keys=True,separators=(',',':')).encode()).digest();planwall=time.monotonic()-t
            reused=signature in cache
            if reused:ja,done,rt=cache[signature]
            else:ja,done,rt=read(folder,audio,adapted,turns,None);cache[signature]=(ja,done,rt)
            assert len(done)==len(chosen)
            jcores=[(a/SR,b/SR) for i in done for a,b,_ in chosen[i]['cores']]
            jointcost=planwall+rt
            for policy in ('open','confidence','anchored'):
                now=time.monotonic();out,s=verify(primary,ja,turns,jcores,views,cv,scv,policy)
                score(mode+'-'+policy,out,basecost+common+jointcost+time.monotonic()-now,dict(s,plan=stats,changedMaskCells=changed,reusedIdenticalInference=reused,jointCandidateWords=len(ja),confidenceWords=sum('jointConfidence' in w for w in ja),jointReadSeconds=rt))
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare as fixture
    import maptask
    cv=json.loads((ROOT/'engine123/speaker143-cv.json').read_text());scv=json.loads((ROOT/'engine123/sequence147-cv.json').read_text());fmt=os.environ['TM_INT_FORMAT'];failed=0
    cases=[('AMI-'+n,lambda n=n,s=s:fixture(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]+[('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    for i,(case,prep) in enumerate(cases):
        try:
            ref=prep()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2);audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            assert case not in cv[case]['trainingCases'] and case not in scv[case]['trainingCases']
            trial(case,fmt,audio,ref,cv[case],scv[case],i)
        except Exception as e:failed+=1;print('MASK178_FAILURE',case,type(e).__name__,str(e)[:220],flush=True);import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
