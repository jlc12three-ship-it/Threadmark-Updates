"""Single-headset teacher fallback for real overlapping AMI training.
Previous all-four-headset transport repeatedly failed. Each available
channel is independently matched/verified on disjoint exclusive regions;
target contribution and the actual mixed-minus-target residual supervise
an acoustic mask, without substituting artificial overlaps or requiring all
four channels. Distinct fixed training/validation meeting groups unchanged.
"""
import sys,time,tempfile,json,gzip,hashlib,base64,concurrent.futures
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import learn_real_overlap145 as m
import learn_real_overlap146 as transport
from meeting_fast import ROOT,grab,header


def bounded_slice(name,kind,start,length):
    # Limit load on the corpus host after repeated 503. No full-file retries.
    part=name+'/audio/'+name+'.'+kind+'.wav';urls=[ROOT+'amicorpus/'+part,m.SOURCE+part] if kind=='Mix-Headset' else [m.SOURCE+part]
    errors=[]
    for url in urls:
        try:
            a,s=header(grab(url,0,65535));assert 32000*(start+length)<=s
            b=grab(url,a+32000*start,a+32000*(start+length)-1)
            assert len(b)==32000*length
            return np.frombuffer(b,dtype='<i2').astype(np.float32)/32768
        except (OSError,ValueError,AssertionError) as e:errors.append(type(e).__name__+': '+str(e)[:80])
    print('REAL149_UNAVAILABLE',name,kind,'; '.join(errors),flush=True);return None


def verify_target(mix,head,mask):
    # Fit target contribution gain on alternating 1s blocks of reference-
    # exclusive speaker activity, check different blocks. Additional
    # simultaneous voices are never used in validating this linear gain.
    frame=320;n=len(mix)//frame;xx=head[:n*frame].reshape(n,frame);yy=mix[:n*frame].reshape(n,frame)
    even=(np.arange(n)//50)%2==0;train=mask&even;test=mask&~even
    if train.sum()<35 or test.sum()<35:return None
    x=xx[train].ravel().astype(np.float64);y=yy[train].ravel().astype(np.float64);gain=float(x@y/(x@x+m.EPS))
    x=xx[test].ravel().astype(np.float64)*gain;y=yy[test].ravel().astype(np.float64)
    corr=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+m.EPS));residual=float(np.linalg.norm(x-y)/(np.linalg.norm(y)+m.EPS))
    if not (.20<=gain<=1.40 and corr>=.94 and residual<=.36):return None
    return gain,dict(gain=gain,exclusiveCorrelation=corr,exclusiveResidual=residual,exclusiveTrainSeconds=float(train.sum()*.02),exclusiveTestSeconds=float(test.sum()*.02))


def align(mix,heads,ref):
    labels=transport.LABELS;n=len(mix)//320;t=(np.arange(n)*320+160)/m.SR;act=m.labels_at(ref,t,labels,.07);solo=act.sum(axis=0)==1
    energies=np.stack([np.mean(x[:n*320].reshape(n,320)**2,axis=1)+1e-10 for _,x in heads]);score=np.full((4,len(heads)),-99.)
    for i in range(4):
        own=act[i]&solo;other=~act[i]&solo
        if own.sum()>=35 and other.sum()>=35:score[i]=10*np.log10(np.median(energies[:,own],axis=1)/np.maximum(np.median(energies[:,other],axis=1),1e-10))
    a,b=linear_sum_assignment(score,maximize=True);sources=np.zeros((4,len(mix)),np.float32);verified=[]
    for i,j in zip(a,b):
        ch,head=heads[j];contrast=float(score[i,j]);margin=contrast-max((float(score[k,j]) for k in range(4) if k!=i),default=-99.)
        if contrast<3. or margin<1.:continue
        q=verify_target(mix,head,act[i]&solo)
        if q is None:continue
        gain,stats=q;sources[i]=head*gain;verified.append((int(i),dict(channel=int(ch),speaker=int(i),contrastDb=contrast,contrastMarginDb=margin,**stats)))
    return sources,verified


def load(case):
    name,_,length=case
    with tempfile.TemporaryDirectory() as d:
        allref=transport.read_refs(name,Path(d));_,start,ex,co=transport.choose(allref,length)
    print('REAL149_WINDOW',json.dumps(dict(case=name,start=start,length=length,exclusiveSeconds=ex,overlapSeconds=co)),flush=True)
    ref=[(max(a-start,0.),min(b-start,length),'',who) for a,b,_,who in allref if b>start and a<start+length]
    mix=bounded_slice(name,'Mix-Headset',start,length)
    if mix is None:raise ValueError('original mix unavailable')
    # Fetch sequentially, in a single bounded range request per channel.
    # Partial verified examples are retained; unavailable channels excluded.
    heads=[]
    for ch in range(4):
        x=bounded_slice(name,f'Headset-{ch}',start,length)
        if x is not None:heads.append((ch,x))
    if not heads:raise ValueError('no individual headset available')
    src,verified=align(mix,heads,ref)
    print('REAL149_PREFLIGHT',json.dumps(dict(case=name,start=start,channelsAvailable=len(heads),verified=[q for _,q in verified])),flush=True)
    if not verified:raise ValueError('no independently verified headset contribution')
    return (name,mix,src,ref,transport.LABELS),[i for i,_ in verified],start


def prepare(case,indices,collect):
    name,mix,sources,ref,labels=case;t,z=m.spec(mix);act=m.labels_at(ref,t,labels);ds,p=m.dictionaries(z,act)
    select=act.sum(axis=0)>=2;frames=np.flatnonzero(select);z0=z[:,select];a=act[:,select];est=m.estimate(z0,a,ds);rows=[];validation=[];rng=np.random.default_rng(149)
    if len(frames)<125:raise ValueError('not enough observed overlap')
    for i in indices:
        f,base=m.features(z0,a,est,p,i)
        # Real target headset contribution vs the actual observed mixed
        # residual. No inferred missing channels and no synthetic mixture.
        x=m.spec(sources[i])[1][:,select];res=z0-x;truth=m.target_ratio(np.stack([x,res]),0)
        mask=np.broadcast_to(a[i][None,:],truth.shape);ix=np.flatnonzero(mask.ravel())
        if len(ix)<2000:continue
        energy=np.sqrt(abs(z0).ravel()[ix]+m.EPS);weight=.15+energy/max(float(np.mean(energy)),m.EPS);sel=rng.choice(ix,min(24000,len(ix)),replace=False,p=weight/weight.sum())
        rows.append((f.reshape(-1,f.shape[-1])[sel],base.ravel()[sel],truth.ravel()[sel]))
        if not collect:validation.append((i,f,base,truth,a[i]))
    if not rows:raise ValueError('no admissible target frames')
    return rows,(name,mix,sources,z,frames,validation,t,act)


def test():
    rng=np.random.default_rng(149);n=8*m.SR;src=rng.normal(0,.05,n).astype(np.float32);mix=.8*src+rng.normal(0,.002,n).astype(np.float32);q=verify_target(mix,src,np.ones(n//320,bool));assert q and abs(q[0]-.8)<.01
    assert verify_target(mix,rng.normal(0,.05,n).astype(np.float32),np.ones(n//320,bool)) is None
    print('REAL149_TESTS_PASS',flush=True)

if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    ts=[];vs=[];details=[];success={'train':[], 'validation':[]};failures=[];windows={};began=time.monotonic()
    for role,cases in [('train',m.TRAIN),('validation',m.VALID)]:
        for case in cases:
            try:
                clip,indices,start=load(case);rows,d=prepare(clip,indices,role=='train');windows[case[0]]=start
                success[role].append(case[0]);(ts if role=='train' else vs).extend(rows)
                if role=='validation':details.append(d)
            except Exception as e:failures.append((role,case[0]));print('REAL149_FAILURE',role,case[0],type(e).__name__,str(e)[:400],flush=True)
    if len(success['train'])<3 or len(success['validation'])<2 or len(ts)<6 or len(vs)<4:raise SystemExit('insufficient verified target teachers across distinct groups')
    model,metrics=m.fit(ts,vs);scores=[]
    for d in details:scores.extend(m.evaluate(model,d))
    gain=float(np.mean([x['gainDb'] for x in scores])) if scores else -99.
    # Smaller partial-teacher corpus: require 4 target channels across both
    # held-out groups, ≥75% improve. Acoustic candidate only, ASR next.
    accepted=bool(len(scores)>=4 and len({q['case'] for q in scores})==2 and gain>=.50 and sum(x['gainDb']>0 for x in scores)>=.75*len(scores))
    print('REAL149_SUMMARY',json.dumps(dict(accepted=accepted,meanGainDb=gain,voices=len(scores),trainingTargets=len(ts),groups=success,failures=failures,windows=windows,seconds=time.monotonic()-began,**metrics)),flush=True)
    if accepted:
        payload=dict(schema=1,attribution=m.ATTRIBUTION,training=success['train'],validation=success['validation'],windows=windows,parameters={k:v.tolist() for k,v in model.items()},metrics=metrics,partialTeacher=True)
        enc=gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        print('REAL149_MODEL',hashlib.sha256(enc).hexdigest(),base64.b64encode(enc).decode(),flush=True)
