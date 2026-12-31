"""Train a tiny conditional spectral mask from synchronized public AMI
training meetings (not Threadmark dev/qualification meetings). Validate on
two different official-training meeting groups with isolated mic targets.
This is an acoustic, oracle-training/activity diagnostic, NOT mono ASR
accuracy. No source audio, transcripts, enrollment or private data exported.
"""
from pathlib import Path
import os,sys,json,tempfile,time,wave,hashlib,gzip,base64
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]
import numpy as np
from scipy.signal import stft,istft
from scipy.optimize import linear_sum_assignment
from scipy.special import expit,logit
import adaptive_overlap as adaptive

SR=16000;FFT=512;HOP=128;EPS=1e-8
# Frozen before feature training. All six are official scenario-training
# groups, distinct from all original development/qualification groups.
TRAIN=(('ES2002a',300,120),('ES2005a',300,120),('IS1000a',300,120),('TS3005a',300,120))
VALID=(('ES2006a',300,120),('IS1001a',300,120))
SOURCE='https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/'
ATTRIBUTION='AMI Meeting Corpus, AMI/AMIDA consortium, CC BY 4.0; https://groups.inf.ed.ac.uk/ami/corpus/ ; official scenario-only partition https://groups.inf.ed.ac.uk/ami/corpus/datasets.shtml'

def fetch_channel(name,index,start,length,d):
    from meeting_fast import grab,header,fetch
    url=SOURCE+name+'/audio/'+name+f'.Headset-{index}.wav'
    try:
        offset,size=header(grab(url,0,65535));assert 32000*(start+length)<=size
        b=grab(url,offset+32000*start,offset+32000*(start+length)-1)
    except (OSError,ValueError,AssertionError):
        p=d/f'headset-{index}.wav';fetch(url,p)
        with wave.open(str(p),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,SR)
            f.setpos(start*SR);b=f.readframes(length*SR)
    assert len(b)==length*SR*2
    return np.frombuffer(b,dtype='<i2').astype(np.float32)/32768

def labels_at(ref,t,labels,pad=.045):
    out=np.zeros((len(labels),len(t)),bool)
    for a,b,_,who in ref:
        if who in labels:out[labels.index(who)]|=(t>=a-pad)&(t<=b+pad)
    return out

def align_channels(heads,ref):
    labels=sorted({q[3] for q in ref});n=heads.shape[1]
    if len(labels)!=4:raise ValueError('training clip must contain four annotated voices')
    frames=n//320;t=(np.arange(frames)*320+160)/SR
    m=labels_at(ref,t,labels,.07);e=np.mean(heads[:,:frames*320].reshape(4,frames,320)**2,axis=2)+1e-10
    solo=m.sum(axis=0)==1;contrast=np.zeros((4,4))
    for i in range(4):
        own=m[i]&solo;other=~m[i]&solo
        if own.sum()<35 or other.sum()<35:raise ValueError('insufficient exclusive speech for microphone alignment')
        contrast[i]=10*np.log10(np.median(e[:,own],axis=1)/np.maximum(np.median(e[:,other],axis=1),1e-10))
    a,b=linear_sum_assignment(contrast,maximize=True);mapping=np.zeros(4,int);mapping[a]=b
    matched=[float(contrast[i,mapping[i]]) for i in range(4)]
    if min(matched)<3.:raise ValueError('channel/annotation contrast below 3 dB')
    return heads[mapping],labels,dict(channelMap=[int(x) for x in mapping],ownContrastDb=matched)

def verify_mix(mix,heads):
    n=len(mix);x=heads.T;train=np.arange(0,n//2,8);test=np.arange(n//2,n,8)
    gain=np.linalg.lstsq(x[train],mix[train],rcond=None)[0]
    est=x[test]@gain
    corr=float(np.dot(est,mix[test])/(np.linalg.norm(est)*np.linalg.norm(mix[test])+EPS))
    residual=float(np.linalg.norm(est-mix[test])/(np.linalg.norm(mix[test])+EPS))
    # Real mix may have additional normalization. Reject unverified
    # training labels rather than silently treat arbitrary channels as
    # ground truth. All four contributions must be nonnegative.
    ok=bool(corr>=.93 and residual<=.36 and np.min(gain)>=.015)
    return gain,dict(mixCorrelation=corr,mixResidual=residual,gains=gain.tolist(),verified=ok)

def load(case):
    from meeting_fixed import prepare
    name,start,length=case
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);ref=prepare(name,temp,start,length)
        with wave.open(str(temp/'meeting.wav'),'rb') as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,SR)
            mix=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
        heads=np.stack([fetch_channel(name,j,start,length,temp) for j in range(4)])
    heads,labels,identity=align_channels(heads,ref);gain,verified=verify_mix(mix,heads)
    if not verified['verified']:
        print('REAL145_PREFLIGHT',json.dumps(dict(case=name,**identity,**verified,reason='original mix not sufficiently aligned to four microphone contributions')),flush=True)
        raise ValueError('unverified actual mixture decomposition; no synthetic substitution')
    sources=heads*gain[:,None]
    print('REAL145_PREFLIGHT',json.dumps(dict(case=name,**identity,**verified)),flush=True)
    return name,mix,sources,ref,labels

def spec(x):
    _,t,z=stft(x,fs=SR,nperseg=FFT,noverlap=FFT-HOP,nfft=FFT,boundary='zeros',padded=True)
    return t,z

def dictionaries(z,act):
    mag=np.abs(z);rng=np.random.default_rng(145);d=[];profiles=[];count=act.sum(axis=0)
    for i in range(act.shape[0]):
        take=act[i]&(count==1)
        if take.sum()<75:raise ValueError('too few actual clear target frames')
        v=mag[:,take];power=(v*v).sum(axis=0);v=v[:,power>=np.percentile(power,25)]
        dictionary=adaptive.dictionary(v,rng,8)
        if dictionary is None:raise ValueError('empty acoustic dictionary')
        d.append(dictionary)
        profiles.append(np.mean(adaptive.normalize(v),axis=1))
    return d,np.stack(profiles)

def estimate(z,act,dictionaries,iterations=14):
    # Use actual enrollment dictionaries only, not any isolated target
    # reference channel. Run the same function in future native inference.
    v=np.maximum(abs(z).astype(np.float32),EPS);norm=np.maximum(v.sum(axis=0,keepdims=True),EPS);v=v/norm
    dims=[d.shape[1] for d in dictionaries];d=np.concatenate(dictionaries,axis=1).astype(np.float32);p=np.ones((d.shape[1],v.shape[1]),np.float32)
    pos=0
    for i,g in enumerate(dims):
        p[pos:pos+g,~act[i]]=2.0;pos+=g
    h=np.maximum(d.T@v,EPS);h/=np.maximum(h.sum(axis=0,keepdims=True),EPS)
    for _ in range(iterations):
        est=np.maximum(d@h,EPS);h*=((d.T@(v/est))/p);h=np.maximum(h,EPS)
    pos=0;out=[]
    for g in dims:out.append(d[:,pos:pos+g]@h[pos:pos+g]);pos+=g
    return np.stack(out)

def features(z,act,estimate,profiles,i):
    v=abs(z).astype(np.float32);f,t=v.shape
    vn=v/np.maximum(v.sum(axis=0,keepdims=True),EPS)
    target=estimate[i];other=np.maximum(estimate.sum(axis=0)-target,EPS)
    p=np.maximum(estimate,EPS)**1.7;baseline=(p[i]/np.maximum(p.sum(axis=0),EPS)).astype(np.float32)
    a=act.copy();a[i]=False
    op=profiles.T@a.astype(np.float32)/np.maximum(a.sum(axis=0,keepdims=True),1)
    tp=np.broadcast_to(profiles[i,:,None],(f,t))
    freq=np.broadcast_to(np.linspace(0.,1.,f,dtype=np.float32)[:,None],(f,t))
    frame=np.broadcast_to(np.clip(np.log1p(v.sum(axis=0)*1000.),0.,8.)[None,:],(f,t))
    count=np.broadcast_to(act.sum(axis=0)[None,:]/4.,(f,t))
    L=lambda r:np.log1p(np.maximum(r,0.)*f)
    x=np.stack([L(vn),L(target),L(other),L(tp),L(op),L(tp)-L(op),L(target)-L(other),baseline,
        np.clip(logit(np.clip(baseline,.01,.99)),-4.6,4.6),freq,frame,count,
        np.diff(L(vn),axis=0,prepend=L(vn)[:1]),np.diff(L(vn),axis=1,prepend=L(vn)[:,:1])],axis=-1)
    return x.astype(np.float32),baseline

def target_ratio(spectra,i):
    p=np.maximum(abs(spectra),EPS)**1.7
    return (p[i]/np.maximum(p.sum(axis=0),EPS)).astype(np.float32)

def prepare_features(case,collect=True):
    name,mix,sources,ref,labels=case
    t,z=spec(mix);act=labels_at(ref,t,labels);ds,p=dictionaries(z,act)
    select=act.sum(axis=0)>=2
    if select.sum()<125:raise ValueError('insufficient real co-speech')
    frames=np.flatnonzero(select);z0=z[:,select];a=act[:,select]
    est=estimate(z0,a,ds)
    true=np.stack([spec(q)[1][:,select] for q in sources])
    rows=[];validation=[];rng=np.random.default_rng(145)
    for i in range(len(labels)):
        f,base=features(z0,a,est,p,i);truth=target_ratio(true,i)
        mask=np.broadcast_to(a[i][None,:],truth.shape);indices=np.flatnonzero(mask.ravel())
        if len(indices)<2000:continue
        # Sample actual co-speech TF cells, energy weighted but retain
        # broad frequency coverage so the mask doesn't optimize silence.
        energy=np.sqrt(abs(z0).ravel()[indices]+EPS)
        weight=.15+energy/max(float(np.mean(energy)),EPS)
        sel=rng.choice(indices,min(24000,len(indices)),replace=False,p=weight/weight.sum())
        rows.append((f.reshape(-1,f.shape[-1])[sel],base.ravel()[sel],truth.ravel()[sel]))
        if not collect:validation.append((i,f,base,truth,a[i]))
    if not rows:raise ValueError('no supervised overlap frames')
    return rows,(name,mix,sources,z,frames,validation,t,act)

def forward(model,x,base):
    X=np.clip((x-model['mu'])/model['sd'],-6.,6.)
    h=np.tanh(X@model['W1']+model['b1']);res=h@model['W2']+model['b2']
    y=expit(logit(np.clip(base,.015,.985))+np.clip(res[:,0],-3.,3.))
    return y,h,X

def fit(rows,val):
    X=np.concatenate([x for x,_,_ in rows]);b=np.concatenate([b for _,b,_ in rows]);Y=np.concatenate([y for _,_,y in rows])
    VX=np.concatenate([x for x,_,_ in val]);vb=np.concatenate([b for _,b,_ in val]);vy=np.concatenate([y for _,_,y in val])
    rng=np.random.default_rng(145);model=dict(mu=X.mean(axis=0),sd=np.maximum(X.std(axis=0),.12),W1=rng.normal(0,.10,(X.shape[1],32)).astype(np.float32),b1=np.zeros(32,np.float32),W2=np.zeros((32,1),np.float32),b2=np.zeros(1,np.float32))
    fields=('W1','b1','W2','b2');mom={k:np.zeros_like(model[k]) for k in fields};vel={k:np.zeros_like(model[k]) for k in fields}
    best=None;step=0
    print('REAL145_TRAIN_DATA',dict(samples=len(X),validation=len(VX),features=X.shape[1],baselineMSE=float(np.mean((vb-vy)**2))),flush=True)
    for epoch in range(6):
        ix=rng.permutation(len(X))
        for j in range(0,len(ix),2048):
            sel=ix[j:j+2048];pred,h,z=forward(model,X[sel],b[sel]);y=Y[sel]
            delta=(2*(pred-y)*pred*(1-pred)/len(sel))[:,None]
            g2=h.T@delta+.00015*model['W2'];g0=(delta@model['W2'].T)*(1-h*h)
            grads=dict(W1=z.T@g0+.00015*model['W1'],b1=g0.sum(axis=0),W2=g2,b2=delta.sum(axis=0))
            step+=1
            for k,g in grads.items():
                mom[k]=.9*mom[k]+.1*g;vel[k]=.999*vel[k]+.001*g*g
                model[k]-=.003*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-7)
        v=forward(model,VX,vb)[0];mse=float(np.mean((v-vy)**2))
        print('REAL145_EPOCH',epoch+1,'heldoutMaskMSE',mse,flush=True)
        if best is None or mse<best[0]:best=(mse,{k:v.copy() for k,v in model.items()})
    return best[1],dict(baselineMSE=float(np.mean((vb-vy)**2)),trainedMSE=best[0],samples=len(X),validation=len(VX))

def sisdr(y,target):
    x=target.astype(np.float64);v=y.astype(np.float64);x-=x.mean();v-=v.mean()
    scale=np.dot(v,x)/(np.dot(x,x)+EPS);estimated=scale*x
    return float(10*np.log10((np.dot(estimated,estimated)+EPS)/(np.dot(v-estimated,v-estimated)+EPS)))

def evaluate(model,details):
    name,mix,sources,z,frames,rows,t,act=details;out=[]
    for i,f,base,truth,active in rows:
        raw=base.copy();learned=forward(model,f.reshape(-1,f.shape[-1]),base.ravel())[0].reshape(base.shape)
        use=frames[active];mask=np.zeros(len(mix),bool)
        for k in use:
            a=max(0,int(round(t[k]*SR-HOP/2)));b=min(len(mix),a+HOP);mask[a:b]=True
        if mask.sum()<.5*SR:continue
        scores=[]
        for p in (raw,learned):
            zz=np.zeros_like(z);zz[:,use]=z[:,use]*p[:,active]
            _,y=istft(zz,fs=SR,nperseg=FFT,noverlap=FFT-HOP,nfft=FFT,input_onesided=True,boundary=True)
            y=y[:len(mix)]
            if len(y)!=len(mix):raise ValueError('reconstruction clock changed')
            scores.append(sisdr(y[mask],sources[i][mask]))
        row=dict(case=name,voice=i,overlapSeconds=float(mask.sum()/SR),mixtureSISDR=sisdr(mix[mask],sources[i][mask]),classicalSISDR=scores[0],learnedSISDR=scores[1],gainDb=scores[1]-scores[0])
        out.append(row);print('REAL145_VALIDATION',json.dumps(row),flush=True)
    return out

def test():
    t=np.arange(2*SR)/SR;x=(.1*np.sin(2*np.pi*190*t)).astype(np.float32);s=(.08*np.sin(2*np.pi*350*t)).astype(np.float32)
    _,z=spec(x+s);p=np.ones((2,FFT//2+1),np.float32)/(FFT//2+1);a=np.ones((2,z.shape[1]),bool)
    f,b=features(z,a,np.stack([abs(spec(x)[1]),abs(spec(s)[1])]),p,0)
    assert f.shape[:2]==b.shape and np.isfinite(f).all()
    rng=np.random.default_rng(1);X=rng.normal(size=(400,14)).astype(np.float32);p0=np.full(400,.5,np.float32);Y=expit(X[:,0])
    model,stats=fit([(X,p0,Y)],[(X,p0,Y)])
    assert stats['trainedMSE']<stats['baselineMSE']
    print('REAL145_TESTS_PASS',flush=True)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    ts=[];vs=[];details=[];failures=[];began=time.monotonic()
    for role,cases in [('train',TRAIN),('validation',VALID)]:
        for case in cases:
            try:
                clip=load(case);rows,d=prepare_features(clip,role=='train')
                (ts if role=='train' else vs).extend(rows)
                if role=='validation':details.append(d)
            except Exception as e:failures.append((role,case[0]));print('REAL145_FAILURE',role,case[0],type(e).__name__,str(e)[:350],flush=True)
    if len(TRAIN)-sum(k=='train' for k,c in failures)<3 or len(VALID)-sum(k=='validation' for k,c in failures)<2:
        raise SystemExit('insufficient distinct verified official-training/validation meetings')
    model,metrics=fit(ts,vs);scores=[]
    for d in details:scores.extend(evaluate(model,d))
    gain=float(np.mean([x['gainDb'] for x in scores])) if scores else -99.
    accepted=bool(len(scores)>=6 and gain>=.50 and sum(x['gainDb']>0 for x in scores)>=.65*len(scores))
    print('REAL145_SUMMARY',json.dumps(dict(accepted=accepted,meanGainDb=gain,voices=len(scores),failures=failures,seconds=time.monotonic()-began,**metrics)),flush=True)
    if accepted:
        payload=dict(schema=1,attribution=ATTRIBUTION,training=[c[0] for c in TRAIN],validation=[c[0] for c in VALID],parameters={k:v.tolist() for k,v in model.items()},metrics=metrics)
        enc=gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        print('REAL145_MODEL',hashlib.sha256(enc).hexdigest(),base64.b64encode(enc).decode(),flush=True)
