"""Recording-local supervised pair-mask learning (research).
Train a tiny nonlinear ridge model from synthetic mixtures of actual
exclusive speech frames from the same recording. No transcript/reference,
remote model, retained personal voiceprint or external training data.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
from itertools import combinations
import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter1d
SR=16000;FFT=512;HOP=128;EPS=1e-8

def spec(x):
    return stft(np.asarray(x,np.float32),fs=SR,nperseg=FFT,nfft=FFT,noverlap=FFT-HOP,boundary="zeros",padded=True)[1:]

def activity(turns,t,labels,margin=0.):
    a=np.zeros((len(labels),len(t)),bool)
    for q in turns:
        if q["speaker"] in labels:
            a[labels.index(q["speaker"])]|=(t>=q["start"]-margin)&(t<q["end"]+margin)
    return a

def features(m):
    # Scale invariant spectral shape + local spectral contrast.
    m=np.asarray(m,np.float32)
    avg=np.maximum(m.mean(axis=0,keepdims=True),EPS)
    shape=np.log1p(m/avg)
    smooth=uniform_filter1d(m,9,axis=0,mode="nearest")
    contrast=np.clip(np.log((m+.08*avg)/(smooth+.08*avg)),-3,3)
    # Downsample contrast by 2; retain all frequency bins in shape.
    return np.concatenate([shape,contrast[::2]],axis=0).T.astype(np.float32)

def mixtures(a,b,rng,n):
    # Actual complex source frames, independently sampled from native
    # exclusive windows; random relative gain, normalize each frame
    # before mixing to expose low-level and loud interruptions.
    aa=a[:,rng.integers(a.shape[1],size=n)].copy()
    bb=b[:,rng.integers(b.shape[1],size=n)].copy()
    aa/=np.maximum(np.sqrt(np.mean(abs(aa)**2,axis=0)),EPS)
    bb/=np.maximum(np.sqrt(np.mean(abs(bb)**2,axis=0)),EPS)
    snr=rng.uniform(-10.,10.,size=n)
    bb*=10**(-snr/20.)
    # Tiny independent shifts correspond to valid frequency phase ramps.
    phase=np.exp(-2j*np.pi*np.arange(aa.shape[0])[:,None]*rng.uniform(-2.,2.,size=n)[None,:]/FFT)
    bb*=phase.astype(np.complex64)
    return aa,bb

def hidden(x,w,b):
    z=np.tanh(x@w+b)
    # Low-resolution direct spectral features plus nonlinear projections.
    return np.concatenate([z,x[:,::6],np.ones((len(x),1),np.float32)],axis=1)

def fit(a,b,va,vb,rng,n=4096):
    x,y=mixtures(a,b,rng,n);mix=x+y
    f=features(abs(mix));w=(rng.normal(size=(f.shape[1],112))/np.sqrt(f.shape[1])).astype(np.float32)
    bias=rng.uniform(-.8,.8,size=w.shape[1]).astype(np.float32)
    h=hidden(f,w,bias)
    ideal=(abs(x)**2/np.maximum(abs(x)**2+abs(y)**2,EPS)).T.astype(np.float32)
    # Regularization keeps fit stable even when one voice has limited
    # enrollment; no backpropagation or long hardware training job.
    gram=h.T@h;gram.flat[::gram.shape[0]+1]+=.035*len(h)
    coef=np.linalg.solve(gram,h.T@ideal).astype(np.float32)
    v0,v1=mixtures(va,vb,rng,768);v=v0+v1
    pred=np.clip(hidden(features(abs(v)),w,bias)@coef,.01,.99).T
    def error(mask):
        return float(np.sum(abs(mask*v-v0)**2+abs((1-mask)*v-v1)**2)/np.sum(abs(v0)**2+abs(v1)**2))
    naive=error(.5);actual=error(pred)
    # A learned mask must improve reconstruction on held-out native
    # source frames before it can produce any candidate speech.
    stats=dict(validationError=actual,naiveError=naive,relativeGain=1-actual/max(EPS,naive))
    if not np.isfinite(actual) or actual>naive*.97:return None,stats
    return (w,bias,coef),stats

def train(audio,turns):
    t,z=spec(audio);labels=sorted({q["speaker"] for q in turns})
    a=activity(turns,t,labels,.055);exact=activity(turns,t,labels)
    energy=np.sum(abs(z)**2,axis=0);pairs={};stats={};parts={}
    for i,who in enumerate(labels):
        solo=exact[i]&(a.sum(axis=0)==1)
        if solo.sum()<150:continue
        floor=max(1e-9,float(np.percentile(energy[solo],20)))
        bins=np.flatnonzero(solo&(energy>=floor))
        # Split by whole one-second blocks, not neighboring STFT frames.
        test=(np.floor(t[bins]).astype(int)%4)==0
        tr=bins[~test];te=bins[test]
        if len(tr)<100 or len(te)<40:continue
        parts[who]=(z[:,tr],z[:,te])
    for j,p in enumerate(combinations(sorted(parts),2)):
        a,va=parts[p[0]];b,vb=parts[p[1]]
        model,diag=fit(a,b,va,vb,np.random.default_rng(131+j))
        stats[str(p)]=diag
        if model is not None:pairs[p]=model
    return pairs,stats

def separate(x,pair,turns,start,models):
    pair=tuple(pair)
    if pair not in models or len(x)<FFT:return None
    t,z=spec(x);w,b,c=models[pair];p=np.clip(hidden(features(abs(z)),w,b)@c,.01,.99).T
    p=uniform_filter1d(p,3,axis=1,mode="nearest")
    a=activity(turns,t+start,list(pair),.04)
    # Preserve actual single-speaker context for ASR, mask only
    # co-activity (or uncertainty where both are inactive).
    p[:,a[0]&~a[1]]=1.;p[:,a[1]&~a[0]]=0.
    out=[]
    for mask in (p,1-p):
        _,y=istft(z*mask,fs=SR,nperseg=FFT,nfft=FFT,noverlap=FFT-HOP,boundary=True)
        y=np.asarray(y[:len(x)],np.float32)
        if len(y)<len(x):y=np.pad(y,(0,len(x)-len(y)))
        if not np.all(np.isfinite(y)):return None
        out.append(y)
    return np.stack(out)

def test():
    t=np.arange(14*SR)/SR
    def voice(f):
        phase=2*np.pi*(f*t+1.7*np.sin(2*np.pi*.17*t))
        return sum((.04/k)*(1+.2*np.sin(2*np.pi*.7*t+k))*np.sin(k*phase) for k in range(1,9)).astype(np.float32)
    a=voice(137.);b=voice(247.);x=a*(t<9.)+b*(t>=5.)
    turns=[dict(start=0.,end=9.,speaker=0),dict(start=5.,end=14.,speaker=1)]
    models,stats=train(x,turns);assert (0,1) in models,stats
    y=separate(x,(0,1),turns,0.,models)
    assert y.shape==(2,len(x)) and np.all(np.isfinite(y))
    region=(t>5.3)&(t<8.7)
    err=lambda u,v:float(np.mean((u[region]-v[region])**2))
    assert err(y[0],a)<err(x*.5,a) and err(y[1],b)<err(x*.5,b)
    assert np.max(abs(y.sum(axis=0)-x))<1e-4
    assert separate(x,(0,2),turns,0.,models) is None
    print("PAIRLEARN131_TESTS_PASS",stats,flush=True)
if __name__=="__main__":test()
