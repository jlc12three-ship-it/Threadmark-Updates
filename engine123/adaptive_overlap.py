"""Recording-adaptive, speaker-labelled spectral dictionaries for local
overlap separation. Deterministic, offline, no external weights, references
or training transcripts. A lightweight candidate, not yet a release feature.
"""
import numpy as np
from scipy.signal import stft,istft
SR=16000;FFT=512;HOP=128;EPS=1e-8
def spec(x):
    _,t,z=stft(np.asarray(x,dtype=np.float32),fs=SR,nperseg=FFT,noverlap=FFT-HOP,
               nfft=FFT,boundary="zeros",padded=True)
    return t,z
def normalize(v):
    return v/np.maximum(v.sum(axis=0,keepdims=True),EPS)
def dictionary(mags,rng,max_basis=24):
    if mags.shape[1]<20:return None
    v=normalize(mags.astype(np.float32))
    # Use deterministic, evenly distributed candidate frames; avoid
    # accidentally emphasizing the longest single word.
    if v.shape[1]>2400:v=v[:,np.linspace(0,v.shape[1]-1,2400,dtype=int)]
    k=min(max_basis,max(4,v.shape[1]//15))
    # Kmeans++ initialization in Hellinger space emphasizes spectral
    # shape rather than absolute loudness.
    f=np.sqrt(v);indices=[int(rng.integers(f.shape[1]))]
    dist=np.sum((f-f[:,indices[0],None])**2,axis=0)
    for _ in range(1,k):
        if dist.sum()<EPS:break
        j=int(rng.choice(f.shape[1],p=dist/dist.sum()));indices.append(j)
        dist=np.minimum(dist,np.sum((f-f[:,j,None])**2,axis=0))
    c=f[:,indices].copy()
    for _ in range(8):
        # All vectors are unit norm in Hellinger space.
        classes=np.argmax(c.T@f,axis=0)
        for j in range(c.shape[1]):
            chosen=classes==j
            if np.any(chosen):
                x=np.mean(f[:,chosen],axis=1);c[:,j]=x/max(EPS,np.linalg.norm(x))
    # Real per-cluster average spectra, robust to outlier amplitudes.
    d=[]
    for j in range(c.shape[1]):
        take=classes==j
        if np.sum(take)>=3:d.append(np.mean(v[:,take],axis=1))
    return normalize(np.stack(d,axis=1).astype(np.float32)) if len(d)>=2 else None
def activity_at(turns,coords,labels,margin=0):
    out=np.zeros((len(labels),len(coords)),bool)
    for x in turns:
        if x["speaker"] not in labels:continue
        out[labels.index(x["speaker"])]|=(coords>=x["start"]-margin)&(coords<x["end"]+margin)
    return out
def train(audio,turns):
    t,z=spec(audio);m=np.abs(z);labels=sorted({x["speaker"] for x in turns})
    mask=activity_at(turns,t,labels);near=activity_at(turns,t,labels,.065)
    powers=np.sum(m*m,axis=0);rng=np.random.default_rng(124)
    out={}
    for i,who in enumerate(labels):
        exclusive=mask[i]&(near.sum(axis=0)==1)
        # Avoid near-silent frames and avoid the transition into a competing
        # voice. All identity evidence comes from inferred native turns.
        if exclusive.sum()<int(.60*SR/HOP):continue
        floor=max(1e-10,float(np.percentile(powers[exclusive],25)))
        cols=exclusive&(powers>=floor)
        d=dictionary(m[:,cols],rng,24)
        if d is not None:out[who]=d
    quiet=~np.any(near,axis=0)
    noise=dictionary(m[:,quiet],rng,6) if quiet.sum()>=20 else None
    return out,noise
def separate(x,pair,turns,start,trained,noise,iterations=18):
    if len(x)<FFT or any(w not in trained for w in pair):return None
    t,z=spec(x);v=np.maximum(np.abs(z).astype(np.float32),EPS)
    # Columns sum to one; rescale each frame for numerical conditioning.
    # Magnitude decomposition with KL (nonnegative) updates.
    total=np.maximum(v.sum(axis=0,keepdims=True),EPS);v=v/total
    bases=[trained[w] for w in pair];groups=[bases[0].shape[1],bases[1].shape[1]]
    if noise is not None:bases.append(noise);groups.append(noise.shape[1])
    d=np.concatenate(bases,axis=1).astype(np.float32)
    act=activity_at(turns,t+start,list(pair),.085)
    penalty=np.ones((d.shape[1],v.shape[1]),dtype=np.float32)
    # Soft activity prior, not a hard gate: local speaker timings are
    # imperfect. Penalize but do not prohibit unexplained energy.
    k=0
    for i,g in enumerate(groups):
        if i<2:penalty[k:k+g,~act[i]]=1.8
        else:penalty[k:k+g,:]=1.15
        k+=g
    h=np.maximum((d.T@v),EPS)
    h=h/np.maximum(h.sum(axis=0,keepdims=True),EPS)
    for _ in range(iterations):
        estimate=np.maximum(d@h,EPS)
        h*=((d.T@(v/estimate))/penalty)
        h=np.maximum(h,EPS)
    components=[];k=0
    for g in groups:
        components.append(d[:,k:k+g]@h[k:k+g]);k+=g
    amps=np.stack(components,axis=0)
    # Wiener masks retain mixed phase, suppress noise and preserve original
    # clock. Mild square-root smoothing prevents over-aggressive spectral holes.
    p=amps**1.7
    denom=np.maximum(p.sum(axis=0),EPS)
    result=[]
    for i in range(2):
        q=np.clip(p[i]/denom,0,1)
        _,y=istft(z*q,fs=SR,nperseg=FFT,noverlap=FFT-HOP,nfft=FFT,input_onesided=True,boundary=True)
        y=np.asarray(y[:len(x)],dtype=np.float32)
        if len(y)<len(x):y=np.pad(y,(0,len(x)-len(y)))
        if not np.all(np.isfinite(y)):return None
        result.append(y)
    return np.stack(result)
def tests():
    n=5*SR;t=np.arange(n)/SR
    a=(.10*np.sin(2*np.pi*193*t)+.035*np.sin(2*np.pi*386*t)).astype(np.float32)
    b=(.09*np.sin(2*np.pi*337*t)+.025*np.sin(2*np.pi*674*t)).astype(np.float32)
    am=(t<2.7);bm=(t>=1.8)&(t<4.8);x=a*am+b*bm
    turns=[dict(start=0.,end=2.7,speaker=0),dict(start=1.8,end=4.8,speaker=1)]
    d,noise=train(x,turns)
    assert set(d)=={0,1}
    y=separate(x,(0,1),turns,0.,d,noise)
    assert y.shape==(2,len(x)) and np.all(np.isfinite(y))
    s=(t>=1.9)&(t<2.6)
    # Isolated test tones merely validate labelled source reconstruction and
    # output clocks; they are not speech quality or training results.
    def similarity(u,v):return abs(np.dot(u,v))/(np.linalg.norm(u)*np.linalg.norm(v))
    assert similarity(y[0,s],a[s])>similarity(y[0,s],b[s])
    assert similarity(y[1,s],b[s])>similarity(y[1,s],a[s])
    assert separate(x,(0,9),turns,0.,d,noise) is None
    print("ADAPTIVE_OVERLAP_TESTS_PASS",flush=True)
if __name__=="__main__":tests()
