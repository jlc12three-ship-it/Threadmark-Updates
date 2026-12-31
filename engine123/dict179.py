"""Recording-adaptive nonnegative spectral speaker extraction.
Only exclusive, diarized speech from the actual mixture trains prototypes.
No reference text, separate microphone channel, or synthetic augmentation.
Per-window Wiener reconstruction stays on the original PCM clock.
Research-only. """
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
import numpy as np
N=512;H=160;SR=16000;W=np.sqrt(np.hanning(N+1)[:-1]).astype(np.float32)
def stft(x):
    x=np.asarray(x,np.float32);n=len(x);m=(n+H-1)//H+1
    z=np.pad(x,(N//2,max(0,(m-1)*H+N-(n+N//2))))
    frames=np.lib.stride_tricks.sliding_window_view(z,N)[::H][:m]
    return np.fft.rfft(frames*W,axis=1).astype(np.complex64)
def istft(z,n):
    fr=np.fft.irfft(z,n=N,axis=1).astype(np.float32)*W
    out=np.zeros((len(fr)-1)*H+N,np.float32);den=np.zeros_like(out)
    for i,f in enumerate(fr):
        a=i*H;out[a:a+N]+=f;den[a:a+N]+=W*W
    return (out/np.maximum(den,1e-8))[N//2:N//2+n]
def unit(x,axis=-1):
    return x/np.maximum(np.sqrt(np.sum(x*x,axis=axis,keepdims=True)),1e-8)
def dictionary(x,k=40):
    x=np.asarray(x,np.float32)
    assert x.ndim==2 and 1<=k
    # Keep time diversity, then remove near-silent frames. Normalized
    # templates capture spectra rather than recording volume.
    energy=np.linalg.norm(x,axis=1);x=x[energy>=max(1e-4,float(np.quantile(energy,.20)))]
    if len(x)<12:return None
    if len(x)>1600:x=x[np.linspace(0,len(x)-1,1600,dtype=int)]
    x=unit(x);k=min(k,len(x))
    # Deterministic farthest-point angular seeds; avoids selecting only
    # loud vowels or relying on reference phonetic classes.
    indices=[int(np.argmax(x.sum(axis=1)))];sim=x@x[indices[0]]
    for _ in range(k-1):
        i=int(np.argmin(sim));indices.append(i);sim=np.maximum(sim,x@x[i])
    c=x[indices].copy()
    for _ in range(6):
        q=np.argmax(x@c.T,axis=1)
        counts=np.bincount(q,minlength=k);s=np.zeros_like(c);np.add.at(s,q,x)
        c=unit(np.where(counts[:,None]>0,s,c))
    # Keep column L2 normalization invariant across speakers.
    return np.ascontiguousarray(c.T)
def activity_at(raw,t):
    p=np.asarray(raw['rawActivity10ms'],np.float32)
    i=np.minimum(np.maximum(np.rint(t/.01).astype(int),0),len(p)-1)
    return p[i]
def binary_at(turns,labels,t,margin=0.):
    b=np.zeros((len(t),len(labels)),bool)
    for q in turns:
        if q['speaker'] in labels:
            b[:,labels.index(q['speaker'])]|=(t>=q['start']+margin)&(t<q['end']-margin)
    return b
def enroll(audio,turns,raw,labels):
    z=stft(audio);mag=np.abs(z);t=np.arange(len(z))*H/SR
    p=activity_at(raw,t);b=binary_at(turns,labels,t);inner=binary_at(turns,labels,t,.035)
    out={};stats={}
    for j,s in enumerate(labels):
        # Exclusive by our diarization, plus true posterior confidence
        # and 35ms interior guard. Never take overlap as training speech.
        other=np.max(np.delete(p,s,axis=1),axis=1) if p.shape[1]>1 else np.zeros(len(p))
        solo=inner[:,j]&(b.sum(axis=1)==1)&(p[:,s]>=.65)&(other<=.30)
        if solo.sum()<40:
            solo=inner[:,j]&(b.sum(axis=1)==1)&(p[:,s]>=.5)&(other<=.45)
        stats[str(s)]=int(solo.sum())
        if int(solo.sum())>=40:
            d=dictionary(mag[solo])
            if d is not None:out[s]=d
    quiet=(b.sum(axis=1)==0)&(np.max(p,axis=1)<.15)
    noise=dictionary(mag[quiet],8) if quiet.sum()>=40 else None
    return out,noise,stats
def nmf_mask(z,dicts,prior,noise=None,iters=14):
    # Fit nonnegative speaker dictionary magnitudes by multiplicative
    # least squares; soft activity penalty leaves a floor for diarization
    # errors. Noise bases compete but never enter a speaker stream.
    d=np.concatenate(dicts+([noise] if noise is not None else []),axis=1)
    sizes=[q.shape[1] for q in dicts]
    if noise is not None:sizes.append(noise.shape[1])
    v=unit(np.abs(z)).T.astype(np.float32);d=np.ascontiguousarray(d,np.float32)
    cross=d.T@v;gram=d.T@d
    a=np.repeat(np.asarray(prior,np.float32).T,sizes[:len(dicts)],axis=0)
    if noise is not None:a=np.vstack([a,np.ones((sizes[-1],len(z)),np.float32)*.8])
    # Free route sets prior=1. Activity route suppresses unsupported
    # bases through nonnegative regularization, not hard deletion.
    penalty=.12*(1.-a)+.006
    h=np.maximum(cross,1.e-6)
    for _ in range(iters):h*=cross/np.maximum(gram@h+penalty,1.e-8)
    parts=[];i=0
    for k in sizes:
        parts.append((d[:,i:i+k]@h[i:i+k]).T**2);i+=k
    v=np.stack(parts);den=v.sum(axis=0)
    mask=v/np.maximum(den,1.e-10)
    # At negligible reconstructed magnitude, avoid confident assignment.
    mask=np.where(den[None,:,:]>1.e-10,mask,1./len(parts))
    return mask[:len(dicts)]
def separate(x,l,pair,raw,dicts,noise,mode):
    if not all(s in dicts for s in pair):return None
    z=stft(x);t=(l+np.arange(len(z))*H)/SR
    if mode=='activity':prior=.15+.85*activity_at(raw,t)[:,pair]
    elif mode=='free':prior=np.ones((len(z),len(pair)),np.float32)
    else:raise ValueError(mode)
    masks=nmf_mask(z,[dicts[s] for s in pair],prior,noise)
    y=np.stack([istft(z*m,len(x)) for m in masks]);assert y.shape==(len(pair),len(x)) and np.isfinite(y).all()
    return y
def test():
    n=SR*2;t=np.arange(n)/SR;x=(.1*np.sin(2*np.pi*437*t)+.05*np.sin(2*np.pi*1137*t)).astype(np.float32)
    assert np.max(np.abs(istft(stft(x),n)-x))<2.e-6
    a=(.1*np.sin(2*np.pi*437*t)).astype(np.float32);b=(.05*np.sin(2*np.pi*1137*t)).astype(np.float32)
    da=dictionary(np.abs(stft(a)),4);db=dictionary(np.abs(stft(b)),4)
    raw=dict(rawActivity10ms=np.ones((201,2),np.float32).tolist())
    y=separate(a+b,0,[0,1],raw,{0:da,1:db},None,'free')
    assert np.max(np.abs(y.sum(axis=0)-a-b))<2.e-6
    assert np.mean((y[0]-a)**2)<.001*np.mean(b*b) and np.mean((y[1]-b)**2)<.001*np.mean(a*a)
    q=np.array([[.8,.1]]*201,np.float32);z=stft(a+b);m=nmf_mask(z,[da,db],q[:len(z)],None)
    assert np.isfinite(m).all() and np.allclose(m.sum(axis=0),1.)
    print('DICT179_TESTS_PASS',flush=True)

