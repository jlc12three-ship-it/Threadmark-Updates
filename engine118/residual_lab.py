"""Experimental conservative mixture-constrained spectral residual refinement.
No training or remote processing; exact same locally decoded source audio.
"""
import numpy as np
from scipy.signal import stft, istft
RATE=16000

def refine(audio, signals):
    x=np.asarray(audio,dtype='f4');y=np.asarray(signals,dtype='f4')
    if y.shape!=(2,len(x)) or not np.isfinite(y).all():return y
    def tf(a):return stft(a,fs=RATE,nperseg=512,noverlap=384,boundary='zeros',padded=True)[2]
    M=tf(x);Y=tf(y);R=M-Y.sum(axis=0)
    P=np.abs(Y)**2
    share=P/np.maximum(P.sum(axis=0),1e-12)
    # Only redistribute residual in confident time-frequency bins.
    confidence=np.clip((share.max(axis=0)-.65)/.25,0,1)
    bound=.35*(np.abs(M)+np.abs(Y).sum(axis=0))
    residual=R*np.minimum(1.,bound/np.maximum(np.abs(R),1e-12))*confidence*.65
    estimate=Y+share*residual
    _,z=istft(estimate,fs=RATE,nperseg=512,noverlap=384,input_onesided=True,boundary=True)
    z=z[:,:len(x)].astype('f4')
    if z.shape!=y.shape or not np.isfinite(z).all():return y
    error=lambda a:float(np.linalg.norm(x-a.sum(axis=0)))
    if error(z)>error(y)+1e-6 or np.max(np.abs(z))>max(1.,1.12*np.max(np.abs(y))):return y
    return z

def scores(reference, estimates):
    """Negative dB allowed; choose the two permutations using references for scoring only."""
    def score(s,t):
        s=s.astype('f8')-np.mean(s,dtype='f8');t=t.astype('f8')-np.mean(t,dtype='f8')
        projected=s*np.dot(s,t)/max(1e-12,np.dot(s,s))
        return 10*np.log10(max(np.dot(projected,projected),1e-12)/max(np.dot(t-projected,t-projected),1e-12))
    scores=[[score(s,t) for t in estimates] for s in reference]
    a=(scores[0][0],scores[1][1]);b=(scores[0][1],scores[1][0])
    return list(map(float,max(a,b,key=sum)))
