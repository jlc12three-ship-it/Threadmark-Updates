"""Experimental recording-local pitch-guided residual separation.
No language/reference labels, no source reconstruction from transcripts.
Only modify spectral ownership where two distinct voiced tracks are
observed; otherwise keep the adaptive separator waveform unchanged.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import maximum_filter1d,uniform_filter1d
from scipy.special import logsumexp
import adaptive_overlap as adaptive
SR=16000;FFT=1024;HOP=160;EPS=1e-8
FREQ=np.arange(FFT//2+1)*SR/FFT
PITCH=65.*2**(np.arange(80)/32.)
PITCH=PITCH[PITCH<=365.]
BINS=np.arange(len(FREQ))
# Sparse-ish two-bin harmonic deposition, with negative evidence between
# harmonics. Aperiodic speech/noise produces little coherent salience.
def templates():
    t=np.zeros((len(PITCH),len(FREQ)),np.float32)
    for i,f0 in enumerate(PITCH):
        for k in range(1,int(3200/f0)+1):
            center=k*f0*FFT/SR
            # Broader peak matching above the first few harmonics.
            width=0.75+0.0015*k*f0*FFT/SR
            peak=np.maximum(0.,1.-abs(BINS-center)/width)
            between=np.maximum(0.,1.-abs(BINS-(k+.5)*f0*FFT/SR)/width)
            weight=(k**-.55)*(1.25 if k%2 else 1.)
            t[i]+=weight*(peak-.55*between)
        t[i]/=max(EPS,float(np.linalg.norm(t[i])))
    return t
TEMPLATE=templates()

def spec(x):
    return stft(np.asarray(x,np.float32),fs=SR,nperseg=FFT,nfft=FFT,
                noverlap=FFT-HOP,boundary="zeros",padded=True)[1:]
def salience(m):
    # Local spectral whitening prevents loud vowels from winning merely
    # through amplitude. Compress weak bins rather than divide by silence.
    smooth=uniform_filter1d(m,19,axis=0,mode="nearest")
    white=np.log1p(m/np.maximum(smooth,1e-5))
    white[:3]=0.;white[FREQ>3400]=0.
    norm=np.maximum(np.linalg.norm(white,axis=0,keepdims=True),EPS)
    return (TEMPLATE@(white/norm)).astype(np.float32)

def activity(turns,t,pair,margin=0.):
    a=np.zeros((len(pair),len(t)),bool)
    for q in turns:
        if q["speaker"] in pair:
            a[pair.index(q["speaker"])]|=(t>=q["start"]-margin)&(t<q["end"]+margin)
    return a
def train(x,turns):
    t,z=spec(x);m=np.abs(z);s=salience(m)
    owners=sorted({q["speaker"] for q in turns});a=activity(turns,t,owners,.06)
    best=s.argmax(axis=0);score=s[best,np.arange(len(t))]
    rms=np.sqrt(np.mean(m*m,axis=0));profiles={}
    for i,who in enumerate(owners):
        clean=a[i]&(a.sum(axis=0)==1)&(score>.14)&(rms>1e-4)
        if clean.sum()<35:continue
        lp=np.log2(PITCH[best[clean]])
        med=float(np.median(lp));dev=float(np.median(abs(lp-med)))*1.48
        # Broad by construction: no static pitch stereotype or gender.
        profiles[who]=(med,max(.16,min(.45,dev)))
    return profiles

def tracks(m,sources,pair,profiles):
    """Observe pitch on the mixed spectrum and the two existing source
    estimates. Distinct, non-octave competing hypotheses only."""
    mixed=salience(m);sa=np.stack([salience(s) for s in sources])
    scores=[]
    for i,who in enumerate(pair):
        med,dev=profiles.get(who,(0.,2.))
        prior=np.zeros(len(PITCH),np.float32) if who not in profiles else             np.maximum(-.12,-.018*((np.log2(PITCH)-med)/dev)**2).astype(np.float32)
        scores.append(.58*sa[i]+.42*mixed+prior[:,None])
    s0,s1=scores;count=m.shape[1];f0=np.zeros((2,count),np.float32);conf=np.zeros(count,np.float32)
    # 6 best non-neighboring pitch candidates per speaker (including
    # candidates evident in the mixture but attenuated by original mask).
    peaks=(maximum_filter1d(s0,5,axis=0,mode="nearest")==s0)
    p0=np.argpartition(np.where(peaks,s0,-1.),-6,axis=0)[-6:]
    peaks=(maximum_filter1d(s1,5,axis=0,mode="nearest")==s1)
    p1=np.argpartition(np.where(peaks,s1,-1.),-6,axis=0)[-6:]
    k=np.arange(count);a=PITCH[p0][:,None,:];b=PITCH[p1][None,:,:]
    delta=np.abs(np.log2(a/b));separate=(delta>=.105)&(np.abs(delta-1.)>=.10)
    merits=s0[p0,k][:,None,:]+s1[p1,k][None,:,:]
    merits=np.where(separate,merits,-10.)
    flat=merits.reshape(36,count);v=flat.argmax(axis=0)
    i,j=v//6,v%6;ix0=p0[i,k];ix1=p1[j,k]
    # Both selected tracks must have real mixed spectral support and
    # sufficient own-view score. Without it the original NMF mask wins.
    sA=sa[0,ix0,k];sB=sa[1,ix1,k];mA=mixed[ix0,k];mB=mixed[ix1,k]
    valid=(flat[v,k]>-.1)&(sA>.13)&(sB>.13)&(mA>.11)&(mB>.11)
    f0[0]=PITCH[ix0];f0[1]=PITCH[ix1]
    # Short voiced trajectories must remain reasonably coherent. Reject
    # isolated high scores and pitch jumps (rather than invent interpolation).
    stable=np.ones(count,bool)
    if count>2:
        d=np.max(abs(np.log2(f0[:,1:]/f0[:,:-1])),axis=0)
        stable[1:]&=d<.28;stable[:-1]&=d<.28
    conf=np.where(valid&stable,np.clip((np.minimum.reduce([sA,sB,mA,mB])-.10)/.15,0.,1.),0.)
    return f0,conf

def refine(x,baseline,pair,turns,start,profiles):
    y=np.asarray(baseline,np.float32)
    if y.shape!=(2,len(x)) or len(x)<FFT or not np.isfinite(y).all():return y,dict(refinedFrames=0)
    t,z=spec(x);za=np.stack([spec(v)[1] for v in y]);ma=np.abs(za);m=np.abs(z)
    if z.shape[1]<3:return y,dict(refinedFrames=0)
    f0,confidence=tracks(m,ma,pair,profiles)
    active=activity(turns,t+start,list(pair),.015).sum(axis=0)==2
    confidence=np.where(active,confidence,0.)
    # Pitch-based routing only in harmonic bins where one candidate
    # has distinctly closer harmonics. Never apply a hard bandpass to
    # unvoiced consonants or replace the baseline outside actual overlap.
    f=FREQ[:,None];fo=f0[:,None,:]
    diff=abs(f-np.round(f/fo)*fo)
    comb=np.exp(-.5*(diff/(9.+.003*f))**2)
    comb[:,FREQ<75]=0.;comb[:,FREQ>3800]=0.
    total=comb.sum(axis=0)
    ratio=comb/np.maximum(total,EPS)
    certainty=np.maximum(0.,abs(comb[0]-comb[1])-.16)*np.maximum(comb[0],comb[1])
    strength=np.minimum(.68,.85*certainty*confidence[None,:])
    share=ma/np.maximum(ma.sum(axis=0),EPS)
    # Preserve NMF spectral total, including its noise reduction.
    gain=np.clip(ma.sum(axis=0)/np.maximum(m,EPS),0.,1.)
    mask=(share*(1.-strength)+ratio*strength)*gain
    # Exact source clock (no resampling or synthetic oscillator).
    revised=[]
    for i in range(2):
        # Only modify frames with pitch evidence; otherwise preserve
        # original complex source estimate rather than reconstruct it.
        changed=np.where(strength>.0,z*mask[i],za[i])
        _,r=istft(changed,fs=SR,nperseg=FFT,nfft=FFT,noverlap=FFT-HOP,boundary=True)
        r=np.asarray(r[:len(x)],np.float32)
        if len(r)<len(x):r=np.pad(r,(0,len(x)-len(r)))
        revised.append(r)
    out=np.stack(revised)
    if not np.isfinite(out).all():return y,dict(refinedFrames=0)
    return out,dict(refinedFrames=int(np.count_nonzero(confidence)),overlapFrames=int(active.sum()),
                    meanStrength=float(np.mean(strength)),maxStrength=float(np.max(strength)))

def separate(x,pair,turns,start,trained,noise,profiles):
    base=adaptive.separate(x,pair,turns,start,trained,noise)
    if base is None:return None,dict(refinedFrames=0)
    return refine(x,base,pair,turns,start,profiles)

def test():
    t=np.arange(6*SR)/SR
    # Voiced complex mixtures test pitch ownership, not natural speech WER.
    def harmonic(f):
        return sum(.035/k*np.sin(2*np.pi*k*f*t) for k in range(1,11)).astype(np.float32)
    a=harmonic(143.);b=harmonic(231.);x=a*(t<3.8)+b*(t>=2.)
    turns=[dict(start=0.,end=3.8,speaker=0),dict(start=2.,end=6.,speaker=1)]
    p=train(x,turns);assert set(p)=={0,1},p
    # Simulated leaky separation: both sources have interference.
    baseline=np.stack([a*(t<3.8)+.24*b*((t>=2.)&(t<3.8)),
                       b*(t>=2.)+.24*a*((t>=2.)&(t<3.8))])
    y,stats=refine(x,baseline,(0,1),turns,0.,p)
    assert y.shape==baseline.shape and np.isfinite(y).all() and stats["refinedFrames"]>0,stats
    region=(t>2.2)&(t<3.6)
    # Ensure energy of the competing known test waveform was reduced.
    def leak(w,other):return abs(float(np.dot(w[region],other[region])))
    assert leak(y[0],b)<leak(baseline[0],b)
    assert leak(y[1],a)<leak(baseline[1],a)
    assert np.max(abs(y[:,t<1.5]-baseline[:,t<1.5]))<1e-5
    z,stat=refine(x,baseline,(0,1),[dict(start=0.,end=6.,speaker=0)],0.,p)
    assert stat["refinedFrames"]==0 and np.max(abs(z-baseline))<1e-5
    print("HARMONIC_OVERLAP126_TESTS_PASS",stats,flush=True)
if __name__=="__main__":test()
