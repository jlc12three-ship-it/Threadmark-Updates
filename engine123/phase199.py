"""Conservative phase-coherent residual return to verified neural streams.
Use original mixture residual, not synthetic audio. Only existing target
spectral evidence can claim energy, and only in diarized co-speech.
"""
import numpy as np
from dict179 import stft,istft,SR,H
def fade(mask,span=320):
    a=np.zeros(len(mask),np.float32)
    edge=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    for l,r in zip(edge[::2],edge[1::2]):
        i=np.arange(r-l);a[l:r]=np.minimum(1.,np.minimum(i,r-l-1-i)/max(1,span))
    return a
def restore(x,sources,local,labels,pair,mapping):
    x=np.asarray(x,np.float32);z=np.asarray(sources,np.float32)
    assert z.shape==(2,len(x)) and sorted(mapping)==[0,1]
    assert np.isfinite(x).all() and np.isfinite(z).all()
    y=stft(x);a=np.stack([stft(v) for v in z]);r=y-a.sum(axis=0)
    mag=np.abs(a);res=np.abs(r)
    # Do not amplify separator noise, cancellation or competing speech.
    # Assign at most half the phase-coherent residue and at most 40%
    # relative spectral amplitude. A weak absent component cannot claim it.
    dominance=mag**2/np.maximum(np.sum(mag**2,axis=0),1e-12)
    coherence=np.real(a*np.conj(r)[None])/np.maximum(mag*res[None],1e-12)
    support=np.clip((dominance-.68)/.22,0.,1.)*np.clip((coherence-.25)/.75,0.,1.)
    gain=np.minimum(.5*support,.4*mag/np.maximum(res[None],1e-12))
    # Per-bin claims are disjoint by dominance and never exceed half.
    assert np.max(gain.sum(axis=0))<=.50001
    out=z.copy();applied=0
    both=local[labels.index(pair[0])]&local[labels.index(pair[1])]
    if not both.any():return out,0
    gate=fade(both)
    for index in mapping:
        if not np.any(gain[index]>0):continue
        delta=istft(r*gain[index],len(x))*gate
        # Small spectral corrections only; exact preservation outside overlap.
        # Refuse non-finite or large waveform changes from numerical outliers.
        energy=float(np.mean(z[index]**2));difference=float(np.mean(delta**2))
        if not np.isfinite(delta).all() or difference>.20*max(energy,1e-12) or difference<1e-10:continue
        out[index]+=delta;applied+=1
    assert np.array_equal(out[:,~both],z[:,~both]) and np.isfinite(out).all()
    return out,applied

def test():
    n=SR;t=np.arange(n)/SR
    a=(.15*np.sin(2*np.pi*437*t)).astype(np.float32)
    b=(.09*np.sin(2*np.pi*1137*t)).astype(np.float32)
    mask=np.ones((2,n),bool);z=np.stack([a*.7,b*.7]);x=a+b
    r,count=restore(x,z,mask,[0,1],[0,1],[0,1]);assert count==2
    assert all(np.mean((r[i]-v)**2)<np.mean((z[i]-v)**2)*.9 for i,v in enumerate((a,b)))
    q,count=restore(x,np.stack([a,b]),mask,[0,1],[0,1],[0,1]);assert count==0 and np.array_equal(q,np.stack([a,b]))
    mask[1,:n//2]=False
    r,count=restore(x,z,mask,[0,1],[0,1],[0,1]);assert np.array_equal(r[:,:n//2],z[:,:n//2])
    mask[1,:]=False
    q,count=restore(x,z,mask,[0,1],[0,1],[0,1]);assert count==0 and np.array_equal(q,z)
    # Permutation must preserve corrected waveforms, not change speakers.
    mask[:]=True;r,_=restore(x,z,mask,[0,1],[0,1],[0,1]);q,_=restore(x,z[::-1],mask,[0,1],[0,1],[1,0]);assert np.array_equal(r,q[::-1])
    print('PHASE199_TESTS_PASS',flush=True)
if __name__=='__main__':test()
