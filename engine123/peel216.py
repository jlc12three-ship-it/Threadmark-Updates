"""Bounded three-voice successive-interference cancellation.
Only actual mixture and recording-enrolled, independently verified sources.
Subtract a verified first voice on its true activity; no generated speech,
no synthetic samples or clock changes. Fall back on verified dictionary
sources if remaining two identities cannot both be confirmed.
"""
import numpy as np
SR=16000

def power(x):return float(np.mean(np.asarray(x,np.float64)**2))+1e-12

def taper(mask,fade=160):
    m=np.asarray(mask,bool);a=m.astype(np.float32);edges=np.flatnonzero(np.diff(np.r_[False,m,False]))
    for l,r in zip(edges[::2],edges[1::2]):
        n=min(fade,(r-l)//2)
        if n:a[l:l+n]=np.linspace(0,1,n,dtype=np.float32);a[r-n:r]=np.linspace(1,0,n,dtype=np.float32)
    return a

def peel(x,z,local,labels,ids,index):
    x=np.asarray(x,np.float32);z=np.asarray(z,np.float32);local=np.asarray(local,bool)
    assert len(ids)==3 and z.shape==(3,len(x)) and local.shape==(len(labels),len(x))
    if not (np.isfinite(x).all() and np.isfinite(z).all()):return None
    active=local[labels.index(ids[index])];count=local.sum(axis=0);solo=active&(count==1);other=(~active)&(count==1)
    # No subtraction if either anchor's uncontaminated contribution or
    # competing exclusive leakage cannot be measured locally.
    if solo.sum()<.12*SR or other.sum()<.12*SR or (active&(count>=3)).sum()<.08*SR:return None
    if power(z[index,solo])<1.e-7 or power(x[solo])<1.e-7:return None
    if power(z[index,other])/power(x[other])>.18:return None
    a=np.asarray(z[index,solo],np.float64);b=np.asarray(x[solo],np.float64);g=float(a@b/(a@a+1.e-12))
    if not .35<=g<=2.5:return None
    # Partial cancellation avoids subtracting all uncertain spectral energy.
    g=min(.90,.70*g);anchor=z[index]*taper(active)*np.float32(g)
    residual=x-anchor
    if not (np.isfinite(residual).all() and np.allclose(anchor+residual,x,atol=1.e-6)) :return None
    if power(residual)>1.03*power(x) or power(residual)<.03*power(x):return None
    if power(residual[solo])>=.80*power(x[solo]):return None
    return anchor,residual,g

def test():
    t=np.arange(3*SR)/SR;a=(np.sin(2*np.pi*220*t)*.1).astype(np.float32);b=(np.sin(2*np.pi*370*t)*.08).astype(np.float32);c=(np.sin(2*np.pi*510*t)*.07).astype(np.float32)
    m=np.stack([t<1.8,(t>=.6)&(t<2.4),(t>=1.2)&(t<2.9)])
    z=np.stack([a,b,c])*m;x=z.sum(axis=0)
    y=peel(x,z,m,[0,1,2],[0,1,2],0);assert y is not None
    anchor,residual,g=y;assert .35<=g<=.9 and np.max(abs(anchor+residual-x))<1.e-6
    assert np.allclose(residual[~m[0]],x[~m[0]]) and power(residual[m[0]&(~m[1])])<power(x[m[0]&(~m[1])])
    bad=z.copy();bad[0]=x;assert peel(x,bad,m,[0,1,2],[0,1,2],0) is None
    assert peel(x,z,np.ones_like(m),[0,1,2],[0,1,2],0) is None
    print('PEEL216_TESTS_PASS',flush=True)
if __name__=='__main__':test()
