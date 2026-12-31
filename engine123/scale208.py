"""Bounded input scale adaptation for the exact same pinned separator.
Old complementary acoustic observations used peak-normalized inference.
Retain original sample clock, restore physical amplitude, and never bypass
independent output gain/identity validation. No inference model in tests.
"""
import numpy as np

def normalized(infer,session,x):
    x=np.asarray(x,np.float32)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all():raise ValueError('invalid mono input')
    peak=max(.02,float(np.max(np.abs(x))))
    y=np.asarray(infer(session,x/np.float32(peak)),np.float32)
    if y.shape!=(2,len(x)) or not np.isfinite(y).all():raise ValueError('invalid separated output')
    return y*np.float32(peak),peak

def test():
    t=np.arange(16000,dtype=np.float32)/16000
    x=np.sin(2*np.pi*180*t)*.03
    def stub(_,a):
        assert np.max(np.abs(a))<=1.000001
        return np.stack([a*.6,a*.4])
    for v in [x,x*.01,x*20,np.zeros_like(x)]:
        y,g=normalized(stub,None,v);assert y.shape==(2,len(v)) and g>=.02 and np.allclose(y.sum(axis=0),v,atol=2e-7)
    for v in [np.array([np.nan]),np.zeros((2,100)),np.zeros(0)]:
        try:normalized(stub,None,v)
        except ValueError:continue
        raise AssertionError('invalid input accepted')
    print('SCALE208_TESTS_PASS',flush=True)
if __name__=='__main__':test()
