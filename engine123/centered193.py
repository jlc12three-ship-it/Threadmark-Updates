"""Genuine source-clock mask integration, same audio and original cores."""
import numpy as np
from cover177 import SR,HOP,RAW
def union_intervals(turns,who):
    out=[]
    for a,b in sorted((float(q['start'])*SR,float(q['end'])*SR) for q in turns if q['speaker']==who):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
        else:out.append([a,b])
    return out
def occupancy(edges,intervals):
    n=np.zeros(len(edges)-1,np.float64)
    for l,r in intervals:n+=np.maximum(0.,np.minimum(edges[1:],r)-np.maximum(edges[:-1],l))
    return np.clip(n/np.diff(edges),0.,1.)
def integral_pool(p,edges,lo,hi,shift=0):
    c=np.vstack([np.zeros((1,p.shape[1])),np.cumsum(p,axis=0,dtype=np.float64)])
    z=np.clip(np.clip(edges+shift,lo,hi)/RAW,0,len(p));ix=np.minimum(z.astype(int),len(p)-1)
    u=c[ix]+(z-ix)[:,None]*p[ix]
    return np.clip(np.diff(u,axis=0)/(np.diff(edges)[:,None]/RAW),0.,1.)
def short_peak(p,edges,base,occ,cores,labels):
    out=base.copy()
    for j,who in enumerate(labels):
        short=[(a,b) for a,b,s in cores if s==who and b-a<=.64*SR]
        if not short:continue
        support=occupancy(edges,short)
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            if support[i]<=0 or occ[i,j]<=0:continue
            lo=max(0,int(a//RAW));hi=min(len(p),int(np.ceil(b/RAW)))
            if hi<=lo:continue
            peak=float(p[lo:hi,j].max())
            # Strengthen genuine short target activity without treating
            # an entire native frame as active on a single 10ms spike.
            boosted=.90*peak*(.5+.5*np.sqrt(occ[i,j]))
            out[i,j]=max(base[i,j],boosted)
    return np.clip(out,0.,1.)
def transform(chosen,turns,p,mode):
    out=[]
    for q in chosen:
        edges=np.r_[np.arange(q['l'],q['r'],HOP),q['r']].astype(np.float64)
        labels=q['labels'];cols=p[:,labels]
        base=np.asarray(q['rows'],np.float64).T
        calc=integral_pool(cols,edges,q['l'],q['r'])
        assert np.allclose(calc,base,rtol=0.,atol=1e-8),'source clock mismatch'
        occ=np.stack([occupancy(edges,union_intervals(turns,who)) for who in labels],axis=1)
        if mode=='raw':rows=base
        elif mode=='turn-blend':rows=.55*base+.45*occ
        elif mode=='short-peak':rows=short_peak(cols,edges,base,occ,q['cores'],labels)
        elif mode=='centered':rows=integral_pool(cols,edges,q['l'],q['r'],-HOP//2)
        else:raise ValueError('unknown mask mode')
        assert rows.shape==base.shape and np.isfinite(rows).all() and (rows>=0).all() and (rows<=1).all()
        out.append(dict(q,rows=rows.T.tolist()))
    return out
