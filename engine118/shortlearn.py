"""Experimental clean, recording-local dual-view short voice learning.
Independent two-model anchors and disjoint queries; no cross-recording memory.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster,linkage
from scipy.spatial.distance import squareform
from collections import Counter
RATE=16000

def unit(x):return x/max(1e-8,float(np.linalg.norm(x)))

def fit(a,b,labels,sites):
    if len(a)<6 or len(b)!=len(a):return []
    d=np.maximum(1-a@a.T,1-b@b.T)
    np.fill_diagonal(d,0)
    groups=fcluster(linkage(squareform(np.clip((d+d.T)*.5,0,2),checks=False),method='complete'),.60,criterion='distance')
    bank=[]
    for g in sorted(set(groups)):
        ids=np.flatnonzero(groups==g)
        if len(ids)<3 or len({sites[i][2] for i in ids})<2:continue
        first=unit(a[ids].mean(0));second=unit(b[ids].mean(0))
        if min(float(np.min(a[ids]@first)),float(np.min(b[ids]@second)))<.65:continue
        # All anchors must have an independent leave-one-out match on both views.
        if any(min(float(a[i]@unit(a[ids[ids!=i]].mean(0))),float(b[i]@unit(b[ids[ids!=i]].mean(0))))<.45 for i in ids):continue
        vote=Counter()
        for i in ids:
            start,end,turn,*_=sites[i];name=labels[turn]['speaker']
            if name is not None:vote[name]+=end-start
        if not vote:continue
        name,support=vote.most_common(1)[0]
        if support<3.5 or support<.55*vote.total():continue
        # A fragmented dominant identity can be learned but renamed only
        # in the observed clean ranges; no unobserved segments inherit it.
        bank.append(dict(ids=ids,name=name,first=first,second=second,vote=dict(vote)))
    counts=Counter(z['name'] for z in bank)
    return [z for z in bank if counts[z['name']]==1]

def query_sites(raw,old,regions,activity,bank,sites):
    out=[]
    # Include short exclusive replies previously left unresolved, plus
    # clean tiles from labels that conflict within a verified neural core.
    for i,spans in enumerate(regions):
        if old[i]['speaker'] is not None:continue
        for left,right in spans:
            left+=1280;right-=1280
            if right-left<.85*RATE:continue
            if right-left>3*RATE:
                n=int(np.ceil((right-left)/(2.5*RATE)))
            else:n=1
            for j in range(n):
                l=left+round(j*(right-left)/n);r=left+round((j+1)*(right-left)/n)
                if r-l<.85*RATE:continue
                a,b=l/RATE,r/RATE
                active=sum(max(0,min(y,b)-max(x,a)) for x,y in activity)
                if active<.60*(b-a):continue
                out.append((a,b,i,l,r,False))
    if len(out)>40:return []
    for group in bank:
        for index in group['ids']:
            t=sites[index]
            if old[t[2]]['speaker'] not in (None,group['name']):
                out.append((*t,True))
    return out if len(out)<=64 else []

def infer(a,b,bank,sites,left,right,x,y,existing,fragment):
    options=[]
    for z in bank:
        ids=[i for i in z['ids'] if sites[i][1]<=left-.08 or sites[i][0]>=right+.08]
        if len(ids)<2:continue
        p=unit(a[ids].mean(0));q=unit(b[ids].mean(0))
        f=float(x@p);g=float(y@q)
        # Require two disjoint corroborating examples, not a single close clip.
        support=int(np.count_nonzero((a[ids]@x>=.40)&(b[ids]@y>=.40)))
        options.append((min(f,g),f,g,support,z['name'],ids))
    if not options:return None
    options.sort(key=lambda z:-z[0]);winner=options[0];_,p,q,n,name,ids=winner
    if n<2 or min(p,q)<(.55 if fragment else .53):return None
    if any(min(p-r[1],q-r[2])<.13 for r in options[1:]):return None
    # Rival samples not assigned to coherent anchors remain veto evidence.
    other=[i for i,t in enumerate(sites) if i not in ids and (t[1]<=left-.08 or t[0]>=right+.08)]
    if not other:return None
    for i in other:
        f=float(a[i]@x);g=float(b[i]@y)
        if min(f,g)>=.46 and min(p-f,q-g)<.07:
            if not any(i in z['ids'] and z['name']==name for z in bank):return None
    if fragment:
        if existing is None or existing==name or min(p,q)<.60:return None
    elif existing is not None:return None
    return name
