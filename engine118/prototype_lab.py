"""Experimental two-view, recording-local neural speaker prototypes.
No source audio, vectors or fitted speaker profiles leave a job. Only clean,
non-overlapping sample intervals can be reconsidered. No human names or
cross-recording identities. Independent references are evaluation only.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from scipy.optimize import linear_sum_assignment

RATE=16000
def unit(x):
    return x / max(1e-8,float(np.linalg.norm(x)))

def clean_tiles(raw,regions,length,activity):
    # Disjoint, equal-context windows stop a long monologue from being
    # represented by just one embedding. No audio from overlaps or pauses.
    intervals=[]
    for i,spans in enumerate(regions):
        for a,b in spans:
            a+=round(.10*RATE);b-=round(.10*RATE)
            if b-a<2*RATE:continue
            n=max(1,round((b-a)/(3*RATE)))
            for j in range(n):
                l=a+round(j*(b-a)/n);r=a+round((j+1)*(b-a)/n)
                if r-l<2*RATE:continue
                width=min(r-l,round(3.4*RATE));l=(l+r-width)//2;r=l+width
                a0,b0=l/RATE,r/RATE
                live=sum(max(0.,min(b0,y)-max(a0,x)) for x,y in activity)
                if live>=.66*(b0-a0):
                    intervals.append((a0,b0,i,l,r))
    # One independent 196s block at most, and bounded cost. Do not discard
    # all observations of quiet voices by sampling only the longest track.
    if len(intervals)>64:return []
    return intervals

def learn(a,b,old,sites):
    if len(a)<8 or len(a)!=len(b):return None,{}
    sim1=np.clip(a@a.T,-1,1);sim2=np.clip(b@b.T,-1,1)
    # Complete linkage on the worse of two cosine distances. A chain of
    # near neighbours cannot connect two incompatible speakers.
    dist=np.maximum(1-sim1,1-sim2);np.fill_diagonal(dist,0)
    z=linkage(squareform((dist+dist.T)*.5,checks=False),method='average')
    candidates=[]
    for k in range(2,min(6,len(a)//2)+1):
        labels=cut_tree(z,n_clusters=k).ravel()
        sizes=np.bincount(labels)
        if sizes.min()<2:continue
        s1=float(silhouette_score(a,labels,metric='cosine'))
        s2=float(silhouette_score(b,labels,metric='cosine'))
        p=np.stack([unit(a[labels==g].mean(0)) for g in range(k)])
        q=np.stack([unit(b[labels==g].mean(0)) for g in range(k)])
        accepted=[]
        for i,g in enumerate(labels):
            others=np.flatnonzero((labels==g)&(np.arange(len(a))!=i))
            # Leave the observation out of its own prototype; two models
            # must independently agree with a real, disjoint sample.
            c1=unit(a[others].mean(0));c2=unit(b[others].mean(0))
            f1=float(a[i]@c1);f2=float(b[i]@c2)
            r1=float(np.max(np.delete(p@a[i],g)));r2=float(np.max(np.delete(q@b[i],g)))
            if min(f1,f2)>=.42 and min(f1-r1,f2-r2)>=.11 and np.any((sim1[i,others]>=.35)&(sim2[i,others]>=.35)):
                accepted.append(i)
        support=np.bincount(labels[accepted],minlength=k)
        candidates.append((min(s1,s2)-.012*k,labels,accepted,p,q,dict(k=k,silhouette=[round(s1,3),round(s2,3)],sizes=sizes.tolist(),support=support.tolist())))
    diagnostics=[x[-1] for x in candidates]
    valid=[x for x in candidates if min(x[-1]['silhouette'])>=.20 and min(x[-1]['support'])>=2 and len(x[2])>=.70*len(a)]
    if not valid:return None,dict(candidates=diagnostics)
    _,labels,accepted,p,q,detail=max(valid,key=lambda x:x[0])
    k=len(p);names=sorted({x['speaker'] for x in old if x['speaker'] is not None})
    vote=np.zeros((k,len(names)),dtype=float)
    for i in accepted:
        t=sites[i]
        label=old[t[2]]['speaker']
        if label in names:vote[labels[i],names.index(label)]+=t[1]-t[0]
    identity={}
    if vote.size:
        groups,cols=linear_sum_assignment(vote,maximize=True)
        for g,j in zip(groups,cols):
            # A weak duration association is not enough to rename a voice.
            if vote[g,j]>=3.0 and vote[g,j]>=.65*max(.001,vote[g].sum()):
                identity[int(g)]=names[j]
    next_id=max(names,default=-1)+1
    # Novel identity: at least three clean independent observations,
    # sufficient separation from ALL existing fitted groups in both models.
    for g in range(k):
        if g in identity:continue
        ids=[i for i in accepted if labels[i]==g]
        if len(ids)<3 or sum(sites[i][1]-sites[i][0] for i in ids)<7 or max(sites[i][1] for i in ids)-min(sites[i][0] for i in ids)<8:continue
        if max(np.max(np.delete(p@p[g],g)),np.max(np.delete(q@q[g],g)))>.55:continue
        identity[g]=next_id;next_id+=1
    proposed=[]
    for i in accepted:
        g=int(labels[i])
        if g not in identity:continue
        l,r,idx,*_=sites[i];name=identity[g]
        if name!=old[idx]['speaker']:
            proposed.append((l,r,idx,name))
    return proposed,dict(selected=detail,identity=len(identity),proposals=len(proposed),candidates=diagnostics)

def project(old,proposals):
    if not proposals:return old
    result=[]
    for i,row in enumerate(old):
        ranges=sorted((a,b,name) for a,b,idx,name in proposals if idx==i)
        cursor=row['start']
        for a,b,name in ranges:
            if not cursor<=a<b<=row['end']:raise ValueError('Bad acoustic proposal')
            if a>cursor:result.append(dict(row,start=cursor,end=a))
            result.append(dict(row,start=a,end=b,speaker=name,voice_review=True,provisional=True))
            cursor=b
        if cursor<row['end']:result.append(dict(row,start=cursor))
    return sorted(result,key=lambda r:(r['start'],r['end']))
