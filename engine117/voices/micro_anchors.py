"""Research: corroborate short anonymous turns with independent acoustic banks.

No label is inferred from text, no existing identified turn is overwritten,
no speaker profile persists beyond the recording. Only clean exclusive
source portions can earn a suggested identity.
"""
from collections import defaultdict
import numpy as np
RATE=16000

def unit(v):
    n=float(np.linalg.norm(v))
    return v/n if n>1e-8 else None

def bank_candidates(turns,labels,regions):
    by=defaultdict(list)
    for i,t in enumerate(turns):
        if labels[i]['speaker'] is not None:continue
        spans=[(a+800,b-800) for a,b in regions[i] if b-a>=.35*RATE]
        # One source turn can join only one bank. Silence and overlap cannot
        # extend a clip to the minimum model input; concatenate clean parts.
        chosen=[];left=int(1.7*RATE)
        for a,b in sorted(spans,key=lambda ab:ab[0]-ab[1]):
            n=min(left,b-a)
            if n<.25*RATE:continue
            u=(a+b-n)//2;chosen.append((u,u+n));left-=n
            if left<.25*RATE:break
        if chosen:by[t['speaker']].append((i,sorted(chosen)))
    result=[]
    for raw,parts in by.items():
        parts=sorted(parts,key=lambda p:turns[p[0]]['start'])
        if len(parts)<3:continue
        banks=[];current=[];n=0
        for i,spans in parts:
            current.append((i,spans));n+=sum(b-a for a,b in spans)
            if n>=1.5*RATE:
                banks.append(current);current=[];n=0
                if len(banks)==3:break
        if len(banks)<2:continue
        ids={i for bank in banks for i,_ in bank}
        if len(ids)<3:continue
        if turns[max(ids,key=lambda i:turns[i]['start'])]['start']-turns[min(ids,key=lambda i:turns[i]['start'])]['start']<4:continue
        result.append((raw,banks))
    # Bounded per 2–3 minute test block. Do not create more work than the
    # original diarizer; verify larger recordings as independent blocks.
    return sorted(result,key=lambda t:-sum(b-a for bank in t[1] for _,spans in bank for a,b in spans))[:4]

def feature_rows(audio,banks,embed):
    rows=[]
    for bank in banks:
        x=np.concatenate([np.asarray(audio[a:b],dtype='f4') for _,spans in bank for a,b in spans])
        if len(x)<1.5*RATE or not np.isfinite(x).all():return None
        v=embed(x)
        if v is None or not np.isfinite(v).all():return None
        q=unit(v)
        if q is None:return None
        rows.append(q)
    return np.stack(rows)

def decision(rows,profiles,*,independent=False,novel=False):
    """Every disjoint bank must support the same winner against every rival."""
    if rows is None or len(rows)<2 or len(profiles)<2:return None
    affinity=rows@rows.T
    pair=affinity[np.triu_indices(len(rows),1)]
    if np.min(pair)<(.44 if independent else .46):return None
    names=list(profiles)
    scores=rows@np.stack([profiles[k] for k in names]).T
    winners=scores.argmax(axis=1)
    if len(set(winners))==1:
        best=int(winners[0]);own=scores[:,best]
        rival=np.delete(scores,best,axis=1).max(axis=1)
        if np.min(own)>=(.52 if independent else .55) and np.min(own-rival)>=(.12 if independent else .15):
            return ('known',names[best])
    if novel and len(rows)>=3 and np.min(pair)>=.50 and np.max(scores)<=.39:
        return ('new',None)
    return None

def apply_slices(labels,proposals):
    out=[]
    for i,t in enumerate(labels):
        props=proposals.get(i,())
        if not props or t['speaker'] is not None:out.append(t);continue
        left=t['start']
        for a,b,who in sorted(props):
            a=max(left,t['start'],a);b=min(t['end'],b)
            if b<=a:continue
            if a>left:out.append(dict(t,start=left,end=a))
            out.append(dict(t,start=a,end=b,speaker=who,voice_review=True,provisional=True))
            left=b
        if left<t['end']:out.append(dict(t,start=left))
    return sorted(out,key=lambda t:t['start'])

def inspect(audio,turns,labels,indices,vectors,regions,embed_primary,embed_secondary):
    stats=dict(raw=len({t['speaker'] for t in turns}),unassigned=sum(t['speaker'] is None for t in labels),candidates=0,primary=0,confirmed=0,new=0,seconds=0.)
    if len(labels)!=len(turns) or len(indices)!=len(vectors) or len(audio)>196*RATE:return labels,stats
    names=sorted({t['speaker'] for t in labels if t['speaker'] is not None})
    if not 2<=len(names)<=6:return labels,stats
    # Reference turns are independent of every candidate (which is unknown).
    known={}
    second={}
    for k in names:
        refs=[(int(i),v) for i,v in zip(indices,vectors) if labels[int(i)]['speaker']==k and
              not labels[int(i)].get('voice_review') and not labels[int(i)].get('provisional')]
        if len(refs)<2:continue
        u=unit(np.stack([v for _,v in refs]).mean(axis=0))
        if u is None:continue
        known[k]=u
        # Two different clean source turns. The independent witness never
        # compares a secondary model embedding to a primary embedding.
        clean=[]
        for i,_ in refs:
            if regions[i]:
                a,b=max(regions[i],key=lambda ab:ab[1]-ab[0]);n=min(b-a-1600,3*RATE)
                if n>=1.5*RATE:
                    start=(a+b-n)//2;clean.append((n,start,start+n))
        clean.sort(reverse=True)
        if len(clean)>=2:second[k]=clean[:2]
    if len(known)<2 or set(known)!=set(second):return labels,stats
    candidates=bank_candidates(turns,labels,regions);stats['candidates']=len(candidates)
    partial=[]
    for raw,banks in candidates:
        rows=feature_rows(audio,banks,embed_primary)
        proposal=decision(rows,known,novel=len(names)<6)
        if proposal:partial.append((raw,banks,proposal));stats['primary']+=1
    if not partial:return labels,stats
    secondary={}
    for name,ranges in second.items():
        v=[embed_secondary(np.asarray(audio[a:b],dtype='f4')) for _,a,b in ranges]
        if any(x is None or not np.isfinite(x).all() for x in v):return labels,stats
        v=[unit(x) for x in v]
        if any(x is None for x in v) or v[0]@v[1]<.44:return labels,stats
        secondary[name]=unit(np.stack(v).mean(axis=0))
    proposals=defaultdict(list);newname=max(names)+1
    for raw,banks,claim in partial:
        rows=feature_rows(audio,banks,embed_secondary)
        confirm=decision(rows,secondary,independent=True,novel=len(names)<6)
        if confirm!=claim:continue
        kind,who=claim
        if kind=='new':
            if stats['new']:continue
            who=newname;stats['new']+=1
        # Never assign the same voice concurrently to another raw turn.
        for bank in banks:
            for i,spans in bank:
                for a,b in spans:
                    a/=RATE;b/=RATE
                    if any(t['speaker']==who and min(b,t['end'])-max(a,t['start'])>.12 for t in labels):continue
                    proposals[i].append((a,b,who));stats['seconds']+=b-a
        stats['confirmed']+=1
    stats['seconds']=round(stats['seconds'],3)
    return apply_slices(labels,proposals),stats
