"""Experimental acoustic constraints for already established anonymous speakers.

Independent clean embeddings from temporally overlapping raw tracks may not
be one physical speaker. Move an ambiguous turn only to an existing stable
profile, never invent identities or modify the original recording.
"""
import numpy as np

def resolve(turns,labels,indices,vectors):
    if len(indices)<4 or len(indices)>128 or len(turns)!=len(labels) or len(vectors)!=len(indices):
        return labels,dict(conflicts=0,moved=0)
    idx={int(i):row for row,i in enumerate(indices)}
    if not np.isfinite(vectors).all():return labels,dict(conflicts=0,moved=0)
    names=sorted({t['speaker'] for t in labels if t['speaker'] is not None})
    def overlap(i,j):return min(turns[i]['end'],turns[j]['end'])-max(turns[i]['start'],turns[j]['start'])
    def distinct(i,j):
        return (turns[i]['speaker']!=turns[j]['speaker'] and overlap(i,j)>=.45
                and float(vectors[idx[i]]@vectors[idx[j]])<=.40)
    edges=[(i,j) for i in idx for j in idx if i<j and distinct(i,j)]
    out=[dict(t) for t in labels]
    initial=[(i,j) for i,j in edges if out[i]['speaker'] is not None and out[i]['speaker']==out[j]['speaker']]
    # Exclude every conflicted turn from identity profiles; a weak observation
    # cannot reinforce itself or another conflicting turn.
    contested={x for pair in initial for x in pair}
    profiles={}
    for name in names:
        members=[vectors[row] for i,row in idx.items() if out[i]['speaker']==name and i not in contested]
        if len(members)>=2:
            bank=np.stack(members)
            if float(np.min((bank@bank.T)[np.triu_indices(len(bank),1)]))<.38:continue
            centre=bank.mean(0);norm=np.linalg.norm(centre)
            if norm>.01:profiles[name]=centre/norm
    changes=[]
    for i,j in initial:
        own=out[i]['speaker']
        if own is None or own!=out[j]['speaker'] or own not in profiles:continue
        alternatives=[]
        for victim,other in ((i,j),(j,i)):
            v=vectors[idx[victim]]
            own_score=float(v@profiles[own])
            other_score=float(vectors[idx[other]]@profiles[own])
            # Retain the established speaker's stronger acoustic anchor.
            if other_score<.50 or other_score-own_score<.13:continue
            ranked=sorted(((float(v@p),name) for name,p in profiles.items() if name!=own),reverse=True)
            if not ranked:continue
            score,name=ranked[0]
            if score<.55 or score<own_score-.08 or (len(ranked)>1 and score-ranked[1][0]<.10):continue
            # Never create a new simultaneous conflict in a confirmed group.
            if any(t['speaker']==name and overlap(victim,k)>.20 for k,t in enumerate(out) if k!=victim):continue
            alternatives.append((victim,name))
        if len(alternatives)!=1:continue
        victim,name=alternatives[0]
        out[victim]['speaker']=name
        out[victim]['voice_review']=True
        changes.append(victim)
    return out,dict(conflicts=len(initial),moved=len(set(changes)))
