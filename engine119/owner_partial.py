"""Partial bank: underrepresented speakers remain rival vetoes, never candidates."""
import numpy as np
from ownership import embed,RATE

def build_partial(extractors,anchors):
    if len(anchors)<2 or any(not x for x in anchors.values()):return None
    banks=[]
    for extractor in extractors:
        model={}
        for name,samples in anchors.items():
            values=[embed(extractor,x) for x in samples]
            valid=[v for v in values if v is not None]
            if not valid:return None
            model[name]=np.stack(valid)
        banks.append(model)
    # One weak exemplar survives solely as a rival. Every proposed name
    # must have repeated coherent observations on both acoustic models.
    assignable={name for name in anchors if all(len(b[name])>=2 and float(np.min(b[name]@b[name].T))>=.42 for b in banks)}
    if len(assignable)<2:return None
    return banks,assignable

def identify_partial(extractors,bank,tracks,spans):
    if not bank:return [None,None]
    banks,assignable=bank;out=[]
    for y,intervals in zip(tracks,spans):
        voiced=np.concatenate([y[round(a*RATE):round(b*RATE)] for a,b in intervals]) if intervals else np.array([],dtype='f4')
        if len(voiced)<1.25*RATE:out.append(None);continue
        proof=[]
        for extractor,matrix in zip(extractors,banks):
            v=embed(extractor,voiced)
            if v is None:break
            scores={name:refs@v for name,refs in matrix.items()}
            best=max(scores,key=lambda name:float(scores[name].mean()))
            if best not in assignable:break
            fit=float(scores[best].min());rival=max(float(row.max()) for name,row in scores.items() if name!=best)
            # With incomplete reference coverage, apply a stricter margin
            # against every rival, including the unassignable examples.
            if fit<.40 or fit-rival<.17:break
            proof.append((best,fit,fit-rival))
        if len(proof)==len(extractors) and len({x[0] for x in proof})==1 and any(x[1]>=.50 and x[2]>=.23 for x in proof):
            out.append(proof[0][0])
        else:out.append(None)
    return out if None not in out and len(set(out))==2 else [None,None]
