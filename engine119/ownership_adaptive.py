"""Calibrated two-view comparison, research only. Two tracks must agree."""
import numpy as np
from ownership import RATE,embed
def identify_adaptive(extractors,bank,tracks,spans):
    if not bank:return [None,None]
    labels=[]
    for y,intervals in zip(tracks,spans):
        voiced=np.concatenate([y[round(a*RATE):round(b*RATE)] for a,b in intervals]) if intervals else np.array([],dtype='f4')
        if len(voiced)<1.25*RATE:labels.append(None);continue
        evidence=[]
        for extractor,model in zip(extractors,bank):
            v=embed(extractor,voiced)
            if v is None:break
            scores={name:r@v for name,r in model.items()}
            best=max(scores,key=lambda name:float(scores[name].mean()))
            fit=float(scores[best].min());rival=max(float(r.max()) for name,r in scores.items() if name!=best)
            pair=model[best]
            cohesion=float(np.min(pair@pair.T))
            # Use only independent, internally consistent references. Strong
            # agreement from one view must corroborate moderate evidence in
            # the other; a relative winner alone can never name a track.
            threshold=max(.34,min(.46,.55*cohesion))
            if fit<threshold or fit-rival<.12:break
            evidence.append((best,fit,fit-rival))
        if len(evidence)!=len(extractors) or len({x[0] for x in evidence})!=1 or not any(x[1]>=.48 and x[2]>=.16 for x in evidence):
            labels.append(None)
        else:labels.append(evidence[0][0])
    return labels if None not in labels and labels[0]!=labels[1] else [None,None]
