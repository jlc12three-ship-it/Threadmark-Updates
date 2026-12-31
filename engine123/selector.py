"""Train a small acoustic-evidence selector on development meetings.
Leave-one-meeting-out only: no held-out qualification corpus. No textual
features, no reference-dependent inference. No standalone word deletion.
"""
from pathlib import Path
import sys,math
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from lattice import key,mid,width,intersection,word_support,match
from speaker_path import assign
from consensus import align
from scoring import reference_rows
def proposals(draft,conditioned,turns):
    d,_=assign(sorted(draft,key=lambda w:(w["start"],w["end"])),turns,conditioned)
    c=sorted(conditioned,key=lambda w:(w["start"],w["end"],w["speaker"]))
    a,b=match(d,c,turns)
    out=[]
    for j,w in enumerate(c):
        who=w.get("speaker")
        if j in b or len(key(w))!=1 or who is None or not .035<=width(w)<=1.8:continue
        s=word_support(w,turns);own=s.get(who,0.)
        if own<.45:continue
        other=max([v for k,v in s.items() if k!=who]+[0.])
        same=[];other_near=[];near=[]
        for i,p in enumerate(d):
            dt=abs(mid(w)-mid(p))
            if dt>.85 or not key(p):continue
            near.append((i,p,dt))
            if p.get("speaker") in (who,None):same.append((i,p,dt))
            else:other_near.append((i,p,dt))
        # Do not add a duplicate of an already transcribed word even if a
        # native speaker label was ambiguous. Exact repeats with convincing
        # distinct speakers remain visible as unselected alternatives.
        if any(key(p)==key(w) and dt<=.48 for i,p,dt in near):continue
        competing=[(i,p,dt) for i,p,dt in same if intersection(w,p)>.035 or dt<.12]
        if len(competing)>1:continue
        replace=None
        if competing:
            i,p,dt=competing[0]
            if len(key(p))!=1 or i in a or p.get("speaker")!=who:continue
            if dt>.32 or intersection(w,p)<.03:continue
            replace=i
        elif any(p.get("speaker") is None and dt<.2 for i,p,dt in near):continue
        anchors=[c[k] for k in b if c[k]["speaker"]==who]
        left=min([max(0,w["start"]-z["end"]) for z in anchors if z["end"]<=w["start"]]+[2.])
        right=min([max(0,z["start"]-w["end"]) for z in anchors if z["start"]>=w["end"]]+[2.])
        nearest=min([dt for _,_,dt in same]+[2.])
        overlap=max([intersection(w,p)/max(.04,min(width(w),width(p))) for _,p,_ in same]+[0.])
        overlap_other=max([intersection(w,p)/max(.04,min(width(w),width(p))) for _,p,_ in other_near]+[0.])
        p=d[replace] if replace is not None else None
        features=[float(replace is not None),min(1.,own),min(1.,other),max(-1.,min(1.,own-other)),
            width(w),min(20,len(key(w)[0]))/20.,nearest,overlap,overlap_other,
            min(2.,left),min(2.,right),float(left<.8 and right<.8),
            min(10,len(near))/10.,min(10,len(other_near))/10.,
            float(p is not None and p.get("speaker")==who),width(p) if p else 0.,
            abs(mid(p)-mid(w)) if p else 0.,
            min(1.,word_support(p,turns).get(who,0.)) if p else 0.]
        out.append(dict(word=w,replace=replace,features=features))
    return d,out
def training_labels(reference,draft,proposals):
    # One-to-one lexical/time alignment and anonymous speaker permutation.
    # Only performed when constructing TRAINING rows. No inference uses these.
    r=[dict(text=t,start=a,end=b,speaker=None,referenceSpeaker=s) for t,a,b,s in reference_rows(reference)]
    for w in r:
        if w["end"]<w["start"]:w["end"]=w["start"]
    plain=[dict(w,speaker=None) for w in draft]
    pairs=align(r,plain)
    matching={}
    for i,j in pairs:
        if i is not None and j is not None and key(r[i])==key(plain[j]) and key(r[i]) and abs(mid(r[i])-mid(plain[j]))<=.55:
            matching[j]=i
    rs=sorted({w["referenceSpeaker"] for w in r});hs=sorted({w["speaker"] for w in draft if w["speaker"] is not None})
    mat=np.zeros((len(rs),len(hs)))
    for j,i in matching.items():
        if draft[j]["speaker"] is not None:mat[rs.index(r[i]["referenceSpeaker"]),hs.index(draft[j]["speaker"])]+=1
    mapping={}
    if mat.size:
        a,b=linear_sum_assignment(mat,maximize=True)
        mapping={hs[j]:rs[i] for i,j in zip(a,b) if mat[i,j]>0}
    used=set(matching.values());labels=[]
    for prop in proposals:
        w=prop["word"];who=mapping.get(w["speaker"]);i=prop["replace"]
        target=any(k not in used and key(z)==key(w) and z["referenceSpeaker"]==who and abs(mid(w)-mid(z))<=.50 for k,z in enumerate(r))
        labels.append(int(target and (i is None or i not in matching)))
    return labels
def fit(x,y):
    if len(x)<20 or len(set(y))<2:raise ValueError("insufficient candidate training diversity")
    a=np.asarray(x,dtype=np.float64);b=np.asarray(y,dtype=np.float64)
    mu=a.mean(axis=0);sd=a.std(axis=0);sd=np.maximum(sd,.1);a=(a-mu)/sd
    a=np.column_stack((a,np.ones(len(a))));w=np.zeros(a.shape[1])
    for _ in range(600):
        z=np.clip(a@w,-30,30);p=1/(1+np.exp(-z))
        grad=a.T@(p-b)/len(a)
        grad[:-1]+=.08*w[:-1]
        w-=.12*grad
    return mu,sd,w
def predict(model,features):
    mu,sd,w=model
    a=(np.asarray(features)-mu)/sd
    return float(1/(1+np.exp(-np.clip(a@w[:-1]+w[-1],-30,30))))
def select(draft,props,model,turns,conditioned,threshold=.75):
    selected=[];alternatives=[];out=[dict(w) for w in draft];replaced=set()
    for prob,p in sorted([(predict(model,p["features"]),p) for p in props],key=lambda row:-row[0]):
        w=p["word"];i=p["replace"]
        if prob<threshold:continue
        if i in replaced:continue
        peers=[(j,z) for j,z in enumerate(out) if j!=i and abs(mid(w)-mid(z))<=.55 and key(z)]
        if any(key(z)==key(w) and abs(mid(w)-mid(z))<=.48 for j,z in peers):continue
        if any((z.get("speaker") in (None,w["speaker"])) and (intersection(w,z)>.035 or abs(mid(w)-mid(z))<.12) for j,z in peers):continue
        if i is None:out.append(dict(w))
        else:
            alternatives.append(dict(original=out[i],replacement=w))
            out[i]=dict(w);replaced.add(i)
        selected.append(dict(prop=p,score=prob))
    # Exact count conservation for replaced units; all original alternatives
    # remain retained, no word removal or guessed wording.
    assert sum(len(key(w)) for w in out)>=sum(len(key(w)) for w in draft)
    out.sort(key=lambda w:(w["start"],w["end"]))
    result,_=assign(out,turns,conditioned)
    return result,selected,alternatives
if __name__=="__main__":
    def w(a,b,t,s=0):return dict(start=a,end=b,text=t,speaker=s)
    d=[w(0,.2,"hello"),w(.8,1.,"there")]
    c=[w(0,.2,"hello"),w(.4,.6,"friend"),w(.8,1.,"there")]
    ref=[(0,.2,"hello","A"),(.4,.6,"friend","A"),(.8,1.,"there","A")]
    turns=[w(0,1.1,"")]
    primary,p=proposals(d,c,turns)
    assert len(p)==1 and p[0]["replace"] is None
    assert training_labels(ref,primary,p)==[1]
    f=np.asarray(p[0]["features"]);model=(np.zeros(len(f)),np.ones(len(f)),np.r_[np.zeros(len(f)),10.])
    out,s,a=select(primary,p,model,turns,c)
    assert [x["text"] for x in out]==["hello","friend","there"] and len(s)==1 and not a
    print("SELECTOR123_TESTS_PASS",flush=True)
