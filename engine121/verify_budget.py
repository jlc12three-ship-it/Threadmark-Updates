"""Blind bounded verification scheduler; no reference labels/text as inputs.

Research only. Never modifies, redacts or suppresses the transcript. Separate
risk ranking from evaluation and count all context in the decoding budget.
"""
from math import isfinite
from collections import defaultdict
from bisect import bisect_right

def union(spans):
    result=[]
    for a,b in sorted(spans):
        if b<=a:continue
        if result and a<=result[-1][1]:
            result[-1]=(result[-1][0],max(result[-1][1],b))
        else:result.append((a,b))
    return result

class Coverage:
    """Exact interval-union length in O(log n), using a prefix sum."""
    def __init__(self,spans):
        self.spans=union(spans);self.starts=[a for a,b in self.spans];self.prefix=[0.]
        for a,b in self.spans:self.prefix.append(self.prefix[-1]+b-a)
    def at(self,t):
        j=bisect_right(self.starts,t)-1
        if j<0:return 0.
        a,b=self.spans[j]
        return self.prefix[j]+max(0.,min(t,b)-a)
    def covered(self,a,b):return max(0.,self.at(b)-self.at(a))

def risk_windows(doc,width=2.0):
    duration=float(doc["duration"]);evidence=doc["evidence"]
    if not isfinite(duration) or duration<=0:raise ValueError("invalid duration")
    speech=Coverage(evidence.get("speech",[]));overlaps=Coverage(evidence.get("overlaps",[]))
    words=[(w,s) for s in doc["segments"] for w in s["words"]]
    words.sort(key=lambda v:v[0]["start"])
    wordcoverage=Coverage((w["start"],w["end"]) for w,s in words)
    risk=[]
    # Index words by fixed bins; avoid quadratic scanning of long transcripts.
    bins=defaultdict(list)
    for w,s in words:
        a=max(0,w["start"]);b=min(duration,w["end"])
        if b<a:continue
        for j in range(int(a//width),int(b//width)+1):bins[j].append((w,s))
    for j in range(int((duration+width-1e-8)//width)):
        a=j*width;b=min(duration,a+width)
        live=speech.covered(a,b);competition=overlaps.covered(a,b)
        if not live and not bins[j]:continue
        local=bins[j];probs=[float(w["probability"]) for w,s in local if "probability" in w and isfinite(float(w["probability"]))]
        doubt=max([0.0]+[1.-max(0.,min(1.,p)) for p in probs])
        # Word probability is model confidence, not a calibrated WER.
        gap=max(0.,live-wordcoverage.covered(a,b))
        unclear=any(not s["speaker"].startswith("Speaker ") for w,s in local)
        transitions=sum(x[1]["speaker"]!=y[1]["speaker"] for x,y in zip(local,local[1:]))
        flags=any(any(t in ("Check wording","Possible gap","Review overlap","Low confidence") for t in s.get("flags",[])) for w,s in local)
        components=dict(overlap=competition/max(.01,b-a),gap=gap/max(.01,b-a),confidence=doubt,
                        uncertainty=float(unclear),transition=min(2,transitions)/2,flag=float(flags))
        risk.append((a,b,components))
    return risk

def plan(doc,budget,mode="combined",context=.5):
    duration=float(doc["duration"])
    if not 0<budget<=1:raise ValueError("budget")
    risks=risk_windows(doc)
    def rank(item):
        a,b,v=item
        if mode=="confidence":score=v["confidence"]
        elif mode=="overlap":score=v["overlap"]
        elif mode=="uniform":score=-((int(a/2)*2654435761)%2**32)/2**32
        elif mode=="combined":score=2.0*v["overlap"]+1.5*v["gap"]+v["confidence"]+.5*v["uncertainty"]+.35*v["transition"]+.2*v["flag"]
        else:raise ValueError("unknown risk mode")
        return (-score,a)
    core=[];decode=[]
    for a,b,_ in sorted(risks,key=rank):
        trial=union([*decode,(max(0,a-context),min(duration,b+context))])
        if sum(y-x for x,y in trial)<=budget*duration+1e-7:
            core.append((a,b));decode=trial
    return dict(core=union(core),decode=decode,decodeSeconds=sum(y-x for x,y in decode),coreSeconds=sum(y-x for x,y in union(core)))

if __name__=="__main__":
    doc={"duration":20.,"evidence":{"speech":[[0,20]],"overlaps":[[8,12]]},
         "segments":[{"speaker":"Speaker 1","flags":[],"words":[{"start":i,"end":i+.8,"probability":.98} for i in range(20)]}]}
    p=plan(doc,.25)
    assert p["core"]==[(8.,12.)] and p["decodeSeconds"]==5.
    assert plan(doc,.1)["decodeSeconds"]<=2.
    assert union([(0,1),(.5,2),(3,4)])==[(0,2),(3,4)]
    c=Coverage([(0,1),(.5,2),(3,4)])
    assert c.covered(.5,3.5)==2 and c.covered(2,3)==0
    print("PASS bounded, context-inclusive, deterministic verification scheduler")
