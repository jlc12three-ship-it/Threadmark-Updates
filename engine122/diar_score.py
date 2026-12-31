"""Exact interval speaker-time scoring, with no collar; reference labels never enter inference."""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
def union(rows):
    out=[]
    for a,b in sorted(rows):
        if b<=a:continue
        if out and a<=out[-1][1]:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out
def by_speaker(rows,duration):
    groups=defaultdict(list)
    for a,b,s in rows:
        a=max(0.,min(duration,a));b=max(0.,min(duration,b))
        if b>a:groups[s].append((a,b))
    return {s:union(r) for s,r in groups.items()}
def timeline(a,b,duration):
    events=defaultdict(list)
    for side,group in enumerate((a,b)):
        for s,spans in group.items():
            for l,r in spans:events[l].append((side,s,1));events[r].append((side,s,-1))
    events[0.];events[duration]
    left=0.;states=[set(),set()]
    for t in sorted(events):
        if t>left:yield left,t,frozenset(states[0]),frozenset(states[1])
        for side,s,delta in sorted(events[t],key=lambda x:x[2]):
            if delta<0:states[side].discard(s)
            else:states[side].add(s)
        left=t
def measure(reference,predicted,duration,words):
    ref=by_speaker(reference,duration);hyp=by_speaker(predicted,duration)
    a=sorted(ref);b=sorted(hyp);matrix=np.zeros((len(a),len(b)))
    ai={k:i for i,k in enumerate(a)};bi={k:i for i,k in enumerate(b)}
    pieces=list(timeline(ref,hyp,duration))
    for l,r,rs,hs in pieces:
        for i in rs:
            for j in hs:matrix[ai[i],bi[j]]+=r-l
    mapping={}
    if matrix.size:
        i,j=linear_sum_assignment(matrix,maximize=True)
        mapping={b[y]:a[x] for x,y in zip(i,j) if matrix[x,y]>0}
    miss=fa=conf=total=ref_overlap=hyp_overlap=detected_overlap=0.
    overlap_bins=[]
    for l,r,rs,hs in pieces:
        dt=r-l;correct=sum(mapping.get(h) in rs for h in hs)
        total+=len(rs)*dt;miss+=max(0,len(rs)-len(hs))*dt;fa+=max(0,len(hs)-len(rs))*dt
        conf+=(min(len(rs),len(hs))-correct)*dt
        if len(rs)>1:ref_overlap+=dt
        if len(hs)>1:hyp_overlap+=dt;overlap_bins.append((l,r))
        if len(rs)>1 and len(hs)>1:detected_overlap+=dt
    inverse={r:h for h,r in mapping.items()}
    def cover(a,b,spans):return sum(max(0.,min(b,y)-max(a,x)) for x,y in spans)
    ref_overlap_intervals=union((l,r) for l,r,rs,hs in pieces if len(rs)>1)
    hyp_overlap_intervals=union(overlap_bins)
    word_total=word_covered=word_overlap=word_overlap_detected=0
    for l,r,_,s in words:
        if r<=l:continue
        word_total+=1
        if cover(l,r,hyp.get(inverse.get(s),[]))>=.5*(r-l):word_covered+=1
        if cover(l,r,ref_overlap_intervals)>=min(.03,.5*(r-l)):
            word_overlap+=1
            if cover(l,r,hyp_overlap_intervals)>=min(.03,.5*(r-l)):word_overlap_detected+=1
    return dict(referenceSpeakerSeconds=round(total,3),missSeconds=round(miss,3),falseAlarmSeconds=round(fa,3),
        confusionSeconds=round(conf,3),speakerErrorRate=round(100*(miss+fa+conf)/max(total,.001),2),
        referenceSpeakers=len(a),predictedSpeakers=len(b),matchedSpeakers=len(mapping),
        referenceOverlapSeconds=round(ref_overlap,3),predictedOverlapSeconds=round(hyp_overlap,3),
        detectedOverlapSeconds=round(detected_overlap,3),overlapRecall=round(100*detected_overlap/max(ref_overlap,.001),2),
        overlapPrecision=round(100*detected_overlap/max(hyp_overlap,.001),2),referenceWordUnits=word_total,
        speakerCoveredWordUnits=word_covered,referenceOverlapWordUnits=word_overlap,detectedOverlapWordUnits=word_overlap_detected)
if __name__=="__main__":
    r=measure([(0,2,"A"),(1,3,"B")],[(0,2,7),(1,3,9)],3,[(1.2,1.4,"x","B")])
    assert r["speakerErrorRate"]==0 and r["overlapRecall"]==100 and r["speakerCoveredWordUnits"]==1
    r=measure([(0,2,"A"),(1,3,"B")],[(0,3,7)],3,[])
    assert r["missSeconds"]==1 and r["confusionSeconds"]==1 and r["speakerErrorRate"]==50
    r=measure([(0,1,"A")],[(0,1,2),(1,2,3)],2,[])
    assert r["falseAlarmSeconds"]==1 and r["speakerErrorRate"]==100
    print("PASS precise speaker error and overlap scoring")
