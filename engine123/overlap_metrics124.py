"""Same chronological and timed-speaker metrics as 12.4 research. No ASR/model imports."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scoring import reference_rows,hypothesis_rows,overlapping,diagnose
from fusion import doc
def overlap_metrics(ref,words,turns):
    # Exact same raw-WER tokenization as existing project, sorted by onset.
    rr=sorted(reference_rows(ref),key=lambda q:(q[1],q[3]));hh=sorted(hypothesis_rows(doc(words,turns)),key=lambda q:(q[1],q[3]))
    raw=diagnose(rr,hh);ov=overlapping(rr);categories=raw["categories"];cat=categories["overlap"]
    # Additional order-independent but time-bounded one-to-one lexical
    # recovery. Matching is by token and onset within 600ms, no duplicate
    # credit or counting nearby repetitions twice.
    rby=defaultdict(list);hby=defaultdict(list)
    for i,x in enumerate(rr):rby[x[0]].append(i)
    for j,x in enumerate(hh):hby[x[0]].append(j)
    pairs=[]
    for token,ii in rby.items():
        jj=hby.get(token,[])
        if not jj:continue
        cost=np.array([[abs(rr[i][1]-hh[j][1]) if abs(rr[i][1]-hh[j][1])<=.6 else 100. for j in jj] for i in ii])
        a,b=linear_sum_assignment(cost)
        pairs.extend((ii[x],jj[y]) for x,y in zip(a,b) if cost[x,y]<100)
    # Map anonymous speaker IDs using matched EXCLUSIVE words only, then
    # assess overlap-specific attribution without using overlap labels.
    ra=sorted({x[3] for x in rr});ha=sorted({x[3] for x in hh if x[3].startswith("Speaker ")})
    matrix=np.zeros((len(ra),len(ha)),dtype=int)
    for i,j in pairs:
        if not ov[i] and hh[j][3] in ha:matrix[ra.index(rr[i][3]),ha.index(hh[j][3])]+=1
    mapping={}
    if matrix.size:
        aa,bb=linear_sum_assignment(matrix,maximize=True)
        mapping={ha[b]:ra[a] for a,b in zip(aa,bb) if matrix[a,b]>0}
    matched=sum(ov[i] for i,j in pairs)
    correct=sum(ov[i] and rr[i][3]==mapping.get(hh[j][3]) for i,j in pairs)
    total=sum(ov)
    matched_by_ref={i:j for i,j in pairs}
    # Diagnose missed detection versus missed ASR, only after hypotheses
    # have been frozen. The global identity map comes from exclusive words.
    # A "detected" overlap here requires both predicted voice activity AND
    # the correct anonymous identity for the reference voice.
    detections=defaultdict(int);duration_bins=defaultdict(lambda:dict(reference=0,matched=0,speakerCorrect=0))
    for i,(token,a,b,who) in enumerate(rr):
        if not ov[i]:continue
        j=matched_by_ref.get(i);lex=(j is not None);sp=bool(lex and who==mapping.get(hh[j][3]))
        binname="under250ms" if b-a<.25 else "250msAndLonger"
        duration_bins[binname]["reference"]+=1
        duration_bins[binname]["matched"]+=int(lex)
        duration_bins[binname]["speakerCorrect"]+=int(sp)
        native={q["speaker"] for q in turns if min(q["end"],b)-max(q["start"],a)>=min(.03,(b-a)*.35)}
        has_overlap=len(native)>=2
        has_target=any(mapping.get(f"Speaker {k+1}")==who for k in native)
        detected=has_overlap and has_target
        detections["overlapDetected"]+=int(has_overlap)
        detections["overlapWithCorrectTargetActivity"]+=int(detected)
        if not sp:
            detections["speakerAttributedFailure"]+=1
            detections["failureWithCorrectActivity" if detected else "failureWithoutCorrectActivity"]+=1
        if not lex:detections["lexicalMissWithCorrectActivity" if detected else "lexicalMissWithoutCorrectActivity"]+=1
    exclusive_ref=len(rr)-total
    exclusive_match=sum(not ov[i] for i,j in pairs)
    exclusive_good=sum(not ov[i] and rr[i][3]==mapping.get(hh[j][3]) for i,j in pairs)
    return dict(wer=raw["wer"],edits=raw["edits"],reference=raw["reference"],categories=categories,
      overlapReference=total,overlapChronologicalErrors=cat.get("deletions",0)+cat.get("substitutions",0),
      overlapTimeLexicalMatched=matched,overlapTimeSpeakerCorrect=correct,
      overlapChronologicalErrorRate=100*(cat.get("deletions",0)+cat.get("substitutions",0))/max(1,total),
      overlapTimedLexicalMissRate=100*(total-matched)/max(1,total),
      overlapTimedSpeakerMissRate=100*(total-correct)/max(1,total),
      overallTimedLexicalMatched=len(pairs),overallTimedSpeakerCorrect=exclusive_good+correct,
      exclusiveReference=exclusive_ref,exclusiveTimedLexicalMatched=exclusive_match,exclusiveTimedSpeakerCorrect=exclusive_good,
      overlapFailureDecomposition=dict(detections),overlapDurationBins=dict(duration_bins))
