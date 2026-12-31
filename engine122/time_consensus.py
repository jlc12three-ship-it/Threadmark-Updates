"""Retiming by an independent native acoustic observation. No invented
timestamps or lexical edits. Preserve all original words and within-speaker
order. A repeated or ambiguous lexical match is never used as a clock anchor.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"engine120"),str(ROOT/"engine121")]
from collections import defaultdict
from statistics import median
from scoring import tokens
from fusion import support,speaker
def mid(w):return (w["start"]+w["end"])/2
def retime(conditioned,draft,turns,max_delta=.5):
    words=[dict(w) for w in conditioned]
    # Index words by lexical unit; avoid quadratic all-to-all scans.
    index=defaultdict(list);dindex=defaultdict(list)
    for i,w in enumerate(words):
        if tokens(w["text"]):index[tuple(tokens(w["text"]))].append(i)
    for j,w in enumerate(draft):
        if tokens(w["text"]):dindex[tuple(tokens(w["text"]))].append(j)
    proposals={}
    for j,d in enumerate(draft):
        key=tuple(tokens(d["text"]))
        if not key or d["end"]<=d["start"]:continue
        near=[i for i in index[key] if abs(mid(words[i])-mid(d))<=max_delta]
        if len(near)!=1:continue
        i=near[0];w=words[i]
        # Mutual uniqueness and explicit observed diarization support.
        if sum(abs(mid(draft[k])-mid(w))<=max_delta for k in dindex[key])!=1:continue
        assigned=speaker(d,turns)
        if assigned is not None and assigned!=w["speaker"]:continue
        if support(d,turns).get(w["speaker"],0)<.35:continue
        if abs(d["start"]-w["start"])>max_delta:continue
        if abs(d["start"]-w["start"])<.015:continue
        proposals[i]=(d["start"],d["end"])
    # Process each speaker in original native onset order. Reject crossing
    # anchors, rather than clamping or synthesizing a timestamp.
    groups=defaultdict(list)
    for i,w in enumerate(words):groups[w["speaker"]].append(i)
    moved=[]
    for group in groups.values():
        group.sort(key=lambda i:(words[i]["start"],i))
        last=-1.
        for k,i in enumerate(group):
            w=words[i];next_start=words[group[k+1]]["start"] if k+1<len(group) else float("inf")
            if i in proposals:
                a,b=proposals[i]
                if last<=a<=next_start and b>=a:
                    moved.append(abs(a-w["start"]));w["start"]=a;w["end"]=b
            last=w["start"]
        assert all(words[i]["start"]<=words[j]["start"] for i,j in zip(group,group[1:]))
    assert [w["text"] for w in words]==[w["text"] for w in conditioned]
    assert [w["speaker"] for w in words]==[w["speaker"] for w in conditioned]
    return sorted(words,key=lambda w:(w["start"],w["speaker"])),dict(proposals=len(proposals),moved=len(moved),medianAbsoluteShift=round(median(moved),4) if moved else None)
if __name__=="__main__":
    turns=[dict(start=0,end=5,speaker=0),dict(start=1,end=2,speaker=1)]
    c=[dict(start=.5,end=.7,text="hello",speaker=0),dict(start=1.1,end=1.3,text="yes",speaker=0),dict(start=1.2,end=1.4,text="yes",speaker=1)]
    d=[dict(start=.7,end=.9,text="hello"),dict(start=1.15,end=1.35,text="yes")]
    out,s=retime(c,d,turns)
    assert s["moved"]==1 and out[0]["start"]==.7
    assert sorted(w["text"] for w in out)==sorted(w["text"] for w in c)
    print("PASS exact lexical/speaker conservation and repeated-anchor rejection")
