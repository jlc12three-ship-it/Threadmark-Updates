"""Experimental independent-model, anchor-bounded insertion. No first-pass edits."""
import math
RATE=16000

def mid(w):return (w['start']+w['end'])/2

def anchored_fill(audio,start,stop,words,gaps,live,read,lexical,uncovered):
    if len(gaps)!=1 or len(words)<6:return None
    left,right=gaps[0]
    if not 2<=right-left<=6 or stop-start<14:return None
    before=[w for w in words if w['end']<=left+.02 and lexical(w['text'])]
    after=[w for w in words if w['start']>=right-.02 and lexical(w['text'])]
    if len(before)<2 or len(after)<2:return None
    anchors=before[-2:]+after[:2]
    if left-before[-1]['end']>1.2 or after[0]['start']-right>1.2:return None
    # Strong original context on both sides. Require a truly shorter crop.
    if any(w.get('probability',0)<.60 or w.get('check_text') for w in anchors):return None
    lo=max(start,anchors[0]['start']-.75);hi=min(stop,anchors[-1]['end']+.75)
    if not hi-lo<=min(12.,.52*(stop-start)):return None
    a,b=round(lo*RATE),round(hi*RATE)
    rows=read(audio[a:b])
    rows=[dict(w,start=round(w['start']+a/RATE,3),end=round(w['end']+a/RATE,3)) for w in rows]
    # Anchor identities and times must agree in their original order; a word
    # can witness only one anchor. Never use a duplicate match twice.
    positions=[]
    for t in anchors:
        matches=[i for i,w in enumerate(rows) if lexical(w['text'])==lexical(t['text'])
                 and abs(mid(w)-mid(t))<=.38 and w.get('probability',0)>=.60]
        if len(matches)!=1:return None
        positions.append(matches[0])
    if positions!=sorted(set(positions)):return None
    if positions[1]!=positions[0]+1 or positions[3]!=positions[2]+1:return None
    found=rows[positions[1]+1:positions[2]]
    if not 2<=len(found)<=24:return None
    if any(not all(math.isfinite(w[k]) for k in ('start','end','probability')) or
           not lexical(w['text']) or w['probability']<.62 or
           w['start']<left-.07 or w['end']>right+.07 or
           w['end']<=w['start'] for w in found):return None
    if any(min(w['end'],t['end'])-max(w['start'],t['start'])>.02 for w in found for t in words):return None
    if any(x['end']>y['start']+.02 for x,y in zip(found,found[1:])):return None
    # No duplicate edge words. Preserve original dicts and native timestamps.
    if lexical(found[0]['text'])==lexical(before[-1]['text']) or lexical(found[-1]['text'])==lexical(after[0]['text']):return None
    adds=[dict(w,text=' '+w['text'].strip(),check_text=True) for w in found]
    joined=sorted(words+adds,key=lambda w:(w['start'],w['end']))
    if sum(b-a for a,b in gaps)-sum(b-a for a,b in uncovered(joined,live))<1.0:return None
    return joined
