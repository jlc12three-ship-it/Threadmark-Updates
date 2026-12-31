"""Experimental word ownership evidence from independently separated tracks.
Names are anonymous within one recording. A mixture is never used to identify
both speakers, and a token shared by both separated decoders is withheld.
"""
import math,re
import numpy as np
RATE=16000
def unit(v):
    if v is None or not np.isfinite(v).all():return None
    n=np.linalg.norm(v)
    return v/n if n>1e-7 else None
def token(text):return re.findall(r"[^\W_]+",text.casefold())
def embed(extractor,samples):
    from refine_short_turns import embedding
    return unit(embedding(extractor,samples))
def build_bank(extractors,anchors):
    bank=[]
    for extractor in extractors:
        model={}
        for name,items in anchors.items():
            if len(items)<2:return None
            values=[embed(extractor,x) for x in items]
            if any(x is None for x in values):return None
            m=np.stack(values)
            if float(np.min(m@m.T))<.42:return None
            model[name]=m
        if len(model)<2:return None
        bank.append(model)
    return bank
def identify(extractors,bank,tracks,spans):
    out=[]
    if not bank:return [None,None]
    for y,intervals in zip(tracks,spans):
        voiced=np.concatenate([y[round(a*RATE):round(b*RATE)] for a,b in intervals]) if intervals else np.array([],dtype='f4')
        if len(voiced)<1.25*RATE:out.append(None);continue
        names=[]
        for extractor,model in zip(extractors,bank):
            v=embed(extractor,voiced)
            if v is None:break
            scores={name:r@v for name,r in model.items()}
            best=max(scores,key=lambda name:float(scores[name].mean()))
            fit=float(scores[best].min());rival=max(float(r.max()) for name,r in scores.items() if name!=best)
            if fit<.48 or fit-rival<.14:break
            names.append(best)
        out.append(names[0] if len(names)==len(extractors) and len(set(names))==1 else None)
    if out[0] is None or out[1] is None or out[0]==out[1]:return [None,None]
    return out

def read_words(x,intervals,model):
    segments,_=model.transcribe(np.pad(x,(4000,6400)),language="en",task="transcribe",temperature=0.,
                                condition_on_previous_text=False,beam_size=3,word_timestamps=True)
    out=[]
    for s in segments:
        if s.no_speech_prob>.6 or s.avg_logprob< -1 or s.compression_ratio>2.4:return []
        for w in s.words or ():
            a,b=w.start-.25,w.end-.25
            if not(0<=a<b<=len(x)/RATE+.02) or not any(min(b,e)-max(a,c)>=.4*(b-a) for c,e in intervals):continue
            if len(token(w.word))!=1:continue
            out.append(dict(text=w.word,start=a,end=b,probability=float(w.probability)))
    return out
def evidence(word,reads,labels,offset=0.):
    """Unique timed lexical support on one track, verified distinct identity."""
    if len(set(labels))!=2 or None in labels or len(token(word["text"]))!=1:return None
    if word.get("probability",0)<.65:return None
    a,b=word["start"]-offset,word["end"]-offset
    if not .08<=b-a<=1.5:return None
    middle=(a+b)/2;options=[]
    for i,rows in enumerate(reads):
        others=[w for w in rows if token(w["text"])==token(word["text"]) and abs((w["start"]+w["end"])/2-middle)<=.40]
        if len(others)==1:options.append((i,others[0]))
        elif others:return None
    if len(options)!=1:return None
    i,w=options[0]
    if w["probability"]<.77 or abs((w["start"]+w["end"])/2-middle)>.25:return None
    if min(b,w["end"])-max(a,w["start"])<.35*min(b-a,w["end"]-w["start"]):return None
    return labels[i]
