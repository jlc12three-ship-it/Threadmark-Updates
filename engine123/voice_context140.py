"""Cheap speaker-identity refinement on existing mixed PCM and observed words.
A dominant-voice embedding is NOT proof of the lexical speaker. Require
two differently centered contexts, activity evidence and an unopposed
native lexical observation when present; reject uncertain identity changes.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
from collections import defaultdict,Counter
import numpy as np
import overlap124 as core
from vox_trial import SR,native_pipeline,enrollment
from rawpair124 import fused
from lattice import key,word_support,mid,width
from overlap_metrics124 import overlap_metrics

def evidence(audio,base,cond,turns,model):
    t=time.monotonic();labels,m,seed=enrollment(audio,turns,base)
    anchors=core.anchors(model,audio,labels,m,seed)
    n=len(audio);cache={};obs=defaultdict(list);proposals=[]
    for w in cond:
        if key(w):obs[key(w)].append(w)
    def read(center):
        # Quantize to 160ms. Neighboring words reuse embeddings instead
        # of forwarding redundant, nearly identical acoustic contexts.
        c=int(round(center*SR/2560))*2560;length=int(.74*SR)
        l=max(0,min(n-length,c-length//2));h=min(n,l+length)
        if (l,h) not in cache:
            v=core.embed(model,audio[l:h])
            cache[l,h]=None if v is None else sorted([(float(v@a),k) for k,a in anchors.items()],reverse=True)
        return cache[l,h]
    for i,w in enumerate(base):
        if not key(w):continue
        s=word_support(w,turns);old=w.get('speaker')
        if len([k for k,v in s.items() if v>=.18])<2:continue
        candidates=[q for q in obs[key(w)] if abs(mid(q)-mid(w))<=.34 and word_support(q,turns).get(q.get('speaker'),0.)>=.60]
        native={q['speaker'] for q in candidates if q.get('speaker') is not None}
        # Don't override an unopposed lexical target already confirming
        # the existing identity; raw mixture embeddings may represent the
        # louder of two people rather than the actual pronounced word.
        if native=={old}:continue
        if len(native)>1:continue
        c=mid(w);views=[read(c-.16),read(c+.16)]
        if width(w)>=.55:
            l=max(0,int(w['start']*SR));h=min(n,int(w['end']*SR))
            v=core.embed(model,audio[l:h])
            if v is not None:views.append(sorted([(float(v@a),k) for k,a in anchors.items()],reverse=True))
        if any(v is None or len(v)<2 for v in views):continue
        who=views[0][0][1]
        if any(v[0][1]!=who for v in views) or who==old:continue
        if native and who not in native:continue
        if s.get(who,0.)<.60:continue
        proposals.append(dict(index=i,who=who,similarity=min(v[0][0] for v in views),margin=min(v[0][0]-v[1][0] for v in views),native=who in native,old=old))
    return proposals,dict(anchors=len(anchors),embeddingWindows=len(cache),eligible=len(proposals),seconds=time.monotonic()-t)

def apply(base,proposals,mode='strict'):
    out=[dict(w) for w in base];stats=Counter()
    for p in proposals:
        if mode=='strict':
            similarity,margin=(.56,.20) if p['old'] is None else (.66,.28)
        else:similarity,margin=(.43,.13) if p['old'] is None else (.56,.20)
        if p['native']:similarity-=.05;margin-=.03
        if p['similarity']<similarity or p['margin']<margin:continue
        out[p['index']]['speaker']=p['who'];stats['resolved' if p['old'] is None else 'corrected']+=1
    assert [(x['text'],x['start'],x['end']) for x in base]==[(x['text'],x['start'],x['end']) for x in out]
    return out,dict(stats)
def test():
    b=[dict(text='yes',start=1.,end=1.3,speaker=None)]
    ps=[dict(index=0,who=1,similarity=.58,margin=.22,native=False,old=None)]
    out,st=apply(b,ps);assert out[0]['speaker']==1 and st['resolved']==1
    ps[0]['margin']=.05;assert apply(b,ps)[0]==b
    print('VOICE_CONTEXT140_TESTS_PASS',flush=True)

def trial(name,fmt,audio,ref,model,prepared=None):
    if prepared is None:
        with tempfile.TemporaryDirectory() as d:
            t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,Path(d),.20)
            base=fused(raw['draft'],raw['conditioned'],raw['diarization']);bt=time.monotonic()-t
    else:raw,base,bt=prepared
    turns=raw['diarization'];ps,details=evidence(audio,base,raw['conditioned'],turns,model)
    results=[('baseline',base,bt,{})]
    for policy in ('strict','balanced'):
        t=time.monotonic();out,stats=apply(base,ps,policy)
        results.append((policy,out,bt+details['seconds']+time.monotonic()-t,stats))
    for mode,out,sec,stats in results:
        print('VOICE_CONTEXT140_RESULT',json.dumps(dict(case=name,variant=mode,metrics=overlap_metrics(ref,out,turns),seconds=sec,speed=len(audio)/SR/sec,details=details,stats=stats)),flush=True)
