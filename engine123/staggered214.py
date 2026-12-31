"""Research-only exact word rescue for staggered cross-speaker repeat events.
All added words are genuine timed acoustic observations, no text generation.
Strictly preserve base words and reject coincident echo or same-voice conflict.
"""
from collections import defaultdict,Counter
from lattice import key,mid,width,intersection,word_support
from local_overlap_fusion import overlap,conflict

def group(family):
    return 'conditioned' if family in ('native','packed','conditioned') else family

def staggered(base,turns,views):
    """Admit *non-coincident* same-token interruption if timed evidence and
    known hard activity confirm a distinct window. No echo close in time.
    Single observed source may suffice only for clearly disjoint intervals.
    """
    rows=defaultdict(list)
    for name,v in views.items():
        if v.get('failed'):continue
        for w in v['words']:
            if len(key(w))!=1 or not .035<=width(w)<=1.6 or not overlap(w,turns):continue
            if not any(a<=mid(w)<b for a,b in v['cores']):continue
            rows[key(w),w['speaker']].append((w,group(v['family'])))
    by_token=defaultdict(list)
    for (k,who),z in rows.items():by_token[k].append((who,z))
    out=[dict(w) for w in base];stats=Counter()
    for (token,who),z in rows.items():
        clusters=[]
        for q in sorted(z,key=lambda q:mid(q[0])):
            if not clusters or mid(q[0])-mid(clusters[-1][0][0])>.12:clusters.append([q])
            else:clusters[-1].append(q)
        for c in clusters:
            w=c[len(c)//2][0];t=mid(w);near=[p for p in out if key(p)==token and abs(mid(p)-t)<=.48]
            if not near or any(p.get('speaker') in (None,who) for p in near):continue
            if any(p.get('speaker') in (None,who) and conflict(p,w) for p in out):continue
            if word_support(w,turns).get(who,0.)<.75:continue
            if any(abs(mid(p)-t)<.16 or intersection(p,w)>.035 for p in near):continue
            # Contradictory same-token readings inside the new event are
            # strong echo risk. A nearby different event is not a conflict.
            if any(other!=who and any(abs(mid(q)-t)<.10 for q,_ in obs) for other,obs in by_token[token]):continue
            out.append(dict(w));stats['added']+=1
    assert out[:len(base)]==base
    return sorted(out,key=lambda w:(w['start'],w['end'],w['speaker'] if w['speaker'] is not None else -1)),dict(stats)


def test():
    def w(x,a,b,s):return dict(text=x,start=a,end=b,speaker=s)
    turns=[dict(start=0.,end=3.,speaker=0),dict(start=0.,end=3.,speaker=1)]
    base=[w('yes',.6,.8,0),w('next',.86,1.25,0)]
    new=w('yes',.92,1.08,1)
    def v(words):return dict(family='packed',words=words,turns=turns,cores=[(0.,3.)])
    out,s=staggered(base,turns,{'a':v([new])});assert s['added']==1 and new in out and all(q in out for q in base)
    assert not staggered(base,turns,{'a':v([dict(new,start=.62,end=.82)])})[1].get('added',0)
    assert not staggered(base,turns,{'a':v([new,dict(new,speaker=0)])})[1].get('added',0)
    assert not staggered(base+[dict(new,text='other')],turns,{'a':v([new])})[1].get('added',0)
    print('STAGGERED_HELPER214_TESTS_PASS',flush=True)
