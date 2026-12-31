"""Recording-disjoint speaker assignment on already observed lexical words.
No added/removed words, shifted clocks, name inference or reference use at
runtime. Only co-active/uncertain words are eligible. Cheap acoustic activity
and local native lexical anchors; the final qualification set is untouched.
"""
from pathlib import Path
import sys,time,json
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
import numpy as np
from scipy.special import expit
from lattice import key,mid,width,word_support
from scoring import reference_rows,hypothesis_rows,overlapping
from evidence124 import load_logs,exclusive_map,timed_pairs
from fusion import doc
from learned_ranker132 import fit
from overlap_metrics124 import overlap_metrics
from local_overlap_fusion import local_merge
from multiview125 import group

def support(p,turns,pad=0.):
    if pad:p=dict(start=max(0,p['start']-pad),end=p['end']+pad)
    return word_support(p,turns)
def identity(s):
    return 'Unclear' if s is None else f'Speaker {s+1}'
def candidates(base,turns,views):
    # Index once, use lexical equality only for actual acoustic
    # corroboration. Opaque token values and speaker IDs are not features.
    observed=defaultdict(list)
    for name,v in views.items():
        if v.get('failed'):continue
        for w in v['words']:
            if key(w):observed[key(w)].append((w,group(v['family']),name))
    s=[support(w,turns) for w in base];clear=defaultdict(list)
    for i,(w,sp) in enumerate(zip(base,s)):
        k=w.get('speaker')
        if k is not None and sp.get(k,0.)>=.85 and max((v for j,v in sp.items() if j!=k),default=0.)<.10:
            clear[k].append(mid(w))
    out=[]
    for i,w in enumerate(base):
        k=key(w);x=mid(w)
        if len(k)!=1 or not .025<=width(w)<=1.8:continue
        p=s[i];near=support(w,turns,.12);wide=support(w,turns,.5)
        # Strict co-speech word eligibility; do not use the model to
        # re-label ordinary clear single-speaker transcript passages.
        possible=[j for j,z in near.items() if z>=.30]
        if len([j for j,z in p.items() if z>=.14])<2 or len(possible)<2:continue
        old=w.get('speaker');obs=[(r,g,n) for r,g,n in observed[k] if abs(mid(r)-x)<=.50]
        for who in possible:
            if p.get(who,0)<.14:continue
            own=[r for r,g,n in obs if r.get('speaker')==who]
            families={g for r,g,n in obs if r.get('speaker')==who}
            opposing={g for r,g,n in obs if r.get('speaker') not in (who,None)}
            left=[x-z for z in clear[who] if 0<x-z<=2.];right=[z-x for z in clear[who] if 0<z-x<=2.]
            t=[q for q in turns if q['speaker']==who and q['start']<=x<=q['end']]
            t=sorted(t,key=lambda q:q['end']-q['start'])
            a,b=(t[0]['start'],t[0]['end']) if t else (x,x)
            local=[(j,q) for j,q in enumerate(base[max(0,i-3):i+4],start=max(0,i-3)) if j!=i and abs(mid(q)-x)<=1.]
            own_left=[x-mid(q) for j,q in local if q.get('speaker')==who and mid(q)<x]
            own_right=[mid(q)-x for j,q in local if q.get('speaker')==who and mid(q)>x]
            opp=max((z for j,z in p.items() if j!=who),default=0.)
            f=[old==who,old is None,width(w),p.get(who,0.),opp,p.get(who,0.)-opp,
               near.get(who,0.),max((z for j,z in near.items() if j!=who),default=0.),
               wide.get(who,0.),max((z for j,z in wide.items() if j!=who),default=0.),
               min(3.,max(0.,x-a)),min(3.,max(0.,b-x)),min(5.,b-a),
               abs(w['start']-a)<.18,abs(w['end']-b)<.18,
               len(families),len(opposing),len(own),len(obs)-len(own),
               min((abs(mid(q)-x) for q in own),default=.6),
               min(left,default=2.5),min(right,default=2.5),len(left),len(right),
               min(own_left,default=1.2),min(own_right,default=1.2),len(own_left),len(own_right),
               len(possible),len([j for j,z in p.items() if z>=.5])]
            out.append(dict(kind='identity',index=i,who=who,x=np.asarray(f,float)))
    return out

def training_labels(ref,base,turns,actions):
    rr=sorted(reference_rows(ref),key=lambda x:(x[1],x[3]))
    hh=sorted(hypothesis_rows(doc(base,turns)),key=lambda x:(x[1],x[3]))
    mp=exclusive_map(rr,hh)
    seq=[];index=[]
    for i,w in enumerate(base):
        for token in key(w):
            seq.append((token,w['start'],w['end'],identity(w.get('speaker'))));index.append(i)
    match={index[j]:rr[i][3] for i,j in timed_pairs(rr,seq)}
    # Unaligned lexical tokens aren't positive examples of any speaker.
    return np.array([float(q['index'] in match and mp.get(identity(q['who']))==match[q['index']]) for q in actions])

def predictions(model,actions):
    if not actions:return np.zeros(0)
    mu,sd,w=model
    return expit(np.c_[np.ones(len(actions)),np.clip((np.stack([q['x'] for q in actions])-mu)/sd,-6.,6.)]@w)

def apply(base,actions,model,known=.80,unknown=.62,margin=.20):
    out=[dict(w) for w in base];p=predictions(model,actions);by=defaultdict(list)
    for i,q in enumerate(actions):by[q['index']].append((float(p[i]),q['who']))
    stats=Counter()
    for i,q in by.items():
        q.sort(reverse=True);s,who=q[0];old=out[i].get('speaker')
        if len(q)<2 or who==old:continue
        limit=unknown if old is None else known
        if s<limit or s-q[1][0]<margin:continue
        out[i]['speaker']=who;stats['resolved' if old is None else 'corrected']+=1
    assert [(w['text'],w['start'],w['end']) for w in out]==[(w['text'],w['start'],w['end']) for w in base]
    return out,dict(stats)

def replay(data):
    pre=[]
    for run,e in data:
        options=[('native',{'native':e['views']['native']})]
        for k,v in e['views'].items():
            if k in ('adaptive','tasnet','pairlearn','packed-primed','packed-native','packed-enhanced','normal','dilated','singlepass'):
                options.append((k,{'native':e['views']['native'],k:v}))
        for policy,views in options:
            t=time.monotonic()
            # Test either unchanged native baseline or actual conservative
            # local fusion of ONE captured target view, not an oracle.
            base=e['base']
            if policy!='native':
                v=views[policy];base=local_merge(base,v['words'],v['turns'],v['cores'],False)[0]
            acts=candidates(base,e['turns'],views);cost=time.monotonic()-t
            y=training_labels(e['ref'],base,e['turns'],acts)
            pre.append((run,e,policy,views,base,acts,y,cost))
    cache={}
    for run,e,policy,views,base,acts,y,ct in pre:
        # Held-out recording excluded from all training copies and routes.
        c=e['case']
        if c not in cache:
            train=[(q['case'],a,z) for _,q,_,_,_,a,z,_ in pre if q['case']!=c]
            m,_,st=fit(train);cache[c]=(m,st)
        m,st=cache[c];baseline=overlap_metrics(e['ref'],base,e['turns'])
        for mode,limits in [('conservative',(.82,.68,.24)),('balanced',(.70,.55,.16)),('recall',(.57,.46,.10))]:
            t=time.monotonic();out,stats=apply(base,acts,m,*limits);local=ct+time.monotonic()-t
            wall=e['baseSeconds']+sum(v['seconds'] for v in views.values())
            result=overlap_metrics(e['ref'],out,e['turns'])
            print('SPEAKER139_RESULT',json.dumps(dict(run=run,case=c,view=policy,mode=mode,baseline=baseline,metrics=result,selectionSeconds=local,capturedPipelineSeconds=wall,estimatedSpeed=e['duration']/(wall+local),actions=stats,train=st)),flush=True)
def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text='before',start=.1,end=.4,speaker=0),dict(text='yes',start=1.2,end=1.4,speaker=None)]
    v={'native':dict(words=[dict(text='yes',start=1.2,end=1.4,speaker=1)],family='native')}
    a=candidates(base,t,v);assert len(a)==2 and all(x['index']==1 for x in a)
    n=len(a[0]['x']);model=(np.zeros(n),np.ones(n),np.zeros(n+1))
    out,stats=apply(base,a,model);assert out==base and not stats
    print('SPEAKER139_TESTS_PASS',flush=True)
if __name__=='__main__':
    test();folder=Path(__file__).resolve().parent/'evidence';data=[]
    for run in ('packed125','harmonic126','pairlearn131','precondition134','dilation136','singlepass138'):
        paths=sorted(folder.glob(run+'-*.log'))
        if paths:data.extend((run,e) for e in load_logs(paths).values())
    replay(data)
