"""Sequence-aware incremental overlap recovery from actual captured words.
Distinct from event-level fusion: monotone within-speaker acoustic anchors
provide local clock/sequence evidence, permitting tightly spaced candidates
and gaps where both voices were missed. No generated text, no reference in
inference. Training/scoring uses only the six development cases; every
copy of the target is excluded. Research replay, not desktop speed.
"""
from pathlib import Path
import sys,time,json
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
import numpy as np
from scipy.special import expit
from evidence124 import load_logs
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import local_merge,overlap,conflict
from learned_ranker132 import training_labels,fit
from overlap_metrics124 import overlap_metrics

# A maximum ordered weighted chain of actual equal lexical observations.
# Small windows, indexed lexical candidates; no full N*M matrix or token
# model. Native timestamps stay unmodified; anchor shifts are features.
def anchors(base,read,who):
    b=[(i,w) for i,w in enumerate(base) if w.get('speaker')==who and key(w)]
    r=[(i,w) for i,w in enumerate(read) if w.get('speaker')==who and key(w)]
    b.sort(key=lambda x:mid(x[1]));r.sort(key=lambda x:mid(x[1]))
    by=defaultdict(list)
    for i,(k,w) in enumerate(b):by[key(w)].append((i,k,w))
    nodes=[]
    for j,(k,w) in enumerate(r):
        for i,l,p in by[key(w)]:
            d=abs(mid(p)-mid(w))
            if d<=.40:nodes.append((j,i,k,l,1.-d))
    nodes.sort();score=[];prev=[]
    for j,i,k,l,weight in nodes:
        best=-1
        for n,(jj,ii,*_) in enumerate(nodes[:len(score)]):
            if jj<j and ii<i and (best<0 or score[n]>score[best]):best=n
        score.append(weight+(score[best] if best>=0 else 0.));prev.append(best)
    out={};n=int(np.argmax(score)) if score else -1
    while n>=0:
        j,i,k,l,_=nodes[n];out[k]=l;n=prev[n]
    return out

def candidate_actions(base,turns,views):
    raw=[]
    for name,v in views.items():
        if v.get('failed'):continue
        read=sorted(v['words'],key=lambda x:(mid(x),x.get('speaker') if x.get('speaker') is not None else -1));who_set={w.get('speaker') for w in read}-{None}
        for who in who_set:
            mp=anchors(base,read,who);aa=sorted((mid(read[j]),j,i) for j,i in mp.items());same=[(j,w) for j,w in enumerate(read) if w.get('speaker')==who]
            for j,w in same:
                if j in mp or len(key(w))!=1 or not .025<=width(w)<=1.5:continue
                t=mid(w)
                if not any(a<=t<b for a,b in v['cores']):continue
                s=word_support(w,v['turns']);target=s.get(who,0.);other=max((q for k,q in s.items() if k!=who),default=0.)
                if target<.50 or other<.12:continue
                left=[x for x in aa if -.03<t-x[0]<1.5];right=[x for x in aa if -.03<x[0]-t<1.5]
                l=max(left,default=None);r=min(right,default=None)
                # All same speaker words, including native exclusive anchors.
                lo=[p for p in base if p.get('speaker')==who and mid(p)<t-.04];ro=[p for p in base if p.get('speaker')==who and mid(p)>t+.04]
                ll=min((t-mid(p) for p in lo),default=1.5);rr=min((mid(p)-t for p in ro),default=1.5)
                neighbors=[q for _,q in same if q is not w and abs(mid(q)-t)<.85]
                anchored=[q for k,q in same if k in mp and abs(mid(q)-t)<.85]
                shifts=[mid(base[i])-mid(read[k]) for _,k,i in aa if abs(mid(read[k])-t)<1.5]
                bracket=bool(l and r and l[1]!=r[1] and mid(base[l[2]])<mid(base[r[2]]))
                f=[target,other,width(w),min(1.5,t-l[0]) if l else 1.5,min(1.5,r[0]-t) if r else 1.5,
                   bracket,len(neighbors),len(anchored),min(3,len(shifts)),abs(float(np.median(shifts))) if shifts else .5,float(np.std(shifts)) if shifts else .5,ll,rr]
                raw.append((w,name,v['family'],f))
    # One candidate per local lexical/speaker event across actual views.
    groups=defaultdict(list)
    for w,name,fam,f in raw:groups[(key(w),w['speaker'])].append((w,name,fam,f))
    acts=[]
    for _,events in groups.items():
        clusters=[]
        for q in sorted(events,key=lambda x:mid(x[0])):
            if not clusters or mid(q[0])-mid(clusters[-1][0][0])>.23:clusters.append([q])
            else:clusters[-1].append(q)
        for obs in clusters:
            w,name,fam,f=max(obs,key=lambda x:(x[3][5],x[3][7],x[3][0],-x[3][3]-x[3][4]));who=w['speaker'];t=mid(w)
            around=[(i,p) for i,p in enumerate(base) if abs(mid(p)-t)<=.75];similar=[p for _,p in around if key(p)==key(w) and abs(mid(p)-t)<=.40]
            if similar:continue
            own=[(i,p) for i,p in around if p.get('speaker') in (None,who) and conflict(p,w)]
            competitors=[p for _,p in around if p.get('speaker') not in (None,who) and intersection(p,w)>.025]
            echoes=[p for p,n,g,z in raw if p.get('speaker')!=who and key(p)==key(w) and abs(mid(p)-t)<=.25]
            if echoes:continue
            maxint=max((intersection(p,w)/max(.03,min(width(p),width(w))) for _,p in own),default=0.)
            nearest=min((abs(mid(p)-t) for _,p in own),default=.75)
            # Bounded clock collision is permissible only for separately
            # observed, adjacent tokens; larger collision is an alternative,
            # not an insertion. Preserve original words outside overlap.
            old=None;kind='add'
            if own and (maxint>.25 or nearest<.055):
                if len(own)!=1:continue
                i,p=own[0]
                if p.get('speaker')!=who or not overlap(p,turns):continue
                if abs(mid(p)-t)>.28:continue
                kind='replace';old=i
            sup=word_support(w,turns);orig=sup.get(who,0.);opp=max((q for k,q in sup.items() if k!=who),default=0.)
            f=list(f)+[kind=='add',kind=='replace',len({q[1] for q in obs}),len({q[2] for q in obs}),len(competitors),len(own),maxint,nearest,orig,opp,any(q[2]=='packed' for q in obs),abs(float(np.mean([mid(q[0]) for q in obs]))-t)]
            acts.append(dict(word=w,kind=kind,old=old,x=np.asarray(f,dtype=float),event=len(acts)))
    return acts

def probabilities(model,acts):
    if not acts:return np.zeros(0)
    mu,sd,w=model; x=np.stack([q['x'] for q in acts]);return expit(np.c_[np.ones(len(x)),np.clip((x-mu)/sd,-6.,6.)]@w)

def apply(base,turns,acts,prob,add=.45,replace=.99):
    out=[dict(w) for w in base];stats=Counter();changed=set()
    for j in np.argsort(-prob):
        a=acts[j];w=a['word'];old=a['old'];who=w['speaker']
        if prob[j]<(add if old is None else replace):continue
        if any(key(p)==key(w) and abs(mid(p)-mid(w))<=.4 for i,p in enumerate(out) if i!=old):continue
        peers=[p for i,p in enumerate(out) if i!=old and p.get('speaker') in (None,who) and conflict(w,p)]
        if any(intersection(w,p)/max(.03,min(width(w),width(p)))>.25 or abs(mid(w)-mid(p))<.055 for p in peers):continue
        if old is None:out.append(dict(w));stats['add']+=1
        elif old not in changed and overlap(out[old],turns) and out[old].get('speaker')==who:
            out[old]=dict(w);stats['replace']+=1;changed.add(old)
    assert len(out)>=len(base)
    assert all(out[i]==w or i in changed for i,w in enumerate(base))
    return sorted(out,key=lambda w:(w['start'],w['end'],-1 if w['speaker'] is None else w['speaker'])),dict(stats)

def test():
    t=[dict(start=0.,end=4.,speaker=0),dict(start=.6,end=3.,speaker=1)]
    def w(text,a,b,s=1):return dict(text=text,start=a,end=b,speaker=s)
    base=[w('a',.7,.9),w('c',1.1,1.35)];read=[w('a',.7,.9),w('b',.91,1.07),w('c',1.1,1.35)]
    a=candidate_actions(base,t,{'read':dict(family='packed',words=read,turns=t,cores=[(.6,3.)])});assert len(a)==1 and a[0]['word']['text']=='b' and a[0]['x'][5]
    out,stats=apply(base,t,a,np.ones(len(a)));assert [x['text'] for x in out]==['a','b','c'] and stats['add']==1
    print('SEQUENCE147_TESTS_PASS',flush=True)

def replay():
    folder=ROOT/'engine123/evidence';data=[]
    for run in ('packed125','harmonic126','pairlearn131','precondition134','dilation136','multisource143'):
        paths=sorted(folder.glob(run+'-*.log'))
        if paths:data.extend((run,e) for e in load_logs(paths).values())
    prepared=[]
    for run,e in data:
        for k,v in e['views'].items():
            if k=='native' or k.endswith('-harmonic'):continue
            t=time.monotonic();views={'native':e['views']['native'],k:v};base,_,_=local_merge(e['base'],v['words'],e['turns'],v['cores'],False)
            a=candidate_actions(base,e['turns'],views);dt=time.monotonic()-t
            y=training_labels(dict(e,base=base),a);prepared.append((run,e,k,base,a,y,dt))
    cache={}
    joint="--joint" in sys.argv
    if joint:
        import speaker139 as speaker
        cv=json.loads((ROOT/"engine123/speaker143-cv.json").read_text())
    for run,e,k,base,a,y,dt in prepared:
        if joint and (run not in ("dilation136","multisource143") or k!="dilated"):continue
        case=e['case']
        if case not in cache:
            train=[(other['case'],acts,labels) for _,other,_,_,acts,labels,_ in prepared if other['case']!=case]
            model,_,stats=fit(train);cache[case]=(model,stats)
        model,train=cache[case];p=probabilities(model,a)
        print('SEQ147_BASE',json.dumps(dict(run=run,case=case,view=k,metrics=overlap_metrics(e['ref'],base,e['turns']),actions=len(a),oraclePositive=int(y.sum()),train=train)),flush=True)
        for name,ad,rep in [('strict',.60,.99),('balanced',.45,.75),('recall',.30,.70),('aggressive',.22,.60)]+([("label-only",1.1,1.1)] if joint else []):
            tick=time.monotonic();out,s=apply(base,e['turns'],a,p,ad,rep);local=dt+time.monotonic()-tick
            if joint:
                tick=time.monotonic();c=cv[case];assert case not in c["trainingCases"];mdl=(np.array(c["mean"]),np.array(c["scale"]),np.array(c["coefficients"]));ac=speaker.candidates(out,e["turns"],{"native":e["views"]["native"],k:e["views"][k]});out,ss=speaker.apply(out,ac,mdl,.57,.46,.10);local+=time.monotonic()-tick;s["speaker"]=ss
            print('SEQ147_RESULT',json.dumps(dict(run=run,case=case,view=k,policy=name,metrics=overlap_metrics(e['ref'],out,e['turns']),seconds=e['baseSeconds']+e['views'][k]['seconds']+local,selectionSeconds=local,stats=s)),flush=True)
    if joint:
        dest=ROOT/"engine123/sequence147-cv.json";dest.write_text(json.dumps({case:dict(trainingCases=sorted({e["case"] for _,e,_,_,_,_,_ in prepared if e["case"]!=case}),mean=mdl[0].tolist(),scale=mdl[1].tolist(),coefficients=mdl[2].tolist()) for case,(mdl,_) in cache.items()},separators=(",",":")))

if __name__=='__main__':
    test()
    if '--test' not in sys.argv:replay()
