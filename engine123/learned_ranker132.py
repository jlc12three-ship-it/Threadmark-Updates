"""Development-only acoustic event ranker, leave-one-recording-out.
Training labels are drawn from annotated development clips ONLY. Runtime
features have no reference words, lexical IDs, corpus labels or speaker IDs.
No final qualification recordings are loaded. Every output word remains an
actual acoustic observation (no text reconstruction or generation).
"""
from pathlib import Path
import sys,json,time,tempfile,math
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scoring import reference_rows,hypothesis_rows,overlapping
from fusion import doc
from lattice import key,mid,width,word_support,intersection
from local_overlap_fusion import overlap,conflict
from event_lattice130 import evidence
from evidence124 import load_logs,exclusive_map,timed_pairs
from evidence_joint129 import fetch_log
from overlap_metrics124 import overlap_metrics

def nearby(a,b,dt=.40):return key(a)==key(b) and abs(mid(a)-mid(b))<=dt
def voice(s):return f"Speaker {s+1}" if isinstance(s,int) and s>=0 else "Unclear"
def target_support(word,turns,who):
    return float(word_support(word,turns).get(who,0.))

def candidates(base,turns,views):
    """Generate acoustic-only potential actions and numeric features.
    One event may have multiple competing real speaker observations.
    """
    events=evidence(base,views)
    support_cache={}
    def corrob(p):
        if id(p) not in support_cache:
            support_cache[id(p)]={g for q in events for w,n,g,t in q["all"] if w["speaker"]==p.get("speaker") and nearby(w,p,.32)}
        return support_cache[id(p)]
    out=[]
    for eid,q in enumerate(events):
        by=defaultdict(list)
        for w,n,g,t in q["all"]:by[w["speaker"]].append((w,n,g,t))
        for who,obs in by.items():
            if who is None:continue
            center=float(np.median([mid(x[0]) for x in obs]))
            w,name,g,t=min(obs,key=lambda x:abs(mid(x[0])-center))
            if len(key(w))!=1 or not overlap(w,t):continue
            near=[(i,p) for i,p in enumerate(base) if nearby(p,w)]
            same=[(i,p) for i,p in enumerate(base) if p.get("speaker") in (None,who) and conflict(p,w)]
            own=[p for p in base if p.get("speaker")==who and abs(mid(p)-mid(w))<1.5]
            other=[p for p in base if p.get("speaker") not in (None,who) and intersection(p,w)>.025]
            old=None;kind="add"
            if near:
                if len(near)!=1:continue
                i,p=near[0]
                if p.get("speaker")==who or not (p.get("speaker") is None or overlap(p,turns)):continue
                if target_support(p,t,who)<.55:continue
                old=i;kind="identity"
            elif same:
                if len(same)!=1:continue
                i,p=same[0]
                if p.get("speaker")!=who or not overlap(p,t) or abs(mid(p)-mid(w))>.24:continue
                old=i;kind="replace"
            fam={x[2] for x in obs};names={x[1] for x in obs}
            opposed=[(a,b,c,d) for k,v in by.items() if k!=who for a,b,c,d in v]
            oldw=base[old] if old is not None else None
            strength=word_support(w,t);orig=word_support(w,turns)
            left=[p for p in own if mid(p)<mid(w)-.04]
            right=[p for p in own if mid(p)>mid(w)+.04]
            # The lexical identity itself is never encoded as a feature.
            f=[kind=="add",kind=="identity",kind=="replace",
               len(fam),len(names),len({x[2] for x in opposed}),len({x[1] for x in opposed}),
               "conditioned" in fam, "adaptive" in fam, "tasnet" in fam, "pairlearn" in fam,
               width(w),float(np.std([mid(x[0]) for x in obs])),
               strength.get(who,0.),max((v for k,v in strength.items() if k!=who),default=0.),
               orig.get(who,0.),max((v for k,v in orig.items() if k!=who),default=0.),
               len(other),len(own),len(same),len(left),len(right),
               min((abs(mid(p)-mid(w)) for p in left),default=1.5),
               min((abs(mid(p)-mid(w)) for p in right),default=1.5),
               sum(bool(corrob(p)) for p in left),sum(bool(corrob(p)) for p in right),
               0 if oldw is None else abs(mid(oldw)-mid(w)),
               0 if oldw is None else len(corrob(oldw)),
               0 if oldw is None else oldw.get("speaker") is None,
               0 if oldw is None else width(oldw)]
            out.append(dict(event=eid,word=w,turns=t,kind=kind,old=old,x=np.asarray(f,float)))
    return out

def training_labels(e,actions):
    """Score-only training labels. Never called by runtime apply().
    Match reference events one-to-one to baseline by token/clock.
    """
    rr=sorted(reference_rows(e["ref"]),key=lambda q:(q[1],q[3]))
    ov=overlapping(rr);base=e["base"]
    hh=sorted(hypothesis_rows(doc(base,e["turns"])),key=lambda q:(q[1],q[3]))
    mp=exclusive_map(rr,hh)
    rows=[];index=[]
    for i,p in enumerate(base):
        for token in key(p):rows.append((token,p["start"],p["end"],voice(p["speaker"])));index.append(i)
    pairs=timed_pairs(rr,rows);ref_to_old={a:index[b] for a,b in pairs}
    old_to_ref=defaultdict(list)
    for a,b in pairs:old_to_ref[index[b]].append(a)
    positives=np.zeros(len(actions),np.float64)
    potential=defaultdict(list)
    for i,q in enumerate(actions):
        w=q["word"];who=mp.get(voice(w["speaker"]));token=key(w)[0]
        if who is None:continue
        if q["kind"]=="identity":
            old=q["old"]
            if mp.get(voice(base[old]["speaker"]))==who:continue
            hits=[j for j in old_to_ref[old] if ov[j] and rr[j][0]==token and rr[j][3]==who and abs(rr[j][1]-w["start"])<=.60]
        else:
            if q["kind"]=="replace" and old_to_ref[q["old"]]:continue
            hits=[j for j,r in enumerate(rr) if ov[j] and j not in ref_to_old and r[0]==token and r[3]==who and abs(r[1]-w["start"])<=.60]
        for j in hits:potential[j].append((abs(rr[j][1]-w["start"]),i))
    # One training target per actual reference event; don't count echoes
    # or nearby repeated utterances twice. A proposal gets at most one label.
    matched=set()
    for j,hit in sorted(potential.items(),key=lambda z:min(q[0] for q in z[1])):
        for _,i in sorted(hit):
            if i not in matched:positives[i]=1.;matched.add(i);break
    return positives

def fit(examples):
    rows=[(c,q,y) for c,acts,labels in examples for q,y in zip(acts,labels)]
    if not rows:raise ValueError("empty training actions")
    X=np.stack([q["x"] for _,q,_ in rows]);y=np.array([v for _,_,v in rows]);cases=[c for c,_,_ in rows]
    # Weight recordings equally, prevent extra repeated runs from
    # dominating. No recording ID enters the feature vector.
    n=Counter(cases);weight=np.array([1/n[c] for c in cases]);weight/=weight.sum()
    mu=np.sum(X*weight[:,None],axis=0);sd=np.sqrt(np.sum((X-mu)**2*weight[:,None],axis=0))
    sd=np.maximum(sd,.08);z=np.clip((X-mu)/sd,-6.,6.);z=np.c_[np.ones(len(z)),z]
    penalty=np.r_[0.,np.full(z.shape[1]-1,.035)]
    def target(w):
        p=z@w;loss=np.sum(weight*(np.logaddexp(0,p)-p*y))+.5*np.sum(penalty*w*w)
        grad=z.T@(weight*(expit(p)-y))+penalty*w
        return loss,grad
    res=minimize(target,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":180})
    if not np.isfinite(res.fun):raise ValueError("nonfinite classifier")
    pred=expit(z@res.x)
    # Precision-oriented threshold selected ONLY on training actions.
    # The fixed .50/.70 trials are separately reported dev diagnostics.
    thresholds={}
    for kind in ("identity","add","replace"):
        k=np.array([q["kind"]==kind for _,q,_ in rows])
        choices=[]
        for th in (.50,.60,.70,.80,.90,.95,.98):
            take=k&(pred>=th)
            if take.sum()>=5 and y[take].mean()>=.85:choices.append(th)
        thresholds[kind]=min(choices,default=.99)
    return (mu,sd,res.x),thresholds,dict(rows=len(rows),positive=int(y.sum()),recordings=len(n),converged=bool(res.success))

def apply(base,turns,actions,model,thresholds,replacements=False):
    out=[dict(w) for w in base];mu,sd,w=model
    if not actions:return out,{}
    X=np.stack([q["x"] for q in actions]);p=expit(np.c_[np.ones(len(X)),np.clip((X-mu)/sd,-6.,6.)]@w)
    done=set();used=set();stats=Counter()
    for i in np.argsort(-p):
        q=actions[i];a=q["word"];kind=q["kind"];old=q["old"]
        if p[i]<thresholds[kind] or q["event"] in used:continue
        if kind=="replace" and not replacements:continue
        if old is not None:
            if old in done:continue
            b=out[old]
            if kind=="identity":
                if not nearby(a,b) or b.get("speaker")==a["speaker"]:continue
                out[old]=dict(b,speaker=a["speaker"])
            else:
                if not overlap(b,q["turns"]) or abs(mid(a)-mid(b))>.24:continue
                if any(j!=old and nearby(a,x) for j,x in enumerate(out)):continue
                out[old]=dict(a)
            done.add(old)
        else:
            if any(nearby(a,b) for b in out):continue
            if any(b.get("speaker") in (None,a["speaker"]) and conflict(b,a) for b in out):continue
            out.append(dict(a))
        used.add(q["event"]);stats[kind]+=1
    assert len(out)>=len(base)
    for i,b in enumerate(base):
        if b!=out[i]:assert i in done
    return sorted(out,key=lambda w:(w["start"],w["end"],-1 if w.get("speaker") is None else w["speaker"])),dict(stats)

def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text="before",start=.1,end=.4,speaker=0)]
    new=dict(text="yes",start=1.2,end=1.4,speaker=1)
    def v(f,w):return dict(family=f,words=w,turns=t,cores=[(1.,2.)],seconds=1.)
    acts=candidates(base,t,{"a":v("packed",[new]),"b":v("tasnet",[new])})
    assert len(acts)==1 and acts[0]["kind"]=="add"
    n=len(acts[0]["x"]);mdl=(np.zeros(n),np.ones(n),np.r_[12.,np.zeros(n)])
    out,stats=apply(base,t,acts,mdl,{"add":.9,"identity":.9,"replace":.9})
    assert len(out)==2 and out[0]==base[0] and stats["add"]==1
    print("RANKER132_TESTS_PASS",flush=True)

def replay(data):
    # Same-recording leakage prevention even when evidence from two runs
    # exists: all copies of the held-out case are excluded from fitting.
    policies={"native":("native",),"packed":("native","packed-primed"),
              "separation":("native","adaptive","tasnet"),"all":None}
    for pname,keys in policies.items():
        prepared=[]
        for run,e in data:
            if keys is not None and any(k not in e["views"] for k in keys):continue
            v=e["views"] if keys is None else {k:e["views"][k] for k in keys}
            a=candidates(e["base"],e["turns"],v);y=training_labels(e,a)
            prepared.append((run,e,v,a,y))
        for run,e,v,a,y in prepared:
            train=[(other["case"],acts,labels) for _,other,_,acts,labels in prepared if other["case"]!=e["case"]]
            model,th,stats=fit(train)
            for profile,thresholds,replace in (("calibrated",th,False),("fixed70",dict.fromkeys(("identity","add","replace"),.70),False),
                ("fixed50",dict.fromkeys(("identity","add","replace"),.50),False),("calibrated-replace",th,True)):
                tick=time.monotonic();out,actions=apply(e["base"],e["turns"],a,model,thresholds,replace)
                elapsed=e["baseSeconds"]+sum(x["seconds"] for x in v.values())+time.monotonic()-tick
                print("RANKER132_RESULT",json.dumps(dict(run=run,case=e["case"],policy=pname,profile=profile,metrics=overlap_metrics(e["ref"],out,e["turns"]),seconds=elapsed,speed=e["duration"]/elapsed,train=stats,thresholds=thresholds,candidates=len(a),trainingLabelDiagnostic=int(y.sum()),actions=actions)),flush=True)

if __name__=="__main__":
    test()
    if "--github" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);all_data=[]
            for name,ids in (("packed125",[163876824871,163876825256]),("harmonic126",[163880251789,163880252071])):
                paths=[]
                for j in ids:
                    f=p/f"{j}.log";fetch_log(j,f);paths.append(f)
                all_data.extend((name,e) for e in load_logs(paths).values())
            replay(all_data)
