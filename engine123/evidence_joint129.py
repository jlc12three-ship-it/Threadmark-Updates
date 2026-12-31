"""Score-only acoustic evidence coverage across actual development runs.
Consolidate repeated token observations before one-to-one matching. No
reference-based transcript construction, no holdout, no user audio.
"""
from pathlib import Path
import sys,os,json,tempfile,urllib.request,urllib.error,secrets
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120")]
import numpy as np
from scipy.optimize import linear_sum_assignment
from evidence124 import load_logs,exclusive_map,timed_pairs,ceiling
from scoring import reference_rows,hypothesis_rows,overlapping
from fusion import doc
from overlap_metrics124 import overlap_metrics
from multiview125 import merge

def score_rows(e):
    rr=sorted(reference_rows(e["ref"]),key=lambda q:(q[1],q[3]))
    hh=sorted(hypothesis_rows(doc(e["base"],e["turns"])),key=lambda q:(q[1],q[3]))
    return rr,hh

def score_only_map(a,b):
    """Both fixtures have the same known annotation, with random opaque
    IDs. Link these equality classes solely for a union coverage diagnostic.
    The function must never feed automatic fusion or choose a transcript.
    """
    if a["case"]!=b["case"] or len(a["ref"])!=len(b["ref"]):raise ValueError("different fixture")
    forward={};reverse={}
    def add(x,y):
        if x in forward and forward[x]!=y or y in reverse and reverse[y]!=x:raise ValueError("inconsistent token equality")
        forward[x]=y;reverse[y]=x
    for x,y in zip(a["ref"],b["ref"]):
        if x[:2]!=y[:2] or x[3]!=y[3]:raise ValueError("different annotation clock")
        p=x[2].split();q=y[2].split()
        if len(p)!=len(q):raise ValueError("different annotation tokens")
        for i,j in zip(q,p):add(i,j)
    # Base lexical equality for hypothesis-only token classes.
    if len(a["base"])!=len(b["base"]):raise ValueError("different baseline length")
    for x,y in zip(a["base"],b["base"]):
        if abs(x["start"]-y["start"])>.001 or abs(x["end"]-y["end"])>.001 or x["speaker"]!=y["speaker"]:raise ValueError("different baseline word coordinates")
        p=x["text"].split();q=y["text"].split()
        if len(p)!=len(q):raise ValueError("different baseline token count")
        for i,j in zip(q,p):add(i,j)
    return forward

def observed(e,mapping=None):
    rows=[]
    for n,v in [("base",dict(words=e["base"],turns=e["turns"]))]+list(e["views"].items()):
        if v.get("failed"):continue
        for token,a,b,s in hypothesis_rows(doc(v["words"],v["turns"])):
            if mapping is not None:
                # Unmapped tokens cannot be assumed equal across runs.
                token=mapping.get(token,"unknown-"+token)
            rows.append((token,a,b,s,n))
    return rows

def clustered(rr,rows,identity,delta=.18):
    refs=defaultdict(list);obs=defaultdict(list)
    for i,q in enumerate(rr):refs[q[0]].append(q)
    for o in rows:obs[o[0]].append(o)
    lex=0;sp=0;nclusters=0
    for k,ref in refs.items():
        # A cluster represents one possible occurrence. All view labels
        # within that occurrence can support attribution, but only one
        # reference word may match. Same-word repetitions <=180ms can
        # be consolidated, so label this conservative diagnostic, not
        # a strict mathematical upper bound on available audio information.
        clusters=[]
        for o in sorted(obs.get(k,[]),key=lambda x:(x[1],x[2],x[4])):
            if not clusters or o[1]-clusters[-1][0][1]>delta:clusters.append([o])
            else:clusters[-1].append(o)
        nclusters+=len(clusters)
        if not clusters:continue
        for attributed in (False,True):
            costs=np.full((len(ref),len(clusters)),100.,dtype=float)
            for i,r in enumerate(ref):
                for j,c in enumerate(clusters):
                    d=[abs(r[1]-o[1]) for o in c if not attributed or identity.get(o[3])==r[3]]
                    if d and min(d)<=.6:costs[i,j]=min(d)
            i,j=linear_sum_assignment(costs);n=int(np.sum(costs[i,j]<100))
            if attributed:sp+=n
            else:lex+=n
    return dict(overlapReference=len(rr),lexical=lex,speaker=sp,clusters=nclusters,
                lexicalMiss=100*(len(rr)-lex)/max(1,len(rr)),speakerMiss=100*(len(rr)-sp)/max(1,len(rr)))

def diagnose(a,b=None):
    rr,hh=score_rows(a);identity=exclusive_map(rr,hh);ov=overlapping(rr)
    ref=[q for i,q in enumerate(rr) if ov[i]]
    rows=observed(a)
    if b is not None:rows+=observed(b,score_only_map(a,b))
    loose=[q[:4] for q in rows]
    loose_lex=len(timed_pairs(ref,loose));loose_sp=len(timed_pairs(ref,loose,identity))
    return dict(case=a["case"],joined=b is not None,overlapReference=len(ref),
        looseLexical=loose_lex,looseSpeaker=loose_sp,
        dedup120ms=clustered(ref,rows,identity,.12),dedup180ms=clustered(ref,rows,identity,.18),
        dedup240ms=clustered(ref,rows,identity,.24))

def test():
    ref=[("a",1.,1.2,"r0"),("a",1.06,1.26,"r1")]
    rows=[("a",1.,1.2,"Speaker 1","v1"),("a",1.06,1.26,"Speaker 2","v2")]
    q=clustered(ref,rows,{"Speaker 1":"r0","Speaker 2":"r1"},.18)
    assert q["lexical"]==1 and q["speaker"]==1
    assert clustered(ref,rows,{"Speaker 1":"r0","Speaker 2":"r1"},.02)["lexical"]==2
    print("EVIDENCE_JOINT129_TESTS_PASS",flush=True)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def fetch_log(job,dest):
    repo=os.environ["GITHUB_REPOSITORY"];token=os.environ["GH_ACTIONS_READ"]
    assert repo.lower()=="jlc12three-ship-it/threadmark-updates"
    req=urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/jobs/{job}/logs",
        headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
    opener=urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(req,timeout=30) as r:raw=r.read(20_000_001)
    except urllib.error.HTTPError as e:
        if e.code not in (301,302,303,307,308):raise
        loc=e.headers["Location"]
        if not loc.startswith("https://"):raise ValueError("unexpected log redirect")
        # No GitHub authentication header is forwarded to artifact CDN.
        with urllib.request.urlopen(loc,timeout=60) as r:raw=r.read(20_000_001)
    if len(raw)>20_000_000:raise ValueError("oversized job log")
    dest.write_bytes(raw)
def run(a,b):
    for case,e in sorted(a.items()):
        try:
            row=diagnose(e,b.get(case));print("JOINT129_COVERAGE",json.dumps(row),flush=True)
        except ValueError as problem:
            print("JOINT129_MISMATCH",case,str(problem),flush=True)
            print("JOINT129_COVERAGE",json.dumps(diagnose(e)),flush=True)
        # Real candidate replay uses only same-run words, with no reference
        # token mapping. Reference enters ONLY the scoring call.
        out,stats=merge(e["base"],e["turns"],e["views"],True,2,False)
        cost=e["baseSeconds"]+sum(v["seconds"] for v in e["views"].values())
        print("JOINT129_REPLAY",json.dumps(dict(case=case,metrics=overlap_metrics(e["ref"],out,e["turns"]),stats=stats,conservativeSpeed=e["duration"]/cost)),flush=True)

if __name__=="__main__":
    test()
    if "--github" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=[];b=[]
            for j,arr in ((163880251789,a),(163880252071,a),(163876824871,b),(163876825256,b)):
                f=p/f"{j}.log";fetch_log(j,f);arr.append(f)
            run(load_logs(a),load_logs(b))
