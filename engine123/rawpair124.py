"""Independent pair-activity recovery then native target-conditioned decoding.
Global identities are inferred from clear speech. References evaluate only.
"""
from pathlib import Path
import sys,os,time,wave,tempfile,json,subprocess
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
from overlap124 import embedding_model,anchors,embed,overlap_metrics
from vox_trial import native_pipeline,enrollment,intervals,mask,SR,FRAME
from lattice import key,mid,lattice
from speaker_path import assign
from consensus import residual_recovery
from powerchain_trial import fetch_local,session,probability,match_local,activity,CLASS,WIN,STEP,FIELD
def local_voice(clip,probs,t,model,enroll,mapping,labels):
    # Existing temporal anchors have priority. Map only an unclaimed local
    # speaker when a global voiceprint independently clears a margin.
    edges=[]
    for local in range(3):
        if local in mapping:continue
        chunks=[]
        for a,b in intervals(probs[:,local+1]>=.72):
            l=max(0,int((t[a]-STEP/(2*SR))*SR));r=min(len(clip),int((t[b-1]+STEP/(2*SR))*SR))
            if r-l>=.18*SR:chunks.append(clip[l:r])
        if not chunks:continue
        x=np.concatenate(chunks)[:3*SR]
        if len(x)<.65*SR:continue
        v=embed(model,x)
        if v is None:continue
        scores=sorted(((float(np.dot(v,e)),labels.index(who)) for who,e in enroll.items()),reverse=True)
        if not scores:continue
        s,g=scores[0];runner=scores[1][0] if len(scores)>1 else -1.
        if s>=.33 and s-runner>=.15 and g not in mapping.values():edges.append((s,local,g))
    for s,local,g in sorted(edges,reverse=True):
        if local not in mapping and g not in mapping.values():mapping[local]=g
    return mapping
def refine(obj,model,audio,turns,draft,raw_probs=None):
    labels,m,seed=enrollment(audio,turns,draft)
    if len(labels)<2:return turns,dict(labels=len(labels),newPairSeconds=0,seconds=0)
    tick=time.monotonic();enroll=anchors(model,audio,labels,m,seed);length=len(audio)/SR
    n=m.shape[1];t=(np.arange(n)*FRAME+FRAME/2)/SR
    votes=defaultdict(lambda:np.zeros(n,dtype=np.uint8))
    strong=defaultdict(lambda:np.zeros(n,dtype=bool))
    coverage=np.zeros(n,dtype=np.uint8);any_vote=np.zeros(n,dtype=np.uint8);any_strong=np.zeros(n,dtype=bool);clock=(np.arange(589)*STEP+(FIELD-1)/2)/SR
    counts=defaultdict(int)
    for left in np.arange(-2.5,length,2.5):
        start=int(round((left-2.5)*SR));end=start+WIN
        clip=np.zeros(WIN,dtype=np.float32);l=max(0,start);r=min(len(audio),end)
        if r<=l:continue
        clip[l-start:r-start]=audio[l:r]
        p=probability(obj.run(None,{obj.get_inputs()[0].name:clip.reshape(1,1,WIN)})[0][0])
        gt=clock+start/SR
        ba=activity([(x["start"],x["end"],x["speaker"]) for x in turns],gt,labels)
        mapping=match_local(p,ba);before=len(mapping)
        mapping=local_voice(clip,p,clock,model,enroll,mapping,labels)
        counts["voiceMapped"]+=len(mapping)-before;counts["windows"]+=1;counts["mappedPairs"]+=int(len(mapping)>=2)
        # Center masking avoids treating padded audio as evidence.
        ix=np.flatnonzero((t>=max(0.,left))&(t<min(length,left+5.)))
        if not len(ix):continue
        coverage[ix]+=1
        k=np.searchsorted(gt,t[ix]);k=np.clip(k,1,len(gt)-1)
        k=np.where(np.abs(gt[k]-t[ix])<np.abs(gt[k-1]-t[ix]),k,k-1)
        pair_probability=p[k,4:].sum(axis=1)
        any_vote[ix]+=(pair_probability>=.60).astype(np.uint8)
        any_strong[ix]|=(pair_probability>=.87)
        for ci,(a,b) in enumerate(((0,1),(0,2),(1,2)),4):
            if a not in mapping or b not in mapping:continue
            i,j=sorted((mapping[a],mapping[b]));v=p[k,ci]
            votes[i,j][ix]+=(v>=.48).astype(np.uint8)
            strong[i,j][ix]|=(v>=.82)
    repaired=m.copy();original_count=m.sum(axis=0);added=np.zeros(n,bool)
    for (i,j),v in votes.items():
        active=m[i]|m[j]
        # At least two independent-context votes, or exceptional model
        # evidence plus an established voice. Require an existing voice
        # somewhere in the pair; no free-floating activity invention.
        possible=active&((v>=2)|(strong[i,j]&(v>=1)))
        possible&=(original_count<3)
        for a,b in intervals(possible):
            if b-a<4:continue
            repaired[i,a:b]=True;repaired[j,a:b]=True
            added[a:b]|=~(m[i,a:b]&m[j,a:b])
    weak_added=np.zeros(n,bool)
    if raw_probs is not None:
        p=np.asarray(raw_probs,dtype=np.float32)
        if p.ndim!=2 or not np.all(np.isfinite(p)) or np.min(p)<0 or np.max(p)>1 or p.shape[1]<=max(labels) or abs(p.shape[0]-len(audio)/160)>32:
            raise ValueError("unexpected raw diarization probability clock or values")
        # Raw Sortformer bins are 10ms, matching post_process in the pinned
        # crate. Sample at our 20ms frame center; require agreement of two
        # independent local-window overlap estimates or a very strong one.
        row=np.minimum(np.arange(n)*2+1,p.shape[0]-1)
        x=p[row][:,labels].T
        # Single existing global label anchored in time, plus independent
        # powerset evidence of overlap and a distinct lower-threshold voice
        # whose posterior clears all other known second-voice candidates.
        confirmed=(any_vote>=2)|any_strong
        existing=(m.sum(axis=0)==1)&confirmed
        for i,who in enumerate(labels):
            if who not in enroll:continue
            other=x.copy();other[i]=-1
            # Existing voice must be active and independently well supported.
            primary=np.max(np.where(m,x,-1.),axis=0)
            spare=np.max(np.where(m|np.eye(len(labels),dtype=bool)[i,:,None],-1.,other),axis=0)
            possible=existing&~m[i]&(repaired.sum(axis=0)<2)&(primary>=.42)&(x[i]>=.24)&(x[i]-spare>=.08)
            for a,b in intervals(possible):
                if b-a<4:continue
                repaired[i,a:b]=True;weak_added[a:b]=True
        added|=weak_added
    # Keep the exact original times, rather than replacing them with raster
    # boundaries. Proposed additions are sample-accurate to 20ms bins.
    out=list(turns)
    for k,who in enumerate(labels):
        for a,b in intervals(repaired[k]&~m[k]):
            out.append(dict(start=a*FRAME/SR,end=min(length,b*FRAME/SR),speaker=who))
    return out,dict(counts,labels=len(labels),enrolled=len(enroll),newPairSeconds=float(added.sum()*FRAME/SR),rawSupportedNewSeconds=float(weak_added.sum()*FRAME/SR),
      originalOverlapSeconds=float(np.sum(original_count>=2)*FRAME/SR),repairedOverlapSeconds=float(np.sum(repaired.sum(axis=0)>=2)*FRAME/SR),seconds=time.monotonic()-tick)
def join(spans,gap=0):
    out=[]
    for a,b in sorted(spans):
        if out and a<=out[-1][1]+gap:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out
def plan(turns,length,cap=.50,words=None):
    labels=sorted({x["speaker"] for x in turns});m=mask(turns,length,labels)
    runs=[(a*FRAME,min(length,b*FRAME)) for a,b in intervals(m.sum(axis=0)>=2) if b-a>=4]
    # Actual first-pass per-voice word coverage. A gap in the primary
    # transcript within predicted co-speech attracts targeted decoding.
    uncovered=None
    if words is not None:
        observed=np.zeros_like(m)
        for w in words:
            who=w.get("speaker")
            if who not in labels or not key(w):continue
            a=max(0,int((w["start"]-.12)*SR/FRAME));b=min(m.shape[1],int(np.ceil((w["end"]+.12)*SR/FRAME)))
            observed[labels.index(who),a:b]=True
        uncovered=(m&~observed&(m.sum(axis=0)>=2)).sum(axis=0)
    # Decode overlapping nearby cores jointly. Price actual merged context,
    # not sum of tiny individual intervals; prefer highest overlap density.
    groups=join(runs,int(.6*SR));candidates=[]
    for a,b in groups:
        while a<b:
            stop=min(b,a+8*SR)
            l=max(0,a-int(.7*SR));r=min(length,stop+int(.7*SR))
            ov=sum(max(0,min(stop,y)-max(a,x)) for x,y in runs)
            need=0 if uncovered is None else int(uncovered[a//FRAME:(stop+FRAME-1)//FRAME].sum())*FRAME
            if ov>=.08*SR:candidates.append(((ov+.65*need)/(r-l),l,r,a,stop))
            a=stop
    windows=[];cores=[]
    for _,l,r,a,b in sorted(candidates,reverse=True):
        w=join(windows+[(l,r)])
        if sum(y-x for x,y in w)<=length*cap:
            windows=w;cores=join(cores+[(a,b)])
    return dict(windows=[(int(a),int(b)) for a,b in windows],cores=[(int(a),int(b)) for a,b in cores],turns=[(int(max(0,round(q["start"]*SR))),int(min(length,round(q["end"]*SR))),int(q["speaker"])) for q in turns if round(q["end"]*SR)>round(q["start"]*SR)]),dict(decodeSeconds=sum(b-a for a,b in windows)/SR,coreSeconds=sum(b-a for a,b in cores)/SR,windows=len(windows))
def conditional(fmt,audio,plan,temp,batch=1):
    if not plan["windows"]:return [],0.
    folder=APP/"models/ultra121";cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine123/hybrid/target/release/overlap_reads.exe";p=temp/"ov-plan.json";out=temp/"ov-words.json";pcm=temp/"ov.pcm"
    p.write_text(json.dumps(plan));audio.astype("<f4").tofile(pcm)
    tick=time.monotonic();r=subprocess.run([exe,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,p,out],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900,env=dict(os.environ,TM_COND_BATCH=str(batch)))
    if r.returncode:raise RuntimeError(r.stderr.decode("utf8","replace")[-400:])
    result=json.loads(out.read_text());words=result["words"]
    if any(not (0<=w["start"]<=w["end"]<=len(audio)/SR+.1) for w in words):raise ValueError("conditioned word clock")
    return words,time.monotonic()-tick
def fused(d,c,turns):
    if not any(key(w) for w in c):return assign(d,turns,[])[0]
    p,_,_=lattice(d,c,turns,False);p,_=assign(p,turns,c)
    p,_,_=residual_recovery(p,c,turns);p,_=assign(p,turns,c);return p
def candidate(fmt,audio,ref,obj,model):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
        dwords=raw["draft"];base=fused(dwords,raw["conditioned"],raw["diarization"]);base_turns=raw["diarization"]
        btime=time.monotonic()-tick
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        os.environ["TM_RAW_ACTIVITY"]="1"
        try:raw,_,_=native_pipeline(fmt,audio,temp,0.)
        finally:os.environ.pop("TM_RAW_ACTIVITY",None)
        dwords=raw["draft"];turns=raw["diarization"];primary,_=assign(dwords,turns,[]);prefill=time.monotonic()-tick
        modes=[]
        for improved,batch in ((False,1),(True,1),(True,2)):
            tick=time.monotonic()
            try:
                repaired,stats=refine(obj,model,audio,turns,dwords,raw.get("rawActivity10ms") if improved else None)
                p,cost=plan(repaired,len(audio),words=primary if improved else None)
                c,ct=conditional(fmt,audio,p,temp,batch)
                final=fused(dwords,c,repaired);elapsed=prefill+time.monotonic()-tick
                modes.append(dict(improved=improved,batch=batch,metrics=overlap_metrics(ref,final,repaired),seconds=elapsed,speed=length/elapsed,
                    repair=stats,planning=cost,conditionedSeconds=ct,conditionedWords=len(c),verificationFailure=bool(p["windows"] and not c)))
            except Exception as e:modes.append(dict(improved=improved,batch=batch,error=type(e).__name__+":"+str(e)[:250]))
    return dict(baseline=overlap_metrics(ref,base,base_turns),baselineSeconds=btime,baselineSpeed=length/btime,variants=modes)
def test():
    turns=[dict(start=0,end=4,speaker=0),dict(start=1,end=2,speaker=1),dict(start=3,end=3.5,speaker=1)]
    p,s=plan(turns,10*SR)
    assert s["decodeSeconds"]<=5 and s["windows"]>0
    assert all(any(a<=l and r<=b for a,b in p["windows"]) for l,r in p["cores"])
    assert json.loads(json.dumps(p))["windows"]
    assert join([(0,5),(2,6),(7,8)])==[(0,6),(7,8)]
    print("PAIR124_TESTS_PASS",flush=True)
if __name__=="__main__":
    test()
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        t=time.monotonic();folder=Path(d);model=embedding_model(folder);obj=session(fetch_local(folder))
        print("PAIR124_MODEL_LOAD",time.monotonic()-t,flush=True);failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                r=candidate(fmt,audio,ref,obj,model)
                print("RAWPAIR124",json.dumps(dict(case=name,scope="mixed-mono development only; cold native draft and conditioned reads, warm local models, no desktop queue",**r)),flush=True)
                failed+=sum("error" in v for v in r["variants"])
            except Exception as e:failed+=1;print("PAIR124_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
        if failed:raise SystemExit(f"{failed} failed overlap research cases")
