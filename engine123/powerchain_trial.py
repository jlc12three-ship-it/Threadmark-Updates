"""Local powerset overlap repair with identity mapping, development-only experiment.
Public sherpa ONNX 3.0 export: pinned revision, SHA256 and frame metadata.
No reference labels influence segment proposals, thresholds, or mapping.
"""
from pathlib import Path
import sys,os,time,math,wave,json,tempfile,hashlib
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine122","engine121","engine120","engine118")]
import numpy as np
from scipy.optimize import linear_sum_assignment
from diar_trial import model,native,ami_prepare,ami_activity,adaptive,maptask
from diar_score import measure,by_speaker
from draft_assets import fetch as download
from diar_score import union
REPO="csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
REV="340b52f1f5cd12d45a30fa284691417eaad2ff92"
SHA="10a438c2e0d90ed5f5da545cec2244d887315f6dbbbf1d3d564d00745b01952e"
CLASS=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1]])
SR=16000;WIN=160000;STEP=270;FIELD=991
def fetch_local(folder):
    path=folder/"powerset.int8.onnx"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        tmp=path.with_suffix(".partial")
        download(f"https://huggingface.co/{REPO}/resolve/{REV}/model.int8.onnx",tmp)
        assert hashlib.sha256(tmp.read_bytes()).hexdigest()==SHA,"segmentation model hash mismatch"
        tmp.replace(path)
    return path
def session(path):
    import onnxruntime as ort
    cfg=ort.SessionOptions();cfg.intra_op_num_threads=2;cfg.inter_op_num_threads=1
    obj=ort.InferenceSession(str(path),sess_options=cfg,providers=["CPUExecutionProvider"])
    meta=obj.get_modelmeta().custom_metadata_map
    values={"sample_rate":SR,"window_size":WIN,"receptive_field_size":FIELD,"receptive_field_shift":STEP,"num_speakers":3,"powerset_max_classes":2,"num_classes":7}
    assert all(int(meta[k])==v for k,v in values.items()),meta
    assert meta["model_type"]=="pyannote-segmentation-3.0",meta
    return obj
def probability(y):
    assert y.shape==(589,7) and np.all(np.isfinite(y)),y.shape
    if np.all(y>=0) and np.max(np.abs(y.sum(axis=1)-1))<.001:return y
    p=np.exp(y)
    if np.max(np.abs(p.sum(axis=1)-1))<.001:return p
    raise ValueError("Unknown score semantics; refusing probability threshold")
def activity(rows,t,labels):
    a=np.zeros((len(t),len(labels)),dtype=bool)
    for l,r,s in rows:
        if s in labels:a[:,labels.index(s)]|=(t>=l)&(t<r)
    return a
def match_local(p,base):
    # Temporal anchors only, restricted to exclusive known speaker turns.
    # Reject ambiguous row identity even if Hungarian assignment is unique.
    single=p[:,1:4]
    a=(base.sum(axis=1)==1)
    b=(single.max(axis=1)>=.65)
    weights=(single*(a&b)[:,None]).T@base.astype(float)*STEP/SR
    mapping={}
    if not weights.size:return mapping
    i,j=linear_sum_assignment(weights,maximize=True)
    for x,k in zip(i,j):
        val=weights[x,k];total=weights[x].sum()
        alt=np.max(np.delete(weights[x],k)) if len(weights[x])>1 else 0.
        if val>=.22 and val/max(total,.001)>=.65 and val-alt>=.16:
            mapping[int(x)]=int(k)
    return mapping
def mask_spans(t,m,owner_left,owner_right,min_len=.075):
    # Convert contiguous frame ownership to global time, no crossing window ownership.
    half=STEP/(2*SR);result=[]
    for i in np.flatnonzero(m):
        a=max(owner_left,t[i]-half);b=min(owner_right,t[i]+half)
        if b<=a:continue
        if result and a<=result[-1][1]+1e-7:result[-1]=(result[-1][0],b)
        else:result.append((a,b))
    return [(a,b) for a,b in result if b-a>=min_len]
def fuse(base, additions,duration,overlap_only):
    # Exact interval intersection, not approximate frame centers.
    # Never add new speech in silence when doing overlap-only repair.
    rows=list(base)
    for a,b,s in additions:
        if overlap_only:
            rows.extend((max(a,l),min(b,r),s) for l,r,o in base if o!=s and min(b,r)>max(a,l))
        else:rows.append((a,b,s))
    return [(a,b,s) for s,spans in by_speaker(rows,duration).items() for a,b in spans]
def link_windows(left,right):
    """Link different local labels using mutually exclusive evidence in the
    shared time range. Require two-sided dominance, not only a Hungarian match."""
    lt,lp=left["t"],left["p"];rt,rp=right["t"],right["p"]
    li=np.flatnonzero((lt>=rt[0])&(lt<=rt[-1]))
    if not len(li):return []
    rix=np.searchsorted(rt,lt[li]);rix=np.clip(rix,1,len(rt)-1)
    rix=np.where(np.abs(rt[rix]-lt[li])<np.abs(rt[rix-1]-lt[li]),rix,rix-1)
    a=lp[li,1:4];b=rp[rix,1:4]
    keep=(a.max(axis=1)>=.65)&(b.max(axis=1)>=.65)
    w=(a[keep].T@b[keep])*STEP/SR
    i,j=linear_sum_assignment(w,maximize=True);edges=[]
    for x,y in zip(i,j):
        val=w[x,y]
        if val>=.25 and val/max(.001,w[x].sum())>=.7 and val/max(.001,w[:,y].sum())>=.7 and val-np.max(np.delete(w[x],y))>=.15 and val-np.max(np.delete(w[:,y],x))>=.15:
            edges.append((int(x),int(y)))
    return edges
def propagate(maps,edges,passes=2):
    # Direct anchors never overwritten. New links require agreement and
    # one-to-one global labels inside every window. At most two hops.
    maps=[dict(x) for x in maps]
    for _ in range(passes):
        proposals=defaultdict(set)
        for i,pairs in enumerate(edges):
            for a,b in pairs:
                if a in maps[i] and b not in maps[i+1]:proposals[(i+1,b)].add(maps[i][a])
                if b in maps[i+1] and a not in maps[i]:proposals[(i,a)].add(maps[i+1][b])
        candidates=defaultdict(list)
        for (i,k),values in proposals.items():
            if len(values)==1:
                g=next(iter(values))
                if g not in maps[i].values():candidates[(i,g)].append(k)
        for (i,g),keys in candidates.items():
            if len(keys)==1:maps[i][keys[0]]=g
    return maps
def near_speech_fuse(base, additions,duration,pad=.30):
    support=union((max(0.,a-pad),min(duration,b+pad)) for a,b,_ in base)
    clipped=[(max(a,l),min(b,r),s) for a,b,s in additions for l,r in support if min(b,r)>max(a,l)]
    return fuse(base,clipped,duration,False)
def predict(obj,pcm,base):
    duration=len(pcm)/SR;labels=sorted({s for _,_,s in base})
    out={k:[] for k in ("strict","broad","full","chainStrict","chainFull")}
    stats=defaultdict(int);windows=[]
    clk=(np.arange(589)*STEP+(FIELD-1)/2)/SR
    for left in np.arange(0,duration,5.):
        start=int(round((left-2.5)*SR));end=start+WIN
        clip=np.zeros(WIN,dtype=np.float32);l=max(0,start);r=min(len(pcm),end)
        clip[l-start:r-start]=pcm[l:r]
        p=probability(obj.run(None,{obj.get_inputs()[0].name:clip.reshape(1,1,WIN)})[0][0])
        t=clk+start/SR;ba=activity(base,t,labels)
        windows.append(dict(left=left,t=t,p=p,ba=ba,mapping=match_local(p,ba)))
    links=[link_windows(a,b) for a,b in zip(windows,windows[1:])]
    maps=propagate([w["mapping"] for w in windows],links)
    stats["linkedEdges"]=sum(map(len,links))
    for w,chain in zip(windows,maps):
        left=w["left"];t=w["t"];p=w["p"];ba=w["ba"];mapping=w["mapping"]
        stats["windows"]+=1;stats["mappedLabels"]+=len(mapping)
        stats["mappedPairWindows"]+=int(len(mapping)>=2)
        stats["chainMappedLabels"]+=len(chain);stats["chainMappedPairWindows"]+=int(len(chain)>=2)
        marg=p@CLASS;pair=p[:,4:].sum(axis=1)
        own=(t>=left)&(t<min(left+5,duration))
        stats["localOverlapFrames"]+=int(np.sum(own&(pair>=.5)))
        for method,current in (("direct",mapping),("chain",chain)):
            mapped_other=np.zeros((len(t),len(labels)),dtype=bool)
            for local,g in current.items():mapped_other[:,g]=(marg[:,local]>=.55)
            for local,g in current.items():
                other=ba.copy();other[:,g]=False
                local_other=mapped_other.copy();local_other[:,g]=False
                strict=(pair>=.55)&(marg[:,local]>=.65)&np.any(other&local_other,axis=1)
                broad=(pair>=.40)&(marg[:,local]>=.55)&np.any(other,axis=1)
                full=marg[:,local]>=.65
                variants=(("strict",strict),("broad",broad),("full",full)) if method=="direct" else (("chainStrict",strict),("chainFull",full))
                for key,mask in variants:
                    for a,b in mask_spans(t,mask&own,left,min(left+5,duration)):
                        out[key].append((a,b,labels[g]))
    results={k:fuse(base,rows,duration,k not in ("full","chainFull")) for k,rows in out.items()}
    results["chainNear"]=near_speech_fuse(base,out["chainFull"],duration)
    # Fixed count gate, no reference labels. Never apply broad activity repair
    # to one- and two-speaker recordings based on prior development results.
    return results,dict(stats)
def tests():
    base=np.zeros((100,2),dtype=bool);base[:50,0]=True;base[50:,1]=True
    p=np.zeros((100,7));p[:50,2]=1;p[50:,1]=1
    assert match_local(p,base)=={0:1,1:0}
    p[:]=0;p[:,1]=1
    assert match_local(p,base)=={}
    assert sorted(fuse([(0,1,0)],[(.5,2,1)],3,True))==[(0,1,0),(.5,1,1)]
    assert np.allclose(probability(np.log(np.ones((589,7),np.float32)/7)),np.ones((589,7))/7)
    assert propagate([{0:4},{},{},{}],[[(0,1)],[(1,2)],[(2,0)]])==[{0:4},{1:4},{2:4},{}]
    assert propagate([{0:4},{},{0:7}],[[(0,1)],[(1,0)]])==[{0:4},{},{0:7}]
    assert propagate([{0:4},{1:7}],[[(0,1)]])==[{0:4},{1:7}]
    print("POWERCHAIN123_TESTS_PASS",flush=True)
def main():
    tests();family=os.environ["QA_CASE"];failed=0
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);dest=temp/"fixture";cache=temp/"cache";models=temp/"models"
        path=model(models);local=fetch_local(models)
        cases=[("ES2004a",780,120),("ES2011a",730,120),("ES2009a",1130,120)] if family=="ami" else maptask.DEV
        if family=="extended":cases=[("ES2002a",600,120),("ES2005a",600,120),("ES2006a",600,120)]
        for case in cases:
            try:
                name,start,length=case
                if family in ("ami","extended"):
                    words=ami_prepare(name,dest,start,length);refs=ami_activity(name,start,length,temp)
                    scope="human AMI segments; model upstream AMI training exposure possible"
                else:
                    words=maptask.prepare(case,dest,cache);refs=[(a,b,s) for a,b,_,s in words]
                    scope="MapTask timed-unit activity proxy, not standard DER"
                raw,duration=native(dest/"meeting.wav",path,temp)
                with wave.open(str(dest/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                base=next([(x["start"],x["end"],x["speaker"]) for x in v["segments"]] for v in raw["variants"] if v["name"]=="default")
                start_time=time.perf_counter();obj=session(local);loaded=time.perf_counter()
                predictions,stats=predict(obj,pcm,base);done=time.perf_counter();del obj
                variants={"default":base,**dict(adaptive(raw["variants"])),**predictions}
                # Fuse strict overlaps with independent count-gated padding without adding
                # extra speech relative to the combined proposed intervals.
                variants["count-plus-strict"]=fuse(variants["count-gated-edge"],predictions["strict"],duration,False)
                count=len({s for _,_,s in base})
                variants["count-gated-chain-near"]=fuse(variants["count-gated-edge"],predictions["chainNear"],duration,False) if count>=3 else base
                variants["count-gated-chain-full"]=fuse(variants["count-gated-edge"],predictions["chainFull"],duration,False) if count>=3 else base
                result=dict(case=name,scope=scope,audioSeconds=duration,nativeSeconds=raw["inferenceDoneSeconds"],localLoadSeconds=loaded-start_time,localInferenceSeconds=done-loaded,stats=stats,
                    variants={k:measure(refs,v,duration,words) for k,v in variants.items()})
                print("POWERCHAIN123",json.dumps(result),flush=True)
            except Exception as e:
                failed+=1;print("POWERCHAIN123_FAILURE",case,type(e).__name__,str(e)[:400],flush=True)
    if failed:raise SystemExit(f"{failed} samples failed")
if __name__=="__main__":main()
