"""Paired baseline adaptive/TasNet source reads vs harmonic residual routing.
Real mixed-mono clips, source audio only. Independent embedding identity
verification before and after spectral routing; no reference-informed choices.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
import overlap124 as core
import adaptive_overlap as adaptive
import harmonic_overlap126 as harmonic
from vox_trial import SR,native_pipeline,enrollment
from speaker_path import assign
from rawpair124 import fused
from short_residual import residual_identity
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit,ceiling

def identify(model,y,m,labels,pair,enroll,ordered=False):
    mapping,sim=core.identity(model,y,m,labels,pair,enroll)
    method="two-sided"
    if mapping is None:
        rescue=residual_identity(y,m,labels,pair,sim)
        if rescue is None:return None,None
        mapping,_=rescue;method="short-residual"
    if ordered and tuple(mapping)!=(0,1):return None,None
    return mapping,method

def prep(model,audio,turns,draft):
    t=time.monotonic();labels,m,seed=enrollment(audio,turns,draft)
    enroll=core.anchors(model,audio,labels,m,seed)
    common=time.monotonic()-t;tick=time.monotonic()
    profiles=harmonic.train(audio,turns)
    return labels,m,enroll,profiles,common,time.monotonic()-tick

def sources(case,family,model,sep,audio,turns,draft,temp,prepared):
    labels,m,enroll,profiles,common,profile_time=prepared
    t=time.monotonic()
    if family=="adaptive":
        trained,noise=adaptive.train(audio,turns);eligible={k:v for k,v in enroll.items() if k in trained}
    else:trained,noise={},None;eligible=enroll
    selected,stats=core.plan(labels,m,len(audio),eligible)
    base_seconds=common+time.monotonic()-t
    added=profile_time;original=[];enhanced=[];accepted=[];changed=0;frames=0;refine_steps=0;fallback=0
    def write(y,pair,item,wid,method,kind):
        out=[]
        for j,who in enumerate(pair):
            src=y[j].copy();peak=float(np.max(np.abs(src)))
            if peak<1e-5:return []
            src*=min(8.,.5/peak)
            p=temp/f"{family}-{kind}-{wid}-{j}.pcm";src.astype("<f4").tofile(p)
            out.append(dict(path=p,start=item["start"]/SR,end=item["end"]/SR,speaker=who,margin=method,window=wid))
        return out
    for item in selected:
        tick=time.monotonic()
        l,h=item["start"],item["end"];pair=item["pair"];x=audio[l:h]
        if family=="adaptive":y=adaptive.separate(x,pair,turns,l/SR,trained,noise)
        else:y=core.infer(sep,x,"tasnet")
        if y is None or not np.isfinite(y).all() or np.max(np.abs(y))<1e-5:
            base_seconds+=time.monotonic()-tick;continue
        activity=core.sample_mask(m,l,h)
        mapping,method=identify(model,y,activity,labels,pair,enroll,ordered=family=="adaptive")
        if mapping is None:
            base_seconds+=time.monotonic()-tick;continue
        ordered=y[list(mapping)].copy();wid=len(accepted);files=write(ordered,pair,item,wid,method,"original")
        base_seconds+=time.monotonic()-tick
        if not files:continue
        accepted.append(dict(item,window=wid,identity=method));original+=files
        tick=time.monotonic()
        result,details=harmonic.refine(x,ordered,pair,turns,l/SR,profiles)
        frames+=details["refinedFrames"]
        newfiles=[]
        if details["refinedFrames"]>0:
            refine_steps+=1
            verified,newmethod=identify(model,result,activity,labels,pair,enroll,ordered=True)
            # Keep the original if re-verification is weaker or contradicts
            # source identity, rather than losing an existing good stream.
            if verified is not None and (method=="short-residual" or newmethod=="two-sided"):
                newfiles=write(result,pair,item,wid,newmethod,"harmonic")
                if newfiles:changed+=1
        if not newfiles:fallback+=1;newfiles=files
        enhanced+=newfiles;added+=time.monotonic()-tick
    print("HARMONIC126_PLAN",json.dumps(dict(case=case,family=family,**stats,accepted=len(accepted),profiled=len(profiles),changed=changed,refinedFrames=frames,attemptedRefine=refine_steps,fallback=fallback,baseSourceSeconds=base_seconds,harmonicExtraSeconds=added)),flush=True)
    return original,enhanced,accepted,base_seconds,added

def candidate(case,fmt,audio,ref,model,sep):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);t=time.monotonic()
        raw,draft_model,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw["diarization"];draft=raw["draft"];cond=raw["conditioned"]
        base=fused(draft,cond,turns);primary,_=assign(draft,turns,[])
        btime=time.monotonic()-t
        print("HARMONIC126_BASE",json.dumps(dict(case=case,metrics=overlap_metrics(ref,base,turns),seconds=btime,speed=length/btime)),flush=True)
        prepared=prep(model,audio,turns,primary)
        views={"native":dict(family="native",seconds=0.,words=cond,turns=turns,cores=[(0.,length)])}
        failed=[]
        for family in ("adaptive","tasnet"):
            try:
                original,enhanced,windows,bt,extra=sources(case,family,model,sep,audio,turns,primary,temp,prepared)
                cores=[(w["coreStart"]/SR,w["coreEnd"]/SR) for w in windows]
                for name,items,stage in ((family,original,bt),(family+"-harmonic",enhanced,bt+extra)):
                    tick=time.monotonic()
                    read,_=core.packed_read(draft_model,items,temp)
                    retained=core.retain(read,windows,turns);readcost=time.monotonic()-tick
                    views[name]=dict(family=family,seconds=stage+readcost,words=retained,turns=turns,cores=cores)
                    for mode in ("additive","anchored"):
                        t=time.monotonic();out,alternatives,stats=local_merge(base,retained,turns,cores,mode=="anchored")
                        elapsed=btime+stage+readcost+time.monotonic()-t
                        print("HARMONIC126_RESULT",json.dumps(dict(case=case,variant=name+"-"+mode,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=length/elapsed,rawWords=len(read),retained=len(retained),fusion=stats)),flush=True)
            except Exception as e:failed.append(family);print("HARMONIC126_FAILURE",case,family,type(e).__name__,str(e)[:400],flush=True)
        e=make(case,ref,base,turns,views,btime,length)
        try:
            emit(e);print("HARMONIC126_CEILING",json.dumps(dict(case=case,**ceiling(e,list(views)),views=list(views),failed=failed)),flush=True)
        except Exception as e:failed.append("evidence");print("HARMONIC126_EVIDENCE_FAILURE",case,type(e).__name__,str(e)[:400],flush=True)
        return not failed

if __name__=="__main__":
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);model=core.embedding_model(folder)
        import onnxruntime as ort
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        sep=ort.InferenceSession(str(core.get_model(folder,"tasnet")),opts,providers=["CPUExecutionProvider"])
        failed=0
        for name,prepare_case in cases:
            try:
                ref=prepare_case()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                if not candidate(name,fmt,audio,ref,model,sep):failed+=1
            except Exception as e:failed+=1;print("HARMONIC126_CASE_FAILURE",name,type(e).__name__,str(e)[:500],flush=True)
        if failed:raise SystemExit(f"{failed} incomplete benchmark cases")
