"""Paired real mixed-mono recording-local mask research.
Synthetic supervision comes from exclusive native speaker signal only.
Independent source identity checked before native word recovery.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
from vox_trial import native_pipeline,SR,enrollment
import overlap124 as core
import rawpair124 as rawpair
import pairlearn131 as pairlearn
import adaptive_overlap as adaptive
from short_residual import residual_identity
from local_overlap_fusion import local_merge
from event_lattice130 import recover
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit,ceiling

def select_source(model,y,m,labels,pair,vectors):
    mapping,sim=core.identity(model,y,m,labels,pair,vectors)
    flag="two-sided"
    if mapping is None:
        r=residual_identity(y,m,labels,pair,sim)
        if r is None:return None,None
        mapping,_=r;flag="short-residual"
    # Both recording-local algorithms have known target order. Reject
    # contradictory independent identity instead of relabeling guesses.
    if tuple(mapping)!=(0,1):return None,None
    return y,flag

def candidate(case,fmt,audio,ref,embed):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        raw,draft_model,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw["diarization"];draft=raw["draft"];cond=raw["conditioned"]
        base=rawpair.fused(draft,cond,turns);btime=time.monotonic()-tick
        print("PAIRLEARN131_BASE",json.dumps(dict(case=case,metrics=overlap_metrics(ref,base,turns),seconds=btime,speed=length/btime)),flush=True)
        tick=time.monotonic()
        labels,m,seed=enrollment(audio,turns,draft)
        vectors=core.anchors(embed,audio,labels,m,seed)
        common=time.monotonic()-tick
        tick=time.monotonic();learned,diagnostic=pairlearn.train(audio,turns);train_seconds=time.monotonic()-tick
        tick=time.monotonic();nmf,noise=adaptive.train(audio,turns);nmf_seconds=time.monotonic()-tick
        valid={p for p in learned if all(w in vectors and w in nmf for w in p)}
        selected,plan=core.plan(labels,m,len(audio),vectors,.38,allowed_pairs=valid)
        print("PAIRLEARN131_PLAN",json.dumps(dict(case=case,trainedPairs=len(learned),bothMethodsPairs=len(valid),trainingSeconds=train_seconds,nmfSeconds=nmf_seconds,validation=diagnostic,**plan)),flush=True)
        views={"native":dict(family="native",seconds=0.,words=cond,turns=turns,cores=[(0.,length)])}
        if not selected:return
        for mode,model_seconds in (("adaptive",nmf_seconds),("pairlearn",train_seconds)):
            tick=time.monotonic();items=[];windows=[];rejected=0
            for i,q in enumerate(selected):
                l,r=q["start"],q["end"];pair=q["pair"];x=audio[l:r]
                y=adaptive.separate(x,pair,turns,l/SR,nmf,noise) if mode=="adaptive" else pairlearn.separate(x,pair,turns,l/SR,learned)
                if y is None or not np.isfinite(y).all():rejected+=1;continue
                y,margin=select_source(embed,y,core.sample_mask(m,l,r),labels,pair,vectors)
                if y is None:rejected+=1;continue
                paths=[]
                for j,who in enumerate(pair):
                    src=y[j].copy();peak=float(np.max(np.abs(src)))
                    if peak<1e-5:paths=[];break
                    src*=min(8.,.5/peak);path=temp/f"{mode}-{i}-{j}.pcm";src.tofile(path)
                    paths.append(dict(path=path,start=l/SR,end=r/SR,speaker=who,margin=margin,window=i))
                if not paths:rejected+=1;continue
                items+=paths;windows.append(dict(q,window=i,identity=margin))
            reads,_=core.packed_read(draft_model,items,temp)
            kept=core.retain(reads,windows,turns)
            extra=common+model_seconds+time.monotonic()-tick
            cores=[(w["coreStart"]/SR,w["coreEnd"]/SR) for w in windows]
            views[mode]=dict(family=mode,seconds=extra,words=kept,turns=turns,cores=cores)
            for policy in ("local","event-gap"):
                tick=time.monotonic()
                if policy=="local":out,_,stats=local_merge(base,kept,turns,cores,True)
                else:out,stats=recover(base,turns,{"native":views["native"],mode:views[mode]},"gap")
                elapsed=btime+extra+time.monotonic()-tick
                print("PAIRLEARN131_RESULT",json.dumps(dict(case=case,variant=mode+"-"+policy,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=length/elapsed,accepted=len(windows),rejected=rejected,rawWords=len(reads),retained=len(kept),fusion=stats)),flush=True)
        try:
            e=make(case,ref,base,turns,views,btime,length);emit(e)
            print("PAIRLEARN131_CEILING",json.dumps(dict(case=case,**ceiling(e,list(views)))),flush=True)
        except Exception as e:print("PAIRLEARN131_EVIDENCE_FAILURE",case,type(e).__name__,str(e)[:250],flush=True);raise

if __name__=="__main__":
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        model=core.embedding_model(Path(d));failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                candidate(name,fmt,audio,ref,model)
            except Exception as e:failed+=1;print("PAIRLEARN131_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
        if failed:raise SystemExit(f"{failed} incomplete pairlearn cases")
