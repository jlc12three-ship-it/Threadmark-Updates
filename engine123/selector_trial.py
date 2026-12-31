"""Cold native coverage hybrid and cross-validated learned lexical selector."""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import tokens
from meeting_fixed import prepare
from fusion import doc
from lattice import lattice,key
from speaker_path import assign
from eval_score import score
from selector import proposals,training_labels,fit,select
import numpy as np,maptask
def acquire(fmt,ref):
    folder=APP/"models/ultra121";draft=APP/"models"/("ultra-draft-u8" if fmt=="unsigned" else "ultra-draft-lab")
    cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine123/hybrid/target/release/threadmark-hybrid-risk-lab.exe";tick=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("<f4")/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        pcm=Path(d)/"pcm";out=Path(d)/"out.json";pcm.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",pcm,out,"0.35","coverage"],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-300:])
        raw=json.loads(out.read_text())
    elapsed=time.monotonic()-tick
    assert tokens(raw["draftText"]) and tokens(" ".join(x["text"] for x in raw["draft"]))==tokens(raw["draftText"])
    assert raw["decodeSeconds"]<=length*.35+.001
    turns=raw["diarization"];d=raw["draft"];c=raw["conditioned"]
    if not any(key(w) for w in c):raise ValueError("empty conditioned observations")
    tick=time.monotonic();primary,props=proposals(d,c,turns);feature_time=time.monotonic()-tick
    tick=time.monotonic();base,_,_=lattice(d,c,turns,False);base,_=assign(base,turns,c);base_time=time.monotonic()-tick
    labels=training_labels(ref,primary,props)
    return dict(ref=ref,primary=primary,props=props,labels=labels,turns=turns,conditioned=c,nativeTime=elapsed,featureTime=feature_time,baseTime=base_time,baseScore=score(ref,doc(base,turns)),draftScore=score(ref,doc(primary,turns)),length=length)
def evaluate(cases):
    for name,case in cases.items():
        variants=[]
        for mode in ("leave-meeting-out","leave-family-out"):
            train=[v for k,v in cases.items() if k!=name and (mode=="leave-meeting-out" or k.split("-")[0]!=name.split("-")[0])]
            x=[p["features"] for v in train for p in v["props"]];y=[i for v in train for i in v["labels"]]
            try:model=fit(x,y)
            except ValueError as e:
                variants.append(dict(mode=mode,error=str(e),training=len(x),positive=sum(y)));continue
            for threshold in (.65,.80,.90):
                t=time.monotonic();result,selected,alt=select(case["primary"],case["props"],model,case["turns"],case["conditioned"],threshold)
                elapsed=case["nativeTime"]+case["featureTime"]+time.monotonic()-t
                ids={id(v["prop"]) for v in selected};accepted=[label for p,label in zip(case["props"],case["labels"]) if id(p) in ids]
                variants.append(dict(mode=mode,threshold=threshold,score=score(case["ref"],doc(result,case["turns"])),
                    seconds=round(elapsed,3),speed=round(case["length"]/elapsed,3),training=len(x),positive=sum(y),
                    accepted=len(selected),acceptedLabelPositive=sum(accepted),alternatives=len(alt)))
        print("SELECTOR123",json.dumps(dict(case=name,scope="development-only grouped cross-validation; probabilities not calibrated, no production queue or heldout",
            nativeSeconds=case["nativeTime"],featureSeconds=case["featureTime"],baselineSpeed=case["length"]/(case["nativeTime"]+case["baseTime"]),
            base=case["baseScore"],draft=case["draftScore"],proposals=len(case["props"]),positive=sum(case["labels"]),variants=variants)),flush=True)
if __name__=="__main__":
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130),("ES2002a",600),("ES2005a",600),("ES2006a",600))]
    cases.extend(("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV)
    collected={};failed=0
    for name,prep in cases:
        try:
            collected[name]=acquire(os.environ["TM_INT_FORMAT"],prep())
            print("SELECTOR123_ACQUIRED",name,len(collected[name]["props"]),sum(collected[name]["labels"]),flush=True)
        except Exception as e:failed+=1;print("SELECTOR123_FAILURE",name,type(e).__name__,str(e)[:250],flush=True)
    evaluate(collected)
    if failed:raise SystemExit(f"{failed} development cases failed")
