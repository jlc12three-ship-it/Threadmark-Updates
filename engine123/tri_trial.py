"""Same-hardware three-acoustic-view comparison on dev conversations.
Reference only enters score and optimistic coverage after processing.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
from fixtures import DIR
from measure import run,tokens
from meeting_fixed import prepare
from fusion import doc,speaker
from lattice import lattice
from speaker_path import assign
from consensus import reconcile,optimistic_coverage
from eval_score import score
from nano_engine import REPO,model_assets,native_words,seam
import numpy as np,maptask,onnxruntime as ort,onnx_asr
def chronological(d):
    words=[]
    for s in d["segments"]:
        for w in s["words"]:words.append(dict(start=w["start"],end=w["end"],text=w["text"],speaker=s["speaker"],words=[w]))
    words.sort(key=lambda w:(w["start"],w["speaker"]))
    return dict(segments=words,evidence=d.get("evidence",{}))
def opts(n):
    s=ort.SessionOptions();s.intra_op_num_threads=n;s.inter_op_num_threads=1;return s
def nano_read(path,audio):
    model=onnx_asr.load_model(REPO,path=path,quantization="int8",providers=["CPUExecutionProvider"],
        sess_options=opts(2),decoder_config={"sess_options":opts(1)}).with_timestamps()
    windows=[];left=0
    while left<len(audio):
        right=min(len(audio),left+24*16000)
        r=model.recognize(audio[left:right],sample_rate=16000,language="en",verbatim=True)
        w=native_words(r,left/16000,(right-left)/16000);windows.append((left/16000,right/16000,w))
        if right==len(audio):break
        left=right-3*16000
    return seam(windows)[0]
def candidate(fmt,ref,nano_path):
    folder=APP/"models/ultra121";draft=APP/"models"/("ultra-draft-u8" if fmt=="unsigned" else "ultra-draft-lab")
    cond=folder/("ultra-u8" if fmt=="unsigned" else "ultra-int8")
    exe=ROOT/"engine123/hybrid/target/release/threadmark-hybrid-risk-lab.exe"
    tick=time.monotonic()
    with wave.open(str(DIR/"meeting.wav"),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
    length=len(audio)/16000
    with tempfile.TemporaryDirectory() as d:
        rawp=Path(d)/"pcm";out=Path(d)/"out.json";rawp.write_bytes(audio.tobytes())
        p=subprocess.run([exe,draft,cond,folder/"nemotron-3-diarization/nemotron3_diar_v3.onnx",rawp,out,"0.35"],
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        if p.returncode:raise RuntimeError("native runtime "+str(p.returncode)+" "+p.stderr.decode("utf8","replace")[-450:])
        raw=json.loads(out.read_text())
    native_time=time.monotonic()-tick
    a=raw["draft"];c=raw["conditioned"];turns=raw["diarization"]
    assert tokens(raw["draftText"]) and tokens(" ".join(w["text"] for w in a))==tokens(raw["draftText"])
    assert raw["decodeSeconds"]<=length*.35+.001
    t=time.monotonic();b=nano_read(nano_path,audio);nano_time=time.monotonic()-t
    if not tokens(" ".join(w["text"] for w in b)):raise ValueError("independent recognizer returned empty speech")
    assert all(0<=w["start"]<=w["end"]<=length+.5 for w in a+b+c)
    base_time=time.monotonic()-tick
    variants=[]
    def eval_variant(label,method,uses_b=True):
        begin=time.monotonic();words,meta=method();extra=time.monotonic()-begin
        metrics=score(ref,doc(words,turns))
        elapsed=(base_time if uses_b else native_time)+extra
        return dict(variant=label,score=metrics,seconds=round(elapsed,3),speed=round(length/elapsed,3),fusionSeconds=round(extra,3),stats=meta)
    def primary(x):
        p,meta=assign([dict(w,speaker=speaker(w,turns)) for w in x],turns,c)
        return p,meta
    def blend(x):
        if any(tokens(w["text"]) for w in c):
            y,alt,meta=lattice(x,c,turns,False)
            out,path=assign(y,turns,c);return out,meta|dict(path=path)
        return primary(x)
    variants.append(eval_variant("draftPath",lambda:primary(a),False))
    variants.append(eval_variant("draftLattice",lambda:blend(a),False))
    variants.append(eval_variant("nanoPath",lambda:primary(b)))
    variants.append(eval_variant("nanoLattice",lambda:blend(b)))
    for mode in ("confirmed","residual","confidence"):
        def method():
            out,alt,meta=reconcile(a,b,c,turns,mode)
            return out,meta
        variants.append(eval_variant("tri-"+mode,method))
    oracle={name:optimistic_coverage(ref,views) for name,views in (("draft",[a]),("nano",[b]),("draft+conditioned",[a,c]),("draft+nano",[a,b]),("all",[a,b,c]))}
    lp=[w["minLogprob"] for w in b if isinstance(w.get("minLogprob"),(int,float))]
    return dict(format=fmt,nativeSeconds=round(native_time,3),nanoSeconds=round(nano_time,3),combinedSeconds=round(base_time,3),
        combinedSpeed=round(length/base_time,3),budget=raw["budget"],decodeSeconds=raw["decodeSeconds"],
        verificationFailure=bool(raw["decodeSeconds"]>0 and not tokens(" ".join(w["text"] for w in c))),
        independentConfidence=dict(wordsWithNativeLogprob=len(lp),words=len(b),medianLogprob=float(np.median(lp)) if lp else None),
        variants=variants,optimisticCoverage=oracle)
# Official baseline provision uses its own embedded runtime (not system deps).
subprocess.run([APP/"runtime/python.exe","-B","-X","utf8",ROOT/"engine123/prepare_baseline.py"],cwd=APP,check=True,timeout=900)
with tempfile.TemporaryDirectory() as td:
    nano_path=model_assets(Path(td)/"nano");os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",ORT_DISABLE_TELEMETRY="1")
    ort.disable_telemetry_events()
    if os.environ["QA_CASE"]=="ami":
        cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))]
    else:cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    for name,prep in cases:
        ref=prep();baseline,base=run("12.0",loc="meeting",lang="en",n=0,model="rapid",flags=("--detail","efficient"))
        try:result=candidate(os.environ["TM_INT_FORMAT"],ref,nano_path)
        except Exception as e:result=dict(error=str(e)[:500])
        print("TRI123",json.dumps(dict(case=name,baseline=base,baselineScore=score(ref,chronological(baseline)),
            candidate=result,scope="cold sequential native bounded hybrid + independent timed Nano + reconciliation, no production queue")),flush=True)
