"""English only: actual overlap separation + independent local ASR corroboration.
Never accesses stereo references for candidate inference. No queue/release claim.
"""
from pathlib import Path
import sys,os,math,hashlib,time,wave,json,tempfile
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine118")]
import numpy as np,onnxruntime as ort,onnx_asr
import maptask,zipformer
from nano_engine import REPO,model_assets,native_words,seam,tokens
from separator_engine import get_model,activity,select,assign as source_identity,infer,SR,N
from diar_trial import model as diar_model,native
from fusion import doc,speaker
from lattice import lattice,key,mid
from speaker_path import assign
from eval_score import score
def opts(n):
    s=ort.SessionOptions();s.intra_op_num_threads=n;s.inter_op_num_threads=1;return s
def load_nano(path):
    return onnx_asr.load_model(REPO,path=path,quantization="int8",providers=["CPUExecutionProvider"],
        sess_options=opts(2),decoder_config={"sess_options":opts(1)}).with_timestamps()
def mix_read(model,audio):
    windows=[];left=0
    while left<len(audio):
        right=min(len(audio),left+24*SR)
        result=model.recognize(audio[left:right],sample_rate=SR,language="en",verbatim=True)
        words=native_words(result,left/SR,(right-left)/SR)
        windows.append((left/SR,right/SR,words))
        if right==len(audio):break
        left=right-3*SR
    return seam(windows)[0]
def confirmed(word,readings):
    lex=key(word)
    return bool(lex) and sum(tuple(tokens(text))==lex and abs(t-word["start"])<=.45 for text,t in readings)==1
def candidate(audio,fixture,temp,nano_path,diar_path,tas_path,zip_path,ref):
    tick=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=pool.submit(native,fixture,diar_path,temp)
        model=load_nano(nano_path);draft=mix_read(model,audio)
        raw,_=future.result()
    if not any(key(w) for w in draft):raise ValueError("empty native lexical draft")
    turns=next(x["segments"] for x in raw["variants"] if x["name"]=="default")
    ids=sorted({x["speaker"] for x in turns})
    plain=[dict(w,speaker=speaker(w,turns)) for w in draft]
    primary,stats=assign(plain,turns,[])
    base_sec=time.monotonic()-tick
    overlaps=[];plan={};assigned=0;unconfirmed=0;failures=0;reads=0
    if len(ids)==2:
        mask=activity(turns,len(audio),ids);windows,plan=select(mask)
        if windows:
            session=ort.InferenceSession(str(tas_path),opts(2),providers=["CPUExecutionProvider"])
            verifier=None
            for a,b in windows:
                try:
                    x=audio[a:b];m=mask[:,a:b]
                    separated=infer(session,x,"tasnet");mapping=source_identity(separated,m)
                    if mapping is None:continue
                    assigned+=1
                    if verifier is None:verifier=zipformer.load(zip_path,threads=2)
                    for k,src_idx in enumerate(mapping):
                        source=separated[src_idx]
                        if np.max(np.abs(source))<.0001:continue
                        # Gain only to improve inference dynamic range, no
                        # timing or semantic change, no isolated ref input.
                        gain=min(10.,.5/max(.001,float(np.max(np.abs(source)))))
                        level=(source*gain).astype(np.float32)
                        result=model.recognize(level,sample_rate=SR,language="en",verbatim=True)
                        words=native_words(result,0.,len(level)/SR)
                        other=zipformer.readings(verifier,level);reads+=1
                        for w in words:
                            l=max(0,int(w["start"]*SR));r=min(len(level),int(math.ceil(w["end"]*SR)))
                            if r<=l or not key(w):continue
                            co=m[:,l:r].sum(axis=0)==2
                            if co.sum()<min(.03*SR,.2*(r-l)) or m[k,l:r].mean()<.60:continue
                            if not confirmed(w,other):unconfirmed+=1;continue
                            overlaps.append(dict(w,start=w["start"]+a/SR,end=w["end"]+a/SR,speaker=ids[k]))
                except Exception:failures+=1
    if overlaps:
        fused,alternatives,info=lattice(draft,overlaps,turns,False)
        output,pathstats=assign(fused,turns,overlaps)
    else:output=primary;alternatives=[];info={};pathstats=stats
    elapsed=time.monotonic()-tick;length=len(audio)/SR
    result=score(ref,doc(output,turns));before=score(ref,doc(primary,turns))
    return dict(base=before,final=result,baseSeconds=round(base_sec,3),baseSpeed=round(length/base_sec,3),
        seconds=round(elapsed,3),speed=round(length/elapsed,3),recoverySeconds=round(elapsed-base_sec,3),
        plan=plan,assignedWindows=assigned,sourceReads=reads,confirmedWords=len(overlaps),
        unconfirmedWords=unconfirmed,windowFailures=failures,alternativesRetained=len(alternatives),fusion=info,speakerPath=pathstats)
with tempfile.TemporaryDirectory() as td:
    temp=Path(td);nano_path=model_assets(temp/"nano");diar_path=diar_model(temp/"diar");tas_path=get_model(temp,"tasnet");zip_path=zipformer.prepare(temp)
    os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",ORT_DISABLE_TELEMETRY="1")
    ort.disable_telemetry_events()
    for case in maptask.DEV:
        name=case[0];dest=temp/"fixture";ref=maptask.prepare(case,dest,temp/"cache")
        with wave.open(str(dest/"meeting.wav"),"rb") as f:audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
        try:
            result=candidate(audio,dest/"meeting.wav",temp,nano_path,diar_path,tas_path,zip_path,ref)
            print("SEP_ASR123",json.dumps(dict(case=name,**result,scope="isolated cold native timed Nano + diarization + bounded waveform separation + two acoustic reads, no queue")),flush=True)
        except Exception as e:print("SEP_ASR123_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
