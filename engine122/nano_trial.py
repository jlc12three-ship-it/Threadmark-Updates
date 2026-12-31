"""Independent English recognition-only candidate; no deployment or user audio.
All model data pinned and hash-verified before local inference.
"""
from pathlib import Path
import sys,os,json,time,wave,tempfile,urllib.request,hashlib,re
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine121","engine120","engine118")]
from meeting_fixed import prepare
from draft_assets import fetch
import numpy as np,maptask
REPO="istupakov/cohere-transcribe-2.0-nano-onnx"
REV="6ce832f4e483165db459b89e41fddb5fa764778f"
FILES=("alignment.json","config.json","vocab.txt","encoder-model.int8.onnx","decoder-model.int8.onnx")
def model_assets(folder):
    folder.mkdir(exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    entries={x["rfilename"]:x for x in meta["siblings"]}
    for name in FILES:
        item=entries[name];dest=folder/name;size=item["size"];assert 0<size<600_000_000
        fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",dest)
        assert dest.stat().st_size==size
        if item.get("lfs"):
            with dest.open("rb") as h:assert hashlib.file_digest(h,"sha256").hexdigest()==item["lfs"]["sha256"]
        else:assert hashlib.sha1(b"blob "+str(size).encode()+b"\0"+dest.read_bytes()).hexdigest()==item["blobId"]
        print("NANO122_ASSET",name,size,flush=True)
    return folder
def tokens(s):return re.findall(r"[^\W_]+",s.casefold())
def edits(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(row[j]+1,q[-1]+1,row[j-1]+int(x!=y)))
        row=q
    return row[-1]
def native_words(result,offset,length):
    if result.timestamps is None or result.end_timestamps is None or result.tokens is None:
        raise ValueError("missing native timestamps")
    if not len(result.tokens)==len(result.timestamps)==len(result.end_timestamps):raise ValueError("timestamp cardinality")
    groups=[]
    for token,a,b in zip(result.tokens,result.timestamps,result.end_timestamps):
        if a is None or b is None:
            if tokens(token):raise ValueError("untimed lexical token")
            continue
        a,b=float(a),float(b)
        if not 0<=a<=b<=length+.25:raise ValueError("native word time outside audio")
        if groups and abs(groups[-1][0]-a)<.0001 and abs(groups[-1][1]-b)<.0001:
            groups[-1][2]+=token
        else:groups.append([a,b,token])
    words=[dict(start=a+offset,end=b+offset,text=t.replace("▁"," ").replace("Ġ"," ").strip()) for a,b,t in groups]
    if tokens(" ".join(w["text"] for w in words))!=tokens(result.text):
        raise ValueError("native token reconstruction differs from transcription")
    return words
def seam(windows):
    out=[];pending=[];previous=None;conflicts=0
    for a,b,words in windows:
        if previous is None:pending=words
        else:
            center=(a+previous)/2;candidates=[]
            for i,x in enumerate(pending):
                if not a<=x["start"]<=previous or not tokens(x["text"]):continue
                for j,y in enumerate(words):
                    if tokens(x["text"])==tokens(y["text"]) and abs(x["start"]-y["start"])<=.42:
                        candidates.append((abs(x["start"]-center),abs(x["start"]-y["start"]),i,j))
            if candidates:
                _,__,i,j=min(candidates);out+=pending[:i];pending=words[j:]
            else:
                # Both native boundary observations retained in diagnostics;
                # center-based ownership only at conflicting window overlap.
                conflicts+=1;out += [x for x in pending if x["start"]<center];pending=[x for x in words if x["start"]>=center]
        previous=b
    return out+pending,conflicts
def run(model,audio,ref,width,load):
    tick=time.monotonic();left=0;windows=[]
    while left<len(audio):
        right=min(len(audio),left+width*16000)
        r=model.recognize(audio[left:right],sample_rate=16000,language="en",verbatim=True)
        words=native_words(r,left/16000,(right-left)/16000)
        windows.append((left/16000,right/16000,words))
        if right==len(audio):break
        left=right-3*16000
    out,conflicts=seam(windows);elapsed=time.monotonic()-tick
    hyp=tokens(" ".join(w["text"] for w in out));e=edits(ref,hyp)
    return dict(width=width,words=len(hyp),reference=len(ref),edits=e,wer=round(100*e/len(ref),2),
        failure="empty lexical transcription" if not hyp else None,seconds=round(elapsed,3),
        coldSeconds=round(elapsed+load,3),coldSpeed=round(len(audio)/16000/(elapsed+load),3),
        warmSpeed=round(len(audio)/16000/elapsed,3),seamConflicts=conflicts,
        digest=hashlib.sha256(" ".join(hyp).encode()).hexdigest()[:20])
with tempfile.TemporaryDirectory() as td:
    root=Path(td);model_path=model_assets(root/"model");dest=root/"fixture"
    os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",ORT_DISABLE_TELEMETRY="1")
    import onnxruntime as ort
    import onnx_asr
    ort.disable_telemetry_events()
    def options(n):
        s=ort.SessionOptions();s.intra_op_num_threads=n;s.inter_op_num_threads=1;return s
    tick=time.monotonic()
    model=onnx_asr.load_model(REPO,path=model_path,quantization="int8",providers=["CPUExecutionProvider"],
        sess_options=options(2),decoder_config={"sess_options":options(1)}).with_timestamps()
    load=time.monotonic()-tick
    print("NANO122_LOAD",round(load,3),flush=True)
    if os.environ["QA_CASE"]=="ami":
        cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,dest,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))]
    else:cases=[("MapTask-"+c[0],lambda c=c:maptask.prepare(c,dest,root/"cache")) for c in maptask.DEV]
    for name,prep in cases:
        try:
            rows=prep();ref=tokens(" ".join(w[2] for w in rows))
            with wave.open(str(dest/"meeting.wav"),"rb") as f:
                audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
            variants=[]
            for width in (24,32):
                try:variants.append(run(model,audio,ref,width,load))
                except Exception as e:variants.append(dict(width=width,error=str(e)[:350]))
            print("NANO122",json.dumps(dict(case=name,modelLoadSeconds=load,trials=variants,
                audioHash=hashlib.sha256(audio.tobytes()).hexdigest(),scope="recognition-only with native timestamps, no speaker recovery or queue")),flush=True)
        except Exception as e:print("NANO122_FAILURE",name,type(e).__name__,str(e)[:350],flush=True)
