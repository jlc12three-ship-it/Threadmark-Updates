"""Research-only comparison of verified Ultra ONNX exports, same native runtime.
Existing draft, alternate UINT8 encoder/INT8 decoder, and alternate UINT8
encoder/FP32 decoder. No model distribution, no other language evaluation.
"""
from pathlib import Path
import os,sys,urllib.request,json,hashlib,shutil,wave,time,tempfile,subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine118")]
from draft_assets import models,fetch
from u8_recode import model_dir
import numpy as np
from meeting_fixed import prepare
from fusion import doc
from lattice import key
from eval_score import score
import maptask
ALT="marcosremar2/parakeet-ultra-onnx"
REV="273a0a876ef9fe98434a246aaeaee8951f5e0025"
SRC="Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx"
SRC_REV="3b80a92"
def snapshot(repo,rev,files,folder):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=60) as r:meta=json.load(r)
    exact=meta["sha"];assert len(exact)==40 and exact.startswith(rev)
    rows={x["rfilename"]:x for x in meta["siblings"]}
    folder.mkdir(parents=True,exist_ok=True)
    for name,target in files:
        row=rows[name];size=row["size"];assert 0<size<1_000_000_000
        path=folder/target
        fetch(f"https://huggingface.co/{repo}/resolve/{exact}/{name}",path)
        assert path.stat().st_size==size
        if row.get("lfs"):
            with path.open("rb") as f:hash=hashlib.file_digest(f,"sha256").hexdigest()
            assert hash==row["lfs"]["sha256"]
        else:
            raw=path.read_bytes();assert hashlib.sha1(b"blob "+str(size).encode()+b"\0"+raw).hexdigest()==row["blobId"]
            hash=hashlib.sha256(raw).hexdigest()
        print("PRECISION123_ASSET",repo,exact,name,size,hash,flush=True)
def prepare_models(folder,old_cpu):
    base=models(folder/"baseline")
    if old_cpu:base=model_dir(base,folder/"baseline-u8")
    alt=folder/"alternate"
    snapshot(ALT,REV,[(n,n) for n in ("encoder-model.int8.onnx","decoder_joint-model.int8.onnx","vocab.txt")],alt)
    # The exact numerical source tokenizer must match before comparing outputs.
    assert hashlib.sha256((alt/"vocab.txt").read_bytes()).hexdigest()==hashlib.sha256((base/"vocab.txt").read_bytes()).hexdigest(),"tokenizer differs"
    # FP32 joint decoder only: same alternate encoder, same source export.
    # Keep the filename layout used by the native loader. If it loads a
    # different format, fail rather than claiming mixed precision.
    fp=folder/"alternate-fp32joint";fp.mkdir(exist_ok=True)
    snapshot(SRC,SRC_REV,[("fp32/decoder_joint-model.onnx","decoder_joint-model.onnx"),("fp32/decoder_joint-model.onnx.data","decoder_joint-model.onnx.data")],fp)
    # The decoder export is an external-data graph (~72 MB weights).
    import onnx
    g=onnx.load_model(str(fp/"decoder_joint-model.onnx"),load_external_data=False)
    locations={next((a.value for a in t.external_data if a.key=="location"),"") for t in g.graph.initializer if t.data_location==onnx.TensorProto.EXTERNAL}
    assert locations=={"decoder_joint-model.onnx.data"},locations
    assert not any(n.op_type in ("MatMulInteger","MatMulNBits","QLinearMatMul") for n in g.graph.node), "decoder unexpectedly quantized"
    for n in ("encoder-model.int8.onnx","vocab.txt"):
        # Hard-link unchanged weights on the disposable NTFS workspace.
        os.link(alt/n,fp/n)
    return {"existing":base,"alternate-int8":alt,"alternate-fp32joint":fp}
def read(model,audio,temp,tag):
    tick=time.monotonic();path=temp/"in.pcm";audio.astype("<f4").tofile(path);out=temp/"out.json"
    exe=ROOT/"engine123/hybrid/target/release/voice_reads.exe"
    p=subprocess.run([exe,model,out,path],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
    if p.returncode:raise RuntimeError(p.stderr.decode("utf8","replace")[-350:])
    elapsed=time.monotonic()-tick;raw=json.loads(out.read_text());r=raw["results"][0]
    assert key(dict(text=r["text"])),"empty transcript is not a performance result"
    assert sum(len(key(w)) for w in r["words"])==len(key(dict(text=r["text"])))
    duration=len(audio)/16000
    assert all(0<=w["start"]<=w["end"]<=duration+.5 for w in r["words"])
    words=[dict(w,speaker=None) for w in r["words"]]
    return words,dict(seconds=elapsed,speed=duration/elapsed,modelLoad=raw["modelLoadSeconds"],decodeSeconds=r["seconds"])
if __name__=="__main__":
    family=os.environ["QA_CASE"];old=os.environ["TM_INT_FORMAT"]=="unsigned"
    cases=[("ES2004a",780,120),("ES2011a",730,120),("ES2009a",1130,120)] if family=="ami" else maptask.DEV
    failures=0
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);formats=prepare_models(root/"models",old)
        for i,case in enumerate(cases):
            name,start,length=case
            try:
                with tempfile.TemporaryDirectory(dir=root) as td:
                    temp=Path(td);ref=prepare(name,temp,start,length) if family=="ami" else maptask.prepare(case,temp,root/"cache")
                    with wave.open(str(temp/"meeting.wav"),"rb") as f:
                        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
                        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
                    trials=[]
                    order=list(formats)
                    order=order[i%len(order):]+order[:i%len(order)]
                    for tag in order:
                        try:
                            words,timing=read(formats[tag],audio,temp,tag)
                            # No speaker attribution in this diagnostic; lexical WER only.
                            s=score(ref,doc(words,[]))
                            trials.append(dict(format=tag,wer=s["wer"],edits=s["edits"],editTypes=s["editTypes"],reference=s["reference"],**timing))
                        except Exception as e:failures+=1;trials.append(dict(format=tag,error=str(e)[:400]))
                    print("PRECISION123",json.dumps(dict(case=name,scope="cold recognition-only native timed words, mixed microphone audio, no diarization/desktop queue",trials=trials)),flush=True)
            except Exception as e:failures+=1;print("PRECISION123_FAILURE",name,type(e).__name__,str(e)[:350],flush=True)
    if failures:raise SystemExit(f"{failures} research trials failed")
