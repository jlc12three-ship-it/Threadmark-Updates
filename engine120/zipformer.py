"""Small English conversational verifier; pinned model and verified assets."""
import hashlib,json,urllib.request
from specialist import fetch
REPO="k2-fsa/sherpa-onnx-zipformer-gigaspeech-2023-12-12"
REV="8164232911662ed97dd6e5a7ce88085af494a265"
FILES=("encoder-epoch-30-avg-1.int8.onnx","decoder-epoch-30-avg-1.onnx","joiner-epoch-30-avg-1.int8.onnx","tokens.txt")
def prepare(cache):
    folder=cache/"zipformer-lab";folder.mkdir(exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    assets={row["rfilename"]:row for row in meta["siblings"]}
    for name in FILES:
        row=assets[name];dest=folder/name;size=row.get("size");assert type(size)==int and 0<size<150_000_000
        def good(f):
            if not f.exists() or f.stat().st_size!=size:return False
            if row.get("lfs"):
                with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==row["lfs"]["sha256"]
            return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+f.read_bytes()).hexdigest()==row["blobId"]
        if not good(dest):
            t=dest.with_suffix(dest.suffix+".partial");fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",t);assert good(t),name;t.replace(dest)
        print("ZIPFORMER_FILE",name,size,flush=True)
    return folder

def load(folder,search="greedy_search",threads=2):
    import sherpa_onnx
    a,b,c,d=[str(folder/f) for f in FILES]
    return sherpa_onnx.OfflineRecognizer.from_transducer(encoder=a,decoder=b,joiner=c,tokens=d,feature_dim=80,
        decoding_method=search,max_active_paths=4,num_threads=threads,provider="cpu",model_type="zipformer")

def readings(rec,audio,offset=0):
    """Preserve the native lexical onset only; no fabricated word ends."""
    import re
    import numpy as np
    stream=rec.create_stream();stream.accept_waveform(16000,np.asarray(audio,dtype="f4"));rec.decode_stream(stream)
    r=stream.result;tok=list(r.tokens);times=list(r.timestamps)
    assert len(tok)==len(times)
    text="".join(t.replace("▁"," ") for t in tok)
    assert re.findall(r"[^\W_]+",text.casefold())==re.findall(r"[^\W_]+",r.text.casefold())
    index=[i for i,t in enumerate(tok) for _ in t.replace("▁"," ")]
    out=[]
    for m in re.finditer(r"\S+",text):
        t=float(times[index[m.start()]])+offset
        if not np.isfinite(t) or not offset-.05<=t<=offset+len(audio)/16000+.3:raise ValueError("invalid onset")
        out.append((m.group(),t))
    return out
