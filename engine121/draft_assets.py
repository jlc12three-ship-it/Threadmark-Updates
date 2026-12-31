"""Download immutable compact Ultra model bytes; no inference."""
from pathlib import Path
import os,json,urllib.request,hashlib,sys,time,shutil

def fetch(url,target):
    for pause in (0,3,8):
        time.sleep(pause)
        try:
            with urllib.request.urlopen(url,timeout=180) as r,target.open("wb") as f:shutil.copyfileobj(r,f)
            return
        except OSError:
            target.unlink(missing_ok=True)
            if pause==8:raise

REPO="damgoe/parakeet-ultra-onnx-int8"
# Immutable expected digests from conversion's model card; verify even if
# repository HEAD changes. No code from the model repository is executed.
FILES={"encoder-model.int8.onnx":(613755857,"8c90ee35914460976acbde4ab501e06629bc9232eb79fdb15c9c21eca21e1194"),
       "decoder_joint-model.int8.onnx":(18199501,"35e51d8f3fef4013d6b655af5d39fce3e20c1fc13af3304297c2902601b9f8f3"),
       "vocab.txt":(93939,"d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d")}
def models(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}?blobs=true",timeout=60) as r:revision=json.load(r)["sha"]
    assert len(revision)==40
    for name,(size,sha) in FILES.items():
        f=folder/name
        def good(p):
            if not p.exists() or p.stat().st_size!=size:return False
            with p.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==sha
        if not good(f):
            tmp=f.with_suffix(f.suffix+".partial");fetch(f"https://huggingface.co/{REPO}/resolve/{revision}/{name}",tmp)
            assert good(tmp),name;tmp.replace(f)
        print("DRAFT121_MODEL",revision,name,size,sha,flush=True)
    return folder

if __name__=="__main__":models(Path(sys.argv[1]))
