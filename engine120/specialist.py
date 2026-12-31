"""Fetch an English-only TDT checkpoint for evaluation, not user distribution."""
import hashlib,json,urllib.request,shutil,time
from pathlib import Path
REPO="csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
REV="1ab9323565ddb038682214b292f588070a538ce2"
FILES=("encoder.int8.onnx","decoder.int8.onnx","joiner.int8.onnx","tokens.txt")

def fetch(url,target):
    for delay in (0,3,10):
        time.sleep(delay)
        try:
            with urllib.request.urlopen(url,timeout=180) as r,target.open("wb") as f:shutil.copyfileobj(r,f)
            return
        except OSError:
            target.unlink(missing_ok=True)
            if delay==10:raise

def prepare(cache):
    folder=cache/"rapid-v2-lab"
    folder.mkdir(exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    available={row["rfilename"]:row for row in meta["siblings"]}
    for name in FILES:
        row=available[name];dest=folder/name;size=row.get("size")
        assert type(size)==int and 0<size<1_000_000_000
        lfs=row.get("lfs")
        def verified(x):
            if not x.exists() or x.stat().st_size!=size:return False
            if lfs:
                expected=lfs.get("sha256")
                assert isinstance(expected,str) and len(expected)==64
                with x.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==expected
            expected=row.get("blobId");assert isinstance(expected,str) and len(expected)==40
            return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+x.read_bytes()).hexdigest()==expected
        if not verified(dest):
            temp=dest.with_suffix(dest.suffix+".partial")
            fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",temp)
            assert verified(temp),name
            temp.replace(dest)
        print("SPECIALIST_FILE",name,size,flush=True)
    return folder

def select(app):
    from patch import swap
    p=app/"engine/rapid_backend.py"
    swap(p,"        a,b,c,d=[str(self.path/name) for name in MODEL_FILES[:4]]",'''        from speech_language import current
        folder=self.path.parent/"rapid-v2-lab" if current()=="en" else self.path
        a,b,c,d=[str(folder/name) for name in MODEL_FILES[:4]]''')

def short_schedule(app):
    from patch import swap
    p=app/"engine/transcription_overlap.py"
    source=Path(__file__).with_name("specialist_plan.py").read_text(encoding="utf8")
    swap(p,"def pause_plan(audio,start,end,speech,activity):",source+"\n\ndef pause_plan(audio,start,end,speech,activity):")
    p=app/"engine/run.py"
    swap(p,"        schedule=pause_plan(source,0,duration,speech,activity) if native else None",'''        if native and args.language=="en" and args.speakers!=1 and args.detail=="efficient":
            from transcription_overlap import specialist_plan
            schedule=specialist_plan(0,duration,speech,activity)
        else:
            schedule=pause_plan(source,0,duration,speech,activity) if native else None''')
