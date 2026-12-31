"""Experimental weight-only dynamic INT8, preserve original model and speaker gates.
Offline artifact stays on disposable runner; do NOT bundle or publish model.
"""
from pathlib import Path
import sys,urllib.request,shutil,hashlib,json,os,time
REPO="altunenes/parakeet-rs";REV="c0b45070b59cbd8f7a17ed623c6c51486a899d1c"
FILES=["multitalker-parakeet-ultra/"+n for n in ("encoder-model.onnx","encoder-model.onnx.data","decoder_joint-model.onnx","vocab.txt")]+["nemotron-3-diarization/nemotron3_diar_v3.onnx"]
def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    assets={i["rfilename"]:i for i in meta["siblings"]}
    for name in FILES:
        row=assets[name];dest=folder/name;dest.parent.mkdir(exist_ok=True)
        size=row["size"];assert 0<size<3_000_000_000
        def good(f):
            if not f.exists() or f.stat().st_size!=size:return False
            if row.get("lfs"):
                with f.open("rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()==row["lfs"]["sha256"]
            return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+f.read_bytes()).hexdigest()==row["blobId"]
        if not good(dest):
            temp=dest.with_suffix(dest.suffix+".partial")
            for pause in (0,3,8):
                time.sleep(pause)
                try:
                    with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",timeout=180) as r,temp.open("wb") as f:shutil.copyfileobj(r,f)
                    if not good(temp):raise OSError("model hash mismatch")
                    temp.replace(dest);break
                except OSError:
                    temp.unlink(missing_ok=True)
                    if pause==8:raise
        print("ULTRA121_FILE",name,size,flush=True)
    return folder/"multitalker-parakeet-ultra"
def quantize(source,dest):
    import onnx
    import onnxruntime
    from onnxruntime.quantization import quantize_dynamic,QuantType
    dest.mkdir(exist_ok=True)
    print("ULTRA121_QUANT_VERSION",onnx.__version__,onnxruntime.__version__,flush=True)
    # Avoid optimizing the entire >2GB graph at once. Constant-weight MatMul
    # only; attention scores, positional inputs and speaker masks stay FP32.
    start=time.monotonic()
    quantize_dynamic(str(source/"encoder-model.onnx"),str(dest/"encoder-model.onnx"),
                     op_types_to_quantize=["MatMul"],weight_type=QuantType.QInt8,
                     per_channel=True,use_external_data_format=True,
                     extra_options={"MatMulConstBOnly":True})
    print("ULTRA121_QUANT_SECONDS",round(time.monotonic()-start,3),flush=True)
    for name in ("decoder_joint-model.onnx","vocab.txt"):
        shutil.copyfile(source/name,dest/name)
    model=onnx.load_model(str(dest/"encoder-model.onnx"),load_external_data=False)
    from collections import Counter
    ops=Counter(n.op_type for n in model.graph.node)
    if ops["MatMulInteger"]==0:raise RuntimeError("no integer matrix multiplication")
    print("ULTRA121_QUANT_GRAPH",json.dumps(dict(operators=dict(ops),bytes=sum(p.stat().st_size for p in dest.iterdir()))),flush=True)
if __name__=="__main__":
    folder=Path(sys.argv[1]).resolve()
    src=prepare(folder);quantize(src,folder/"ultra-int8")
