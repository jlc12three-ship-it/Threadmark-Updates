"""Research-only 4-second MossFormer2 ONNX overlap-add adapter.

Pin the exact publicly documented conversion, no remote code, no persistence
of separated speech. The heavily overlapping windows keep order through
acoustic continuity, not voice names or transcript inference.
"""
from pathlib import Path
import numpy as np
import time,urllib.request,hashlib,shutil
RATE=16000
WIDTH=64000
PATH='mossformer2_ss_16k.onnx'
URL='https://huggingface.co/mhavo/mossformer2-ss-16k-onnx/resolve/main/'+PATH
HASH='54f956bd96736b6f8713d6d31599c31f12cfe591875768088cbe893193f7f1b6'
SIZE=245120037

def provision(folder):
    folder.mkdir(exist_ok=True)
    dest=folder/PATH
    for wait in (0,4,10):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(URL,timeout=100) as r,dest.open('wb') as f:
                shutil.copyfileobj(r,f)
            break
        except OSError:
            if wait==10:raise
    assert dest.stat().st_size==SIZE
    with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==HASH
    return dest

def load(path):
    import sys
    sys.path.insert(0,str(Path.cwd()/"runtime/overlap"))
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    model=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    assert len(model.get_inputs())==1 and len(model.get_outputs())==1
    return model

def fit(mixture,signals):
    # Orient and fit independent source gains while preserving the relative
    # loudness supported by the actual mixture. Never amplify a near zero.
    x=mixture.astype('f8')
    y=signals.astype('f8')
    scales=np.linalg.lstsq(y.T,x,rcond=1e-4)[0]
    if not np.isfinite(scales).all() or np.any(np.abs(scales)>1e5):
        raise ValueError("Cannot fit source gains")
    return y*scales[:,None]

def align(previous, current):
    # The exact two output permutations, scored by normalised waveform
    # agreement in the shared original audio. Avoid absolute track ordering.
    p=previous-np.mean(previous,axis=1,keepdims=True)
    c=current-np.mean(current,axis=1,keepdims=True)
    norm=np.linalg.norm(p,axis=1)[:,None]*np.linalg.norm(c,axis=1)[None,:]
    score=np.where(norm>1e-8,np.abs(p@c.T)/np.maximum(norm,1e-8),0)
    same=score[0,0]+score[1,1]
    swap=score[0,1]+score[1,0]
    if max(same,swap)<.18 or abs(same-swap)<.10:
        raise ValueError("Insufficient overlap continuity")
    return np.array([1,0]) if swap>same else np.array([0,1])

def separate(model,audio):
    if not (RATE<=len(audio)<=12*RATE and np.isfinite(audio).all()):
        raise ValueError("Invalid separation range")
    x=np.asarray(audio,dtype='f4')
    n=len(x)
    if n<=WIDTH:
        left=(WIDTH-n)//2
        clip=np.pad(x,(left,WIDTH-n-left))
        raw=np.asarray(model.run(None,{model.get_inputs()[0].name:clip[None,:]})[0])
        raw=raw.reshape(2,WIDTH)
        return fit(clip,raw)[:,left:left+n].astype('f4')
    points=list(range(0,n-WIDTH+1,40000))
    if points[-1]!=n-WIDTH:points.append(n-WIDTH)
    acc=np.zeros((2,n),dtype='f8');weight=np.zeros(n)
    prev=None
    end=0
    for start in points:
        clip=x[start:start+WIDTH]
        raw=np.asarray(model.run(None,{model.get_inputs()[0].name:clip[None,:]})[0]).reshape(2,WIDTH)
        if not np.isfinite(raw).all():raise ValueError("Invalid model signal")
        out=fit(clip,raw)
        if prev is not None:
            shared=end-start
            order=align(prev[:,-shared:],out[:,:shared])
            out=out[order]
        # Weighted crossfades through all common support, with an exact
        # endpoint for the first and last excerpt. No track length change.
        win=np.ones(WIDTH)
        if prev is not None:win[:shared]=np.linspace(.01,1.,shared)
        next_start=points[points.index(start)+1] if start!=points[-1] else n
        if next_start<start+WIDTH:
            overlap=start+WIDTH-next_start
            win[-overlap:]*=np.linspace(1.,.01,overlap)
        acc[:,start:start+WIDTH]+=out*win
        weight[start:start+WIDTH]+=win
        prev=out;end=start+WIDTH
    return (acc/np.maximum(weight,1e-8)).astype('f4')


if __name__=="__main__":
    import sys
    path=Path(sys.argv[1])
    n=int(sys.argv[2])
    audio=np.frombuffer(sys.stdin.buffer.read(4*n+4),dtype='<f4')
    assert len(audio)==n
    result=separate(load(path),audio)
    sys.stdout.buffer.write(result.astype('<f4',copy=False).tobytes())
