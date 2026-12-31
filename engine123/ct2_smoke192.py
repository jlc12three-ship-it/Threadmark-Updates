"""Isolated public model load/encode/decode/alignment smoke. No corpus,
no user audio, no model inference claim on real conversations."""
from pathlib import Path
import os,sys,time,json,hashlib,urllib.request,subprocess, tempfile,wave
import numpy as np
REPO='Systran/faster-distil-whisper-small.en';REV='b46fcbdc6c69706cd31b435afb8920cede6b9de4'
MODEL_SHA='1187de3982cdcf962a2fb8f797e429fb4651b875b18fe9ce50b58b52fc9072b7'
FILES=('model.bin','config.json','tokenizer.json','preprocessor_config.json','vocabulary.json')
def provision_whisper(folder):
    folder.mkdir()
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r:meta=json.load(r)
    assert meta['sha']==REV
    entries={a['rfilename']:a for a in meta['siblings']}
    for name in FILES:
        row=entries[name];n=int(row['size'])
        assert 0<n<=350_000_000 if name=='model.bin' else 0<n<=5_000_000
        expected=row.get('lfs',{}).get('sha256')
        if name=='model.bin':assert expected==MODEL_SHA
        h=hashlib.sha256() if expected else hashlib.sha1()
        if not expected:
            expected=row['blobId'];assert len(expected)==40
            h.update(f'blob {n}\0'.encode())
        got=0
        with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}',timeout=180) as r,(folder/name).open('wb') as f:
            while chunk:=r.read(1024*1024):
                got+=len(chunk)
                if got>n:raise ValueError('unexpected model file size')
                h.update(chunk);f.write(chunk)
        assert got==n and h.hexdigest()==expected
        print('ALT183_MODEL_VERIFIED',name,n,flush=True)

def child(folder,pcm,compute,threads):
    import ctranslate2
    from faster_whisper import WhisperModel
    print('CT2_STAGE_IMPORT',flush=True)
    model=WhisperModel(str(folder),device='cpu',compute_type=compute,cpu_threads=int(threads),num_workers=1,local_files_only=True)
    print('CT2_STAGE_LOAD',flush=True)
    x=np.fromfile(pcm,dtype='<f4')
    from faster_whisper.audio import pad_or_trim
    features=pad_or_trim(model.feature_extractor(x))
    z=model.encode(features)
    print('CT2_STAGE_ENCODE',flush=True)
    segments,_=model.transcribe(x,language='en',beam_size=1,best_of=1,temperature=0.,condition_on_previous_text=False,word_timestamps=True,vad_filter=False,without_timestamps=False,compression_ratio_threshold=None,log_prob_threshold=None,no_speech_threshold=None)
    count=0
    for seg in segments:
        count+=len(seg.words or [])
        for w in seg.words or []:
            assert np.isfinite([w.start,w.end,w.probability]).all()
    print('CT2_STAGE_INFERENCE',flush=True)
    print('CT2_SMOKE_WORD_COUNT',count,flush=True)
    # No text or audio emitted.
def matrix(folder,source,revision):
    import ctranslate2
    print('CT2_RUNTIME',revision,ctranslate2.__version__,sorted(ctranslate2.get_supported_compute_types('cpu')),flush=True)
    with wave.open(str(source),'rb') as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,16000,2)
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    assert 16000<=len(x)<=30*16000
    pcm=folder.parent/'smoke.pcm';x.tofile(pcm)
    # Bounded smoke only, isolate native crashes. No unsafe thread or
    # library collision workarounds. Official supported compute/backend flags.
    modes=[('int8-default','int8',4,{}),('int8-single','int8',1,{}),('fp32','float32',2,{}),('int8-unpacked','int8',2,{'CT2_PACKED_GEMM':'0'}),('int8-onednn','int8',2,{'CT2_USE_MKL':'0','CT2_PACKED_GEMM':'0'})]
    if revision=='new':modes=modes[:3]
    for name,compute,threads,overrides in modes:
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2');env.update(overrides)
        t=time.monotonic()
        try:
            proc=subprocess.run([sys.executable,'-X','faulthandler',__file__,'child',str(folder),str(pcm),compute,str(threads)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf8',errors='replace',timeout=180,env=env)
            stages=[s for s in proc.stdout.splitlines() if s in ('CT2_STAGE_IMPORT','CT2_STAGE_LOAD','CT2_STAGE_ENCODE','CT2_STAGE_INFERENCE')]
            count=[s for s in proc.stdout.splitlines() if s.startswith('CT2_SMOKE_WORD_COUNT ')]
            flags=[v for v in ('access violation','Illegal instruction','Fatal Python error','OMP: Error','MemoryError','ImportError','RuntimeError') if v.lower() in proc.stderr.lower()]
            print('CT2_SMOKE_RESULT',json.dumps(dict(revision=revision,mode=name,exitCode=proc.returncode,stages=stages,wordCount=int(count[-1].split()[-1]) if count else None,flags=flags,seconds=time.monotonic()-t)),flush=True)
        except subprocess.TimeoutExpired:print('CT2_SMOKE_RESULT',json.dumps(dict(revision=revision,mode=name,timeout=True,seconds=time.monotonic()-t)),flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='provision':provision_whisper(Path(sys.argv[2]))
    elif mode=='child':child(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])
    elif mode=='matrix':matrix(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
    else:raise SystemExit('unknown mode')
