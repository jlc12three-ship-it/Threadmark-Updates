"""Isolated production adapter for the 22.1 staggered research route.
No fixture labels, references or scoring are involved in recognition.
"""
from pathlib import Path
import os, sys, json, hashlib, shutil, subprocess, tempfile, time
from contextlib import redirect_stdout
PACK=Path(__file__).resolve().parent
PROGRESS=sys.stdout
VERSION='22.1-preview'
for name in ('runtime','engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech'):
    sys.path.insert(0,str(PACK/name))
if os.environ.get('TM_DESKTOP_ENGINE'):sys.path.append(os.environ['TM_DESKTOP_ENGINE'])
# Preserve the research module precedence (the latest module wins).
sys.path[:0]=[str(PACK/n) for n in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]

def notice(kind,value,message):
    print(json.dumps(dict(previewStage=kind,progress=value,stage=message)),file=PROGRESS,flush=True)

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def checked(folder):
    try:
        d=json.loads((folder/'ready.json').read_text())
        if d['version']!=VERSION or d['format'] not in ('signed','unsigned') or not d['files']:return False
        for item in d['files']:
            target=folder/item[0]
            if not target.resolve().is_relative_to(folder.resolve()) or not target.is_file() or target.is_symlink():return False
            if target.stat().st_size!=item[1] or digest(target)!=item[2]:return False
        actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p.name!='ready.json'}
        return actual=={i[0] for i in d['files']}
    except (OSError,KeyError,TypeError,ValueError):return False

def download(url,dest,size,sha):
    import urllib.request
    dest.parent.mkdir(parents=True,exist_ok=True)
    n=0;h=hashlib.sha256()
    with urllib.request.urlopen(url,timeout=180) as r,dest.open('xb') as f:
        while chunk:=r.read(1024*1024):
            n+=len(chunk)
            if n>size:raise ValueError('Unexpected model size')
            h.update(chunk);f.write(chunk)
        f.flush();os.fsync(f.fileno())
    if n!=size or h.hexdigest()!=sha:raise ValueError('Model integrity failed')

def prepare(cache):
    from quantize_ultra import prepare as original,quantize
    from draft_assets import models
    # This is an opt-in download: models (including originals used to
    # quantize) remain in the user's local application cache only.
    cache.mkdir(parents=True,exist_ok=True)
    active=cache/'verified-221'
    if checked(active):return active
    if shutil.disk_usage(cache).free<10*1024**3:raise ValueError('Preview needs 10 GB free for its first model preparation')
    with tempfile.TemporaryDirectory(dir=cache,prefix='.prepare-221-') as temp:
        stage=Path(temp)/'models-ready';stage.mkdir();assets=stage/'models/ultra121';draft=stage/'models/ultra-draft-lab'
        notice('assets',4,'Downloading verified English overlap models (several GB)')
        src=original(assets)
        notice('quantize',12,'Preparing compact local models · first use only')
        quantize(src,assets/'ultra-int8');shutil.rmtree(src)
        models(draft)
        cpu=PACK/'cpucheck.exe'
        fmt='signed' if subprocess.check_output([str(cpu)],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=10).strip()==b'true' else 'unsigned'
        if fmt=='unsigned':
            import gc
            from u8_recode import model_dir,convert
            model_dir(draft,stage/'models/ultra-draft-u8');shutil.rmtree(draft);gc.collect()
            q=assets/'ultra-int8';u=assets/'ultra-u8';u.mkdir()
            if convert(q/'encoder-model.onnx',u/'encoder-model.onnx')['convertedMatMulInteger']<=0:raise ValueError('Incomplete unsigned conversion')
            for n in ('decoder_joint-model.onnx','vocab.txt'):shutil.copyfile(q/n,u/n)
            shutil.rmtree(q)
        notice('assets',19,'Downloading targeted overlap and speaker verification models')
        download('https://huggingface.co/winds-ai/Pandemonium-gguf/resolve/main/Pandemonium-Q8_0.gguf',stage/'models/pand/Pandemonium-Q8_0.gguf',750181408,'740c18be99f60950ee88c09eaa18c1262cf0cd4768e94ee89e4a4146fd361f2f')
        from pair_trial176 import MODELS
        repo,rev,name,size,sha=MODELS['noisy'];modeldir=stage/'models/verify'
        download(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',modeldir/'noisy.onnx',size,sha)
        from overlap124 import embedding_model
        model=embedding_model(modeldir);del model
        files=[]
        for p in sorted(stage.rglob('*')):
            if p.is_file():files.append([p.relative_to(stage).as_posix(),p.stat().st_size,digest(p)])
        (stage/'ready.json').write_text(json.dumps(dict(version=VERSION,format=fmt,files=files)),encoding='utf8')
        if not checked(stage):raise ValueError('Model preparation could not be verified')
        held=None
        if active.exists():
            import uuid
            held=cache/('held-221-'+uuid.uuid4().hex);active.rename(held)
        try:stage.rename(active)
        except OSError:
            if held is not None and not active.exists():held.rename(active)
            raise
        if held is not None:shutil.rmtree(held,ignore_errors=True)
    return active

def recognise(cache,pcm,out):
    import numpy as np
    active=cache/'verified-221'
    if not checked(active):
        # Separate quantisation address space releases several GB of working
        # memory before native speech models are loaded.
        subprocess.run([sys.executable,'-B','-u',__file__,str(cache),'--prepare'],check=True,stdout=PROGRESS,stderr=sys.stderr,timeout=7200,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if not checked(active):raise ValueError('Missing verified preview model cache')
    size=pcm.stat().st_size
    if size%4 or not 15*16000*4<=size<=180*16000*4:raise ValueError('Recording outside preview limit')
    audio=np.fromfile(pcm,dtype='<f4')
    if not np.isfinite(audio).all():raise ValueError('Invalid audio')
    fmt=json.loads((active/'ready.json').read_text())['format']
    os.chdir(active)
    os.environ['TM_PREVIEW_MODEL_ROOT']=str(active/'models')
    # Fixed development calibration, deliberately independent of case names.
    calibration=json.loads((PACK/'frozen-calibration.json').read_text())
    from draft_reads211 import DraftQueue
    from preview_route import recognise_staggered
    notice('recognise',24,'Experimental overlap engine · recognising speech and voices')
    with tempfile.TemporaryDirectory(dir=pcm.parent) as tmp:
        folder=Path(tmp);q=DraftQueue(fmt,folder,True)
        try:
            words,turns,detail=recognise_staggered(q,fmt,audio,calibration['speaker'],calibration['sequence'],active/'models/verify',folder,notice)
        finally:q.close()
    # Only essential transcript data is returned; no raw acoustic posterior,
    # model output dumps, test references or speaker embeddings persisted.
    clean=lambda w:dict(text=str(w['text']),start=float(w['start']),end=float(w['end']),speaker=None if w.get('speaker') is None else int(w['speaker']))
    payload=dict(engine=VERSION,words=[clean(w) for w in words],turns=[dict(start=float(t['start']),end=float(t['end']),speaker=int(t['speaker'])) for t in turns])
    out.write_text(json.dumps(payload,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        cache=Path(sys.argv[1]).resolve()
        if len(sys.argv)==3 and sys.argv[2]=='--prepare':prepare(cache)
        else:recognise(cache/'overlap-221',Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
