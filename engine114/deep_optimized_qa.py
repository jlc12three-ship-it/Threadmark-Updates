"""Real end-to-end manual deep listening review, no stored media changes."""
from pathlib import Path
import sys,os,time,base64,io,wave,tempfile,json,shutil
import numpy as np
ROOT=Path(__file__).resolve().parent;APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech'),str(ROOT)]
from fixtures import DIR,FF,models
from deep_fixtures import pair,mix,quality
from model_cache import prepare,installed
from overlap_review import deep_sources,tracks,voice_hints,ReviewError
from rapid_install import FILES
import voice_runtime
import importlib.util
spec=importlib.util.spec_from_file_location('exact_overlay',ROOT/'overlay.py')
ov=importlib.util.module_from_spec(spec);spec.loader.exec_module(ov)
ov.apply(APP,ROOT/'deep-optimized-changes.json')
def main():
    models()
    assert prepare(APP/'models','rapid',1,lambda *_:None)['rapid']==APP/'models/rapid'
    cache=APP/'models'
    voices=pair('it_it',skip=8)
    mixture,reference=mix(voices,.65,2.,False)
    mixture=mixture[:round(6.8*16000)];reference=reference[:,:len(mixture)]
    path=DIR/'deep-review.wav'
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'))
        f.writeframes(np.rint(np.clip(mixture,-1,1)*32767).astype('<i2').tobytes())
    start=time.monotonic()
    raw=deep_sources({'cache':cache},mixture)
    assert installed(cache,'deep-separator')==cache/'deep-separator'
    with voice_runtime.session():
        signals,spans=tracks(mixture,raw)
        voice_hints({'cache':cache},signals,spans)
    score=quality(reference,signals)
    print('DEEP_ACTUAL',json.dumps(dict(si=[round(float(v),2) for v in score],seconds=round(time.monotonic()-start,2))),flush=True)
    assert min(score)>10
    # The actual saved-project API must use the new option without writing
    # either separated audio or the tentative wording back to the project.
    with tempfile.TemporaryDirectory() as d:
        os.environ.update(THREADMARK_HOME=d,FFMPEG=str(FF),HF_HUB_OFFLINE='1',
            OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
        import workspace
        lib=workspace.Library()
        try:
            opts=dict(model='rapid',language='it',speakers=0,detail='efficient',processing='balanced')
            lib.preferences(opts)
            row=lib.import_recording(path.name,opts,path.stat().st_size,lambda p:shutil.copyfile(path,p))
            for i in range(360):
                doc=lib.get(row['id'])
                if doc['status'] not in ('queued','working'):break
                time.sleep(.5)
            assert doc['status']=='ready',doc['stage']
            before=lib.get(row['id'])
            result=lib.recheck(row['id'],dict(start=0,end=6.8,rev=before['rev'],model='rapid',enhancement='deep-separate'))
            assert len(result['estimates'])==2 and lib.get(row['id'])==before
            for item in result['estimates']:
                with wave.open(io.BytesIO(base64.b64decode(item['wav'])),'rb') as f:
                    assert f.getframerate()==16000 and f.getnchannels()==1 and f.getnframes()==round(6.8*16000)
            print('PASS optimized deep workspace review, original audio and transcript unchanged',flush=True)
        finally:
            lib.stop();lib.worker.join(15)
if __name__=='__main__':main()
