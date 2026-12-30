from pathlib import Path
import sys,os,time,json
ROOT=Path(__file__).resolve().parent
APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP),str(ROOT.parent/'prior/speech'),str(ROOT)]
from refine_trial import pair,mix,quality
from overlap_review import tracks,voice_hints,ReviewError,separate_many
from advanced_separator import provision,load,separate
import voice_runtime
import numpy as np
def examine(model,locale,kind,mixture,reference=None):
    started=time.monotonic()
    original=separate_many([mixture])[0]
    basic=time.monotonic()-started
    started=time.monotonic()
    try:
        candidate=separate(model,mixture)
    except (ValueError,RuntimeError,MemoryError) as e:
        print('ADV_SEP_UNAVAILABLE',locale,kind,type(e).__name__,flush=True)
        return
    advanced=time.monotonic()-started
    metrics={}
    for label,output in [('old',original),('new',candidate)]:
        okay=False
        try:
            signal,spans=tracks(mixture,output)
            voice_hints({'cache':APP/'models'},signal,spans)
            okay=True
        except ReviewError:signal=output
        metrics[label]=dict(accepted=okay,si=None if reference is None else [round(float(v),3) for v in quality(reference,signal)])
    print('ADV_SEP',json.dumps(dict(locale=locale,kind=kind,seconds=round(len(mixture)/16000,2),baselineTime=round(basic,2),
        candidateTime=round(advanced,2),metrics=metrics)),flush=True)
if __name__=='__main__':
    model=load(provision((APP.parent.parent/'advanced-separator').resolve()))
    for locale in (['en_us','it_it'] if os.getenv('QA_CASE')=='en' else ['sk_sk','es_419']):
        voices=pair(locale)
        for ratio,offset,short in [(1.,.9,False),(.4,1.5,True),(.65,2.,False)]:
            mixture,reference=mix(voices,ratio,offset,short)
            with voice_runtime.session():examine(model,locale,'short' if short else str(ratio),mixture,reference)
        for voice in voices:
            single=np.pad(voice,(8000,max(0,8*16000-len(voice)-8000)))
            with voice_runtime.session():examine(model,locale,'single',single)
