"""Share one baseline per real development conversation across experiments."""
from pathlib import Path
import os,sys,time,wave,tempfile
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
import precondition134 as pre
import dilation136 as dil
import supervised_ack137 as ack
import overlap124 as core
from vox_trial import native_pipeline,SR
from rawpair124 import fused
from fixtures import DIR
from meeting_fixed import prepare
import maptask
if __name__=='__main__':
    pre.test();dil.test();ack.test()
    fmt=os.environ['TM_INT_FORMAT'];model_dir=tempfile.TemporaryDirectory();model=core.embedding_model(Path(model_dir.name))
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]
    cases += [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    stored=[];failed=0
    for name,prepare_case in cases:
        try:
            ref=prepare_case()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            with tempfile.TemporaryDirectory() as d:
                t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,Path(d),.20)
                base=fused(raw['draft'],raw['conditioned'],raw['diarization']);prepared=(raw,base,time.monotonic()-t)
            stored.append((name,audio,ref,prepared))
        except Exception as e:
            failed+=1;print('COMBINED136_BASE_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
            import traceback;traceback.print_exc()
            continue
        for label,fn,args in [('precondition',pre.trial,(name,fmt,audio,ref,model,prepared)),('dilation',dil.trial,(name,fmt,audio,ref,prepared))]:
            print('COMBINED136_SECTION',name,label,flush=True)
            try:fn(*args)
            except Exception as e:
                failed+=1;print('COMBINED136_VARIANT_FAILURE',name,label,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
    folds=[(name,ack.training_examples(audio,ref)) for name,audio,ref,_ in stored]
    if len(folds)==6:
        for name,audio,ref,prepared in stored:
            try:ack.run(name,audio,ref,prepared,model,[(n,x) for n,x in folds if n!=name])
            except Exception as e:
                failed+=1;print('COMBINED136_SUPERVISED_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
                import traceback;traceback.print_exc()
    else:failed+=1;print('COMBINED136: six complete development cases required for disjoint fitting',flush=True)
    if failed:raise SystemExit(f'{failed} incomplete results')
