"""Overlap-only time dilation for short speech events (research, not release).
Pitch-preserving time expansion gives the native conditioned decoder more
frames. Restore every recognized word to its original source clock. Fixed
bounded decoding cost; no reference-driven alignment or source selection.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,math
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from scipy.signal import correlate
import packed_target_plan as packing
from precondition134 import decode
from vox_trial import native_pipeline,SR
from rawpair124 import fused
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit

from timewarp148 import stretch,virtual_plan,restore

def trial(name,fmt,audio,ref,prepared=None):
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d)
        if prepared is None:
            t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
            turns=raw['diarization'];base=fused(raw['draft'],raw['conditioned'],turns);base_t=time.monotonic()-t
        else:
            raw,base,base_t=prepared;turns=raw['diarization']
        t=time.monotonic();p,ps=packing.plan(audio,turns,base,.30);pt=time.monotonic()-t
        # Select the same real source pieces for both routes. Reserving
        # extra guard/primer space may remove a whole pack; never score an
        # unequal target set and call it a dilation-only comparison.
        t=time.monotonic();wav,v,maps,vs=virtual_plan(audio,p);transform=time.monotonic()-t
        selected={(q['speaker'],tuple(q['source'])) for q in maps}
        old=[]
        for q in p['packs']:
            pieces=[z for z in q['pieces'] if (q['speaker'],tuple(z['window'])) in selected]
            if pieces:old.append(dict(q,pieces=pieces,reservedSamples=packing.PRIME+packing.GUARD+sum(packing.pad(z['window'][1]-z['window'][0]) for z in pieces)+packing.GUARD*(len(pieces)-1)))
        source=dict(p,packs=old)
        cores=[(a/SR,b/SR) for q in maps for a,b in q['cores']]
        original=decode(fmt,audio,source,temp)
        warped=decode(fmt,wav,v,temp) if v['packs'] else dict(words=[],seconds=0.,decodedSeconds=0.)
        tick=time.monotonic();recovered,discarded=restore(warped['words'],maps);restore_seconds=time.monotonic()-tick
        length=len(audio)/SR;views={'native':dict(family='native',seconds=0.,words=raw['conditioned'],turns=turns,cores=[(0.,length)])}
        results=[('baseline',base,base_t,{})]
        for label,words,extra,read in [('normal',original['words'],pt+original['seconds'],original),('dilated',recovered,pt+transform+warped['seconds']+restore_seconds,warped)]:
            tick=time.monotonic();out,_,stats=local_merge(base,words,turns,cores,False);dt=time.monotonic()-tick
            views[label]=dict(family='packed',seconds=extra,words=words,turns=turns,cores=cores)
            results.append((label,out,base_t+extra+dt,dict(fusion=stats,decodedSeconds=read['decodedSeconds'],words=len(words),retimeRejected=discarded if label=='dilated' else 0)))
        for label,out,sec,stats in results:
            print('DILATION136_RESULT',json.dumps(dict(case=name,variant=label,metrics=overlap_metrics(ref,out,turns),seconds=sec,speed=length/sec,plan=ps,stretch=vs,**stats)),flush=True)
        emit(make(name,ref,base,turns,views,base_t,length))
def test():
    t=np.arange(SR)/SR;x=(.1*np.sin(2*np.pi*220*t)).astype(np.float32);y=stretch(x)
    assert len(y)==20000 and np.isfinite(y).all()
    f=np.argmax(abs(np.fft.rfft(y[2000:-2000])))*SR/(len(y)-4000)
    assert abs(f-220)<5,(f,len(y))
    p=dict(turns=[[0,SR,0],[SR//3,SR//2,1]],packs=[dict(speaker=0,primer=None,pieces=[dict(window=[0,SR],cores=[[SR//3,SR//2]])],reservedSamples=SR+packing.PRIME+packing.GUARD)])
    audio=np.tile(x,12);wav,v,maps,stats=virtual_plan(audio,p,.80,.9)
    assert len(wav)==len(y) and v['packs']
    q=maps[0];l,r=q['virtual'];a,b=q['source'];f=lambda x:(l+(x-a)*(r-l)/(b-a))/SR
    got,n=restore([dict(start=f(.34*SR),end=f(.45*SR),text='yes',speaker=0)],maps)
    assert n==0 and abs(got[0]['start']-.34)<.0001 and abs(got[0]['end']-.45)<.0001
    print('DILATION136_TESTS_PASS',flush=True)
if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ['QA_CASE'];fmt=os.environ['TM_INT_FORMAT']
    cases=[('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))] if family=='ami' else [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    failed=0
    for name,prepare_case in cases:
        try:
            ref=prepare_case()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref)
        except Exception as e:
            failed+=1;print('DILATION136_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
            import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
