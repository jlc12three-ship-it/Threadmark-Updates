"""One first-pass draft and one targeted conditioned decoder model load.
Replace duplicated broad 20%-budget verification + packed recovery by a
single direct packed retrieval. Benchmark against the historical same-run
native .20 route. No user/corpus labels used for route selection.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120','engine119','engine118','engine114','prior/speech')]+[str(APP/'engine'),str(APP)]
import numpy as np
from vox_trial import native_pipeline,SR
from rawpair124 import fused
from speaker_path import assign
from precondition134 import decode
import packed_target_plan as packing
from local_overlap_fusion import local_merge,overlap
from lattice import key,mid,word_support
from overlap_metrics124 import overlap_metrics
from evidence124 import make,emit

def guarded(primary,reads,turns,cores):
    # Local additive recovery first. Where the primary assigned the wrong
    # co-active identity, permit a unique exact native token observation
    # from the target-conditioned stream to correct it. Never alter a
    # clear exclusive word or resolve a same-token double-speaker echo.
    out,_,stats=local_merge(primary,reads,turns,cores,False)
    for i,w in enumerate(out):
        if w.get('speaker') is None or not overlap(w,turns):continue
        if not any(a<=mid(w)<b for a,b in cores):continue
        if not any(key(p)==key(w) and p['start']==w['start'] and p['end']==w['end'] for p in primary):continue
        matches=[r for r in reads if key(r)==key(w) and abs(mid(r)-mid(w))<=.24 and overlap(r,turns)]
        who={r['speaker'] for r in matches}
        if len(who)!=1 or w['speaker'] in who:continue
        target=next(iter(who))
        support=word_support(w,turns)
        if support.get(target,0.)<.72 or support.get(w['speaker'],0.)-support.get(target,0.)>.20:continue
        # Context: if another real lexical target read confirms the old
        # label near this word, don't force a contradictory switch.
        if any(r['speaker']==w['speaker'] and key(r)==key(w) and abs(mid(r)-mid(w))<=.40 for r in reads):continue
        # Require another nearby target-confirmed primary anchor or two
        # distinct target words around the candidate. No one-token identity
        # change if the target voice cannot be independently corroborated.
        anchors=[p for p in primary if p.get('speaker')==target and .08<abs(mid(p)-mid(w))<=1.1 and any(r['speaker']==target and key(r)==key(p) and abs(mid(r)-mid(p))<=.32 for r in reads)]
        if not anchors:continue
        out[i]=dict(w,speaker=target);stats['identityGuarded']=stats.get('identityGuarded',0)+1
    return sorted(out,key=lambda w:(w['start'],w['end'])),stats

def trial(name,fmt,audio,ref):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);t=time.monotonic();raw,_,_=native_pipeline(fmt,audio,temp,.20)
        base=fused(raw['draft'],raw['conditioned'],raw['diarization']);base_t=time.monotonic()-t
        t=time.monotonic();fast,_,_=native_pipeline(fmt,audio,temp,0.)
        turns=fast['diarization'];primary,_=assign(fast['draft'],turns,[]);draft_t=time.monotonic()-t
        t=time.monotonic();p,planstats=packing.plan(audio,turns,primary,.45);plan_t=time.monotonic()-t
        cores=[(a/SR,b/SR) for q in p['packs'] for piece in q['pieces'] for a,b in piece['cores']]
        r=decode(fmt,audio,p,temp);cost=draft_t+plan_t+r['seconds']
        reads=r['words'];results=[('native20',base,raw['diarization'],base_t,{}),('draft-only',primary,turns,draft_t,{})]
        for kind in ('local','guarded','global'):
            t=time.monotonic()
            if kind=='local':hyp,_,stats=local_merge(primary,reads,turns,cores,False)
            elif kind=='guarded':hyp,stats=guarded(primary,reads,turns,cores)
            else:hyp=fused(fast['draft'],reads,turns);stats={}
            results.append((kind,hyp,turns,cost+time.monotonic()-t,stats))
    for kind,hyp,activity,elapsed,stats in results:
        print('SINGLEPASS138_RESULT',json.dumps(dict(case=name,variant=kind,metrics=overlap_metrics(ref,hyp,activity),seconds=elapsed,speed=length/elapsed,fusion=stats,plan=planstats,decodedSeconds=r['decodedSeconds'],packModelLoadSeconds=r.get('loaded'),nativeModelSeconds=raw.get('seconds'),draftOnlySeconds=draft_t,detectedSpeakers=fast.get('detectedSpeakers'))),flush=True)
    # The base for this evidence is the actual draft-only candidate.
    emit(make(name,ref,primary,turns,{'native':dict(family='native',seconds=0.,words=[],turns=turns,cores=[]),'singlepass':dict(family='packed',seconds=plan_t+r['seconds'],words=reads,turns=turns,cores=cores)},draft_t,length))

def test():
    t=[dict(start=0.,end=3.,speaker=0),dict(start=1.,end=2.,speaker=1)]
    base=[dict(text='before',start=.1,end=.4,speaker=0),dict(text='hello',start=1.20,end=1.4,speaker=0)]
    reads=[dict(text='yes',start=1.2,end=1.4,speaker=1)]
    out,st=guarded(base,reads,t,[(1.,2.)]);assert base[0] in out and len(out)==3
    print('SINGLEPASS138_TESTS_PASS',flush=True)
if __name__=='__main__':
    test()
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ['QA_CASE'];fmt=os.environ['TM_INT_FORMAT']
    cases=[]
    if family in ('ami','all'):cases += [('AMI-'+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (('ES2004a',780),('ES2011a',730),('ES2009a',1130))]
    if family in ('maptask','all'):cases += [('MapTask-'+c[0],lambda c=c:maptask.prepare(c,DIR,APP/'models'/'fixture-lab')) for c in maptask.DEV]
    assert cases
    failed=0
    for name,prepare_case in cases:
        try:
            ref=prepare_case()
            with wave.open(str(DIR/'meeting.wav'),'rb') as f:
                assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
            trial(name,fmt,audio,ref)
        except Exception as e:
            failed+=1;print('SINGLEPASS138_FAILURE',name,type(e).__name__,str(e)[:500],flush=True)
            import traceback;traceback.print_exc()
    if failed:raise SystemExit(f'{failed} incomplete benchmark cases')
