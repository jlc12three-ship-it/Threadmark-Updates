"""Compare actual 11.7 to fixed-clip independent Turbo fallback on English."""
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
from rapid_qa import ready
from fixtures import test_set,DIR
from measure import run
from meeting_fast import prepare
from meeting_compare import matched_score
case=os.environ['QA_CASE']
if case=='clean':
    ref=None;loc='en_us';n=1
    test_set(loc,185,skip=85)
else:
    ref=prepare({'hard':'ES2011a','third':'ES2007a','easy':'ES2004a'}[case],DIR,'balanced');loc='meeting';n=0
ready()
args=dict(loc=loc,lang='en',n=n,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.7 Rapid',**args)
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
needle='''            segments,_=model.transcribe(samples,language=language,task="transcribe",
                word_timestamps=True,temperature=0.,condition_on_previous_text=False,
                beam_size=3,hotwords=opts.get("hotwords"))'''
replace='''            segments=None
            if opts.get("gap_fast") and language=="en" and len(samples)<=30*RATE:
                # Fixed, single audio window: one encoder pass and real
                # model word alignment. A failed/repeated/silent reading
                # falls through to the original independent decoder.
                try:
                    from faster_whisper import BatchedInferencePipeline
                    seconds=len(samples)/RATE
                    pipe=BatchedInferencePipeline(model)
                    items,_=pipe.transcribe(samples,language=language,task="transcribe",
                        clip_timestamps=[{"start":0,"end":seconds}],vad_filter=False,
                        batch_size=1,word_timestamps=True,temperature=0.,
                        condition_on_previous_text=False,beam_size=3,without_timestamps=True,
                        hotwords=opts.get("hotwords"))
                    items=list(items)
                    if items and all(t.words and t.compression_ratio<=2.4 and
                        t.avg_logprob>=-1 and t.no_speech_prob<=.6 and
                        t.words[-1].end<=seconds+.1 and all(0<=w.start<=w.end<=seconds+.1
                        and w.end-w.start<=3.5 for w in t.words) for t in items):
                        segments=items
                        self.fixed_gap_hits=getattr(self,"fixed_gap_hits",0)+1
                except (RuntimeError,ValueError,MemoryError,TypeError,AttributeError):
                    pass
            if segments is None:
                segments,_=model.transcribe(samples,language=language,task="transcribe",
                    word_timestamps=True,temperature=0.,condition_on_previous_text=False,
                    beam_size=3,hotwords=opts.get("hotwords"))'''
assert s.count(needle)==1
entry='self.alternate(x,current(),hotwords=hotwords or None)'
assert s.count(entry)==1
p.write_text(s.replace(needle,replace).replace(entry,'self.alternate(x,current(),hotwords=hotwords or None,gap_fast=True)'),encoding='utf8')
q=APP/'engine/run.py';r=q.read_text(encoding='utf8');key='"fallback_windows","gap_checks"'
assert r.count(key)==1
q.write_text(r.replace(key,key+',"fixed_gap_hits"'),encoding='utf8')
new_doc,new=run('fixed clip independent Turbo gap',**args)
result=dict(case=case,old=old,new=new,exact=old_doc['segments']==new_doc['segments'])
if ref:result['speaker']=[matched_score(x,ref) for x in (old_doc,new_doc)]
print('SPEED118',json.dumps(result),flush=True)
assert new['words']>=.9*old['words'] and new['wer']<=old['wer']+1
