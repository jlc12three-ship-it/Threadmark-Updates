"""Recheck fast fallback with the released acceptance policy and exact encode reuse."""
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
if case.startswith('clean'):
    ref=None;loc='en_us';n=1;test_set(loc,185,skip=85 if case=='clean' else 155)
else:
    ref=prepare({'hard':'ES2011a','third':'ES2007a','easy':'ES2004a','holdout':'ES2008a','dominant':'ES2004a'}[case],DIR,'dominant' if case=='dominant' else 'balanced');loc='meeting';n=0
ready()
args=dict(loc=loc,lang='en',n=n,model='rapid',flags=('--detail','efficient'))
old_doc,old=run('11.7 Rapid',**args)
p=APP/'engine/rapid_backend.py';s=p.read_text(encoding='utf8')
# Independent candidate only; preserve the standard decoder if not accepted.
where='    def alternate(self,samples,language,*,allow_native=True,**opts):'
new='''    def fast_gap(self,samples,language,hotwords):
        if language!="en" or not 0<len(samples)<=30*RATE:return None
        import os
        if os.getenv("THREADMARK_DETAIL")!="efficient" or os.getenv("THREADMARK_CPU_MODE")=="quiet":return None
        model=self._whisper()
        if model is None:return None
        try:
            from faster_whisper import BatchedInferencePipeline
            seconds=len(samples)/RATE
            items,_=BatchedInferencePipeline(model).transcribe(samples,language=language,task="transcribe",
                clip_timestamps=[{"start":0,"end":seconds}],vad_filter=False,batch_size=1,
                word_timestamps=True,temperature=0.,condition_on_previous_text=False,
                beam_size=3,without_timestamps=True,hotwords=hotwords or None)
            items=list(items)
            self.fast_gap_attempts=getattr(self,"fast_gap_attempts",0)+1
            if not items or any(not t.words or t.compression_ratio>2.4 or t.avg_logprob< -1 or
                t.no_speech_prob>.6 or any(not 0<=w.start<=w.end<=seconds+.1 or
                w.end-w.start>3.5 for w in t.words) for t in items):return None
            return [dict(text=w.word,start=round(w.start,3),end=round(w.end,3),probability=round(float(w.probability),3))
                for t in items for w in t.words]
        except (RuntimeError,ValueError,MemoryError,TypeError,AttributeError,OSError):
            return None

'''
assert s.count(where)==1;s=s.replace(where,new+where)
# Cache exactly equal CPU features for the immediate standard retry.
line='                        self.fallback=WhisperModel(str(folder),device="cpu",compute_type="int8",'
assert s.count(line)==1;s=s.replace(line,'''                        from inference import decoder_type
                        from speech_language import current
                        fallback_type=decoder_type(WhisperModel,"turbo") if current()=="en" else WhisperModel
                        self.fallback=fallback_type(str(folder),device="cpu",compute_type="int8",''')
start=s.index('        try:\n            trial=self._shift',s.index('    def check_gap'))
s=s[:start]+'''        # The fast route may never replace a failed recovery: the standard
        # independent decoder still gets a chance to recover a missed word.
        old=lexical("".join(w["text"] for w in words))
        def accepted(trial):
            new=lexical("".join(w["text"] for w in trial))
            matched=sum(m.size for m in SequenceMatcher(None,old,new,autojunk=False).get_matching_blocks())
            return (len(new)>=len(old) and (not old or matched==len(old)) and
                sum(b-a for a,b in speech_gaps(trial,live))<sum(b-a for a,b in gaps)-.6)
        fast=self.fast_gap(x,current(),hotwords)
        trial=self._shift(fast,start) if fast else []
        if trial and accepted(trial):
            self.fast_gap_accepted=getattr(self,"fast_gap_accepted",0)+1
            self.fallback_windows+=1
        else:
            try:
                trial=self._shift(self.alternate(x,current(),hotwords=hotwords or None),start)
            except (AlignmentError,RuntimeError,MemoryError,ValueError,OSError):
                return words
            if not accepted(trial):return words
        for w in trial:w["check_text"]=True
        return trial
'''
p.write_text(s,encoding='utf8')
q=APP/'engine/run.py';r=q.read_text(encoding='utf8');key='"fallback_windows","gap_checks"'
assert r.count(key)==1
q.write_text(r.replace(key,key+',"fast_gap_attempts","fast_gap_accepted"'),encoding='utf8')
new_doc,new=run('guarded fixed clip plus exact encoder reuse',**args)
result=dict(case=case,old=old,new=new,exact=old_doc['segments']==new_doc['segments'])
if ref:result['speaker']=[matched_score(x,ref) for x in (old_doc,new_doc)]
print('GUARD118',json.dumps(result),flush=True)
assert new['words']>=.95*old['words'] and new['wer']<=old['wer']+1
