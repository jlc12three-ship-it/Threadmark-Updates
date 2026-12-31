"""Derive experiments from immutable 11.8 source. Preserve all other paths."""
from pathlib import Path

def replace_once(path, a, b):
    text=path.read_text(encoding='utf8')
    assert text.count(a)==1,(path,a[:70])
    path.write_text(text.replace(a,b),encoding='utf8')

def pause(app):
    p=app/'engine/transcription_overlap.py'
    replace_once(p,'def pause_plan(audio,start,end,speech,activity):','def pause_plan(audio,start,end,speech,activity,*,solo=False):')
    hook='    language=current()\n    if language not in ("en","sk") or (language=="en" and end-start<300)'
    replace_once(p,hook,'''    language=current()
    # Stay close to the original 25-second advance. Prefer only a cut
    # with meaningful verified acoustic silence and long contextual clips.
    if language=="en" and solo and 90<=end-start<300:
        return _english_clock_plan(audio,start,end,speech,activity)
    if language not in ("en","sk") or (language=="en" and end-start<300)''')
    code=Path(__file__).with_name('clock_plan.txt').read_text(encoding='utf8')
    replace_once(p,'def pause_plan(audio,start,end,speech,activity,*,solo=False):',code+'\n\ndef pause_plan(audio,start,end,speech,activity,*,solo=False):')
    replace_once(app/'engine/run.py','schedule=pause_plan(source,0,duration,speech,activity) if native else None','schedule=pause_plan(source,0,duration,speech,activity,solo=args.speakers==1) if native else None')

def targeted(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('local_verify.txt').read_text(encoding='utf8')
    replace_once(p,'    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):',code+'\n    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):')
    replace_once(p,'        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]','''        self.gap_checks+=1
        # Narrow repair is English-only; all other languages use the
        # exact released verifier. Weak local evidence retains full recovery.
        if current()=="en" and words:
            local=self._local_gap(audio,start,stop,words,live,gaps,hotwords)
            if local is not None:return local
        x=audio[round(start*RATE):round(stop*RATE)]''')
    replace_once(app/'engine/run.py','"fallback_windows","gap_checks"','"fallback_windows","gap_checks","local_gap_attempts","local_gap_accepted","local_gap_audio_ms"')

def brief(app):
    p=app/'engine/run.py'
    module=Path(__file__).with_name('brief_voice.py').read_text(encoding='utf8')
    q=app/'engine/brief_voice.py'
    assert not q.exists()
    q.write_text(module,encoding='utf8')
    replace_once(p,'        from reconcile import resolve_transitions\n        speakers = resolve_transitions(words, speakers, for_words)','''        from reconcile import resolve_transitions
        speakers = resolve_transitions(words, speakers, for_words)
        if args.language=="en":
            from brief_voice import refine as refine_brief
            speakers,brief_stats=refine_brief(audio,words,speakers,profiles.get("reference"),
                paths["speakers"]/"embedding.onnx",overlaps=profiles.get("overlaps",()),activity=evidence_activity)''')
    replace_once(p,'    if assisted is not None:\n        result["evidence"]["assistedReview"] = assisted','''    if args.speakers!=1 and args.language=="en":
        result["evidence"]["briefCalibration"]=brief_stats
    if assisted is not None:
        result["evidence"]["assistedReview"] = assisted''')
