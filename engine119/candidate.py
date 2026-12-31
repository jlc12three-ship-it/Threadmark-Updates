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

def batching(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('native_batch.txt').read_text(encoding='utf8')
    replace_once(p,'    def _read(self,samples):',code+'\n    def _read(self,samples):')
    replace_once(p,'        self.native_windows+=1\n        stream=self.native.create_stream()','''        self.native_windows+=1
        cached=self._batch_read(x)
        if cached is not None:return cached
        stream=self.native.create_stream()''')
    q=app/'engine/run.py'
    replace_once(q,'        native=getattr(model,"native_rapid",False) is True\n        schedule=', '''        native=getattr(model,"native_rapid",False) is True
        if (native and args.language=="en" and args.speakers==1 and 60<=duration<300
                and THREADS==4 and os.getenv("THREADMARK_CPU_MODE","balanced")=="balanced"
                and noise is None):
            model.batch_enabled=True
        schedule=''')
    replace_once(q,'"fallback_windows","gap_checks"','"fallback_windows","gap_checks","batch_calls","batch_hits"')
    p=app/'engine/transcription_overlap.py'
    replace_once(p,'        elif inside is None or inside:\n            if (following is not None', '''        elif inside is None or inside:
            if (native and getattr(model,"batch_enabled",False) and not getattr(model,"batch_cache",None)
                    and following is not None and inside and following[2]
                    and stop-start==WINDOW and following[1]-following[0]==WINDOW
                    and isinstance(audio,(np.ndarray,AudioBlocks)) and side=="mix"):
                # Use exactly the same acoustic preprocessing as read_words.
                a=_level_quiet_turns(audio[round(start*SAMPLE_RATE):round(stop*SAMPLE_RATE)],start,inside)
                l,r,s=following
                b=_level_quiet_turns(audio[round(l*SAMPLE_RATE):round(r*SAMPLE_RATE)],l,s)
                model.prefetch_pair(a,b)
            if (following is not None''')

def first(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('native_first.txt').read_text(encoding='utf8')
    replace_once(p,'    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):',code+'\n    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):')
    replace_once(p,'        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]','''        self.gap_checks+=1
        if current()=="en":
            candidate=self._native_gap_first(audio,start,stop,words,live,gaps)
            if candidate is not None:return candidate
        x=audio[round(start*RATE):round(stop*RATE)]''')
    replace_once(app/'engine/run.py','"fallback_windows","gap_checks"','"fallback_windows","gap_checks","native_gap_attempts","native_gap_accepted"')

def trim(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('trim.txt').read_text(encoding='utf8')
    replace_once(p,'        if b<a or b-a>3.5:raise AlignmentError("Invalid native word duration")',code+'        if b<a or b-a>3.5:raise AlignmentError("Invalid native word duration")')

def confidence(app):
    p=app/'engine/transcription_overlap.py'
    code=Path(__file__).with_name('confidence.txt').read_text(encoding='utf8')
    replace_once(p,'def decode_chunk(audio, model, start, stop, inside, hotwords, side="mix", *, preview=None, actual=None, safe_end=False):',
                 code+'\n\ndef decode_chunk(audio, model, start, stop, inside, hotwords, side="mix", *, preview=None, actual=None, safe_end=False):')
    replace_once(p,'    if efficient(model) or getattr(model,"native_rapid",False) is True:\n        # Review suggestions are available', '''    if getattr(model,"native_rapid",False) is True and current()=="en" and getattr(model,"confidence_budget",0)>0:
        _rapid_confidence_review(audio,model,start,stop,inside,hotwords,words)
    if efficient(model) or getattr(model,"native_rapid",False) is True:
        # Review suggestions are available''')
    p=app/'engine/run.py'
    replace_once(p,'        native=getattr(model,"native_rapid",False) is True\n        schedule=', '''        native=getattr(model,"native_rapid",False) is True
        if native and args.language=="en" and args.detail=="thorough":
            # Bounded per-job cost, even for multi-hour recordings.
            model.confidence_budget=min(12,max(1,int(duration/25)))
        schedule=''')
    replace_once(p,'        del model, source\n        device_notice("done")','''        if native and args.language=="en" and args.detail=="thorough":
            rapid_stats.update({k:getattr(model,k,0) for k in ("confidence_checks","confidence_suggestions","confidence_audio_ms")})
        del model, source
        device_notice("done")''')

def basefirst(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('base_first.txt').read_text(encoding='utf8')
    replace_once(p,'    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):',code+'\n    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):')
    replace_once(p,'        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]','''        self.gap_checks+=1
        if current()=="en":
            candidate=self._base_gap(audio,start,stop,words,live,gaps,hotwords)
            if candidate is not None:return candidate
            # Keep only one fallback engine resident during the larger retry.
            self.base_gap=None
            self.checked_base_gap=False
        x=audio[round(start*RATE):round(stop*RATE)]''')
    # Only attempt the cheap model before an existing heavy engine is loaded,
    # otherwise retaining both could exceed a user's memory budget.
    replace_once(p,'        if not words or stop-start<12 or len(gaps)>2:return None','        if self.checked_fallback or not words or stop-start<12 or len(gaps)>2:return None')
    replace_once(app/'engine/run.py','"fallback_windows","gap_checks"','"fallback_windows","gap_checks","base_gap_attempts","base_gap_accepted","base_gap_agreed"')

def greedy(app):
    p=app/'engine/rapid_backend.py'
    code=Path(__file__).with_name('greedy.txt').read_text(encoding='utf8')
    replace_once(p,'    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):',code+'\n    def check_gap(self,audio,start,stop,words,activity,hotwords,*,safe_end=False):')
    replace_once(p,'        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]','''        self.gap_checks+=1
        if current()=="en":
            candidate=self._greedy_gap(audio,start,stop,words,live,gaps,hotwords)
            if candidate is not None:return candidate
        x=audio[round(start*RATE):round(stop*RATE)]''')
    replace_once(app/'engine/run.py','"fallback_windows","gap_checks"','"fallback_windows","gap_checks","greedy_gap_attempts","greedy_gap_accepted"')

def independent(app):
    p=app/'engine/run.py'
    code=Path(__file__).with_name('independent_review.txt').read_text(encoding='utf8')
    replace_once(p,'@voice_runtime.session()\ndef _mixed(args, audio):',code+'\n\n@voice_runtime.session()\ndef _mixed(args, audio):')
    replace_once(p,'    joined = time.monotonic()\n    turns = []','''    joined = time.monotonic()
    confidence_stats=None
    if args.model=="rapid" and args.language=="en" and args.detail=="thorough":
        confidence_stats=_review_confidence_local(audio,words,args,duration)
        rapid_stats.update(confidence_checks=confidence_stats["checked"],
            confidence_suggestions=confidence_stats["suggestions"],
            confidence_confirmed=confidence_stats["confirmed"],confidence_audio_ms=confidence_stats["audio_ms"])
    turns = []''')

def seam(app):
    p=app/'engine/transcription_overlap.py'
    code=Path(__file__).with_name('seam.txt').read_text(encoding='utf8')
    replace_once(p,'def join_windows(previous, current, left, right, activity=None):','def join_windows(previous, current, left, right, activity=None, *, audit=None):')
    replace_once(p,'    if changes:\n        # Preserve the unjoined checkpoint, including repeated uses on resume.',code+'    if changes:\n        # Preserve the unjoined checkpoint, including repeated uses on resume.')
    replace_once(p,'                join_windows(pending, words, start, previous_end, activity)\n                if previous_end is not None', '''                join_windows(pending, words, start, previous_end, activity,
                             audit=getattr(model,"seam_audit",None) if native and current_language_is_english else None)
                if previous_end is not None''')
    replace_once(p,'    native=getattr(model,"native_rapid",False) is True\n    if schedule is None and native:', '''    native=getattr(model,"native_rapid",False) is True
    from speech_language import current as selected_language
    current_language_is_english=selected_language()=="en"
    if schedule is None and native:''')
    p=app/'engine/run.py'
    replace_once(p,'        native=getattr(model,"native_rapid",False) is True\n        schedule=', '''        native=getattr(model,"native_rapid",False) is True
        if native and args.language=="en":
            model.seam_audit=dict(comparisons=0,agreements=0,conflicts=0)
        schedule=''')
    replace_once(p,'        del model, source\n        device_notice("done")','''        if native and args.language=="en":
            audit=model.seam_audit
            rapid_stats.update(seam_comparisons=audit["comparisons"],seam_agreements=audit["agreements"],seam_conflicts=audit["conflicts"])
        del model, source
        device_notice("done")''')
