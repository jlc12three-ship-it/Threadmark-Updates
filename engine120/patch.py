"""Apply experiments to a throwaway exact 11.9 installation, never production."""
from pathlib import Path
from shutil import copyfile

def swap(path,old,new):
    data=path.read_text(encoding="utf8")
    assert data.count(old)==1,(path,old)
    path.write_text(data.replace(old,new),encoding="utf8")

def patch(app,policy):
    root=app/"engine"
    backend=root/"rapid_backend.py"
    run=root/"run.py"
    over=root/"transcription_overlap.py"
    hook='        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]'
    if policy in ("ablate","local","local_gain","local_gain_wide"):
        # Ablation is a diagnostic upper-bound, not a release policy.
        middle='            return words' if policy=="ablate" else '''            from local_gap import recover
            return recover(self,audio,start,stop,words,live,gaps)'''
        swap(backend,hook,'''        self.gap_checks+=1
        if getattr(self,"research_local",False):
'''+middle+'''
        x=audio[round(start*RATE):round(stop*RATE)]''')
        if policy!="ablate":copyfile(Path(__file__).with_name("local_gap.py"),root/"local_gap.py")
        swap(run,'            model.seam_audit=dict(comparisons=0,agreements=0,conflicts=0)', '''            model.seam_audit=dict(comparisons=0,agreements=0,conflicts=0)
            model.research_local=args.speakers!=1 and args.detail=="efficient"
            model.local_stats=dict(tries=0,accepted=0)''')
        swap(run,'            audit=model.seam_audit','''            audit=model.seam_audit
            rapid_stats.update({"local_"+k:v for k,v in model.local_stats.items()})''')
    if policy in ("local_gain","local_gain_wide"):
        copyfile(Path(__file__).with_name("gain.py"),root/"gain_lab.py")
        swap(over,'    if beam == 3:\n        snippet = _level_quiet_turns(snippet, start, inside)', '''    if beam == 3:
        snippet = _level_quiet_turns(snippet, start, inside)
        if getattr(model,"research_local",False):
            from gain_lab import balance
            snippet=balance(snippet)''')
    if policy=="local_gain_wide":
        swap(run,'    if duration < .25:', '''    if args.model=="rapid" and args.language=="en" and args.speakers!=1 and args.detail=="efficient" and os.cpu_count()==4:
        THREADS=4
        os.environ["OMP_NUM_THREADS"]=str(THREADS)
    if duration < .25:''')
        # Give the ASR all four lanes and then use the exact original
        # diarizer serially; avoid competing CPU threads.
        inf=root/"inference.py"
        swap(inf,'    if folder is None or not can_overlap(audio, model, backend):','''    if (folder is None or not can_overlap(audio, model, backend)
            or (model=="rapid" and os.cpu_count()==4 and os.getenv("THREADMARK_LANGUAGE")=="en")):''')
