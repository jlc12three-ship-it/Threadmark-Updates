from pathlib import Path
from shutil import copyfile
from patch import swap
def bounded(app):
    root=app/"engine";here=Path(__file__).parent
    copyfile(here/"local_gap.py",root/"local_gap.py")
    copyfile(here/"bounded.py",root/"bounded_gap.py")
    swap(root/"rapid_backend.py",'        self.gap_checks+=1\n        x=audio[round(start*RATE):round(stop*RATE)]','''        self.gap_checks+=1
        if getattr(self,"bounded_local",False):
            from bounded_gap import eligible
            if eligible(start,stop,words,gaps):
                from local_gap import recover
                self.local_stats["bounded"]+=1
                candidate=recover(self,audio,start,stop,words,live,gaps)
                self.local_stats["unresolved"]+=len(speech_gaps(candidate,live))
                return candidate
            self.local_stats["escalated"]+=1
        x=audio[round(start*RATE):round(stop*RATE)]''')
    swap(root/"run.py",'            model.seam_audit=dict(comparisons=0,agreements=0,conflicts=0)','''            model.seam_audit=dict(comparisons=0,agreements=0,conflicts=0)
            if args.speakers!=1 and args.detail=="efficient":
                model.bounded_local=True
                model.local_stats=dict(tries=0,accepted=0,bounded=0,unresolved=0,escalated=0)''')
    swap(root/"run.py",'            audit=model.seam_audit','''            audit=model.seam_audit
            if getattr(model,"bounded_local",False):
                rapid_stats.update({"local_"+k:v for k,v in model.local_stats.items()})''')
