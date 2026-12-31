import sys,tempfile,shutil,types,unittest,os
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
from candidate import seam
if os.getenv("GITHUB_ACTIONS")=="true":
    # The actual engine is separately benchmarked on unmodified Windows.
    APP=Path.cwd()
else:
    t=tempfile.TemporaryDirectory();APP=Path(t.name)
    shutil.copytree(HERE.parent/'release118/App/engine',APP/'engine')
    sys.modules['faster_whisper']=types.SimpleNamespace(WhisperModel=object)
sys.path.insert(0,str(APP/'engine'));seam(APP)
from transcription_overlap import join_windows
def words(items,shift=0.):
    return [dict(text=' '+w,start=round(i*.4+shift,3),end=round(i*.4+.32+shift,3),probability=.9) for i,w in enumerate(items)]
class Seam(unittest.TestCase):
    def test_reuse_same_word_counts_agreement(self):
        a=words(["the","main","voice","is","clear"]);b=words(["the","main","voice","is","clear"],.02)
        stats={}
        before,after,_=join_windows(a,b,0.,2.,[(0.,2.)],audit=stats)
        self.assertEqual([w['text'].strip() for w in before+after],["the","main","voice","is","clear"])
        self.assertEqual(stats.get('agreements'),1)
        self.assertFalse(any(w.get('alternative') for w in before+after))
    def test_conflict_flags_once_without_text_change(self):
        a=words(["the","main","voice","is","clear"]);b=words(["the","main","noise","is","clear"],.02)
        x,y,_=join_windows(a,b,0.,2.,[(0.,2.)])
        stats={}
        before,after,_=join_windows(a,b,0.,2.,[(0.,2.)],audit=stats)
        self.assertEqual([w['text'] for w in before+after],[w['text'] for w in x+y])
        self.assertEqual(stats.get('conflicts'),1)
        self.assertEqual(sum(bool(w.get('alternative')) for w in before+after),1)
        self.assertFalse(any(w.get('alternative') for w in a+b))
    def test_uncertain_or_context_mismatch_is_withheld(self):
        a=words(["the","main","voice","is","clear"]);b=words(["the","other","noise","is","clear"],.02)
        stats={};join_windows(a,b,0.,2.,[(0.,2.)],audit=stats)
        self.assertEqual(stats.get('conflicts',0),0)
    def test_default_path_exact_no_new_audit(self):
        a=words(["the","main","voice","is","clear"]);b=words(["the","main","noise","is","clear"],.02)
        x,y,_=join_windows(a,b,0.,2.,[(0.,2.)])
        self.assertFalse(any(w.get('alternative') for w in x+y))
if __name__=="__main__":unittest.main()
