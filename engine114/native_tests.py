"""Security, alignment, and compatibility checks for the new optional modes."""
from pathlib import Path
import os,sys,json,tempfile,hashlib
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
APP=Path.cwd()
sys.path[:0]=[str(APP/'engine'),str(APP)]
from rapid_backend import aligned,AlignmentError
from deep_separator import align,fit
import checkpoints,transcription_overlap as trans

def result(words,starts,lengths,text=None):
    return NS(tokens=words,timestamps=starts,durations=lengths,ys_log_probs=[-.2]*len(words),
              text=''.join(words).replace('▁',' ') if text is None else text)
x=aligned(result(['▁Dzie','ń','▁dobry.'],[.04,.12,.24],[.08,.08,.2]),1.)
assert [w['text'] for w in x]==['Dzień',' dobry.'] and x[0]['end']<=x[1]['start']
for bad in [result(['▁x'],[.2],[.1],'y'),result(['▁x'],[float('nan')],[.1]), result(['▁x','▁y'],[.8,.1],[.1,.1]),result(['▁x'],[9],[.1])]:
    try:aligned(bad,1.)
    except AlignmentError:pass
    else:raise AssertionError('Invalid native timings accepted')
rng=np.random.default_rng(2)
voices=rng.normal(size=(2,2400))
assert np.array_equal(align(voices,voices[::-1]),[1,0])
assert np.array_equal(align(voices,voices),[0,1])
assert np.allclose(fit(voices[0]+.5*voices[1],voices),voices*np.array([[1],[.5]]))
print('PASS native multilingual lexical integrity, acoustic clock and source continuity')
# Read an exact old 11.4 Whisper window cache without decoding. Verify
# compatibility in both direct and lookahead-keyed checkpoints.
code_hash='d27e1134faa9e2fdeae987f5d15370e1301446ef66e22413cbe82196e1ade626'
audio=np.random.default_rng(3).normal(size=48000).astype('f4')
def test_previous(d,following):
    params=['threadmark-window-v1',code_hash,0,1,'mix',[],None,'en','thorough','turbo']
    digest=hashlib.sha256(json.dumps(params,allow_nan=False).encode())
    digest.update(memoryview(audio[:16000]))
    if following:
        a,b,spans=following
        digest.update(json.dumps([a,b,spans],allow_nan=False).encode())
        digest.update(memoryview(audio[round(a*16000):round(b*16000)]))
    key=digest.digest()
    expected=[[],[dict(test=True)]]
    checkpoints._save(Path(d)/(key.hex()+'.window'),key,expected)
    model=NS(model=NS(device='cpu'),native_rapid=False)
    with patch.dict(os.environ,THREADMARK_CHECKPOINT_DIR=d,THREADMARK_LANGUAGE='en',THREADMARK_DETAIL='thorough',THREADMARK_MODEL_ID='turbo'):
        value=trans.decode_chunk(audio,model,0,1,[],None,next_window=following)
        assert value==tuple(expected)
with tempfile.TemporaryDirectory() as d:test_previous(d,None)
with tempfile.TemporaryDirectory() as d:test_previous(d,(.5,2.,[]))
print('PASS 11.4 direct and seam-specific Whisper checkpoints reused')
