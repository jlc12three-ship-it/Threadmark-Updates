"""Isolated process: no ONNX, native separator or primary model imported."""
from pathlib import Path
import sys, time, json
import numpy as np
from faster_whisper import WhisperModel
print('ALT1832_IMPORT_OK',flush=True)
t=time.monotonic()
model=WhisperModel(sys.argv[1],device='cpu',compute_type='int8',cpu_threads=4,num_workers=1,local_files_only=True)
load=time.monotonic()-t
print('ALT1832_LOAD_OK',flush=True)
out=[]
for filename in sys.argv[3:]:
    x=np.fromfile(filename,dtype='<f4');assert 0<len(x)<=26*16000 and np.isfinite(x).all()
    segments,_=model.transcribe(x,language='en',beam_size=1,best_of=1,temperature=0.,condition_on_previous_text=False,word_timestamps=True,vad_filter=False,without_timestamps=False,compression_ratio_threshold=2.4,log_prob_threshold=-1.,no_speech_threshold=.6)
    rows=[]
    for seg in segments:
        for w in seg.words or []:
            if np.isfinite([w.probability,w.start,w.end]).all() and 0<=w.probability<=1:
                rows.append(dict(text=w.word,start=w.start,end=w.end,asrProbability=float(w.probability)))
    out.append(rows)
print('ALT1832_INFERENCE_OK',flush=True)
Path(sys.argv[2]).write_text(json.dumps(dict(words=out,modelLoadSeconds=load)),encoding='utf8')
