"""Measure real Turbo microbatches before integrating them into the worker.

Faster-whisper 1.2.1 CPU INT8, same model, same feature extraction and
word timestamp method. Compare consecutive two-window batches against
independent windows, keeping each acoustic context independent.
"""
import json,sys,os,wave,time
from pathlib import Path
from dataclasses import replace
import numpy as np
APP=Path.cwd()
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'prior/speech'),str(APP/'engine'),str(APP)]
from fixtures import DIR,test_set,models
from faster_whisper import WhisperModel,BatchedInferencePipeline
from faster_whisper.transcribe import get_compression_ratio
import ctranslate2
from math import ceil
from model_cache import installed
from inference import _available_bytes
from difflib import SequenceMatcher


class IndependentPipeline(BatchedInferencePipeline):
    """Generate with one batched encoder/decoder, align each context alone."""
    def forward(self,features,tokenizer,chunks_metadata,options):
        encoded,outputs=self.generate_segment_batched(features,tokenizer,options)
        # CPU StorageView exports a NumPy buffer; keep the encoded acoustic
        # axes completely independent. No shared token or timestamp state.
        data=np.asarray(encoded)
        if data.ndim!=3 or data.shape[0]!=len(outputs):
            raise ValueError("Unexpected encoder storage")
        segmented=[]
        for j,(meta,output) in enumerate(zip(chunks_metadata,outputs)):
            duration=meta['duration']
            size=int(ceil(duration)*self.model.frames_per_second)
            parts,_,_=self.model._split_segments_by_timestamps(
                tokenizer=tokenizer,tokens=output['tokens'],time_offset=0,
                segment_size=size,segment_duration=duration,seek=0)
            subs=[dict(text=tokenizer.decode(s['tokens']),avg_logprob=output['avg_logprob'],
                        no_speech_prob=output['no_speech_prob'],tokens=s['tokens'],start=s['start'],end=s['end'],
                        compression_ratio=get_compression_ratio(tokenizer.decode(s['tokens'])),seek=0)
                  for s in parts]
            if options.word_timestamps and subs:
                array=np.ascontiguousarray(data[j:j+1])
                view=ctranslate2.StorageView.from_array(array)
                self.model.add_word_timestamps([subs],tokenizer,view,[size],
                    options.prepend_punctuations,options.append_punctuations,0.)
            shift=meta['offset']
            for s in subs:
                s['start']+=shift;s['end']+=shift;s['seek']=round(shift*self.model.frames_per_second)
                for w in s.get('words',()):
                    w['start']+=shift;w['end']+=shift
            segmented.append(subs)
        return segmented


def chunks(model,audio,width,pipeline):
    # Exact original 30s contexts with trailing overlap: a batch only
    # changes native execution, never the source waveform or window plan.
    clip=[]
    for start in range(0,len(audio),25*16000):
        if clip and len(audio)-start<5*16000:break
        clip.append(audio[start:min(len(audio),start+30*16000)])
        if start+30*16000>=len(audio):break
    results=[]
    start=time.perf_counter()
    for first in range(0,len(clip),width):
        rows=clip[first:first+width];joined=np.concatenate(rows)
        offsets=np.cumsum([0]+[len(x) for x in rows])/16000
        timestamps=[dict(start=float(a),end=float(b)) for a,b in zip(offsets,offsets[1:])]
        p=pipeline(model)
        segments,_=p.transcribe(joined,clip_timestamps=timestamps,vad_filter=False,
            language='en',task='transcribe',word_timestamps=True,temperature=0.,
            beam_size=2,batch_size=width,without_timestamps=True,condition_on_previous_text=False)
        out=[[] for _ in rows]
        for seg in segments:
            # seek is the chunk offset in 10 ms feature frames.
            j=int(np.argmin(np.abs(offsets[:-1]-seg.seek/100)))
            for w in seg.words or ():
                out[j].append((w.word.strip(),round(w.start-offsets[j],3),round(w.end-offsets[j],3)))
        results.extend(out)
    return time.perf_counter()-start,results

def compare(control,result):
    mismatches=matched=0;errors=[]
    for a,b in zip(control,result):
        s=SequenceMatcher(None,[w[0] for w in a],[w[0] for w in b],autojunk=False)
        mismatches+=sum(max(i1-i0,j1-j0) for op,i0,i1,j0,j1 in s.get_opcodes() if op!='equal')
        for i,j,n in s.get_matching_blocks():
            matched+=n
            errors.extend(abs(a[i+k][1]-b[j+k][1]) for k in range(n))
    return dict(words=matched,mismatches=mismatches,median=round(float(np.median(errors)),3),
                p95=round(float(np.quantile(errors,.95)),3),exact=control==result)

if __name__=='__main__':
    models()
    test_set('en_us',180,skip=51)
    with wave.open(str(DIR/'en_us.wav'),'rb') as f:
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768
    model=WhisperModel(str(installed(APP/'models','turbo')),device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
    print('MEMORY after model load',_available_bytes(),flush=True)
    ref,control=chunks(model,audio,1,BatchedInferencePipeline)
    print('BATCH_CONTROL',round(ref,3),'windows',len(control),flush=True)
    if _available_bytes()<2*1024**3:
        print('SKIP insufficient safe memory',flush=True)
        sys.exit(0)
    for pipeline in (BatchedInferencePipeline,IndependentPipeline):
        try:
            wall,result=chunks(model,audio,2,pipeline)
            print('BATCH_TRIAL',json.dumps(dict(policy=pipeline.__name__,seconds=round(wall,3),
                saved=round(100*(1-wall/ref),2),**compare(control,result))),flush=True)
        except (RuntimeError,ValueError,MemoryError,TypeError) as exc:
            print('BATCH_FAILURE',pipeline.__name__,type(exc).__name__,str(exc)[:150],flush=True)
