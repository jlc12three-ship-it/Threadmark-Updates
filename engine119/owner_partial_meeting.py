"""Contextual overlap attribution on real AMI with human annotated reference.
Reference is used only after inference to score unique lexical/timing matches.
"""
from pathlib import Path
import os,sys,json,time,wave
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/'engine119'),str(ROOT/'engine118'),str(ROOT/'engine114'),str(ROOT/'prior/speech'),str(APP/'engine'),str(APP)]
import numpy as np
from scipy.optimize import linear_sum_assignment
from rapid_qa import ready
from fixtures import DIR
from measure import run
from meeting_fast import prepare
from ownership import read_words,evidence,token
from owner_partial import build_partial as build_bank, identify_partial as identify_adaptive
from overlap_review import tracks,voice_hints,_guarded_refine,ReviewError,joint_frames
from deep_separator import load,separate
from audit_speech import detect_speech
from hybrid_voice import model_for
from model_cache import prepare as models
from faster_whisper import WhisperModel
from speech_language import configure
import voice_runtime
case=os.environ['QA_CASE'];meeting={'easy':'ES2004a','hard':'ES2011a','fresh':'ES2009a'}[case]
ref=prepare(meeting,DIR,'balanced')
ready()
doc,old=run('11.8 real meeting anchor baseline',loc='meeting',lang='en',n=0,model='rapid',flags=('--detail','efficient'))
with wave.open(str(DIR/'meeting.wav'),'rb') as q:
    audio=np.frombuffer(q.readframes(q.getnframes()),dtype='<i2').astype('f4')/32768
cache=APP/'models';configure('en','base.en')
segments=doc['segments'];overlaps=doc['evidence'].get('overlaps',[])
names=sorted({s['speaker'] for s in segments if s['speaker'].startswith('Speaker ')})
def common(a,b,c,d):return max(0.,min(b,d)-max(a,c))
def cov(a,b,sp):return sum(common(a,b,c,d) for c,d in sp)
anchors={}
for name in names:
    possible=[]
    for s in segments:
        a,b=s['start'],s['end']
        if s['speaker']!=name or b-a<1.8 or cov(a,b,overlaps)>.005 or any("overlap" in f.lower() or "check speaker" in f.lower() or "unclear" in f.lower() for f in s.get('flags',())):continue
        if not s['words'] or np.mean([w.get('probability',0) for w in s['words']])<.68:continue
        if any(s is not r and common(a,b,r['start'],r['end'])>.005 for r in segments):continue
        possible.append((a,b))
    possible=sorted(possible,key=lambda x:-(x[1]-x[0]))
    anchors[name]=[]
    taken=[]
    for a,b in possible:
        if any(common(a,b,x,y)>0 for x,y in taken):continue
        mid=(a+b)/2;left=max(a+.05,mid-1.5);right=min(b-.05,mid+1.5)
        anchors[name].append(audio[round(left*16000):round(right*16000)])
        taken.append((a,b))
        if len(taken)==3:break
stats=dict(case=case,overlaps=len(overlaps),anchors={k:len(v) for k,v in anchors.items()},checked=0,mapped=0,proposed=0,confirmed=0,wrong=0,unscored=0)
if len(names)<2 or len(names)>6 or any(len(v)<1 for v in anchors.values()):
    print('OWNER_MEET119',json.dumps(stats),flush=True);sys.exit(0)
folder=models(cache,'deep-separator',1,lambda *_:None)['deep-separator']
speaker=models(cache,'base.en',0,lambda *_:None)
deep=load(folder/'mossformer2_ss_16k.onnx')
asr=WhisperModel(str(speaker['base.en']),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
encoders=[voice_runtime.extractor(speaker['speakers']/'embedding.onnx'),voice_runtime.extractor(model_for(cache,None))]
bank=build_bank(encoders,anchors)
if bank is None:print('OWNER_MEET119',json.dumps(stats),flush=True);sys.exit(0)
# Human annotation usage below is exclusively measurement.
gt=sorted({w[3] for w in ref})
matrix=np.zeros((len(names),len(gt)),dtype=int)
def truth(w):
    matches=[ch for a,b,x,ch in ref if token(x)==token(w['text']) and abs((a+b-w['start']-w['end'])/2)<=.4]
    return matches[0] if len(matches)==1 else None
for s in segments:
    if s['speaker'] not in names:continue
    for w in s['words']:
        who=truth(w)
        if who in gt:matrix[names.index(s['speaker']),gt.index(who)]+=1
i,j=linear_sum_assignment(matrix,maximize=True)
mapping={names[x]:gt[y] for x,y in zip(i,j) if matrix[x,y]>=5}
seen=set()
eligible=[(a,b) for a,b in overlaps if .20<=b-a<=2.4]
# Time-distributed fixed cap, not selected by reference labels.
for k in np.linspace(0,len(eligible)-1,min(6,len(eligible)),dtype=int) if eligible else []:
    a,b=eligible[k];left=max(0.,min(len(audio)/16000-6.4,(a+b)/2-3.2));right=left+6.4
    raw=audio[round(left*16000):round(right*16000)]
    stats['checked']+=1
    try:
        y=separate(deep,raw);tracks0,spans=tracks(raw,y);req=dict(cache=cache,language='en',enhancement='deep-separate')
        hints=voice_hints(req,tracks0,spans);tracks0,spans,hints=_guarded_refine(req,raw,y,tracks0,spans,hints)
        if joint_frames(tracks0,spans,(a-left,b-left),relative=.03)<5:continue
        labels=identify_adaptive(encoders,bank,tracks0,spans)
        if None in labels:continue
        stats['mapped']+=1
        reads=[read_words(x,sp,asr) for x,sp in zip(tracks0,spans)]
        for si,s in enumerate(segments):
            for wi,w in enumerate(s['words']):
                if (si,wi) in seen or s['speaker'] in names or common(a,b,w['start'],w['end'])<.4*max(.06,w['end']-w['start']):continue
                who=evidence(w,reads,labels,offset=left)
                if who is None:continue
                seen.add((si,wi));stats['proposed']+=1
                expected=truth(w)
                if who not in mapping or expected is None:stats['unscored']+=1
                elif mapping[who]==expected:stats['confirmed']+=1
                else:stats['wrong']+=1
    except (ReviewError,ValueError,RuntimeError,MemoryError,OSError):continue
print('OWNER_MEET119',json.dumps(stats),flush=True)
# Research-only output, never changes actual transcripts, even if all pass.
