"""True two-source separation, research-only on fixed MapTask development audio.
Native diarization alone selects windows and speaker identity. Original stereo
channels are strictly evaluation-only proxies, not clean isolated stems.
"""
from pathlib import Path
import sys,os,math,wave,json,hashlib,time,tempfile,urllib.request
from itertools import permutations
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("engine122","engine121","engine120","engine118")]
import numpy as np
from scipy.signal import resample_poly
import onnxruntime as ort
import maptask
from diar_trial import model as diar_model,native
from draft_assets import fetch
SR=16000;N=4*SR
MODELS={
 "tasnet":("iamdgarcia/ConvTasNet_Libri2Mix_sepnoisy_16k-onnx","da34e6715813c8825f2b238977b35ebdf21e3c7e","convtasnet_sepnoisy_16k.onnx"),
 "mossformer":("mhavo/mossformer2-ss-16k-onnx","3be7f95237b5121caf41dec4c62b0af341a640af","mossformer2_ss_16k.onnx")}
def get_model(folder,label):
    repo,rev,name=MODELS[label]
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=60) as r:m=json.load(r)
    assert m["sha"]==rev
    item=next(v for v in m["siblings"] if v["rfilename"]==name);p=folder/name
    fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{name}",p)
    with p.open("rb") as h:actual=hashlib.file_digest(h,"sha256").hexdigest()
    assert actual==item["lfs"]["sha256"] and p.stat().st_size==item["size"]
    print("SEPARATE122_ASSET",label,rev,p.stat().st_size,actual,flush=True)
    return p
def activity(turns,length,ids):
    m=np.zeros((len(ids),length),dtype=bool)
    for t in turns:
        if t["speaker"] not in ids:continue
        a=max(0,int(t["start"]*SR));b=min(length,int(math.ceil(t["end"]*SR)))
        m[ids.index(t["speaker"]),a:b]=True
    return m
def select(mask,budget=.15):
    overlap=mask.sum(axis=0)==2
    edges=np.flatnonzero(np.diff(np.r_[False,overlap,False]))
    proposals=[]
    for l,r in zip(edges[::2],edges[1::2]):
        if r-l<.05*SR:continue
        a=max(0,min(len(overlap)-N,int((l+r-N)/2)));b=a+N
        # Favor overlap coverage; exclusive context is used to assign output.
        ex=(mask[:,a:b] & (mask[:,a:b].sum(axis=0)==1)).sum(axis=1)
        count=int(overlap[a:b].sum())
        score=count*(1.25 if np.min(ex)>=.2*SR else 1.)
        proposals.append((score,a,b))
    chosen=[];spent=0
    for _,a,b in sorted(proposals,reverse=True):
        if spent+b-a>budget*len(overlap):continue
        if any(min(b,y)-max(a,x)>0 for x,y in chosen):continue
        chosen.append((a,b));spent+=b-a
    return sorted(chosen),dict(proposed=len(proposals),selected=len(chosen),budgetSeconds=spent/SR,
        detectedOverlapSeconds=float(overlap.sum()/SR),
        coveredOverlapSeconds=float(sum(overlap[a:b].sum() for a,b in chosen)/SR))
def assign(sources,mask,min_anchor=.20,margin_db=3.):
    if sources.shape[0]!=2 or mask.shape[0]!=2:return None
    exclusive=mask & (mask.sum(axis=0)==1)
    if np.min(exclusive.sum(axis=1))<min_anchor*SR:return None
    # Output index is arbitrary per separation window; real exclusive
    # activity is the only identity anchor. Refuse weak/contradictory maps.
    db=[]
    for x in exclusive:
        e=np.mean(np.square(sources[:,x],dtype=np.float64),axis=1)+1e-12
        db.append(float(10*np.log10(e[0]/e[1])))
    if db[0]>=margin_db and db[1]<=-margin_db:return (0,1)
    if db[0]<=-margin_db and db[1]>=margin_db:return (1,0)
    return None
def stereo_reference(case,temp):
    name,start,length=case;p=temp/"stereo.wav";fetch(maptask.ROOT+"signals/dialogues/"+name+".mix.wav",p)
    with wave.open(str(p),"rb") as f:
        rate=f.getframerate();assert f.getnchannels()==2 and f.getsampwidth()==2
        f.setpos(rate*start);raw=f.readframes(rate*length)
    ref=np.frombuffer(raw,dtype="<i2").astype(np.float64).reshape(-1,2).T/32768.
    g=math.gcd(rate,SR)
    ref=resample_poly(ref,SR//g,rate//g,axis=1)
    assert ref.shape==(2,SR*length)
    p.unlink();return ref
def sisdr(out,ref):
    x=np.asarray(ref,dtype=np.float64);y=np.asarray(out,dtype=np.float64)
    if len(x)<.05*SR:return None
    x=x-x.mean();y=y-y.mean()
    energy=np.dot(x,x)
    if energy/len(x)<1e-9 or np.dot(y,y)/len(y)<1e-11:return None
    target=np.dot(y,x)/energy*x;noise=y-target
    return float(np.clip(10*np.log10((np.dot(target,target)+1e-12)/(np.dot(noise,noise)+1e-12)),-60,60))
def evaluate(mix,separated,ref,mask,channel_map,identity):
    co=mask.sum(axis=0)==2
    if co.sum()<.05*SR:return dict(referenceUsable=False)
    base=[sisdr(mix[co],r[co]) for r in ref]
    mat=[[sisdr(y[co],r[co]) for r in ref] for y in separated]
    if any(v is None for v in base+[z for row in mat for z in row]):return dict(referenceUsable=False)
    # Oracle output permutation is strictly a separation-quality metric.
    scores=[(sum(mat[p[k]][k] for k in (0,1)),p) for p in permutations((0,1))]
    _,best=max(scores)
    result=dict(referenceUsable=True,mixtureSI_SDR=round(float(np.mean(base)),3),
        oracleSeparatedSI_SDR=round(sum(mat[best[k]][k] for k in (0,1))/2,3),
        improvement=round(sum(mat[best[k]][k]-base[k] for k in (0,1))/2,3))
    if channel_map is not None and identity is not None:
        # channel_map maps diarizer labels to reference channels, for
        # evaluation only. identity was computed before reference metrics.
        result["identityAgreement"]=all(identity[k]==best[channel_map[k]] for k in (0,1))
        result["assignedImprovement"]=round(sum(mat[identity[k]][channel_map[k]]-base[channel_map[k]] for k in (0,1))/2,3)
    return result
def infer(session,x,label):
    peak=max(.02,float(np.max(np.abs(x))));normalized=(x/peak).astype(np.float32)
    raw=session.run(None,{session.get_inputs()[0].name:normalized[None,:]})[0]
    out=np.asarray(raw,dtype=np.float32).reshape(2,-1)[:,:len(x)]*peak
    if out.shape!=(2,len(x)) or not np.all(np.isfinite(out)):raise ValueError("invalid separated output")
    return out
def selftest():
    mask=np.zeros((2,N),bool);mask[0,:SR]=True;mask[1,2*SR:3*SR]=True;mask[:,SR:2*SR]=True
    s=np.zeros((2,N));s[1,:SR]=1.;s[0,2*SR:3*SR]=1.
    assert assign(s,mask)==(1,0)
    assert assign(s,np.ones((2,N),bool)) is None
    w,st=select(mask,.25);assert not w # cannot exceed the budget
    print("PASS separation permutation anchor and budget guards")
selftest()
with tempfile.TemporaryDirectory() as d:
    temp=Path(d);paths={name:get_model(temp,name) for name in MODELS};diar=diar_model(temp/"diar")
    sessions={};loads={}
    for name,p in paths.items():
        opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        tick=time.monotonic();sessions[name]=ort.InferenceSession(str(p),opts,providers=["CPUExecutionProvider"]);loads[name]=time.monotonic()-tick
    for case in maptask.DEV:
        name=case[0];dest=temp/"fixture";rows=maptask.prepare(case,dest,temp/"cache")
        raw,length=native(dest/"meeting.wav",diar,temp)
        with wave.open(str(dest/"meeting.wav"),"rb") as f:audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
        turns=next(x["segments"] for x in raw["variants"] if x["name"]=="default")
        ids=sorted({x["speaker"] for x in turns})
        if len(ids)!=2:
            print("SEPARATE122",json.dumps(dict(case=name,failure="not exactly two native detected voices",detectedSpeakers=len(ids))),flush=True);continue
        mask=activity(turns,len(audio),ids);windows,plan=select(mask)
        # The windows and all source-identity decisions derive only from mono
        # audio and model turns. Original stereo accessed solely for scoring.
        ref=stereo_reference(case,temp)
        assert np.max(np.abs(ref.mean(axis=0)-audio))<.0002
        mapping=assign(ref,mask,min_anchor=.5,margin_db=3)
        results=[]
        for label,session in sessions.items():
            elapsed=0.;scores=[];assigned=0
            for a,b in windows:
                x=audio[a:b];m=mask[:,a:b]
                try:
                    tick=time.monotonic();sources=infer(session,x,label);identity=assign(sources,m);elapsed+=time.monotonic()-tick
                    if identity is not None:assigned+=1
                    results_row=evaluate(x,sources,ref[:,a:b],m,mapping,identity)
                    scores.append(dict(start=a/SR,duration=(b-a)/SR,identityAssigned=identity is not None,**results_row))
                except Exception as e:scores.append(dict(start=a/SR,failure=str(e)[:300]))
            results.append(dict(model=label,loadSeconds=round(loads[label],3),inferenceSeconds=round(elapsed,3),
                totalExtraSeconds=round(elapsed+loads[label],3),assignedWindows=assigned,windows=scores))
        print("SEPARATE122",json.dumps(dict(case=name,plan=plan,diarizationSeconds=raw["inferenceDoneSeconds"],
            variants=results,scope="actual source separation on mono overlap windows; original stereo reference proxy, no ASR or queue claim")),flush=True)
