"""English overlap recovery experiment. Mixed audio only; no reference enters
selection, enrollment, source identity, transcript fusion or replacement.
Reference is scored after every hypothesis is frozen. Development-only.
"""
import os
# Keep numpy/scipy and ORT from oversubscribing the CPU.
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
from pathlib import Path
import sys,time,math,tempfile,json,wave,hashlib,urllib.request
from collections import defaultdict
from itertools import permutations
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
import onnxruntime as ort
import sherpa_onnx
from scipy.optimize import linear_sum_assignment
from vox_trial import native_pipeline,native_read,enrollment,intervals,mask,SR,FRAME
from separator_engine import get_model,infer
from draft_assets import fetch
from short_residual import residual_identity
import adaptive_overlap
import subprocess
from lattice import key,mid,width,word_support,lattice
from speaker_path import assign
from consensus import residual_recovery
from fusion import doc
from scoring import reference_rows,hypothesis_rows,overlapping,diagnose
EMBED="3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
EMBED_SHA="357a834f702b80161e5b981182c038e18553c1f2ca752ed6cec2052365d4129b"
def embedding_model(folder):
    dest=folder/EMBED
    repo="csukuangfj/speaker-embedding-models";short="8be2a75"
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{short}?blobs=true",timeout=60) as f:metadata=json.load(f)
    rev=metadata["sha"];assert rev.startswith(short)
    row=next(x for x in metadata["siblings"] if x["rfilename"]==EMBED)
    assert row["lfs"]["sha256"]==EMBED_SHA and row["size"]==29596978,"official mirror metadata mismatch"
    fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{EMBED}",dest)
    print("OVERLAP124_EMBED_ASSET",rev,dest.stat().st_size,flush=True)
    with dest.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==EMBED_SHA,"embedding digest mismatch"
    config=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(dest),num_threads=2,debug=False,provider="cpu")
    assert config.validate()
    return sherpa_onnx.SpeakerEmbeddingExtractor(config)
def unit(v):
    v=np.asarray(v,dtype=np.float32);n=np.linalg.norm(v)
    if not np.isfinite(n) or n<1e-6:raise ValueError("empty voice embedding")
    return v/n
def embed(model,x):
    if len(x)<.55*SR or not np.all(np.isfinite(x)) or np.mean(x*x)<1e-8:return None
    s=model.create_stream();s.accept_waveform(SR,np.asarray(x,dtype=np.float32));s.input_finished()
    if not model.is_ready(s):return None
    return unit(model.compute(s))
def anchors(model,x,labels,m,seed):
    # Enrollment is derived only from native diarization. More than one
    # distinct clear sample reduces accidental speaker collisions.
    out={}
    for i,who in enumerate(labels):
        vectors=[]
        if who in seed:
            p=embed(model,seed[who])
            if p is not None:vectors.append(p)
        spans=sorted(intervals(m[i]&(m.sum(axis=0)==1)),key=lambda q:-(q[1]-q[0]))
        for a,b in spans:
            a+=8;b-=8
            if b-a<65:continue
            q=(a+b)//2;l=max(a,q-75);r=min(b,l+150)
            p=embed(model,x[l*FRAME:r*FRAME])
            if p is not None:vectors.append(p)
            if len(vectors)==4:break
        if not vectors:
            # A backchannel speaker may never have a single 1.3s turn.
            # Pool multiple short exclusive sections; require at least
            # 0.75s total real speech and use recording-local identities.
            chunks=[]
            for a,b in spans:
                a+=3;b-=3
                if b-a<9:continue
                x0=x[a*FRAME:b*FRAME]
                if np.mean(x0*x0)>=1e-7:chunks.append(x0)
                if sum(map(len,chunks))>=2.5*SR:break
            if chunks and sum(map(len,chunks))>=.75*SR:
                z=embed(model,np.concatenate(chunks)[:3*SR])
                if z is not None:vectors.append(z)
        if vectors:
            out[who]=unit(np.mean(vectors,axis=0))
    return out
def plan(labels,m,length,enrolled,cap=.55,fixed=False):
    """Candidate cores contain exactly two active, enrolled diarized voices.
    Merge nearby overlap of the same pair; keep bounded overlapping context
    and charge actual input duration. The cores themselves never overlap.
    """
    by=defaultdict(list);count=m.sum(axis=0)
    for i in range(len(labels)):
        for j in range(i+1,len(labels)):
            pair=(labels[i],labels[j])
            if not all(k in enrolled for k in pair):continue
            for a,b in intervals(m[i]&m[j]&(count==2)):
                if b-a>=4:by[pair].append((a,b))
    proposals=[]
    for pair,runs in by.items():
        merged=[]
        for a,b in runs:
            if merged and a-merged[-1][1]<=18 and b-merged[-1][0]<=150:
                merged[-1]=(merged[-1][0],b)
            else:merged.append((a,b))
        for a,b in merged:
            while a<b:
                r=min(a+(100 if fixed else 135),b)
                # Context makes short acknowledgments recognizable. Core
                # only contains native overlap and at most 360ms between runs.
                core_a=a*FRAME;core_b=min(length,r*FRAME)
                l=max(0,core_a-int(.85*SR));h=min(length,core_b+int(.85*SR))
                if h-l<2*SR:
                    l=max(0,min(l,h-2*SR));h=min(length,l+2*SR)
                ix=[labels.index(k) for k in pair]
                local=m[:,l//FRAME:(h+FRAME-1)//FRAME]
                other=[k for k in range(len(labels)) if k not in ix]
                # A short third-speaker edge is tolerated, but do not force a
                # two-source model across a genuine three-way conversation.
                foreign=float(np.mean(np.any(local[other],axis=0))) if other else 0.
                ov=float(np.sum(m[ix[0],a:r]&m[ix[1],a:r]&(count[a:r]==2))*FRAME/SR)
                if foreign<=.18 and ov>=.08:
                    proposals.append((ov/(h-l)*SR,ov,l,h,core_a,core_b,pair))
                a=r
    spent=0;selected=[]
    for _,ov,l,h,a,b,pair in sorted(proposals,key=lambda q:(-q[0],-q[1],q[2])):
        cost=4*SR if fixed else h-l
        if spent+cost>length*cap:continue
        if any(min(b,q["coreEnd"])>max(a,q["coreStart"]) for q in selected):continue
        selected.append(dict(start=l,end=h,coreStart=a,coreEnd=b,pair=pair,overlap=ov))
        spent+=cost
    return sorted(selected,key=lambda q:q["coreStart"]),dict(proposals=len(proposals),windows=len(selected),
      budgetSeconds=spent/SR,detectedOverlapSeconds=float(np.sum(count>=2)*FRAME/SR),
      selectedOverlapSeconds=sum(x["overlap"] for x in selected))
def identity(model,sources,m,labels,pair,enroll):
    """Use local exclusive energy AND recording-level speaker embeddings.
    No forcing a permutation if global voice evidence is insufficient.
    """
    co=m.sum(axis=0)
    local=np.zeros((2,2));sim=np.full((2,2),-1.)
    for k,who in enumerate(pair):
        i=labels.index(who);solo=m[i]&(co==1)
        if solo.sum()>=.12*SR:
            e=np.mean(sources[:,solo]**2,axis=1)+1e-10
            local[k]=np.clip(np.log(e/np.mean(e)),-2.,1.)
        for j,src in enumerate(sources):
            # Embedding on samples where this candidate is predicted active.
            # The native separated waveform is not concatenated with other
            # recording excerpts or used for enrollment.
            active=m[i]
            v=embed(model,src[active])
            if v is not None:sim[k,j]=float(np.dot(v,enroll[who]))
    if np.any(np.max(sim,axis=1)<.15):return None,sim.tolist()
    candidates=[]
    for p in ((0,1),(1,0)):
        s=sum(sim[k,p[k]]+.10*local[k,p[k]] for k in (0,1))
        candidates.append((s,p))
    candidates.sort(reverse=True)
    best=candidates[0][1]
    if candidates[0][0]-candidates[1][0]<.12 or any(sim[i,best[i]]<.15 for i in (0,1)):return None,sim.tolist()
    return best,sim.tolist()
def sample_mask(m,l,h):
    return m[:,np.minimum(np.arange(l,h)//FRAME,m.shape[1]-1)]
def sources(model,session,label,raw,turns,draft,temp):
    tick=time.monotonic()
    labels,m,seed=enrollment(raw,turns,draft);enroll=anchors(model,raw,labels,m,seed)
    trained,noise=(adaptive_overlap.train(raw,turns) if label=="adaptive" else ({},None))
    usable_enroll={k:v for k,v in enroll.items() if label!="adaptive" or k in trained}
    selected,stats=plan(labels,m,len(raw),usable_enroll,fixed=(label=="mossformer"))
    results=[];accepted=[];failures=defaultdict(int)
    for item in selected:
        l,h=item["start"],item["end"];pair=item["pair"];x=raw[l:h]
        try:
            if label=="mossformer":
                # Export has an exact static 4s input. Symmetric zero context
                # outside the actual window; crop at original sample clock.
                pad=4*SR-len(x)
                if pad<0:raise ValueError("fixed separator window exceeds four seconds")
                q=pad//2;xx=np.pad(x,(q,pad-q))
                separated=infer(session,xx,label)[:,q:q+len(x)]
            elif label=="adaptive":
                separated=adaptive_overlap.separate(x,pair,turns,l/SR,trained,noise)
                if separated is None:raise ValueError("missing adaptive speaker dictionary")
            else:separated=infer(session,x,label)
            if not np.all(np.isfinite(separated)) or np.max(np.abs(separated))<1e-5:raise ValueError("empty separated signal")
            local=sample_mask(m,l,h)
            mapping,sim=identity(model,separated,local,labels,pair,enroll)
            method="two-sided"
            if mapping is None:
                rescue=residual_identity(separated,local,labels,pair,sim)
                if rescue is None:failures["ambiguous identity"]+=1;continue
                mapping,evidence=rescue;method="short-residual"
            else:evidence=None
            if label=="adaptive" and tuple(mapping)!=(0,1):
                failures["dictionary identity contradiction"]+=1;continue
            wid=len(accepted);accepted.append(dict(item,window=wid,identity=method))
            for i,who in enumerate(pair):
                src=separated[mapping[i]].copy()
                peak=float(np.max(np.abs(src)))
                if peak<1e-5:raise ValueError("silent speaker")
                # No artificial time compression or resampling. Gain only.
                src*=min(8.,.5/peak)
                p=temp/f"isolated-{wid}-{i}.pcm";src.astype("<f4").tofile(p)
                results.append(dict(path=p,start=l/SR,end=h/SR,speaker=who,margin=method,window=wid))
        except Exception as e:failures[type(e).__name__+":"+str(e)[:100]]+=1
    return results,accepted,dict(stats,enrolled=len(enroll),assigned=len(accepted),shortRescued=sum(x["identity"]=="short-residual" for x in accepted),failed=dict(failures),seconds=time.monotonic()-tick)
def packed_read(model,items,temp):
    """Concatenate short isolated views of one voice into <=18s batches;
    450ms zero guard, retain only words whose native timestamps lie fully
    inside a real clip. Never expose artificial audio or synthetic times."""
    if not items:return [],0.
    by=defaultdict(list)
    for x in items:by[x["speaker"]].append(x)
    packs=[];gap=int(.45*SR)
    for who,rows in by.items():
        chunks=[];mapping=[];pos=0
        def flush():
            if not chunks:return
            path=temp/f"packed-{len(packs)}.pcm"
            np.concatenate(chunks).astype("<f4").tofile(path)
            packs.append(dict(path=path,spans=list(mapping),samples=pos))
        for x in sorted(rows,key=lambda q:q["start"]):
            q=np.fromfile(x["path"],dtype="<f4")
            if pos+len(q)+gap>18*SR and chunks:
                flush();chunks=[];mapping=[];pos=0
            if chunks:chunks.append(np.zeros(gap,dtype=np.float32));pos+=gap
            mapping.append((pos,pos+len(q),x));chunks.append(q);pos+=len(q)
        flush()
    start=time.monotonic();path=temp/"packed-reads.json"
    exe=ROOT/"engine123/hybrid/target/release/voice_reads.exe"
    proc=subprocess.run([exe,model,path,*[q["path"] for q in packs]],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
    if proc.returncode:raise RuntimeError(proc.stderr.decode("utf8","replace")[-400:])
    rows=json.loads(path.read_text())["results"];assert len(rows)==len(packs)
    out=[]
    for p,r in zip(packs,rows):
        assert sum(len(key(w)) for w in r["words"])==len(key(dict(text=r["text"]))),"packed native lexical timestamp mismatch"
        for w in r["words"]:
            a=w["start"]*SR;b=w["end"]*SR
            if not 0<=a<=b<=p["samples"]+.5*SR:raise ValueError("packed recognition clock")
            for l,h,x in p["spans"]:
                if l+.10*SR<=a and b<=h-.10*SR:
                    out.append(dict(w,start=x["start"]+(a-l)/SR,end=x["start"]+(b-l)/SR,speaker=x["speaker"],margin=x["margin"]))
                    break
    return out,time.monotonic()-start
def retain(words,accepted,turns):
    out=[]
    for w in words:
        if not key(w) or not .025<=width(w)<=1.8:continue
        t=mid(w);who=w["speaker"];s=word_support(w,turns)
        if s.get(who,0.)<.55:continue
        if not any(a["coreStart"]/SR-.08<=t<a["coreEnd"]/SR+.08 and who in a["pair"] for a in accepted):continue
        if not any(k!=who and v>=.14 for k,v in s.items()):continue
        if any(key(q)==key(w) and q["speaker"]==who and abs(mid(q)-t)<=.22 for q in out):continue
        out.append(dict(w))
    return out
def replacement(base,usable,selected):
    """Experimental full local replacement, only with real two-source reads
    agreeing with at least part of the primary lexical view. Never promote
    without full-WER/insertions and speaker gates. Original words retained
    in the baseline object.
    """
    out=list(base);n=0
    for a in windows:
        l=a["coreStart"]/SR;r=a["coreEnd"]/SR
        old=[w for w in out if l<=mid(w)<r]
        new=[w for w in recovered if l<=mid(w)<r]
        if not old or set(w["speaker"] for w in new)!=set(a["pair"]):continue
        if not any(key(p)==key(q) and abs(mid(p)-mid(q))<.5 for p in old for q in new):continue
        if len(new)<len(old) or len(new)>len(old)*2+3:continue
        out=[w for w in out if not l<=mid(w)<r]+new;n+=1
    return sorted(out,key=lambda w:(w["start"],-1 if w["speaker"] is None else w["speaker"])),n
def overlap_metrics(ref,words,turns):
    # Exact same raw-WER tokenization as existing project, sorted by onset.
    rr=sorted(reference_rows(ref),key=lambda q:(q[1],q[3]));hh=sorted(hypothesis_rows(doc(words,turns)),key=lambda q:(q[1],q[3]))
    raw=diagnose(rr,hh);ov=overlapping(rr);categories=raw["categories"];cat=categories["overlap"]
    # Additional order-independent but time-bounded one-to-one lexical
    # recovery. Matching is by token and onset within 600ms, no duplicate
    # credit or counting nearby repetitions twice.
    rby=defaultdict(list);hby=defaultdict(list)
    for i,x in enumerate(rr):rby[x[0]].append(i)
    for j,x in enumerate(hh):hby[x[0]].append(j)
    pairs=[]
    for token,ii in rby.items():
        jj=hby.get(token,[])
        if not jj:continue
        cost=np.array([[abs(rr[i][1]-hh[j][1]) if abs(rr[i][1]-hh[j][1])<=.6 else 100. for j in jj] for i in ii])
        a,b=linear_sum_assignment(cost)
        pairs.extend((ii[x],jj[y]) for x,y in zip(a,b) if cost[x,y]<100)
    # Map anonymous speaker IDs using matched EXCLUSIVE words only, then
    # assess overlap-specific attribution without using overlap labels.
    ra=sorted({x[3] for x in rr});ha=sorted({x[3] for x in hh if x[3].startswith("Speaker ")})
    matrix=np.zeros((len(ra),len(ha)),dtype=int)
    for i,j in pairs:
        if not ov[i] and hh[j][3] in ha:matrix[ra.index(rr[i][3]),ha.index(hh[j][3])]+=1
    mapping={}
    if matrix.size:
        aa,bb=linear_sum_assignment(matrix,maximize=True)
        mapping={ha[b]:ra[a] for a,b in zip(aa,bb) if matrix[a,b]>0}
    matched=sum(ov[i] for i,j in pairs)
    correct=sum(ov[i] and rr[i][3]==mapping.get(hh[j][3]) for i,j in pairs)
    total=sum(ov)
    matched_by_ref={i:j for i,j in pairs}
    # Diagnose missed detection versus missed ASR, only after hypotheses
    # have been frozen. The global identity map comes from exclusive words.
    # A "detected" overlap here requires both predicted voice activity AND
    # the correct anonymous identity for the reference voice.
    detections=defaultdict(int);duration_bins=defaultdict(lambda:dict(reference=0,matched=0,speakerCorrect=0))
    for i,(token,a,b,who) in enumerate(rr):
        if not ov[i]:continue
        j=matched_by_ref.get(i);lex=(j is not None);sp=bool(lex and who==mapping.get(hh[j][3]))
        binname="under250ms" if b-a<.25 else "250msAndLonger"
        duration_bins[binname]["reference"]+=1
        duration_bins[binname]["matched"]+=int(lex)
        duration_bins[binname]["speakerCorrect"]+=int(sp)
        native={q["speaker"] for q in turns if min(q["end"],b)-max(q["start"],a)>=min(.03,(b-a)*.35)}
        has_overlap=len(native)>=2
        has_target=any(mapping.get(f"Speaker {k+1}")==who for k in native)
        detected=has_overlap and has_target
        detections["overlapDetected"]+=int(has_overlap)
        detections["overlapWithCorrectTargetActivity"]+=int(detected)
        if not sp:
            detections["speakerAttributedFailure"]+=1
            detections["failureWithCorrectActivity" if detected else "failureWithoutCorrectActivity"]+=1
        if not lex:detections["lexicalMissWithCorrectActivity" if detected else "lexicalMissWithoutCorrectActivity"]+=1
    exclusive_ref=len(rr)-total
    exclusive_match=sum(not ov[i] for i,j in pairs)
    exclusive_good=sum(not ov[i] and rr[i][3]==mapping.get(hh[j][3]) for i,j in pairs)
    return dict(wer=raw["wer"],edits=raw["edits"],reference=raw["reference"],categories=categories,
      overlapReference=total,overlapChronologicalErrors=cat.get("deletions",0)+cat.get("substitutions",0),
      overlapTimeLexicalMatched=matched,overlapTimeSpeakerCorrect=correct,
      overlapChronologicalErrorRate=100*(cat.get("deletions",0)+cat.get("substitutions",0))/max(1,total),
      overlapTimedLexicalMissRate=100*(total-matched)/max(1,total),
      overlapTimedSpeakerMissRate=100*(total-correct)/max(1,total),
      overallTimedLexicalMatched=len(pairs),overallTimedSpeakerCorrect=exclusive_good+correct,
      exclusiveReference=exclusive_ref,exclusiveTimedLexicalMatched=exclusive_match,exclusiveTimedSpeakerCorrect=exclusive_good,
      overlapFailureDecomposition=dict(detections),overlapDurationBins=dict(duration_bins))
def candidate(fmt,audio,ref,model,session,label):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        raw,draft_model,base_time=native_pipeline(fmt,audio,temp,.20)
        turns=raw["diarization"];draft=raw["draft"];cond=raw["conditioned"]
        primary,_=assign(draft,turns,[])
        if cond and any(key(w) for w in cond):
            base,_,_=lattice(draft,cond,turns,False);base,_=assign(base,turns,cond)
            base,_,_=residual_recovery(base,cond,turns);base,_=assign(base,turns,cond)
        else:base=primary
        baseline_time=time.monotonic()-tick
        items,windows,stats=sources(model,session,label,audio,turns,primary,temp)
        # Reuse one native recognizer for every isolated stream.
        reads,read_seconds=packed_read(draft_model,items,temp)
        recovered=retain(reads,windows,turns)
        processing=time.monotonic()-tick
        variants=[]
        for mode in ("strict-additive","short-additive","strict-replace-local","short-replace-local"):
            start=time.monotonic()
            usable=[w for w in recovered if not mode.startswith("strict") or w.get("margin")=="two-sided"]
            selected=[w for w in windows if not mode.startswith("strict") or w["identity"]=="two-sided"]
            if usable:
                if mode.endswith("additive"):
                    out,_,_=lattice(draft,cond+usable,turns,False);out,_=assign(out,turns,cond+usable)
                    out,_,_=residual_recovery(out,cond+usable,turns);out,_=assign(out,turns,cond+usable);replaced=0
                else:out,replaced=replacement(base,recovered,windows)
            else:out=base;replaced=0
            elapsed=processing+time.monotonic()-start
            variants.append(dict(mode=mode,seconds=elapsed,speed=length/elapsed,replaced=replaced,metrics=overlap_metrics(ref,out,turns)))
        return dict(draft=overlap_metrics(ref,primary,turns),baseline=overlap_metrics(ref,base,turns),
           baselineSeconds=baseline_time,baselineSpeed=length/baseline_time,plan=stats,readSeconds=read_seconds,
           words=len(reads),retained=len(recovered),shortWords=sum(w.get("margin")=="short-residual" for w in recovered),verificationFailure=bool(stats["windows"] and (not items or not recovered)),variants=variants)
def test():
    labels=[0,1,2];m=np.zeros((3,500),bool);m[0,:260]=1;m[1,150:350]=1;m[2,400:]=1
    plan_rows,stats=plan(labels,m,500*FRAME,{0:None,1:None,2:None},.8)
    assert plan_rows and all(x["pair"]==(0,1) for x in plan_rows)
    assert stats["budgetSeconds"]<=.8*500*FRAME/SR
    ref=[(0.,.4,"yes","a"),(.1,.5,"yes","b")]
    w=[dict(text="yes",start=0.,end=.4,speaker=0)]
    a=overlap_metrics(ref,w,[])
    assert a["overlapReference"]==2 and a["overlapTimeLexicalMatched"]==1
    assert a["overlapChronologicalErrors"]==1
    print("OVERLAP124_TESTS_PASS",flush=True)
if __name__=="__main__":
    test()
    from fixtures import DIR
    from meeting_fixed import prepare
    import maptask
    family=os.environ["QA_CASE"];fmt=os.environ["TM_INT_FORMAT"];label=os.environ["QA_SEPARATOR"]
    cases=[("AMI-"+n,lambda n=n,s=s:prepare(n,DIR,s,120)) for n,s in (("ES2004a",780),("ES2011a",730),("ES2009a",1130))] if family=="ami" else [("MapTask-"+c[0],lambda c=c:maptask.prepare(c,DIR,APP/"models"/"fixture-lab")) for c in maptask.DEV]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);tick=time.monotonic();model=embedding_model(folder)
        if label!="adaptive":
            path=get_model(folder,label);opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
            session=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
        else:session=None
        print("OVERLAP124_MODEL_LOAD",label,time.monotonic()-tick,flush=True)
        failed=0
        for name,prep in cases:
            try:
                ref=prep()
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                r=candidate(fmt,audio,ref,model,session,label)
                print("OVERLAP124",json.dumps(dict(case=name,separator=label,scope="actual mixed-mono development, no queue; fixed 4s separator input correctly padded and charged; warm separator/embedding models, decoder cold",**r)),flush=True)
            except Exception as e:failed+=1;print("OVERLAP124_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
        if failed:raise SystemExit(f"{failed} failed overlap research cases")
