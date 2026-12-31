"""Research-only PS4 target-speaker extraction pilot on MapTask.
Official model training includes AMI; do not test against frozen holdout or
use it for release qualification without a training-split/license audit.
No user audio, external inference service or model redistribution.
"""
from pathlib import Path
import os,sys,time,json,tempfile,wave,hashlib,urllib.request,ast,importlib.util
ROOT=Path(__file__).resolve().parents[1];APP=Path.cwd()
sys.path[:0]=[str(ROOT/p) for p in ("engine123","engine122","engine121","engine120","engine119","engine118","engine114","prior/speech")]+[str(APP/"engine"),str(APP)]
import numpy as np
import torch
from vox_trial import native_pipeline,SR,enrollment
import rawpair124 as rawpair
import packed_target_plan as packing
import overlap124 as core
from local_overlap_fusion import local_merge
from overlap_metrics124 import overlap_metrics
from draft_assets import fetch
REPO="TaurenMountain/PS4"
REV="8feb7a1b3da1264659f155c42bfb40a5be88d730"
WEIGHT_SHA="3d5621c89e4af7d6a42180604aa191962636826b244c86cc3ac5bc2508064196"

def prepare(folder):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",timeout=60) as r:meta=json.load(r)
    assert meta["sha"]==REV
    files={x["rfilename"]:x for x in meta["siblings"]}
    weight=folder/"checkpoint_epoch037.pt";script=folder/"inference.py"
    for dest in (weight,script):
        row=files[dest.name];assert 0<row["size"]<400_000_000
        fetch(f"https://huggingface.co/{REPO}/resolve/{REV}/{dest.name}",dest)
        assert dest.stat().st_size==row["size"]
        if dest==weight:
            assert row["lfs"]["sha256"]==WEIGHT_SHA
            with dest.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==WEIGHT_SHA
        else:
            data=dest.read_bytes()
            assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==row["blobId"]
    # Audit imports and obvious arbitrary-code/network entry points; the
    # pinned official script is used only inside isolated CI without secrets.
    tree=ast.parse(script.read_text(encoding="utf8"))
    allow={"argparse","os","sys","pathlib","typing","numpy","torch","torchaudio"}
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):assert all(x.name.split(".")[0] in allow for x in node.names)
        if isinstance(node,ast.ImportFrom):assert node.level==0 and node.module.split(".")[0] in allow
        if isinstance(node,ast.Call):
            f=node.func
            assert not isinstance(f,ast.Name) or f.id not in {"exec","eval","compile","__import__"}
            assert not isinstance(f,ast.Attribute) or f.attr not in {"system","popen","urlopen","connect","download_url_to_file"}
    spec=importlib.util.spec_from_file_location("ps4_pinned_lab",script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    device=torch.device("cpu");tick=time.monotonic();model=module.build_model(device)
    # Do not execute the upstream unrestricted checkpoint loader.
    ckpt=torch.load(weight,map_location="cpu",weights_only=True)
    state=ckpt["model"] if "model" in ckpt else ckpt.get("state_dict",ckpt)
    assert isinstance(state,dict)
    missing,unexpected=model.load_state_dict(state,strict=False)
    required={name for name,_ in model.named_parameters()}
    if any(name in required for name in missing):raise ValueError("missing learned model parameter")
    model.eval(); del ckpt,state
    print("PS4_128_ASSET",REV,WEIGHT_SHA,"missing buffers",len(missing),"unused entries",len(unexpected),"loadSeconds",time.monotonic()-tick,flush=True)
    return module,model,device

def candidate(case,fmt,audio,ref,embed,ps4):
    length=len(audio)/SR
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d);tick=time.monotonic()
        raw,draft_model,_=native_pipeline(fmt,audio,temp,.20)
        turns=raw["diarization"];draft=raw["draft"];base=rawpair.fused(draft,raw["conditioned"],turns)
        base_seconds=time.monotonic()-tick
        print("PS4_128_BASE",json.dumps(dict(case=case,metrics=overlap_metrics(ref,base,turns),seconds=base_seconds,speed=length/base_seconds)),flush=True)
        tick=time.monotonic();labels,m,seed=enrollment(audio,turns,base);vectors=core.anchors(embed,audio,labels,m,seed)
        p,stat=packing.plan(audio,turns,base,.25,context="utterance")
        module,model,device=ps4;items=[];cores=[];actual=0;attempted=0;reject=0;skipped=0;cost=0.
        for pack in p["packs"]:
            who=pack["speaker"]
            if who not in seed or who not in vectors:skipped+=len(pack["pieces"]);continue
            e=np.asarray(seed[who],dtype=np.float32)
            enroll=torch.from_numpy(e/max(1e-5,float(np.max(abs(e))))).reshape(1,-1)
            for piece in pack["pieces"]:
                l,r=piece["window"]
                x=np.asarray(audio[l:r],dtype=np.float32)
                if len(x)<.65*SR or len(x)>10*SR:skipped+=1;continue
                # Diagnostic hard cap: avoid a full-file heavyweight pass.
                if actual+len(x)>.25*len(audio):skipped+=1;continue
                if cost>45.:skipped+=1;continue
                actual+=len(x);attempted+=1;t0=time.monotonic()
                mixture=torch.from_numpy(x/max(1e-5,float(np.max(abs(x))))).reshape(1,-1)
                with torch.inference_mode():y=module.extract_speaker(model,mixture,enroll,device).detach().cpu().numpy().reshape(-1).astype(np.float32)
                cost+=time.monotonic()-t0
                if len(y)!=len(x) or not np.all(np.isfinite(y)) or np.max(abs(y))<1e-5:reject+=1;continue
                a=core.sample_mask(m,l,r)[labels.index(who)]
                v=core.embed(embed,y[a])
                if v is None:reject+=1;continue
                score=float(np.dot(v,vectors[who]));others=[float(np.dot(v,q)) for k,q in vectors.items() if k!=who]
                if score<.40 or (others and score-max(others)<.12):reject+=1;continue
                peak=float(np.max(abs(y)));y*=min(8.,.5/peak)
                path=temp/f"ps4-{len(items)}.pcm";y.tofile(path)
                items.append(dict(path=path,start=l/SR,end=r/SR,speaker=who,margin="target-verified",window=len(items)))
                cores.extend((a/SR,b/SR) for a,b in piece["cores"])
        reads,_=core.packed_read(draft_model,items,temp)
        phase=time.monotonic()-tick
        t=time.monotonic();out,alts,stats=local_merge(base,reads,turns,cores,True)
        elapsed=base_seconds+phase+time.monotonic()-t
        print("PS4_128_RESULT",json.dumps(dict(case=case,metrics=overlap_metrics(ref,out,turns),seconds=elapsed,speed=length/elapsed,
          actualDecodedAudio=actual/SR,extractSeconds=cost,attempted=attempted,accepted=len(items),rejected=reject,skipped=skipped,rawWords=len(reads),fusion=stats,plan=stat,
          scope="mixed mono development; warm PS4 and embeddings; cold native+verification; no queue")),flush=True)

if __name__=="__main__":
    from fixtures import DIR
    import maptask
    fmt=os.environ["TM_INT_FORMAT"]
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);ps4=prepare(folder);embed=core.embedding_model(folder)
        failed=0
        for c in maptask.DEV:
            if c[0] not in ("q3ec4","q4nc4"):continue
            name="MapTask-"+c[0]
            try:
                ref=maptask.prepare(c,DIR,APP/"models"/"fixture-lab")
                with wave.open(str(DIR/"meeting.wav"),"rb") as f:
                    assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,SR,2)
                    audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
                candidate(name,fmt,audio,ref,embed,ps4)
            except Exception as e:failed+=1;print("PS4_128_FAILURE",name,type(e).__name__,str(e)[:400],flush=True)
        if failed:raise SystemExit(f"{failed} incomplete PS4 pilot cases")
