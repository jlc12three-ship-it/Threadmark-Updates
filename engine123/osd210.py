"""Independent, bounded powerset overlap hints from public sherpa export.
Do not invent identities or change the primary transcript. Match anonymous
local slots to existing clean native exclusive activity before proposing
a second active voice. No reference text or audio channels enter detection.
"""
from pathlib import Path
import sys,time,hashlib,urllib.request,tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
import numpy as np
from posterior158 import checked
from packed_target_plan import intervals
SR=16000;FRAME=160;WINDOW=160000;SHIFT=270;RECEPTIVE=991;N=(WINDOW-RECEPTIVE)//SHIFT+1
URL='https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2'
SHA='d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d'
PAIRS=((0,1),(0,2),(1,2))
def provision(folder):
    # Official publicly distributed MIT licensed export, validated against
    # SHA256 published for the byte-identical release mirror.
    archive=folder/'segmentation.tar.bz2';dst=folder/'segmentation.onnx';n=0
    with urllib.request.urlopen(URL,timeout=120) as r,archive.open('wb') as f:
        while chunk:=r.read(1024*1024):
            n+=len(chunk);assert n<=16_000_000
            f.write(chunk)
    with tarfile.open(archive,'r:bz2') as t:
        matches=[m for m in t.getmembers() if m.name.removeprefix('./')=='sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx']
        assert len(matches)==1
        member=matches[0]
        assert member.isfile() and 0<member.size<2_000_000
        data=t.extractfile(member).read()
        assert len(data)==member.size and hashlib.sha256(data).hexdigest()==SHA
        dst.write_bytes(data)
    archive.unlink()
    print('OSD202_MODEL_VERIFIED',len(data),flush=True)
    return dst
def model(path):
    import onnxruntime as ort
    ort.disable_telemetry_events();o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.log_severity_level=3
    o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
    m=s.get_modelmeta().custom_metadata_map
    for k,v in dict(sample_rate=SR,window_size=WINDOW,receptive_field_size=RECEPTIVE,receptive_field_shift=SHIFT,num_classes=7,powerset_max_classes=2,num_speakers=3).items():
        assert int(m[k])==v,(k,m.get(k))
    assert len(s.get_inputs())==len(s.get_outputs())==1 and s.get_inputs()[0].name=='x' and s.get_outputs()[0].name=='y'
    return s
def probabilities(y):
    y=np.asarray(y,np.float64)
    assert y.shape==(1,N,7) and np.isfinite(y).all()
    p=y[0]
    if np.min(p)<0.:p=np.exp(p)
    assert np.min(p)>=0. and np.max(p)<=1.0001 and np.max(np.abs(p.sum(axis=1)-1.))<.005
    return p/np.sum(p,axis=1,keepdims=True)
def window(audio,start):
    # Fixed original sample clock, pad only outside recording.
    x=np.zeros(WINDOW,np.float32);l=max(0,start);r=min(len(audio),start+WINDOW)
    if l<r:x[l-start:r-start]=audio[l:r]
    return x
def slot_map(prob,native_p,native_binary,labels,valid):
    # Only high-confidence SINGLETON observations anchor local slots.
    # No slot is forced if it lacks clear existing speaker evidence.
    assert prob.shape[1]==7 and native_binary.shape==(len(labels),len(prob))
    active=native_binary.sum(axis=0)==1
    votes={}
    for slot in range(3):
        mask=valid&active&(prob[:,slot+1]>=.60)
        counts=[]
        for i,who in enumerate(labels):
            other=np.max(np.delete(native_p,who,axis=1),axis=1)
            counts.append(int(np.count_nonzero(mask&native_binary[i]&(native_p[:,who]>=.60)&(other<=.30))))
        if sum(counts)<12:continue
        j=int(np.argmax(counts))
        if counts[j]>=12 and counts[j]/sum(counts)>=.80:votes[slot]=labels[j]
    # Reject ambiguous many-to-one assignment, instead of relabelling.
    return {k:v for k,v in votes.items() if list(votes.values()).count(v)==1}
def hints_from_window(prob,start,core_l,core_r,p,binary,labels,length,identity_hook=None):
    n=len(p);centers=start+(RECEPTIVE-1)/2+np.arange(N)*SHIFT
    valid=(centers>=0)&(centers<length)
    idx=np.clip((centers/FRAME).astype(int),0,n-1)
    identity=slot_map(prob,p[idx],binary[:,idx],labels,valid)
    if identity_hook is not None:identity=identity_hook(identity)
    if len(identity)<2:return [],len(identity)
    a=max(0,core_l//FRAME);b=min(n,(core_r+FRAME-1)//FRAME)
    frame_ids=np.arange(a,b);t=(frame_ids+.5)*FRAME
    k=np.rint((t-start-(RECEPTIVE-1)/2)/SHIFT).astype(int)
    mask=(k>=0)&(k<N)&(t<length);k=np.clip(k,0,N-1)
    co=binary[:,frame_ids].sum(axis=0)
    result=[]
    for index,(s0,s1) in enumerate(PAIRS,4):
        if s0 not in identity or s1 not in identity:continue
        w0,w1=identity[s0],identity[s1]
        q=prob[k,index]
        for missing,known in ((w0,w1),(w1,w0)):
            i,j=labels.index(missing),labels.index(known)
            good=mask&(co==1)&(~binary[i,frame_ids])&binary[j,frame_ids]&(p[frame_ids,missing]>=.12)&(p[frame_ids,known]>=.55)&(q>=.60)
            for l,r in intervals(good):
                if 7<=r-l<=150:
                    result.append((missing,a+l,a+r,float(np.mean(q[l:r]))))
    return result,len(identity)
def propose(audio,raw,turns,path,deadline,identity_hook=None):
    p=checked(raw,len(audio),turns);n=(len(audio)+FRAME-1)//FRAME
    p=np.pad(p,((0,max(0,n-len(p))),(0,0)))[:n]
    labels=sorted({q['speaker'] for q in turns});stats=dict(windows=0,eligibleWindows=0,mappedSlots=0,proposedSpans=0,proposedSeconds=0.,skippedDeadline=0)
    if len(labels)<2:return list(turns),[],raw,stats
    t=(np.arange(n)+.5)*FRAME/SR;binary=np.zeros((len(labels),n),bool)
    for q in turns:binary[labels.index(q['speaker'])]|=(t>=q['start'])&(t<q['end'])
    risk=((~binary)&(p[:,labels].T>=.12)&(binary.sum(axis=0)==1)).sum(axis=0)
    # 8s disjoint valid cores with 1 second true context either side.
    candidates=[]
    for a in range(0,n,800):
        b=min(n,a+800);mass=int(np.count_nonzero(risk[a:b]))
        if mass>=6:candidates.append((mass,a,b))
    stats['eligibleWindows']=len(candidates)
    if not candidates or deadline-time.monotonic()<3.:return list(turns),[],raw,stats
    s=model(path);found=[]
    for _,a,b in sorted(candidates,reverse=True):
        if stats['windows']>=8 or deadline-time.monotonic()<2.5:
            stats['skippedDeadline']+=1;continue
        start=a*FRAME-SR;x=window(audio,start)
        prob=probabilities(s.run(['y'],{'x':x[None,None]})[0])
        hook=(lambda identity:identity_hook(prob,start,identity)) if identity_hook is not None else None
        hs,mapped=hints_from_window(prob,start,a*FRAME,min(len(audio),b*FRAME),p,binary,labels,len(audio),hook)
        found.extend(hs);stats['windows']+=1;stats['mappedSlots']+=mapped
    # Boost only the independently mapped existing voice inside actual
    # accepted hint spans. Keep original native posteriors everywhere else.
    boost=p.copy();hints=[]
    # Prevent two provisional missing identities competing in one frame.
    seen={}
    for who,a,b,q in found:
        for j in range(a,b):seen.setdefault(j,set()).add(who)
    for who,a,b,q in found:
        good=np.array([len(seen[j])==1 for j in range(a,b)])
        for l,r in intervals(good):
            if r-l<7:continue
            l+=a;r+=a
            hints.append(dict(start=l*FRAME/SR,end=min(len(audio),r*FRAME)/SR,speaker=who))
            boost[l:r,who]=np.maximum(boost[l:r,who],min(.75,q))
    stats['proposedSpans']=len(hints);stats['proposedSeconds']=sum(h['end']-h['start'] for h in hints)
    if not hints:return list(turns),[],raw,stats
    return list(turns)+hints,hints,dict(raw,rawActivity10ms=boost.tolist()),stats
def test():
    # Known exact frame clock and label-permutation mapping.
    assert N==589
    p=np.zeros((N,7));p[:,0]=1;p[10:40]=0;p[10:40,2]=1;p[60:90]=0;p[60:90,1]=1
    native=np.zeros((N,2));native[10:40,0]=.9;native[60:90,1]=.9
    binary=(native.T>=.5);valid=np.ones(N,bool)
    assert slot_map(p,native,binary,[0,1],valid)=={0:1,1:0}
    p[60:90,1]=0;p[60:90,3]=1;native[60:90,1]=0;native[60:90,0]=.9
    assert slot_map(p,native,native.T>=.5,[0,1],valid)=={}
    # Synthetic slot mapping + exact proposed overlap for a native
    # subthreshold voice. A disputed assignment must emit no hint.
    t=(np.arange(1000)+.5)*FRAME/SR
    rawp=np.zeros((1000,2));rawp[(t>=.5)&(t<2.),0]=.9
    rawp[(t>=3.)&(t<5.),1]=.9;rawp[(t>=4.)&(t<4.3),0]=.3
    rbin=rawp.T>=.5
    clock=((RECEPTIVE-1)/2+np.arange(N)*SHIFT)/SR
    y=np.zeros((N,7));y[:,0]=1
    for lo,hi,cls in ((.5,2.,1),(3.,5.,2),(4.,4.3,4)):
        v=(clock>=lo)&(clock<hi);y[v]=0;y[v,cls]=1
    hs,slots=hints_from_window(y,0,0,WINDOW,rawp,rbin,[0,1],WINDOW)
    assert slots==2 and len(hs)==1 and hs[0][0]==0 and hs[0][1]>=399 and hs[0][2]<=431
    assert not hints_from_window(y,0,0,3*SR,rawp,rbin,[0,1],WINDOW)[0]
    rawp[:,0]=0;rbin=rawp.T>=.5
    assert not hints_from_window(y,0,0,WINDOW,rawp,rbin,[0,1],WINDOW)[0]
    assert np.allclose(probabilities(np.log(np.full((1,N,7),1/7))),1/7)
    x=window(np.ones(SR,np.float32),-SR)
    assert np.all(x[:SR]==0) and np.all(x[SR:2*SR]==1) and np.all(x[2*SR:]==0)
    print('OSD202_TESTS_PASS',flush=True)
if __name__=='__main__':test()
