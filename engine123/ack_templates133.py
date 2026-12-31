"""Recording-local short acknowledgement classifier, experimental.
Only learn lexical classes already observed in clear baseline speech.
No reference annotations, external model, or generative text at runtime.
"""
import numpy as np
from scipy.signal import stft
from scipy.fft import dct
from scipy.spatial.distance import cdist
SR=16000;FFT=512;HOP=160;WIN=400;EPS=1e-8
ACK={"yes","yeah","yep","no","nah","okay","ok","right","uh","um","mm","hmm","mhm","erm","ah","oh"}

def melbank():
    hz=lambda m:700.*(10**(m/2595.)-1.)
    mel=lambda f:2595.*np.log10(1.+f/700.)
    edges=hz(np.linspace(mel(100),mel(7500),28))
    freq=np.arange(FFT//2+1)*SR/FFT
    return np.stack([np.maximum(0.,np.minimum((freq-l)/(m-l),(r-freq)/(r-m))) for l,m,r in zip(edges[:-2],edges[1:-1],edges[2:])]).astype(np.float32)
BANK=melbank()
def features(x):
    x=np.asarray(x,np.float32)
    if len(x)<.055*SR or len(x)>.95*SR or not np.isfinite(x).all() or np.mean(x*x)<1e-9:return None
    if len(x)<WIN:x=np.pad(x,(0,WIN-len(x)))
    # Acoustic shape from actual sound; ignore the energy coefficient to
    # reduce gain dependence, retain time variation for syllable structure.
    _,_,z=stft(x,fs=SR,nperseg=WIN,noverlap=WIN-HOP,nfft=FFT,boundary="zeros",padded=True)
    p=np.abs(z)**2
    energy=p.sum(axis=0)
    keep=energy>=max(1e-9,energy.max()*.015)
    if keep.sum()<4:return None
    i=np.flatnonzero(keep);lo=max(0,i[0]-1);hi=min(len(keep),i[-1]+2)
    m=np.log(np.maximum(BANK@p[:,lo:hi],1e-9))
    c=dct(m,axis=0,norm="ortho")[1:13].T
    delta=np.diff(c,axis=0,prepend=c[:1])
    return np.c_[c,delta*.6].astype(np.float32)
def distance(a,b):
    n,m=len(a),len(b)
    if min(n,m)<3 or max(n,m)/min(n,m)>2.15:return 1e6
    cost=cdist(a,b,"sqeuclidean")/a.shape[1]
    dp=np.full((n+1,m+1),1e6);steps=np.zeros((n+1,m+1),np.int16);dp[0,0]=0.
    # Bound warping and penalize excessive repetition of one frame.
    for i in range(1,n+1):
        for j in range(1,m+1):
            if abs(i/n-j/m)>.42:continue
            opts=((dp[i-1,j-1],i-1,j-1),(dp[i-1,j]+.035,i-1,j),(dp[i,j-1]+.035,i,j-1))
            v,ii,jj=min(opts);dp[i,j]=v+cost[i-1,j-1];steps[i,j]=steps[ii,jj]+1
    return float(dp[n,m]/max(1,steps[n,m]))
def predict(f,who,rows,mu,sd,exclude=-1):
    x=np.clip((f-mu)/sd,-5.,5.);scores={}
    for i,q in enumerate(rows):
        if i==exclude:continue
        # Negative speech samples compete against known acknowledgement
        # templates, not a softmax forced to emit one of the classes.
        label=q["label"]
        if label!="<other>" and q["speaker"]!=who:continue
        d=distance(x,q["normalized"])
        scores[label]=min(scores.get(label,1e6),d)
    rank=sorted(scores.items(),key=lambda q:q[1])
    if not rank:return None
    label,dist=rank[0];margin=(rank[1][1]-dist) if len(rank)>1 else 0.
    return label,float(dist),float(margin)
def calibrate(examples):
    # Deterministic cap for repeated common tokens and non-vocabulary
    # negatives; never train on candidate overlap snippets.
    rows=[];counts={}
    for q in examples:
        k=(q["speaker"],q["label"])
        if counts.get(k,0)>=(24 if q["label"]=="<other>" else 7):continue
        counts[k]=counts.get(k,0)+1;rows.append(dict(q))
    if len(rows)<12:return None,dict(examples=len(rows),reason="insufficient clear examples")
    labels={q["label"] for q in rows if q["label"]!="<other>"}
    allowed={(s,k) for (s,k),n in counts.items() if k in labels and n>=2}
    if not allowed:return None,dict(examples=len(rows),reason="no repeated same-voice class")
    f=np.concatenate([q["f"] for q in rows],axis=0);mu=f.mean(axis=0);sd=np.maximum(f.std(axis=0),.30)
    for q in rows:q["normalized"]=np.clip((q["f"]-mu)/sd,-5.,5.)
    checks=[]
    for i,q in enumerate(rows):
        v=predict(q["f"],q["speaker"],rows,mu,sd,i)
        if v is None:continue
        k,d,m=v
        if (q["speaker"],k) in allowed:checks.append((d,m,k==q["label"],q["speaker"],k))
    # Leave-one-example-out calibration on first-pass pseudo-labels
    # only. Require high precision and at least four successes.
    grid=sorted({q[0] for q in checks if q[2]})
    best=None
    for limit in grid:
        for margin in (.03,.06,.10,.18,.30):
            take=[q for q in checks if q[0]<=limit and q[1]>=margin]
            good=sum(q[2] for q in take)
            if good<4 or good/max(1,len(take))<.90:continue
            rank=(good,-len(take),-limit,margin)
            if best is None or rank>best[0]:best=(rank,limit,margin,take)
    if best is None:return None,dict(examples=len(rows),eligibleClasses=len(allowed),reason="pseudo-label calibration rejected")
    _,limit,margin,take=best
    verified={(q[3],q[4]) for q in take if q[2]}
    return (rows,mu,sd,limit,margin,verified),dict(examples=len(rows),eligibleClasses=len(allowed),
           acceptedClasses=len(verified),pseudoValidation=len(take),pseudoCorrect=sum(q[2] for q in take),distanceLimit=limit,marginLimit=margin)
def classify(x,who,model):
    if model is None:return None
    f=features(x)
    if f is None:return None
    rows,mu,sd,limit,margin,verified=model
    q=predict(f,who,rows,mu,sd)
    if q is None:return None
    label,d,m=q
    if (who,label) not in verified or d>limit or m<margin:return None
    return dict(text=label,distance=d,margin=m)
def test():
    # Synthetic acoustic patterns test classifier mechanics, not speech.
    rows=[]
    for j,(name,f) in enumerate((("yes",350),("no",650),("<other>",1100))):
        for i in range(5):
            t=np.arange(int((.25+i*.008)*SR))/SR
            x=(.12*np.sin(2*np.pi*(f*t+12*t*t))+.03*np.sin(4*np.pi*f*t))*np.hanning(len(t))
            rows.append(dict(label=name,speaker=0,f=features(x)))
    model,stats=calibrate(rows)
    assert model is not None,stats
    t=np.arange(int(.27*SR))/SR;x=(.12*np.sin(2*np.pi*(350*t+12*t*t))+.03*np.sin(4*np.pi*350*t))*np.hanning(len(t))
    hit=classify(x,0,model);assert hit and hit["text"]=="yes",hit
    assert classify(x,1,model) is None
    print("ACK133_TESTS_PASS",stats,flush=True)
if __name__=="__main__":test()
