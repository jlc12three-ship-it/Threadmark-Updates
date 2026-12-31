"""Experimental dual-model evidence for two simultaneous speech estimates."""
import numpy as np
RATE=16000

def probe(x,estimates,spans,extractors):
    from refine_short_turns import embedding
    from overlap_review import joint_frames
    # True simultaneous voiced support, not stitched complementary fragments.
    n=len(x)//320
    centers=(np.arange(n)+.5)*.02
    power=np.mean(estimates[:,:n*320].reshape(2,n,320)**2,axis=2)
    live=np.stack([np.logical_or.reduce([(centers>=a)&(centers<b) for a,b in rows]) if rows else np.zeros(n,dtype=bool) for rows in spans])
    both=np.all(live & (power>=np.maximum(1e-9,.05*power.mean(axis=1,keepdims=True))),axis=0)
    anyvoice=np.any(live,axis=0)
    whole=[];parts=[]
    for model in extractors:
        samples=[np.concatenate([s[round(a*RATE):round(b*RATE)] for a,b in intervals]) if intervals else s[:0] for s,intervals in zip(estimates,spans)]
        vec=[embedding(model,s) if len(s)>=1.5*RATE else None for s in samples]
        mix=embedding(model,x)
        similarities=dict(cross=None,mixture=None)
        if all(v is not None for v in vec):
            similarities['cross']=float(vec[0]@vec[1])
            if mix is not None:similarities['mixture']=[float(mix@v) for v in vec]
        whole.append(similarities)
        # Observe both estimates over the same time windows, each with
        # sufficient concurrent speech, not stitched across turns.
        windows=[]
        for a in range(0,n-100+1,100):
            if both[a:a+100].sum()<40:continue
            e=[embedding(model,z[a*320:(a+100)*320]) for z in estimates]
            if all(v is not None for v in e):windows.append(e)
        if len(windows)>=2:
            u=np.asarray(windows)
            same=[float(u[0,k]@u[1,k]) for k in range(2)]
            cross=[float(u[i,0]@u[i,1]) for i in range(len(u))]
            parts.append(dict(windows=len(u),same=same,cross=cross))
        else:parts.append(dict(windows=len(windows)))
    levels=np.std(estimates,axis=1)
    return dict(whole=whole,parts=parts,joint=round(float(both.sum()/50),2),
                joint_fraction=round(float(both.sum()/max(1,anyvoice.sum())),3),
                levels=float(min(levels)/max(1e-8,max(levels))))
