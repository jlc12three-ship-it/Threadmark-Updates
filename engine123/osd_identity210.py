"""Conservative recording-local identity mapping for previously unmapped
independent OSD slots. Two non-overlapping actual high-singleton waveform
excerpts must independently agree against ALL named recording profiles.
Existing native mappings never change; unknown/duplicate IDs abstain.
"""
import numpy as np
from packed_target_plan import intervals
SR=16000;SHIFT=270;RECEPTIVE=991

def extend_identity(prob,start,audio,original,labels,profiles,embed,can_continue=lambda:True):
    old=dict(original);votes={};stat=dict(embeddingCalls=0,embeddingMapped=0,embeddingAmbiguous=0)
    if len(labels)<2 or any(k not in profiles for k in labels):return old,stat
    n=len(prob);centers=start+(RECEPTIVE-1)//2+np.arange(n)*SHIFT
    for slot in range(3):
        if slot in old or not can_continue():continue
        # Singleton evidence must be both high absolute and separated
        # from all other powerset classes. Use only two real contiguous
        # snippets; no padding, frame stitching, or acoustic reconstruction.
        p=prob[:,slot+1];other=np.max(np.delete(prob,slot+1,axis=1),axis=1)
        good=(p>=.75)&(p-other>=.35)&(centers>=0)&(centers<len(audio))
        spans=[]
        for a,b in intervals(good):
            l=max(0,int(centers[a]+SHIFT));r=min(len(audio),int(centers[b-1]-SHIFT))
            if r-l<.65*SR:continue
            # A long clean turn can supply two independent contiguous
            # samples separated by .12s; use true original samples only.
            if r-l>=1.6*SR:
                spans.extend([(l,l+int(.72*SR)),(r-int(.72*SR),r)])
            else:
                if r-l>1.2*SR:l=(l+r-int(1.2*SR))//2;r=l+int(1.2*SR)
                spans.append((l,r))
        picked=[]
        for l,r in sorted(spans,key=lambda q:(-(q[1]-q[0]),q[0])):
            if any(min(r,b)>max(l,a) for a,b in picked):continue
            picked.append((l,r))
            if len(picked)==2:break
        if len(picked)!=2:continue
        winners=[]
        for l,r in picked:
            if not can_continue():break
            x=audio[l:r];v=embed(x);stat['embeddingCalls']+=1
            if v is None:break
            scores=sorted(((float(v@profiles[k]),k) for k in labels),reverse=True)
            if scores[0][0]<.45 or scores[0][0]-scores[1][0]<.15:break
            winners.append(scores[0][1])
        if len(winners)==2 and len(set(winners))==1 and winners[0] not in old.values():votes[slot]=winners[0]
        else:stat['embeddingAmbiguous']+=1
    for slot,k in votes.items():
        if list(votes.values()).count(k)==1:old[slot]=k;stat['embeddingMapped']+=1
        else:stat['embeddingAmbiguous']+=1
    assert all(old[k]==v for k,v in original.items()) and len(set(old.values()))==len(old)
    return old,stat

def test():
    n=589;prob=np.zeros((n,7));prob[:,0]=1
    # 1.9s of clean singleton speaker B, enough independent snippets.
    prob[60:175]=0;prob[60:175,2]=1
    t=np.arange(160000)/SR;x=np.sin(2*np.pi*370*t).astype(np.float32)*.1
    anchors={0:np.array([1.,0.]),1:np.array([0.,1.])}
    def embed(v):
        assert len(v)>=.55*SR
        return np.array([0.,1.])
    m,s=extend_identity(prob,0,x,{0:0},[0,1],anchors,embed)
    assert m=={0:0,1:1} and s['embeddingCalls']==2
    assert extend_identity(prob,0,x,{0:0},[0,1],anchors,lambda z:np.array([.7,.7]))[0]=={0:0}
    assert extend_identity(prob,0,x,{0:1},[0,1],anchors,embed)[0]=={0:1}
    assert extend_identity(prob,0,x,{0:0},[0,1],{0:anchors[0]},embed)[0]=={0:0}
    assert extend_identity(prob,0,x,{},[0,1],anchors,embed,lambda:False)[0]=={}
    print('OSD_IDENTITY210_TESTS_PASS',flush=True)
if __name__=='__main__':test()

class IdentityHook:
    """Lazy recording-local enrollment. All extraction and loading occurs
    inside the measured detector route and deadline reserve. Never carry
    identities between recordings; only the preverified model file is reused.
    """
    def __init__(self,audio,turns,primary,raw,folder,deadline):
        self.audio=audio;self.turns=turns;self.primary=primary;self.raw=raw;self.folder=folder;self.deadline=deadline
        self.model=None;self.profiles={};self.labels=sorted({q['speaker'] for q in turns});self.initialized=False;self.cost=0.;self.stats={}
    def __call__(self,prob,start,old):
        import time
        tick=time.monotonic()
        if len(old)>=min(3,len(self.labels)) or self.cost>=1.5 or self.deadline-tick<3.8:return old
        # At least 1.3s of actual high singleton observations for a local
        # unmapped slot before expensive recording-level enrollment.
        if not any(np.count_nonzero(prob[:,k+1]>=.75)*SHIFT>=1.3*SR for k in range(3) if k not in old):return old
        try:
            if not self.initialized:
                from isolator167 import enrollment
                from isolation170 import get_extractor
                from overlap124 import anchors
                self.initialized=True
                labels,m,seed=enrollment(self.audio,self.turns,self.primary,self.raw);assert labels==self.labels
                self.model=get_extractor(self.folder);self.profiles=anchors(self.model,self.audio,labels,m,seed)
                self.stats['profiles']=len(self.profiles)
            from overlap124 import embed
            def available():
                now=time.monotonic();return now<self.deadline-2.5 and self.cost+now-tick<1.5
            new,stats=extend_identity(prob,start,self.audio,old,self.labels,self.profiles,lambda x:embed(self.model,x),available)
            for k,v in stats.items():self.stats[k]=self.stats.get(k,0)+v
            return new
        finally:self.cost+=time.monotonic()-tick
