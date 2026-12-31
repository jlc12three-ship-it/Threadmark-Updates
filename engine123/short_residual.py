"""One-sided speaker anchor rescue for short genuine interruptions.
This supplements two-sided identity, never invents a speaker or word.
Uses only separated audio plus native diarized activity and measured
embedding similarity; all thresholds experimental, never a probability.
"""
import numpy as np
def residual_identity(sources,m,labels,pair,sim,*,min_similarity=.42,anchor_margin=.18):
    x=np.asarray(sources,dtype=np.float64);s=np.asarray(sim,dtype=np.float64)
    if x.ndim!=2 or x.shape[0]!=2 or m.shape[1]!=x.shape[1] or s.shape!=(2,2):return None
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(s)):return None
    ixs=[labels.index(p) for p in pair];a=m[ixs[0]];b=m[ixs[1]]
    shared=a&b
    if shared.sum()<.08*16000:return None
    options=[]
    for primary in (0,1):
        secondary=1-primary;pred=np.argmax(s[primary]);opp=1-pred
        margin=float(s[primary,pred]-s[primary,opp])
        if s[primary,pred]<min_similarity or margin<anchor_margin:continue
        # Reject contradiction by an independently identified second voice.
        if s[secondary,pred]>=min_similarity and s[secondary,pred]-s[secondary,opp]>=anchor_margin:continue
        p=m[ixs[primary]];q=m[ixs[secondary]];solo=p&~q&(m.sum(axis=0)==1)
        # Asset is useful precisely when the interrupting voice has too
        # little local exclusive speech for a traditional embedding match.
        if solo.sum()<.35*16000:continue
        cross=p&q;length=cross.sum()
        if length<.08*16000:continue
        def power(z):return float(np.mean(z*z))+1e-12
        e0=power(x[opp,solo]);e1=power(x[opp,cross])
        dominant_solo=power(x[pred,solo]);dominant_cross=power(x[pred,cross])
        burst=10*np.log10(e1/e0)
        leakage=10*np.log10(dominant_solo/e0)
        if burst<5. or leakage<6. or e1<1e-7:continue
        share=e1/(e1+dominant_cross)
        if share<.025:continue
        # Reject copied or inverted primary stream; do not mark same
        # waveform as a second independent human voice.
        v=x[pred,cross];w=x[opp,cross];v=v-v.mean();w=w-w.mean()
        corr=abs(float(np.dot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w)+1e-12)))
        if corr>.78:continue
        order=(int(pred),int(opp)) if primary==0 else (int(opp),int(pred))
        options.append((order,dict(anchorSpeaker=pair[primary],residualSpeaker=pair[secondary],
               similarity=float(s[primary,pred]),margin=margin,residualBurstDb=float(burst),
               primaryLeakageDb=float(leakage),residualShare=float(share),correlation=corr)))
    if not options or len({o[0] for o in options})!=1:return None
    return options[0]
def test():
    n=32000;t=np.arange(n)/16000.;shared=(t>=.9)&(t<1.12)
    m=np.array([np.ones(n,bool),shared])
    base=.08*np.sin(2*np.pi*220*t)
    weak=.002*base+.03*np.sin(2*np.pi*367*t)*shared
    assert residual_identity(np.array([base,weak]),m,[0,1],(0,1),[[.75,.12],[-1.,-1.]])[0]==(0,1)
    assert residual_identity(np.array([weak,base]),m,[0,1],(0,1),[[.12,.75],[-1.,-1.]])[0]==(1,0)
    assert residual_identity(np.array([base,weak]),m,[0,1],(0,1),[[.75,.72],[-1.,-1.]]) is None
    assert residual_identity(np.array([base,base*.2]),m,[0,1],(0,1),[[.75,.12],[-1.,-1.]]) is None
    leak=.001*base+.4*base*shared
    assert residual_identity(np.array([base,leak]),m,[0,1],(0,1),[[.75,.12],[-1.,-1.]]) is None
    assert residual_identity(np.array([base,weak]),m,[0,1],(0,1),[[.75,.12],[.78,.1]]) is None
    print("SHORT_RESIDUAL_TESTS_PASS",flush=True)
if __name__=="__main__":test()
