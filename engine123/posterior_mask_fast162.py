"""Vectorized equivalent of 15.8 posterior area averaging, research only.

No change to probabilities, selected audio, speakers, or source timestamps.
Pure numerical test uses synthetic probabilities, not an ASR benchmark.
"""
from pathlib import Path
import copy,time,sys
import numpy as np
from posterior158 import checked,prepare as original,RAW_FRAME
import packed_target_plan as packing

def prepare(raw,length,turns,plan,maps):
    p=checked(raw,length,turns)
    stats=dict(rawFrames=len(p),rows=0,coactiveRows=0,changedMass=0.)
    source={(q['speaker'],tuple(q['virtual'])):q for q in maps}
    cache={}
    for pack in plan['packs']:
        who=pack['speaker']
        if who not in cache:
            pair=np.stack([p[:,who],np.max(np.delete(p,who,axis=1),axis=1)],axis=1)
            cs=np.vstack([np.zeros(2),np.cumsum(pair,axis=0)])
            cache[who]=(pair,cs)
        pair,cs=cache[who]
        for piece in pack['pieces']:
            l,r=piece['window'];q=source[(who,(l,r))];edges=np.asarray(q['edges'],dtype=np.float64)
            assert len(edges)>0 and np.all(edges[:,1]>edges[:,0]) and np.all(edges[:,3]>edges[:,2])
            assert np.all(edges[:-1,1]==edges[1:,0]) and np.all(edges[:-1,3]==edges[1:,2])
            assert edges[0,2]==0 and edges[-1,3]==r-l
            x=np.r_[edges[0,2],edges[:,3]];y=np.r_[edges[0,0],edges[:,1]]
            # Reconstruct exact piecewise linear clock at each native
            # frame boundary in one vectorized interpolation.
            vv=np.r_[np.arange(0,r-l,packing.HOP),r-l];src=np.interp(vv,x,y)
            z=np.clip(src/RAW_FRAME,0,len(pair));lo=np.minimum(z.astype(np.int64),len(pair)-1)
            integral=cs[lo]+(z-lo)[:,None]*pair[lo]
            masks=np.clip(np.diff(integral,axis=0)/np.maximum(1e-8,np.diff(src)[:,None]/RAW_FRAME),0.,1.)
            assert len(masks)==(r-l+packing.HOP-1)//packing.HOP
            piece['posteriorMasks']=masks.tolist()
            stats['rows']+=len(masks);stats['coactiveRows']+=int(np.sum(np.min(masks,axis=1)>=.35))
            stats['changedMass']+=float(np.sum(np.abs(masks-np.rint(masks))))
    return stats

def test():
    rng=np.random.default_rng(162);length=120*packing.SR
    raw=dict(rawActivity10ms=rng.random((12001,4)).tolist());turns=[dict(speaker=i) for i in range(4)]
    plan=dict(packs=[]);maps=[];src=0;virtual=0
    # Ten packs, 60 source pieces, non-aligned lengths and variable rates.
    for i in range(10):
        who=i%4;pieces=[]
        for j in range(6):
            lens=rng.integers(650,5000,size=4);rates=rng.choice([.70,.8,1.0],size=4);edges=[];v=0
            for n,rate in zip(lens,rates):
                end=src+int(n);nextv=v+int(round(n/rate));edges.append([src,end,v,nextv]);src=end;v=nextv
            assert src<length
            l,r=virtual,virtual+v;virtual=r;pieces.append(dict(window=[l,r]));maps.append(dict(speaker=who,virtual=[l,r],edges=edges))
        plan['packs'].append(dict(speaker=who,pieces=pieces))
    a=copy.deepcopy(plan);b=copy.deepcopy(plan);t=time.perf_counter();sa=original(raw,length,turns,a,maps);old=time.perf_counter()-t
    t=time.perf_counter();sb=prepare(raw,length,turns,b,maps);new=time.perf_counter()-t
    err=max(float(np.max(np.abs(np.array(x['posteriorMasks'])-np.array(y['posteriorMasks'])))) for p,q in zip(a['packs'],b['packs']) for x,y in zip(p['pieces'],q['pieces']))
    assert err<1e-10 and sa['rows']==sb['rows'] and sa['coactiveRows']==sb['coactiveRows'] and abs(sa['changedMass']-sb['changedMass'])<1e-8
    # Adjacent virtual pieces, exact boundaries and a shortened end frame.
    print('POSTERIOR162_TESTS_PASS',dict(rows=sa['rows'],maxError=err,referenceMilliseconds=round(old*1000,3),vectorMilliseconds=round(new*1000,3),speedup=round(old/new,2)),flush=True)

if __name__=='__main__':test()
