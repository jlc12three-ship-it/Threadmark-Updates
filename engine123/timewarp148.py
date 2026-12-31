"""Pure pitch-preserving time warp and exact original-source clock maps.
Moved unchanged from dilation136; no ASR model required for clock tests.
"""
import numpy as np
from scipy.signal import correlate
import packed_target_plan as packing
SR=packing.SR

def stretch(x,rate=.80):
    # WSOLA: 30ms grains, 15ms hop, bounded 8ms waveform alignment.
    # A tiny source-clock deviation at each overlap is bounded by the
    # search radius; nominal mapping is monotonic, not reference aligned.
    x=np.asarray(x,np.float32)
    if not .70<=rate<=1.0 or len(x)<480 or not np.isfinite(x).all():raise ValueError('invalid stretch input')
    if rate==1.:return x.copy()
    win=480;hop=240;radius=128;outlen=int(round(len(x)/rate))
    src=np.pad(x,(win,win*2));result=np.zeros(outlen+win*2,np.float32)
    weights=np.zeros_like(result);window=np.hanning(win+2)[1:-1].astype(np.float32)
    previous=-1
    for pos in range(0,outlen,hop):
        expected=int(round(pos*rate))+win
        lo=max(win,expected-radius,previous+1);hi=min(win+len(x)-1,expected+radius)
        if hi<lo:lo=hi=min(win+len(x)-1,max(win,expected))
        if pos==0 or hi==lo:pick=expected if pos==0 else lo
        else:
            prior=result[pos:pos+hop]/np.maximum(weights[pos:pos+hop],1e-6)
            segment=src[lo:hi+hop]
            dots=correlate(segment,prior,mode='valid',method='direct')
            power=np.sqrt(np.maximum(np.convolve(segment**2,np.ones(hop,np.float32),mode='valid'),1e-9))
            # Small timing penalty avoids phase-hopping through silence.
            denom=max(float(np.linalg.norm(prior)),1e-6)
            merit=dots/(power*denom)-.015*np.abs(np.arange(lo,hi+1)-expected)/radius
            pick=lo+int(np.argmax(merit))
        grain=src[pick:pick+win]
        result[pos:pos+win]+=grain*window;weights[pos:pos+win]+=window
        previous=pick
    return (result[:outlen]/np.maximum(weights[:outlen],1e-6)).astype(np.float32)

def virtual_plan(audio,plan,rate=.80,cap=.44):
    # Every virtual piece refers to the same real source span. A separate
    # source map inverts each native decoded word clock without guessing.
    n=len(audio);chunks=[];offset=0;maps=[];turns=[];packs=[];reserved=0
    H=packing.HOP;G=packing.GUARD;P=packing.PRIME
    def append(x):
        nonlocal offset
        l=offset;chunks.append(x);offset+=len(x);return l,offset
    def cost(q):
        l,r=q['window'];return packing.pad(round((r-l)/rate))
    # Break long transformed packs before adding audio; account for the
    # full expanded signal, one primer, guard and sample padding each.
    proposals=[]
    for p in plan['packs']:
        cur=[];used=P+G
        for q in p['pieces']:
            c=cost(q)
            if c+P+G>packing.MAX_PACK:continue
            if cur and used+c+G>packing.MAX_PACK:
                proposals.append((p,cur,used));cur=[];used=P+G
            used+=c+(G if cur else 0);cur.append(q)
        if cur:proposals.append((p,cur,used))
    # Higher co-speech coverage per reserved source sample first.
    proposals.sort(key=lambda q:-sum(b-a for p in q[1] for a,b in p['cores'])/q[2])
    for p,items,charge in proposals:
        if reserved+charge>n*cap:continue
        who=p['speaker'];new=dict(speaker=who,pieces=[],reservedSamples=charge)
        primer=p.get('primer')
        if primer:
            l,r=primer;vl,vr=append(audio[l:r].copy());new['primer']=[vl,vr];turns.append([vl,vr,who])
        else:new['primer']=None
        for q in items:
            l,r=q['window'];y=stretch(audio[l:r],rate)
            vl,vr=append(y);ratio=len(y)/(r-l)
            def forward(i):return min(vr,max(vl,int(round(vl+(i-l)*ratio))))
            nc=[[forward(a),forward(b)] for a,b in q['cores'] if forward(b)>forward(a)]
            if not nc:raise ValueError('stretch erased core')
            new['pieces'].append(dict(window=[vl,vr],cores=nc))
            maps.append(dict(source=[l,r],virtual=[vl,vr],speaker=who,cores=q['cores']))
            for a,b,s in plan['turns']:
                a=max(a,l);b=min(b,r)
                if b>a and forward(b)>forward(a):turns.append([forward(a),forward(b),s])
        packs.append(new);reserved+=charge
    wav=np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0,np.float32)
    v=dict(turns=turns,packs=packs)
    # Exact accounting with virtual signal cap; same limits as native
    # packed decoder (which inserts its own padding and guard).
    assert len(wav)<=180*SR and reserved<=n*cap+1
    assert all(q['reservedSamples']<=packing.MAX_PACK for q in packs)
    packing.validate(v,len(wav),int(n*cap))
    return wav,v,maps,dict(packs=len(packs),pieces=len(maps),reservedSeconds=reserved/SR,virtualSeconds=len(wav)/SR)

def restore(words,maps):
    out=[];discard=0
    for w in words:
        a,b=w['start']*SR,w['end']*SR;who=w['speaker'];matches=[]
        for q in maps:
            l,r=q['virtual']
            if q['speaker']==who and l<=a<=b<=r:
                x,y=q['source'];rat=(y-x)/(r-l)
                sa=x+(a-l)*rat;sb=x+(b-l)*rat
                if any(c<=(sa+sb)/2<d for c,d in q['cores']):matches.append((sa/SR,sb/SR))
        if len(matches)!=1:discard+=1;continue
        a,b=matches[0];out.append(dict(w,start=a,end=b))
    return out,discard

