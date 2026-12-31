"""Independent transport: official EdinburghCSTR AMI IHM utterance release.
Reassemble only actual microphone samples at their documented meeting clocks;
missing samples remain unavailable and never become training targets. Verify
track identity and gain in disjoint exclusive regions before training on
original mixed-mono overlap. Replacement transport-only groups are predeclared below,
not the Threadmark development or qualification recordings.
Source: https://huggingface.co/datasets/edinburghcstr/ami (CC BY 4.0)
"""
import sys,time,tempfile,json,gzip,base64,hashlib,io,urllib.parse,urllib.request,concurrent.futures
from pathlib import Path
import numpy as np
import learn_real_overlap145 as m
import learn_real_overlap146 as transport
import learn_real_overlap149 as partial
from meeting_fast import ROOT,grab,header
API='https://datasets-server.huggingface.co/filter'; DATASET='edinburghcstr/ami'
# 15.2 transport-only replacements: original IS1000a, TS3005a, IS1001a
# returned zero rows from this official IHM train partition. Replace only
# unavailable groups with distinct AMI scenario-training groups (ES2007,
# ES2008 and ES2010), before any model fit/quality assessment. All four
# development/qualification AMI group IDs remain excluded; same-site
# acoustic diversity is a limitation to test later on other corpora.
TRAIN=(('ES2002a',300,120),('ES2005a',300,120),('ES2007a',300,120))
# Only the three successful training groups remain. ES2008a failed all
# acoustic preflight and was not used in any fit. Move its entire group
# out of training; reserve ES2008b for validation alongside ES2006a and
# predeclared transport-only alternatives ES2012a/ES2013a. Use all valid
# validation groups, never substitute based on mask quality.
VALID=(('ES2006a',300,120),('ES2008b',300,120),('ES2012a',300,120),('ES2013a',300,120))
assert not ({c[0][:6] for c in TRAIN} & {c[0][:6] for c in VALID})
assert not ({c[0][:6] for c in TRAIN+VALID} & {'ES2004','ES2009','ES2011','ES2014','IS1009','TS3003','TS3007'})


def rows(name,start,length):
    where=f'"meeting_id" = \'{name}\' AND "begin_time" < {start+length} AND "end_time" > {start}'
    offset=0;out=[]
    while offset<500:
        q=urllib.parse.urlencode(dict(dataset=DATASET,config='ihm',split='train',where=where,orderby='"begin_time"',offset=offset,length=100))
        with urllib.request.urlopen(API+'?'+q,timeout=40) as r:
            b=r.read(5_000_001);assert len(b)<=5_000_000;data=json.loads(b)
        page=[x['row'] for x in data.get('rows',[])];out.extend(page)
        if len(page)<100:break
        offset+=len(page)
    if not out:raise ValueError('no official IHM utterances for requested training window')
    if len(out)>=500:raise ValueError('unexpected row count bound')
    return out

def mixed(name,start,length):
    url=ROOT+'amicorpus/'+name+'/audio/'+name+'.Mix-Headset.wav';a,s=header(grab(url,0,65535));assert 32000*(start+length)<=s
    b=grab(url,a+32000*start,a+32000*(start+length)-1);assert len(b)==32000*length
    return np.frombuffer(b,dtype='<i2').astype(np.float32)/32768

def download(row,start,length):
    import soundfile as sf
    try:
        a=float(row['begin_time']);b=float(row['end_time']);ch=str(row['microphone_id']);links=row['audio'];link=links[0] if isinstance(links,list) and links else links
        if not isinstance(link,dict) or not isinstance(link.get('src'),str):return None
        url=link['src'];u=urllib.parse.urlparse(url)
        if u.scheme!='https' or not (u.hostname=='huggingface.co' or (u.hostname or '').endswith('.huggingface.co') or (u.hostname or '').endswith('.hf.co')):return None
        if not 0<b-a<=30.:return None
        with urllib.request.urlopen(url,timeout=25) as r:
            if r.headers.get('Content-Length') and int(r.headers['Content-Length'])>3_000_000:return None
            data=r.read(3_000_001)
        if len(data)>3_000_000:return None
        x,sr=sf.read(io.BytesIO(data),dtype='float32');expected=round((b-a)*m.SR)
        if sr!=m.SR or x.ndim!=1 or abs(len(x)-expected)>32 or not np.isfinite(x).all():return None
        # Float32 metadata quantization near a long meeting introduces at
        # most a few samples. Verify the resulting clock and gain rather than
        # resample or invent unavailable audio.
        l=round((a-start)*m.SR);r=l+len(x);aa=max(0,l);bb=min(length*m.SR,r)
        if bb<=aa:return None
        return ch,aa,bb,x[aa-l:bb-l]
    except (OSError,ValueError,TypeError,KeyError,RuntimeError):return None

def tracks(name,start,length,rr):
    # At most four concurrent public clip downloads, no full dataset or
    # repeated attempts against unavailable individual headsets.
    out={};availability={};received=0;conflicts=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for got in pool.map(lambda q:download(q,start,length),rr):
            if got is None:continue
            ch,a,b,x=got;received+=1
            if ch not in out:out[ch]=np.zeros(length*m.SR,np.float32);availability[ch]=np.zeros(length*m.SR,bool)
            existing=availability[ch][a:b];y=out[ch][a:b]
            if existing.sum()>16 and float(np.mean((y[existing]-x[existing])**2))>1e-5:
                # Same mic, duplicated time range but inconsistent audio;
                # discard this fetched crop, never overwrite verified data.
                conflicts+=1;continue
            y[~existing]=x[~existing];availability[ch][a:b]=True
    print('REAL153_TRANSPORT',json.dumps(dict(case=name,rows=len(rr),received=received,conflicts=conflicts,channels={c:float(mk.sum()/m.SR) for c,mk in availability.items()})),flush=True)
    if not out:raise ValueError('no decodable source clips')
    return out,availability

def verified_shift(mix,track,coverage,solo):
    # Segmented timestamp metadata is float32; some channels differ by a
    # few samples. Fit a single offset using only alternating exclusive
    # blocks. Verify a separately held-out set with the existing strict
    # gain/residual rules; do not change target clocks arbitrarily.
    n=len(mix)//320;even=(np.arange(n)//50)%2==0;idx=np.flatnonzero(solo&even)
    if len(idx)<35:return None
    points=(idx[:,None]*320+np.arange(8,312,4)[None,:]).ravel();best=None
    for shift in range(-8,9):
        q=points-shift;keep=coverage[q];x=track[q[keep]].astype(np.float64);y=mix[points[keep]].astype(np.float64)
        if len(x)<2000:continue
        corr=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+m.EPS));rank=(corr,-abs(shift),shift)
        if best is None or rank>best:best=rank
    if best is None:return None
    shift=best[2];y=np.zeros_like(track);good=np.zeros_like(coverage)
    if shift==0:y[:]=track;good[:]=coverage
    elif shift>0:y[shift:]=track[:-shift];good[shift:]=coverage[:-shift]
    else:y[:shift]=track[-shift:];good[:shift]=coverage[-shift:]
    valid=good[:n*320].reshape(n,320).mean(axis=1)>.99
    result=partial.verify_target(mix,y,solo&valid)
    if result is None:return None
    gain,stats=result;return y,good,gain,dict(stats,clockShiftSamples=int(shift))

def align(mix,tracks,coverage,ref):
    labels=transport.LABELS;n=len(mix)//320;t=(np.arange(n)*320+160)/m.SR;act=m.labels_at(ref,t,labels,.07);solo=act.sum(axis=0)==1;channels=sorted(tracks)
    # Assignment uses coverage contrast: IHM clips are sliced to the target
    # speaker's utterances. Require exact acoustic verification on samples.
    cov=np.stack([coverage[c][:n*320].reshape(n,320).mean(axis=1)>.99 for c in channels]);score=np.full((4,len(channels)),-99.)
    for i in range(4):
        own=act[i]&solo;other=~act[i]&solo
        for j in range(len(channels)):
            if own.sum()>=35 and other.sum()>=35:
                score[i,j]=float((cov[j]&own).sum()/own.sum()-(cov[j]&other).sum()/other.sum())
    a,b=partial.linear_sum_assignment(score,maximize=True);src=np.zeros((4,len(mix)),np.float32);avail=np.zeros((4,len(mix)),bool);verified=[]
    for i,j in zip(a,b):
        c=channels[j];target=act[i]&solo&cov[j];margin=float(score[i,j]-max((score[k,j] for k in range(4) if k!=i),default=-1.))
        if score[i,j]<.20 or margin<.10:continue
        q=verified_shift(mix,tracks[c],coverage[c],target)
        if q is None:continue
        y,good,gain,stats=q;src[i]=y*gain;avail[i]=good;verified.append((int(i),dict(channel=c,speaker=int(i),coverageContrast=float(score[i,j]),coverageMargin=margin,**stats)))
    return src,avail,verified

def load(case):
    name,_,length=case
    with tempfile.TemporaryDirectory() as d:
        rr=transport.read_refs(name,Path(d));_,start,ex,co=transport.choose(rr,length)
    print('REAL153_WINDOW',json.dumps(dict(case=name,start=start,length=length)),flush=True)
    ref=[(max(a-start,0.),min(b-start,length),'',who) for a,b,_,who in rr if b>start and a<start+length]
    mix=mixed(name,start,length);tracks0,cov=tracks(name,start,length,rows(name,start,length));src,avail,verified=align(mix,tracks0,cov,ref)
    print('REAL153_PREFLIGHT',json.dumps(dict(case=name,start=start,verified=[q for _,q in verified])),flush=True)
    if not verified:raise ValueError('no exact aligned segmented IHM contribution')
    return (name,mix,src,ref,transport.LABELS),avail,[i for i,_ in verified],start


def prepare(case,avail,indices,collect):
    name,mix,sources,ref,labels=case;t,z=m.spec(mix);act=m.labels_at(ref,t,labels);ds,p=m.dictionaries(z,act);select=act.sum(axis=0)>=2;frames=np.flatnonzero(select);z0=z[:,select];a=act[:,select];est=m.estimate(z0,a,ds);rows=[];validation=[];rng=np.random.default_rng(151)
    if len(frames)<125:raise ValueError('no actual overlap')
    centers=np.rint(t[select]*m.SR).astype(int);l=np.maximum(0,centers-m.FFT//2);r=np.minimum(len(mix),centers+m.FFT//2)
    for i in indices:
        csum=np.r_[0,np.cumsum(avail[i],dtype=np.int32)];covered=(csum[r]-csum[l])==r-l;valid=a[i]&covered
        if valid.sum()<125:continue
        f,base=m.features(z0,a,est,p,i);x=m.spec(sources[i])[1][:,select];truth=m.target_ratio(np.stack([x,z0-x]),0);mask=np.broadcast_to(valid[None,:],truth.shape);ix=np.flatnonzero(mask.ravel())
        energy=np.sqrt(abs(z0).ravel()[ix]+m.EPS);weight=.15+energy/max(float(np.mean(energy)),m.EPS);sel=rng.choice(ix,min(24000,len(ix)),replace=False,p=weight/weight.sum());rows.append((f.reshape(-1,f.shape[-1])[sel],base.ravel()[sel],truth.ravel()[sel]))
        if not collect:validation.append((i,f,base,truth,valid))
    if not rows:raise ValueError('no fully covered target overlap frames')
    return rows,(name,mix,sources,z,frames,validation,t,act)

if __name__=='__main__':
    if '--test' in sys.argv:
        # Real transport kept for the verified CI environment; unit-check
        # coverage semantics and exact single-track gain using synthetic noise.
        partial.test();rng=np.random.default_rng(153);x=rng.normal(0,.05,8*m.SR).astype(np.float32);y=np.r_[np.zeros(3,np.float32),x[:-3]]*.8;z=verified_shift(y,x,np.ones(len(x),bool),np.ones(len(x)//320,bool));assert z and z[3]['clockShiftSamples']==3;print('REAL153_TESTS_PASS');raise SystemExit(0)
    ts=[];vs=[];details=[];success={'train':[],'validation':[]};failures=[];windows={};began=time.monotonic()
    for role,cases in [('train',TRAIN),('validation',VALID)]:
        for case in cases:
            try:
                clip,avail,indices,start=load(case);r,d=prepare(clip,avail,indices,role=='train');windows[case[0]]=start;success[role].append(case[0]);(ts if role=='train' else vs).extend(r)
                if role=='validation':details.append(d)
            except Exception as e:failures.append((role,case[0]));print('REAL153_FAILURE',role,case[0],type(e).__name__,str(e)[:400],flush=True)
    if len(success['train'])<3 or len(success['validation'])<2 or len(ts)<6 or len(vs)<4:raise SystemExit('insufficient verified original mixture teachers across distinct groups')
    model,metrics=m.fit(ts,vs);scores=[]
    for d in details:scores.extend(m.evaluate(model,d))
    gain=float(np.mean([x['gainDb'] for x in scores])) if scores else -99.
    accepted=bool(len(scores)>=4 and len({q['case'] for q in scores})>=2 and gain>=.50 and sum(x['gainDb']>0 for x in scores)>=.75*len(scores))
    print('REAL153_SUMMARY',json.dumps(dict(accepted=accepted,meanGainDb=gain,voices=len(scores),trainingTargets=len(ts),groups=success,failures=failures,windows=windows,seconds=time.monotonic()-began,**metrics)),flush=True)
    if accepted:
        payload=dict(schema=1,attribution=m.ATTRIBUTION+'; https://huggingface.co/datasets/edinburghcstr/ami',training=success['train'],validation=success['validation'],windows=windows,parameters={k:v.tolist() for k,v in model.items()},metrics=metrics,segmentedTeacher=True)
        enc=gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0);print('REAL153_MODEL',hashlib.sha256(enc).hexdigest(),base64.b64encode(enc).decode(),flush=True)
