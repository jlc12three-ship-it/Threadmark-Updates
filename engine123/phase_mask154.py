"""Phase-sensitive acoustic target mask for real synchronized speech.
15.3 mask MSE improved but held-out waveform SI-SDR did not. Train on
complex mixture projection with bounded energy weighting, choose epoch
and blend ONLY on one internal training group, refit all training groups,
then assess independent acoustic validation groups. No ASR holdout used.
"""
import sys,time,json,gzip,base64,hashlib
import numpy as np
from scipy.special import expit
from scipy.signal import istft
import learn_real_overlap145 as m
import learn_real_overlap153 as data

def phase_target(x,z):
    # Optimal real-valued magnitude multiplier for squared complex
    # residual with fixed mixture phase, clipped to an attenuation mask.
    return np.clip(np.real(x*np.conjugate(z))/(np.abs(z)**2+1e-10),0.,1.).astype(np.float32)

def prepare(case,avail,indices,collect):
    name,mix,sources,ref,labels=case;t,z=m.spec(mix);act=m.labels_at(ref,t,labels);ds,p=m.dictionaries(z,act)
    select=act.sum(axis=0)>=2;frames=np.flatnonzero(select);z0=z[:,select];a=act[:,select];est=m.estimate(z0,a,ds)
    rows=[];details=[];rng=np.random.default_rng(154)
    centers=np.rint(t[select]*m.SR).astype(int);l=np.maximum(0,centers-m.FFT//2);r=np.minimum(len(mix),centers+m.FFT//2)
    for i in indices:
        cs=np.r_[0,np.cumsum(avail[i],dtype=np.int32)];valid=a[i]&((cs[r]-cs[l])==r-l)
        if valid.sum()<125:continue
        f,base=m.features(z0,a,est,p,i);x=m.spec(sources[i])[1][:,select];truth=phase_target(x,z0)
        ix=np.flatnonzero(np.broadcast_to(valid[None,:],truth.shape).ravel())
        energy=(np.abs(z0).ravel()[ix]**2).astype(np.float32)
        density=.2+np.sqrt(energy)/max(float(np.sqrt(energy).mean()),1e-8)
        sel=rng.choice(len(ix),min(24000,len(ix)),replace=False,p=density/density.sum());take=ix[sel]
        # Importance weighting for phase-sensitive waveform energy, with
        # a cap to prevent single loud bins dominating the optimization.
        weight=np.clip(energy[sel]/max(float(energy.mean()),1e-10),.05,8.)/density[sel];weight/=max(float(weight.mean()),1e-8)
        rows.append((f.reshape(-1,f.shape[-1])[take],base.ravel()[take],truth.ravel()[take],weight.astype(np.float32)))
        if not collect:details.append((i,f,base,valid))
    if not rows:raise ValueError('no valid phase-sensitive training targets')
    return rows,(name,mix,sources,z,frames,details,t)

def array(rows):
    return tuple(np.concatenate([r[i] for r in rows]) for i in range(4))

def fit(train,internal=None,epochs=6):
    X,b,Y,w=array(train);rng=np.random.default_rng(154);weights=w/w.sum()
    mu=(X*weights[:,None]).sum(axis=0);sd=np.sqrt(((X-mu)**2*weights[:,None]).sum(axis=0));sd=np.maximum(sd,.12)
    model=dict(mu=mu,sd=sd,W1=rng.normal(0,.10,(X.shape[1],32)).astype(np.float32),b1=np.zeros(32,np.float32),W2=np.zeros((32,1),np.float32),b2=np.zeros(1,np.float32))
    fields=('W1','b1','W2','b2');mom={k:np.zeros_like(model[k]) for k in fields};vel={k:np.zeros_like(model[k]) for k in fields};step=0;best=None
    if internal:VX,vb,vy,vw=array(internal)
    for ep in range(epochs):
        ix=rng.permutation(len(X))
        for j in range(0,len(ix),2048):
            sel=ix[j:j+2048];pred,h,z=m.forward(model,X[sel],b[sel]);y=Y[sel];wt=w[sel]
            delta=(2*wt*(pred-y)*pred*(1-pred)/max(float(wt.sum()),1e-8))[:,None]
            g2=h.T@delta+.0002*model['W2'];g0=(delta@model['W2'].T)*(1-h*h);grads=dict(W1=z.T@g0+.0002*model['W1'],b1=g0.sum(axis=0),W2=g2,b2=delta.sum(axis=0));step+=1
            for k,g in grads.items():
                mom[k]=.9*mom[k]+.1*g;vel[k]=.999*vel[k]+.001*g*g
                model[k]-=.002*(mom[k]/(1-.9**step))/(np.sqrt(vel[k]/(1-.999**step))+1e-7)
        if internal:
            v=m.forward(model,VX,vb)[0];loss=float((vw*(v-vy)**2).sum()/vw.sum())
            print('PHASE154_INTERNAL_MSE',ep+1,loss,flush=True)
            if best is None or loss<best[0]:best=(loss,ep+1,{k:v.copy() for k,v in model.items()})
    return (best[2],best[1]) if internal else (model,epochs)

def evaluate(model,detail,blend,tag):
    name,mix,sources,z,frames,rows,t=detail;out=[]
    for i,f,base,active in rows:
        raw=base;pred=m.forward(model,f.reshape(-1,f.shape[-1]),base.ravel())[0].reshape(base.shape);learned=np.clip(base+blend*(pred-base),0.,1.)
        use=frames[active];mask=np.zeros(len(mix),bool)
        for k in use:
            l=max(0,int(round(t[k]*m.SR-m.HOP/2)));r=min(len(mix),l+m.HOP);mask[l:r]=True
        if mask.sum()<.5*m.SR:continue
        scores=[]
        for p in (raw,learned):
            zz=np.zeros_like(z);zz[:,use]=z[:,use]*p[:,active]
            _,y=istft(zz,fs=m.SR,nperseg=m.FFT,noverlap=m.FFT-m.HOP,nfft=m.FFT,input_onesided=True,boundary=True);y=y[:len(mix)]
            if len(y)!=len(mix):raise ValueError('reconstruction clock changed')
            scores.append(m.sisdr(y[mask],sources[i][mask]))
        q=dict(case=name,voice=i,blend=blend,overlapSeconds=float(mask.sum()/m.SR),classicalSISDR=scores[0],learnedSISDR=scores[1],gainDb=scores[1]-scores[0])
        print(tag,json.dumps(q),flush=True);out.append(q)
    return out

def test():
    z=np.array([1+1j,2-2j,1+0j],np.complex64);x=.6*z;assert np.max(abs(phase_target(x,z)-.6))<1e-6
    rng=np.random.default_rng(154);X=rng.normal(size=(800,14)).astype(np.float32);b=np.full(800,.5,np.float32);Y=expit(X[:,0]);w=np.ones(800,np.float32);mdl,_=fit([(X,b,Y,w)],epochs=4);assert np.mean((m.forward(mdl,X,b)[0]-Y)**2)<np.mean((b-Y)**2)
    print('PHASE154_TESTS_PASS',flush=True)

if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    by={};details={};groups={'train':[],'validation':[]};failures=[];windows={};began=time.monotonic()
    for role,cases in [('train',data.TRAIN),('validation',data.VALID)]:
        for case in cases:
            name=case[0]
            try:
                clip,avail,indices,start=data.load(case);r,d=prepare(clip,avail,indices,False);by[name]=r;details[name]=d;groups[role].append(name);windows[name]=start
            except Exception as e:failures.append((role,name));print('PHASE154_FAILURE',role,name,type(e).__name__,str(e)[:400],flush=True)
    if len(groups['train'])<3 or len(groups['validation'])<2 or sum(len(by[n]) for n in groups['validation'])<4:raise SystemExit('insufficient disjoint teacher groups')
    internal=groups['train'][-1];train=[r for n in groups['train'] if n!=internal for r in by[n]]
    mdl,ep=fit(train,by[internal]);rank=[]
    for blend in (.25,.50,.75,1.):
        q=evaluate(mdl,details[internal],blend,'PHASE154_INTERNAL_AUDIO')
        if q:rank.append((float(np.mean([r['gainDb'] for r in q])),blend))
    if not rank:raise SystemExit('no internal acoustic tuning observations')
    internal_gain,blend=max(rank);print('PHASE154_INTERNAL_CHOICE',json.dumps(dict(group=internal,epochs=ep,blend=blend,meanGainDb=internal_gain)),flush=True)
    # No selection based on validation mask loss or validation audio.
    allrows=[r for n in groups['train'] for r in by[n]]
    model,_=fit(allrows,epochs=ep);scores=[]
    for n in groups['validation']:scores.extend(evaluate(model,details[n],blend,'PHASE154_VALIDATION'))
    gain=float(np.mean([x['gainDb'] for x in scores])) if scores else -99.
    accepted=bool(len(scores)>=4 and len({q['case'] for q in scores})>=2 and gain>=.50 and sum(x['gainDb']>0 for x in scores)>=.75*len(scores))
    print('PHASE154_SUMMARY',json.dumps(dict(accepted=accepted,meanGainDb=gain,voices=len(scores),trainingTargets=len(allrows),groups=groups,failures=failures,windows=windows,blend=blend,epochs=ep,internalGainDb=internal_gain,seconds=time.monotonic()-began)),flush=True)
    if accepted:
        payload=dict(schema=2,attribution=m.ATTRIBUTION+'; https://huggingface.co/datasets/edinburghcstr/ami',training=groups['train'],validation=groups['validation'],windows=windows,parameters={k:v.tolist() for k,v in model.items()},blend=blend,phaseSensitive=True,epochs=ep)
        enc=gzip.compress(json.dumps(payload,separators=(',',':'),allow_nan=False).encode(),mtime=0);print('PHASE154_MODEL',hashlib.sha256(enc).hexdigest(),base64.b64encode(enc).decode(),flush=True)
