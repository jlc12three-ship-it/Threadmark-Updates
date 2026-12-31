"""Direct 3-output noise-trained separator research only.
Third-party CC-BY-SA-4.0 weights never bundled; pin revision and digest.
Native streams remain on the original PCM clock, no remote inference.
"""
import hashlib, urllib.request, itertools
from pathlib import Path
import numpy as np
SR=16000
REPO='JorisCos/ConvTasNet_Libri3Mix_sepnoisy_16k'
REV='e3a9f9b5fa7ab2092f14b37859914fb024e12eff'
DIGEST='ef33d23bef0acfc4183d8702283223354b020f2745ef139146f43465acba0391'
def provision(folder):
    import json
    file='pytorch_model.bin';p=Path(folder)/file
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=60) as r:meta=json.load(r)
    assert meta['sha']==REV
    m=next(s for s in meta['siblings'] if s['rfilename']==file)
    size=m['size']
    assert 20_000_000<=size<=21_000_000 and m['lfs']['sha256']==DIGEST
    h=hashlib.sha256();n=0
    with urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/{REV}/{file}',timeout=120) as r,p.open('wb') as f:
        while chunk:=r.read(1024*1024):
            n+=len(chunk)
            if n>size:raise ValueError('oversized checkpoint')
            h.update(chunk);f.write(chunk)
    assert n==size and h.hexdigest()==DIGEST
    print('NEURAL219_WEIGHTS_VERIFIED',n,flush=True)
    return p
def checked_model_args(model_args):
    # This exact published Libri3Mix 16k checkpoint was produced when
    # Astro­id's constructor defaulted sample_rate to 8k. Its author
    # documents 16k training and the 32/16 sample encoder geometry;
    # preserve strict weight loading and reject every other geometry.
    args=dict(model_args)
    meta={k:args.get(k) for k in ('n_src','sample_rate','kernel_size','stride','n_filters','fb_name')}
    print('NEURAL2192_MODEL_METADATA',meta,flush=True)
    if args.get('n_src')!=3 or args.get('kernel_size')!=32 or args.get('stride')!=16 or args.get('n_filters')!=512:
        raise ValueError('unexpected checkpoint source count or filterbank geometry')
    if str(args.get('fb_name','free')).lower() not in ('free','freefb'):
        raise ValueError('unexpected checkpoint filterbank')
    rate=args.get('sample_rate',8000)
    if rate not in (8000,SR):raise ValueError('unexpected checkpoint sample-rate metadata')
    # Learned free-waveform filters are loaded unchanged from the
    # SHA256-pinned checkpoint; no resampling or tensor modification.
    args['sample_rate']=SR
    print('NEURAL2192_TRAINING_RATE',SR,'serialized_rate',rate,flush=True)
    return args
def load(path):
    import torch
    from asteroid.models import ConvTasNet
    with Path(path).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=DIGEST:raise ValueError('unverified checkpoint')
    torch.set_num_threads(2)
    # Explicit restricted tensor deserialization, no remote code.
    conf=torch.load(path,map_location='cpu',weights_only=True)
    assert isinstance(conf,dict) and conf['model_name']=='ConvTasNet'
    args=checked_model_args(conf['model_args'])
    net=ConvTasNet(**args)
    net.load_state_dict(conf['state_dict'],strict=True)
    return net.eval()
def infer(net,x):
    import torch
    x=np.asarray(x,np.float32);n=len(x)
    if not SR*.32<=n<=SR*18 or not np.isfinite(x).all():raise ValueError('invalid source')
    p=np.pad(x,(0,-n%32))
    with torch.inference_mode():y=net(torch.from_numpy(p[None])).detach().cpu().numpy()
    if y.shape!=(1,3,len(p)) or not np.isfinite(y).all():raise ValueError('unexpected model output')
    return y[0,:,:n]
def gain(x,y):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    assert y.shape==(3,len(x))
    if not np.isfinite(y).all():return None
    gram=y@y.T;energy=np.diag(gram)
    if min(energy)<1e-8:return None
    g=np.linalg.solve(gram+np.eye(3)*1e-4*max(energy),y@x)
    if not np.isfinite(g).all() or np.max(np.abs(g))>8 or np.min(np.abs(g))<.02:return None
    z=y*g[:,None]
    if np.mean((x-z.sum(axis=0))**2)>.8*np.mean(x*x):return None
    return z.astype(np.float32)
def permutation(scores):
    # Rows represent enrolled speakers, columns arbitrary neural streams.
    # NaN signifies no independent identity evidence. Maximize independently
    # eligible matches, then margins; discard ambiguous equal-quality maps.
    s=np.asarray(scores,float)
    assert s.shape==(3,3)
    ranked=[]
    for p in itertools.permutations(range(3)):
        vals=[s[i,j] for i,j in enumerate(p) if np.isfinite(s[i,j])]
        ranked.append((len(vals),sum(vals),p))
    ranked.sort(reverse=True)
    n,q,p=ranked[0]
    if not n:return None
    # Permutations differing only on unverified rows are harmless.
    chosen={(i,j) for i,j in enumerate(p) if np.isfinite(s[i,j])}
    for n2,q2,p2 in ranked[1:]:
        if n2!=n or q-q2>.035:break
        alt={(i,j) for i,j in enumerate(p2) if np.isfinite(s[i,j])}
        if alt!=chosen:return None
    return p, {i for i,j in chosen}
def assign(model,z,local,labels,ids,profiles):
    from overlap124 import embed
    from multi_trial186 import power,qualify,identify
    s=np.full((3,3),np.nan);total=local.sum(axis=0)
    full=[embed(model,w) for w in z]
    for i,who in enumerate(ids):
        active=local[labels.index(who)];co=active&(total>=2)
        if co.sum()<.06*SR:continue
        short=active.sum()<.55*SR;solo=active&(total==1)
        energies=[power(w[solo]) for w in z] if solo.sum()>=.12*SR else None
        for j,w in enumerate(z):
            if power(w[co])<1e-8:continue
            vec=full[j] if short else embed(model,w[active])
            if vec is None:continue
            own=float(vec@profiles[who]);other=max(float(vec@v) for k,v in profiles.items() if k!=who)
            contrast=10*np.log10(energies[j]/max(v for k,v in enumerate(energies) if k!=j)) if energies else None
            if qualify(own,other,contrast,short):s[i,j]=own-other
    result=permutation(s)
    if result is None:return z,{},'neuralAmbiguous'
    p,eligible=result;z=z[list(p)]
    verified,_=identify(model,z,local,labels,ids,profiles)
    verified={i:method for i,method in verified.items() if i in eligible}
    return z,verified,'neuralAccepted' if verified else 'neuralRejected'
def test():
    args=dict(n_src=3,sample_rate=8000,kernel_size=32,stride=16,n_filters=512,fb_name='free')
    assert checked_model_args(args)['sample_rate']==SR and args['sample_rate']==8000
    assert checked_model_args(dict(args,sample_rate=16000))['sample_rate']==SR
    for bad in (dict(args,n_src=2),dict(args,kernel_size=16),dict(args,sample_rate=44100),dict(args,fb_name='sinc')):
        try:checked_model_args(bad)
        except ValueError:pass
        else:raise AssertionError('unexpected geometry accepted')
    t=np.arange(SR)/SR;a=np.stack([.1*np.sin(2*np.pi*f*t) for f in (190,271,393)])
    x=a.sum(axis=0);y=gain(x,a[[2,0,1]]*np.array([2.,-.5,1.4])[:,None])
    assert y is not None and np.max(np.abs(y.sum(axis=0)-x))<1e-3
    assert gain(x,np.stack([a[0],a[1],np.zeros_like(t)])) is None
    s=np.full((3,3),np.nan);s[0,1]=.3;s[1,2]=.4;s[2,0]=.2
    assert permutation(s)==((1,2,0),{0,1,2})
    s[0,0]=.3;s[2,1]=.2;assert permutation(s) is None
    s[:]=np.nan;s[1,2]=.4;r=permutation(s);assert r[0][1]==2 and r[1]=={1}
    assert permutation(np.full((3,3),np.nan)) is None
    print('TRIPLE_NEURAL219_TESTS_PASS',flush=True)
if __name__=='__main__':test()
