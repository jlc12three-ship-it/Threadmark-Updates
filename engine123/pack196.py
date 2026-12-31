"""Bin-pack actual isolated overlap waveform chunks into guarded ASR reads.
The independent recognizer sees no speaker prompt. Every source span retains
its own original speaker, source time, and selected core. No guard word can
enter the output. Planning-only; measured ASR accuracy required.
"""
from collections import defaultdict
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('engine123','engine122','engine121','engine120')]
import numpy as np
SR=16000
def bins(items,limit=26.,guard=.60,mode='voice'):
    assert mode in ('voice','clock','bestfit')
    g=int(guard*SR);cap=int(limit*SR);rows=[]
    for i,q in enumerate(items):
        n=round((q['end']-q['start'])*SR)
        assert 0<n<=cap and np.isfinite([q['start'],q['end']]).all()
        rows.append((i,n,q))
    packs=[]
    if mode in ('voice','clock'):
        by=defaultdict(list)
        for row in rows:by[row[2]['speaker'] if mode=='voice' else 0].append(row)
        for who,group in sorted(by.items()):
            current=[];used=0
            for row in sorted(group,key=lambda x:(x[2]['start'],x[2]['end'],x[2]['speaker'],x[0])):
                step=row[1]+(g if current else 0)
                if current and used+step>cap:packs.append(current);current=[];used=0;step=row[1]
                current.append(row);used+=step
            if current:packs.append(current)
    else:
        # Best-fit decreasing, duration only. Tie break fixed by original
        # clocks and anonymous identity. Order inside each pack is chronological.
        used=[]
        for row in sorted(rows,key=lambda x:(-x[1],x[2]['start'],x[2]['speaker'],x[0])):
            choices=[(cap-n-g-row[1],i) for i,n in enumerate(used) if n+g+row[1]<=cap]
            if choices:
                _,j=min(choices);packs[j].append(row);used[j]+=g+row[1]
            else:packs.append([row]);used.append(row[1])
        for p in packs:p.sort(key=lambda x:(x[2]['start'],x[2]['end'],x[2]['speaker'],x[0]))
    assert sorted(r[0] for p in packs for r in p)==list(range(len(items)))
    assert all(sum(r[1] for r in p)+g*(len(p)-1)<=cap for p in packs)
    return packs
def pack(items,limit=26.,guard=.60,mode='voice'):
    out=[];g=int(guard*SR)
    for rows in bins(items,limit,guard,mode):
        data=[];spans=[];pos=0
        for i,n,q in rows:
            x=np.fromfile(q['path'],dtype='<f4');assert len(x)==n and np.isfinite(x).all()
            if data:data.append(np.zeros(g,np.float32));pos+=g
            spans.append((pos,pos+n,q));data.append(x);pos+=n
        pcm=np.concatenate(data)
        assert len(pcm)==pos<=int(limit*SR)
        out.append(dict(audio=pcm,spans=spans))
    return out
def test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d);rows=[]
        for i,(n,s,start) in enumerate([(7,0,0),(5,0,50),(9,1,2),(3,2,7),(2,2,9)]):
            p=folder/f'{i}.pcm';np.full(n*SR,0.01*(i+1),np.float32).tofile(p);rows.append(dict(path=p,start=float(start),end=float(start+n),speaker=s,cores=[(start,start+n)],margin='both'))
        assert len(bins(rows,26,.60,'voice'))==3
        assert len(bins(rows,26,.60,'bestfit'))==2
        for mode in ('voice','clock','bestfit'):
            pairs=pack(rows,26,.60,mode)
            assert sum(len(p['spans']) for p in pairs)==5
            for p in pairs:
                for l,r,q in p['spans']:
                    assert np.array_equal(p['audio'][l:r],np.fromfile(q['path'],dtype='<f4'))
                for (_,r,_),(l,_,_) in zip(p['spans'],p['spans'][1:]):assert l-r==9600 and np.all(p['audio'][r:l]==0)
    print('PACK196_TESTS_PASS',flush=True)
if __name__=='__main__':test()
