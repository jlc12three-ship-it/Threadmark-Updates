"""One bounded pitch-preserving read of verified isolated audio.
Source identity must already be verified; no reference text or clocks enter.
"""
from pathlib import Path
import numpy as np
from timewarp148 import stretch, SR
from lattice import mid

RATE=.80
SHORT=.55

def prepare(items, folder):
    result=[]; maps=[]; cursor=0.; stats=dict(stretchedStreams=0,extraSamples=0)
    for i,q in enumerate(items):
        n=round((q['end']-q['start'])*SR)
        if n<480:raise ValueError('source shorter than WSOLA grain')
        selected=any(0<b-a<=SHORT for a,b in q['cores'])
        p=Path(q['path']); size=p.stat().st_size
        if size!=n*4:raise ValueError('source size mismatch')
        length=n
        if selected:
            x=np.fromfile(p,dtype='<f4')
            y=stretch(x,RATE)
            length=len(y)
            p=folder/('expanded-%03d.pcm'%i)
            y.astype('<f4').tofile(p)
            stats['stretchedStreams']+=1;stats['extraSamples']+=length-n
        end=cursor+length/SR
        result.append(dict(q,path=str(p),start=cursor,end=end))
        maps.append(dict(source=q,virtualStart=cursor,virtualEnd=end,ratio=n/length))
        cursor=end+1.
    return result,maps,stats

def restore(words,maps):
    out=[]
    for w in words:
        p=mid(w)
        m=next((q for q in maps if q['virtualStart']<=p<q['virtualEnd']),None)
        if m is None:continue
        q=m['source']
        if w['speaker']!=q['speaker']:raise ValueError('wrong stream identity')
        a=q['start']+(w['start']-m['virtualStart'])*m['ratio']
        b=q['start']+(w['end']-m['virtualStart'])*m['ratio']
        # Preserve the ordinary read's exact source-time boundary gate.
        if not q['start']+.18<=(a+b)/2<=q['end']-.18:continue
        out.append(dict(w,start=a,end=b))
    return out

def test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f=Path(d);p=f/'a.pcm'
        x=(.3*np.sin(2*np.pi*220*np.arange(2*SR)/SR)).astype('<f4');x.tofile(p)
        items=[dict(path=p,start=10.,end=12.,speaker='A',margin='both',cores=[(10.7,11.)]),
               dict(path=p,start=50.,end=52.,speaker='B',margin='both',cores=[(50.5,51.4)])]
        r,m,s=prepare(items,f)
        assert s==dict(stretchedStreams=1,extraSamples=8000)
        assert r[0]['end']==2.5 and r[1]['start']==3.5 and r[1]['path']==str(p)
        y=np.fromfile(r[0]['path'],dtype='<f4')
        peak=np.argmax(abs(np.fft.rfft(y*np.hanning(len(y)))))*SR/len(y)
        assert abs(peak-220)<4 and np.isfinite(y).all()
        o=restore([dict(text='yes',start=.875,end=1.25,speaker='A'),
                   dict(text='no',start=4.,end=4.3,speaker='B'),
                   dict(text='edge',start=.05,end=.20,speaker='A')],m)
        assert len(o)==2 and abs(o[0]['start']-10.7)<1e-8 and abs(o[0]['end']-11)<1e-8
        assert abs(o[1]['start']-50.5)<1e-8
        try:restore([dict(text='wrong',start=.875,end=1.25,speaker='B')],m)
        except ValueError:pass
        else:raise AssertionError('identity mismatch')
    print('ISOLATED_STRETCH218_TESTS_PASS',flush=True)
if __name__=='__main__':test()
