"""Fast desktop safety tests; no network, models, or private recording."""
from pathlib import Path
import sys, tempfile, json, hashlib, zipfile, ast, copy, types
HERE=Path(__file__).parent;sys.path.insert(0,str(HERE))
from preview_bridge import render,eligible,activity
from preview_component import extract,verified,manifest,safe

def fails(fn):
    try:fn()
    except (ValueError,KeyError,TypeError,AssertionError):return
    raise AssertionError('Malformed input was accepted')

def run(app):
    app=Path(app);sys.path.insert(0,str(app));sys.path.insert(0,str(app/'engine'))
    from formats import validate_project
    # Execute the exact production segment formatter without loading speech models.
    node=next(n for n in ast.parse((app/'engine/run.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='collect_segments')
    env=dict(UNCLEAR='Unclear speaker',OVERLAP='Overlapping speakers');exec(compile(ast.Module(body=[node],type_ignores=[]),'collect_segments','exec'),env)
    collect=env['collect_segments']
    args=types.SimpleNamespace(language='en',speakers=0,detail='efficient',assist=False,hybrid=False,reduce_noise=False)
    assert eligible(args,120) and not eligible(args,181)
    for key,value in [('language','it'),('language','sk'),('speakers',2),('speakers','stereo'),('detail','thorough'),('assist',True),('hybrid',True),('reduce_noise',True)]:
        assert not eligible(types.SimpleNamespace(**(vars(args)|{key:value})),120)
    turns=[dict(start=0.,end=5.,speaker=1),dict(start=1.,end=3.,speaker=1),dict(start=2.,end=4.,speaker=2)]
    assert activity(turns,6)==([[0.,5.]],[[2.,4.]])
    p=dict(engine='22.1-preview',turns=turns,words=[dict(text='first',start=1.,end=1.5,speaker=1),dict(text='yes',start=2.1,end=2.5,speaker=2),dict(text='second',start=2.2,end=2.8,speaker=1)])
    out=render(p,6.,collect);doc=validate_project(out)
    assert len(doc['segments'])==3 and {x['speaker'] for x in doc['segments']}=={'Speaker 1','Speaker 2'}
    assert out['evidence']['experimentalEngine']['name']=='Chorus'
    assert out['evidence']['overlaps']==[[2.,4.]] and out['evidence']['experimentalEngine']['confidenceCalibrated'] is False
    for key,value in [('start',float('nan')),('end',60.),('speaker','1'),('text','\nraw')]:
        b=copy.deepcopy(p);b['words'][0][key]=value;fails(lambda:render(b,6.,collect))
    from speech_language import validate
    assert validate('en','overlap-221')=='en'
    fails(lambda:validate('it','overlap-221'));fails(lambda:validate('sk','overlap-221'))
    assert validate('it','rapid')=='it' and validate('sk','turbo')=='sk'
    for n in ('../outside','C:/x','a/../x','a\\b','CON','a/NUL.txt','a//b','/root'):
        assert not safe(n),n
    with tempfile.TemporaryDirectory() as t:
        d=Path(t);archive=d/'test.zip';data=b'print("fixture")\n';h=lambda x:hashlib.sha256(x).hexdigest()
        m=json.dumps([['preview_worker.py',len(data),h(data)]]).encode()
        with zipfile.ZipFile(archive,'w') as z:z.writestr('manifest.json',m);z.writestr('preview_worker.py',data)
        s=dict(size=archive.stat().st_size,expandedSize=len(data),sha256=h(archive.read_bytes()),manifestSha256=h(m))
        extract(archive,d/'good',s);assert verified(d/'good',s)
        (d/'good/preview_worker.py').write_bytes(b'x'*len(data));assert not verified(d/'good',s)
        fails(lambda:extract(archive,d/'bad',s|{'sha256':'0'*64}))
        b=json.dumps([['../outside',len(data),h(data)]]).encode();fails(lambda:manifest(b,s|{'manifestSha256':h(b)}))
        with zipfile.ZipFile(archive,'a') as z:z.writestr('unexpected.py','x')
        fails(lambda:extract(archive,d/'injected',s|dict(size=archive.stat().st_size,sha256=h(archive.read_bytes()))))
    print('PASS preview scope, speaker intervals, transcript validation, malformed output, archive tamper and language isolation',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
