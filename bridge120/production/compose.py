"""Compose the already-approved delta chain, never modify application files.
Verify every original notice/hash and reconstruct the exact release inventory.
"""
import hashlib,json,sys,zipfile,urllib.request
from pathlib import Path
VERSIONS=['11.3','11.4','11.5','11.6','11.7','11.8','11.9','12.0']
EXPECTED={
'11.4':(461655,'b022ecabe31aa8eadfeabc2b0b085580a8f520abe58b14ea7e40459905619925'),
'11.5':(528313,'edae4fd52cc4434cae9692004d69eebab052195173f6bac25750636ab102e0a5'),
'11.6':(478089,'c39b6a12c40d7783f2cf3bf9b175f46df435521060fe8fd9c37e2f70f58cc0d1'),
'11.7':(453839,'9d5e0b31b3ea9cde4cf0f17e11639e98b4b36c1af6ca2d64331f391855989f0a'),
'11.8':(455504,'a2f229fcf41c1ab95324a06b97ae9f9847f287f9e3be35575e52fe4771b1e87b'),
'11.9':(460748,'4b7edeb6ef01088fd47e4573781b690a25ab9fc772617a8e99173b13dd533c3d'),
'12.0':(456300,'e2f4a15b53ef1929242617d48c4c94e64358ca9e2506dccfe46b4ec693730263')}
PRODUCT='Threadmark/windows-x64/preview-v1'
BASE='11.4';TARGET='12.0'
REF='24d58407bd1aed587568330c98f00cc353f34506'

def sha(b):return hashlib.sha256(b).hexdigest()

def get(a,b,folders):
    n=f'Threadmark-{b}-Update-from-{a}.zip'
    for folder in folders:
        p=folder/n
        if p.is_file():data=p.read_bytes();break
    else:
        url=f'https://raw.githubusercontent.com/jlc12three-ship-it/Threadmark-Updates/{REF}/{n}'
        with urllib.request.urlopen(url,timeout=60) as r:data=r.read(2_000_000)
    assert (len(data),sha(data))==EXPECTED[b],n
    return data

def compose(out,folders):
    from io import BytesIO
    published={};initial=None;previous=None
    for a,b in zip(VERSIONS,VERSIONS[1:]):
        with zipfile.ZipFile(BytesIO(get(a,b,folders))) as z:
            doc=json.loads(z.read('manifest.json'));assert doc['product']==PRODUCT and doc['base']==a and doc['version']==b and z.testzip() is None
            rows=doc['files'];table={p:(n,h) for p,n,h,c in rows};assert len(table)==len(rows)
            if b==BASE:initial=table;previous=table;continue
            for p,n,h,c in rows:
                assert c or previous.get(p)==(n,h),('unchanged mismatch',b,p)
                if c:
                    data=z.read('changes/'+p);assert len(data)==n and sha(data)==h,(b,p)
                    published[p]=data
            previous=table
    assert initial is not None and previous is not None
    final=previous;rows=[];out.mkdir(parents=True,exist_ok=True)
    path=out/f'Threadmark-{TARGET}-Update-from-{BASE}.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p,(n,h) in sorted(final.items()):
            changed=initial.get(p)!=(n,h)
            if changed:
                data=published[p];assert len(data)==n and sha(data)==h,p
                info=zipfile.ZipInfo('changes/'+p,(2027,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,data,compresslevel=8)
            rows.append([p,n,h,changed])
        info=zipfile.ZipInfo('manifest.json',(2027,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,json.dumps(dict(product=PRODUCT,base=BASE,version=TARGET,files=rows),separators=(',',':')),compresslevel=8)
    meta=dict(base=BASE,version=TARGET,size=path.stat().st_size,sha256=sha(path.read_bytes()))
    (out/'bridge.json').write_text(json.dumps(meta),encoding='utf8')
    print('DIRECT BRIDGE',json.dumps(meta),'files',sum(r[-1] for r in rows),flush=True)
    return path,initial,final
if __name__=='__main__':compose(Path(sys.argv[1]),[Path(x) for x in sys.argv[2:]])
