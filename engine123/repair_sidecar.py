"""Local native research adapter. Only input is PCM and actual native diarization.
No user data leaves the process; no reference annotations are loaded."""
from pathlib import Path
import sys,json
import numpy as np
from powerchain_trial import session,predict,fuse,SR
def main():
    pcm_path,inp,out,model=map(Path,sys.argv[1:])
    data=json.loads(inp.read_text());audio=np.fromfile(pcm_path,dtype="<f4")
    assert data["schema"]==1 and len(audio)==data["samples"] and np.all(np.isfinite(audio))
    def secs(rows):return [(a/SR,b/SR,s) for a,b,s in rows]
    base=secs(data["default"]);padded=secs(data["padded"])
    assert len({s for _,_,s in base})>=3
    obj=session(model);pred,_=predict(obj,audio,base)
    merged=fuse(padded,pred["chainFull"],len(audio)/SR,False)
    result=[(round(a*SR),round(b*SR),s) for a,b,s in merged if round(b*SR)>round(a*SR)]
    # Preserve exact input padding regardless of seconds conversion.
    assert all(any(l<=a and r>=b and k==s for l,r,k in result) for a,b,s in data["padded"])
    out.write_text(json.dumps(dict(schema=1,samples=len(audio),segments=result)))
if __name__=="__main__":main()
