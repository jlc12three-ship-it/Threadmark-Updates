"""Development-corpus acoustic evidence, never user recordings.

Opaque per-fixture token equality classes and native clocks enable local
fusion ablations without repeating expensive model inference. No token map,
raw transcript, PCM, embeddings, or user-identifying metadata is exported.
Reference tokens exist only in the scoring payload, not in inference.
"""
import base64
import gzip
import hashlib
import json
import math
import secrets
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("engine123", "engine122", "engine121", "engine120")]
from scoring import tokens, reference_rows, hypothesis_rows, overlapping
from fusion import doc
from scipy.optimize import linear_sum_assignment
import numpy as np

CASES = {"MapTask-q2nc1", "MapTask-q3ec4", "MapTask-q4nc4",
         "AMI-ES2004a", "AMI-ES2011a", "AMI-ES2009a"}
SCHEMA = 1
MAX_BYTES = 2_000_000


def make(case, ref, base, turns, views, base_seconds, duration=120.0):
    if case not in CASES or not 0 < duration <= 180 or not 0 < base_seconds < 3600:
        raise ValueError("not a fixed development recording")
    # Generate fresh opaque values per fixture. Never serialize lookup table.
    ids = {}
    assigned = set()
    def opaque(text):
        out = []
        for token in tokens(text):
            if token not in ids:
                k = "z" + secrets.token_hex(5)
                while k in assigned:
                    k = "z" + secrets.token_hex(5)
                ids[token] = k
                assigned.add(k)
            out.append(ids[token])
        return " ".join(out)
    identities = {k: "r" + str(i) for i, k in enumerate(sorted({q[3] for q in ref}))}
    def word(x):
        # Keep exact native time and anonymity. Do not preserve free-form
        # confidence fields that could inadvertently contain source text.
        return dict(start=float(x["start"]), end=float(x["end"]),
                    text=opaque(x["text"]),
                    speaker=None if x.get("speaker") is None else int(x["speaker"]))
    def turn(x):
        return dict(start=float(x["start"]), end=float(x["end"]), speaker=int(x["speaker"]))
    def pair(x):
        return [float(x[0]), float(x[1])]
    result = dict(schema=SCHEMA, case=case, duration=float(duration),
                  baseSeconds=float(base_seconds),
                  ref=[[float(a), float(b), opaque(w), identities[s]] for a,b,w,s in ref],
                  base=[word(x) for x in base], turns=[turn(x) for x in turns],
                  views={})
    for name, v in views.items():
        if not name.replace("-", "").isalnum():
            raise ValueError("invalid view name")
        result["views"][name] = dict(
            family=str(v["family"]), seconds=float(v["seconds"]),
            words=[word(x) for x in v["words"]],
            turns=[turn(x) for x in v.get("turns", turns)],
            cores=[pair(x) for x in v["cores"]],
            failed=bool(v.get("failed", False)))
    validate(result)
    return result


def validate(e):
    assert e["schema"] == SCHEMA and e["case"] in CASES
    length = e["duration"]
    assert 0 < length <= 180 and 0 < e["baseSeconds"] < 3600
    def clock(a, b):
        assert math.isfinite(a) and math.isfinite(b) and 0 <= a <= b <= length + .1
    def anonymized(text):
        # Empty punctuation-only records are permitted; no source text.
        assert all(len(k)==11 and k.startswith("z") and
                   all(c in "0123456789abcdef" for c in k[1:]) for k in text.split())
    for a,b,w,s in e["ref"]:
        # References are selected by onset; preserve exact annotation end
        # even when a word straddles the fixed clip end. Do not clip or
        # drop it, since that would change the paired scoring denominator.
        assert math.isfinite(a) and math.isfinite(b) and 0 <= a < length and a <= b <= length+5.0
        anonymized(w)
        assert s.startswith("r") and s[1:].isdigit()
    for words in [e["base"]]+[v["words"] for v in e["views"].values()]:
        for w in words:
            clock(w["start"],w["end"]);anonymized(w["text"])
            assert w["speaker"] is None or isinstance(w["speaker"],int) and 0 <= w["speaker"] < 64
    for turns in [e["turns"]]+[v["turns"] for v in e["views"].values()]:
        for t in turns:
            clock(t["start"],t["end"])
            assert isinstance(t["speaker"],int) and 0 <= t["speaker"] < 64
    for v in e["views"].values():
        assert 0 <= v["seconds"] < 3600
        for a,b in v["cores"]:clock(a,b)


def emit(e):
    validate(e)
    blob = gzip.compress(json.dumps(e, separators=(",",":"), allow_nan=False).encode(), mtime=0)
    if len(blob) > MAX_BYTES:raise ValueError("evidence payload too large")
    digest = hashlib.sha256(blob).hexdigest()
    payload = base64.b64encode(blob).decode()
    chunks = [payload[i:i+7000] for i in range(0,len(payload),7000)]
    for i, chunk in enumerate(chunks):
        print("EVIDENCE125",e["case"],f"{i+1}/{len(chunks)}",digest,chunk,flush=True)


def load_logs(paths):
    grouped = {}
    for path in paths:
        for line in Path(path).read_text(errors="replace",encoding="utf8").splitlines():
            if "EVIDENCE125 " not in line:continue
            case,part,digest,payload=line.split("EVIDENCE125 ",1)[1].strip().split()
            i,n=map(int,part.split("/"))
            assert case in CASES and 1 <= i <= n <= 200 and len(digest)==64
            key = (case,digest,n)
            d = grouped.setdefault(key,{})
            if i in d and d[i]!=payload:raise ValueError("different duplicate evidence")
            d[i]=payload
    out = {}
    for (case,digest,n),chunks in grouped.items():
        if len(chunks)!=n:raise ValueError("incomplete: "+case)
        data=base64.b64decode("".join(chunks[i] for i in range(1,n+1)),validate=True)
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError("evidence digest")
        with gzip.GzipFile(fileobj=__import__("io").BytesIO(data)) as f:
            raw=f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:raise ValueError("evidence too large")
        e=json.loads(raw);validate(e)
        if case!=e["case"] or case in out:raise ValueError("mixed or repeated runs")
        out[case]=e
    return out


def timed_pairs(rr, hh, speaker_map=None):
    """Maximum count of time-bounded same-token observations.

    Speaker-constrained matching is optional and used solely for oracle
    diagnostic coverage, never constructing a transcript.
    """
    rby=defaultdict(list);hby=defaultdict(list)
    for i,x in enumerate(rr):rby[x[0]].append(i)
    for j,x in enumerate(hh):hby[x[0]].append(j)
    pairs=[]
    for token,ii in rby.items():
        jj=hby.get(token,[])
        if not jj:continue
        c=np.full((len(ii),len(jj)),100.,dtype=float)
        for u,i in enumerate(ii):
            for v,j in enumerate(jj):
                dt=abs(rr[i][1]-hh[j][1])
                if dt<=.6 and (speaker_map is None or speaker_map.get(hh[j][3])==rr[i][3]):
                    c[u,v]=dt
        a,b=linear_sum_assignment(c)
        pairs.extend((ii[x],jj[y]) for x,y in zip(a,b) if c[x,y]<100)
    return pairs


def exclusive_map(rr, hh):
    ov=overlapping(rr)
    ra=sorted({x[3] for x in rr});ha=sorted({x[3] for x in hh if x[3].startswith("Speaker ")})
    votes=np.zeros((len(ra),len(ha)),dtype=int)
    for i,j in timed_pairs(rr,hh):
        if not ov[i] and hh[j][3] in ha:votes[ra.index(rr[i][3]),ha.index(hh[j][3])]+=1
    if not votes.size:return {}
    a,b=linear_sum_assignment(votes,maximize=True)
    return {ha[j]:ra[i] for i,j in zip(a,b) if votes[i,j]>0}


def ceiling(e, views):
    """Optimistic available acoustic word evidence, NOT output WER.

    All observations are allowed, including competing and duplicated views.
    Ref matches are one-to-one, but repeated acoustically identical
    observations can still inflate this upper bound. Thus never promote it.
    """
    rr=sorted(reference_rows(e["ref"]),key=lambda q:(q[1],q[3]))
    base=sorted(hypothesis_rows(doc(e["base"],e["turns"])),key=lambda q:(q[1],q[3]))
    ids=exclusive_map(rr,base)
    ov=overlapping(rr);rr=[q for i,q in enumerate(rr) if ov[i]]
    hh=base[:]
    for name in views:
        v=e["views"][name]
        if not v["failed"]:hh+=hypothesis_rows(doc(v["words"],v["turns"]))
    lexical=len(timed_pairs(rr,hh))
    attributed=len(timed_pairs(rr,hh,ids))
    return dict(overlapReference=len(rr),availableLexical=lexical,
                availableWithFixedSpeakerMap=attributed,
                optimisticLexicalMiss=100*(len(rr)-lexical)/max(1,len(rr)),
                optimisticSpeakerMiss=100*(len(rr)-attributed)/max(1,len(rr)))


def test():
    ref=[(0.,.3,"Hello world","A"),(.1,.3,"yes","B"),(1.,1.2,"yes","B")]
    words=[dict(start=0.,end=.3,text="hello world",speaker=0),
           dict(start=1.,end=1.2,text="yes",speaker=1)]
    turns=[dict(start=0.,end=.4,speaker=0),dict(start=.1,end=.3,speaker=1),dict(start=1.,end=1.2,speaker=1)]
    e=make("MapTask-q2nc1",ref,words,turns,{"direct":dict(family="direct",seconds=1.,
           words=[dict(start=.1,end=.3,text="yes",speaker=1)],cores=[(.0,.4)])},2.)
    assert "hello" not in json.dumps(e).lower()
    assert e["ref"][1][2]==e["base"][1]["text"]
    assert ceiling(e,["direct"])["availableLexical"]==3
    from overlap_metrics124 import overlap_metrics
    assert overlap_metrics(ref,words,turns)==overlap_metrics(e["ref"],e["base"],e["turns"])
    print("EVIDENCE125_TESTS_PASS")


if __name__=="__main__":test()
