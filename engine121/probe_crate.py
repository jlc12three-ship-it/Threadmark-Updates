"""Inspect public crate source for actual native word timestamp path, not audio."""
import os,re
from pathlib import Path
root=Path(os.environ.get("CARGO_HOME",str(Path.home()/".cargo")))/"registry/src"
paths=list(root.glob("*/parakeet-rs-0.6.0/src"))
assert len(paths)==1,paths
for p in paths[0].rglob("*.rs"):
    if "multitalker" not in str(p.relative_to(paths[0])).lower():continue
    text=p.read_text(encoding="utf8");lines=text.splitlines()
    print("CRATE121_FILE",str(p.relative_to(paths[0])),len(lines),flush=True)
    if "tdt" not in str(p.name).lower() and "tdt" not in str(p.parent.name).lower():continue
    # Return methods and public representation; discover native timestamp data
    # without emitting the full crate source in CI logs.
    ranges=[]
    for i,line in enumerate(lines):
        if re.search(r"pub (struct|fn) |process_timestamps\(|TimestampMode::|utterances\.push|SpeakerUtterance\s*\{|word_timestamps",line):
            ranges.append((max(0,i-2),min(len(lines),i+14)))
    used=set()
    for a,b in ranges:
        for i in range(a,b):
            if i not in used:
                print("CRATE121_SOURCE",p.name,i+1,lines[i],flush=True);used.add(i)
