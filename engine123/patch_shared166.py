"""Research-only pinned crate patch: return already-loaded conditioned model.
No decoder or inference changes. No vendored crate content committed.
"""
from pathlib import Path
import os,shutil
ROOT=Path(__file__).resolve().parents[1];HYBRID=ROOT/'engine123/hybrid'
def patch(src):
    p=src/'multitalker_tdt.rs';t=p.read_text(encoding='utf8')
    anchor='    pub fn with_config(mut self, config: MultitalkerTDTConfig) -> Self {'
    assert t.count(anchor)==1 and 'threadmark_into_model' not in t
    t=t.replace(anchor,'''    /// Research-only transfer of the already-loaded model. Reset targets
    /// before returning ownership; the diarizer is released.
    pub fn threadmark_into_model(mut self) -> ParakeetTDT {
        self.model.set_speaker_targets(None);
        self.model
    }

'''+anchor)
    p.write_text(t,encoding='utf8')
if __name__=='__main__':
    reg=Path(os.environ.get('CARGO_HOME',str(Path.home()/'.cargo')))/'registry/src';sources=list(reg.glob('*/parakeet-rs-0.6.0'))
    if len(sources)!=1:raise SystemExit('exact Cargo registry crate not located')
    dest=HYBRID/'target/threadmark-parakeet-166'
    if dest.exists():raise SystemExit('existing patch dir; refuse overwrite')
    shutil.copytree(sources[0],dest);patch(dest/'src');m=HYBRID/'Cargo.toml'
    if '[patch.crates-io]' in m.read_text():raise ValueError('existing crate patch')
    with m.open('a',encoding='utf8') as f:f.write('\n[patch.crates-io]\nparakeet-rs = { path = "target/threadmark-parakeet-166" }\n')
    print('SHARED166_PATCH_APPLIED',flush=True)
