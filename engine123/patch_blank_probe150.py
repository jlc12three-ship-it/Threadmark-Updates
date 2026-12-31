"""Build-local experimental patch to exact Cargo-pinned parakeet-rs 0.6.0.
No third-party source is committed or published; copy the Cargo-verified
registry crate to target/ and patch two exact source anchors. Fail closed
if the registry source layout differs. Normal decode untouched when disabled.
"""
from pathlib import Path
import shutil,sys,os,re,tempfile
ROOT=Path(__file__).resolve().parents[1];HYBRID=ROOT/'engine123/hybrid'
PROBE=r'''//! Threadmark research: conservative blank-duration verification, not beam search.
use std::cell::RefCell;
#[derive(Default)]
struct Policy { target: Vec<f32>, other: Vec<f32>, cap: usize, changed: usize, skipped: usize, margin: f32 }
thread_local! { static POLICY: RefCell<Policy> = RefCell::new(Policy::default()); }
/// One local, single-packed-clip decoding request. Probe only frames with
/// target and competitor activity, at most 10% of eligible frames (max 12).
pub fn configure(target: &[f32], other: &[f32], margin: f32) {
    let active=target.iter().zip(other).filter(|(a,b)| **a>=0.45 && **b>=0.18).count();
    let cap=if margin.is_finite() && margin>0.0 { (active.div_ceil(10)).min(12) } else { 0 };
    POLICY.with(|p| *p.borrow_mut()=Policy{target:target.to_vec(),other:other.to_vec(),cap,changed:0,skipped:0,margin});
}
/// Return changed blank jumps and avoided skip frames; clear request state.
pub fn finish()->(usize,usize) { POLICY.with(|p| { let mut p=p.borrow_mut();let result=(p.changed,p.skipped);*p=Policy::default();result }) }
/// Never change the token selected by the original decoder. Only revisit
/// potentially skipped acoustic frames on uncertain blanks. The model may
/// still output a blank; no guessed word or token is inserted here.
#[doc(hidden)]
pub fn adjust(frame:usize, token:usize, blank:usize, duration:usize, logits:&[f32])->usize {
    if token!=blank || duration<2 { return duration; }
    POLICY.with(|p| {
        let mut p=p.borrow_mut();
        if p.changed>=p.cap { return duration; }
        let current=p.target.get(frame).copied().unwrap_or(0.0)>=0.45 && p.other.get(frame).copied().unwrap_or(0.0)>=0.18;
        let lookahead=(frame..frame.saturating_add(duration.min(8))).any(|j|p.target.get(j).copied().unwrap_or(0.0)>=0.45 && p.other.get(j).copied().unwrap_or(0.0)>=0.18);
        if !lookahead { return duration; }
        let Some(&blank_logit)=logits.get(blank) else { return duration; };
        if !blank_logit.is_finite() { return duration; }
        let best=logits[..blank].iter().copied().filter(|v|v.is_finite()).fold(f32::NEG_INFINITY,f32::max);
        let limit=if current { p.margin } else { p.margin*0.75 };
        if !best.is_finite() || blank_logit-best>limit { return duration; }
        p.changed+=1;p.skipped+=duration-1;1
    })
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn no_change_when_disabled_or_confident(){ finish();assert_eq!(adjust(0,2,2,4,&[1.,2.,3.]),4);configure(&[1.;20],&[1.;20],1.);assert_eq!(adjust(0,2,2,4,&[0.,1.,5.]),4);assert_eq!(adjust(0,1,2,4,&[0.,1.,2.]),4);assert_eq!(finish(),(0,0)); }
    #[test] fn only_coactive_budgeted_blanks(){ configure(&[1.;20],&[1.;20],2.);assert_eq!(adjust(0,2,2,3,&[1.,2.,3.]),1);assert_eq!(adjust(1,2,2,2,&[1.,2.,3.]),1);assert_eq!(adjust(2,2,2,2,&[1.,2.,3.]),2);assert_eq!(finish(),(2,3)); }
    #[test] fn outside_target_never_changes(){ configure(&[1.,0.],&[1.,1.],3.);assert_eq!(adjust(1,2,2,4,&[1.,2.,3.]),4);finish(); }
}
'''

def patch(src):
    t=src/'transducer.rs';lib=src/'lib.rs';s=t.read_text(encoding='utf-8');l=lib.read_text(encoding='utf-8')
    anchor='            if token_id != blank_id {\n                found[i].tokens.push(token_id);'
    replacement='            let duration_step = crate::threadmark_probe::adjust(t[i], token_id, blank_id, duration_step, logits);\n'+anchor
    if s.count(anchor)!=1 or 'let (token_id, duration_step) = pick(logits, blank_id + 1);' not in s or 'threadmark_probe' in s or 'threadmark_probe' in l:
        raise ValueError('pinned transducer source anchors not found exactly once; abort build-local experiment')
    t.write_text(s.replace(anchor,replacement),encoding='utf8');lib.write_text(l+'\n/// Threadmark bounded research-only acoustic blank probing.\npub mod threadmark_probe;\n',encoding='utf8');(src/'threadmark_probe.rs').write_text(PROBE,encoding='utf8')

def test():
    with tempfile.TemporaryDirectory() as d:
        z=Path(d);(z/'transducer.rs').write_text('            let (token_id, duration_step) = pick(logits, blank_id + 1);\n            if token_id != blank_id {\n                found[i].tokens.push(token_id);\n');(z/'lib.rs').write_text('// test\n');patch(z)
        assert 'threadmark_probe::adjust' in (z/'transducer.rs').read_text() and (z/'threadmark_probe.rs').read_text()==PROBE
        try:patch(z)
        except ValueError:pass
        else:raise AssertionError('duplicate patch not rejected')
    print('BLANK150_PATCH_TESTS_PASS')

if __name__=='__main__':
    test()
    if '--test' in sys.argv:raise SystemExit(0)
    reg=Path(os.environ.get('CARGO_HOME',str(Path.home()/'.cargo')))/'registry/src';sources=list(reg.glob('*/parakeet-rs-0.6.0'))
    if len(sources)!=1:raise SystemExit('exact Cargo registry crate not located')
    dest=HYBRID/'target/threadmark-parakeet-150'
    if dest.exists():raise SystemExit('existing experiment patch; refuse overwrite')
    shutil.copytree(sources[0],dest);patch(dest/'src');manifest=HYBRID/'Cargo.toml';s=manifest.read_text()
    if '[patch.crates-io]' in s:raise ValueError('existing crate patch; refuse duplicate')
    with manifest.open('a',encoding='utf8') as f:f.write('\n[patch.crates-io]\nparakeet-rs = { path = "target/threadmark-parakeet-150" }\n')
    print('BLANK150_PATCH_APPLIED',flush=True)
