"""Build-local pinned parakeet-rs 0.6.0 instrumentation. Research only.

Observe greedy token logits and the native token-to-word grouping. No
decoder choices, timestamps, vocabulary or weights are changed. Fail
closed on unexpected crate source or a non-single-clip decode. Only
original code/patch is committed; the crate is copied from Cargo's cache.
"""
from pathlib import Path
import os,shutil
ROOT=Path(__file__).resolve().parents[1];HYBRID=ROOT/'engine123/hybrid'
MODULE=r'''//! Research-only acoustic confidence, never a lexical decision.
use std::cell::RefCell;

#[derive(Clone,Copy,Debug)]
struct Token { id:usize, frame:usize, gap:f32, lp:f32, blank:f32 }
#[derive(Clone,Copy,Debug)]
pub struct WordConfidence {
    pub count:usize, pub min_gap:f32, pub mean_gap:f32,
    pub min_logp:f32, pub mean_logp:f32, pub min_blank_margin:f32,
}
#[derive(Default)]
struct State { enabled:bool, valid:bool, decodes:usize, tokens:Vec<Token>, raw:Vec<usize>, groups:Vec<(usize,usize)> }
thread_local! { static STATE:RefCell<State>=RefCell::new(State::default()); }
pub fn configure(enabled:bool) { STATE.with(|s|*s.borrow_mut()=State{enabled,valid:enabled,..Default::default()}); }
pub(crate) fn begin_decode(clips:usize) { STATE.with(|s|{let mut s=s.borrow_mut();if s.enabled{s.decodes+=1;if clips!=1||s.decodes!=1{s.valid=false;}}}); }
pub(crate) fn record(frame:usize,id:usize,blank:usize,logits:&[f32]) {
    STATE.with(|s|{
        let mut s=s.borrow_mut();if !s.enabled||!s.valid{return;}
        if id>=blank||blank>=logits.len()||s.tokens.len()>=4096{s.valid=false;return;}
        let v=&logits[..=blank];if v.iter().any(|x|!x.is_finite()){s.valid=false;return;}
        let chosen=v[id];let peak=v.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        let second=v.iter().enumerate().filter(|(i,_)|*i!=id).map(|(_,x)|*x).fold(f32::NEG_INFINITY,f32::max);
        let sum=v.iter().map(|x|(*x-peak).exp()).sum::<f32>();
        let (gap,lp,b)=(chosen-second,chosen-peak-sum.ln(),chosen-v[blank]);
        if !gap.is_finite()||!lp.is_finite()||!b.is_finite(){s.valid=false;return;}
        s.tokens.push(Token{id,frame,gap,lp,blank:b});
    });
}
/// Called only for a real, non-special native timed token.
pub(crate) fn raw_index(index:usize,id:usize,frame:usize) {
    STATE.with(|s|{let mut s=s.borrow_mut();if !s.enabled||!s.valid{return;}
        if s.tokens.get(index).is_none_or(|x|x.id!=id||x.frame!=frame)||s.raw.last().is_some_and(|x|*x>=index){s.valid=false;return;}
        s.raw.push(index);
    });
}
/// Exactly the indices consumed by native grouping, including contractions.
pub(crate) fn group(first:usize,end:usize) {
    STATE.with(|s|{let mut s=s.borrow_mut();if !s.enabled||!s.valid{return;}
        if first>=end||end>s.raw.len()||s.groups.last().is_some_and(|x|x.1>first){s.valid=false;return;}
        s.groups.push((first,end));
    });
}
/// Return nothing if any grouping/clock mismatch occurred. Always clear state.
pub fn take(expected_words:usize)->Option<Vec<WordConfidence>> {
    STATE.with(|s|{
        let state=std::mem::take(&mut *s.borrow_mut());
        if !state.enabled||!state.valid||state.decodes!=1||state.groups.len()!=expected_words{return None;}
        let mut out=Vec::with_capacity(expected_words);
        for (a,b) in state.groups {
            let mut n=0usize;let mut gap=0.0f32;let mut lp=0.0f32;
            let mut min_gap=f32::INFINITY;let mut min_lp=f32::INFINITY;let mut min_blank=f32::INFINITY;
            for &i in &state.raw[a..b] {let p=state.tokens[i];n+=1;gap+=p.gap;lp+=p.lp;min_gap=min_gap.min(p.gap);min_lp=min_lp.min(p.lp);min_blank=min_blank.min(p.blank);}
            if n==0{return None;}
            out.push(WordConfidence{count:n,min_gap,mean_gap:gap/n as f32,min_logp:min_lp,mean_logp:lp/n as f32,min_blank_margin:min_blank});
        }
        Some(out)
    })
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn exact_group_and_reset(){
        configure(true);begin_decode(1);record(3,0,2,&[4.,1.,0.,99.]);record(3,1,2,&[1.,3.,0.,100.]);
        raw_index(0,0,3);raw_index(1,1,3);group(0,2);
        let w=take(1).unwrap();assert_eq!(w[0].count,2);assert!((w[0].min_gap-2.).abs()<1e-6);assert!(w[0].mean_logp<0.);assert!(take(1).is_none());
        configure(true);begin_decode(1);record(3,0,2,&[4.,1.,0.]);raw_index(0,0,4);assert!(take(1).is_none());
        configure(true);begin_decode(2);assert!(take(0).is_none());
    }
}
'''

def one(s,a,b):
    if s.count(a)!=1:raise ValueError('exact crate anchor missing: '+a[:100])
    return s.replace(a,b)

def patch(src):
    tr=src/'transducer.rs';td=src/'decoder_tdt.rs';ts=src/'timestamps.rs';lib=src/'lib.rs'
    t=tr.read_text(encoding='utf8');d=td.read_text(encoding='utf8');s=ts.read_text(encoding='utf8');l=lib.read_text(encoding='utf8')
    assert 'threadmark_confidence' not in t and 'threadmark_confidence' not in l
    t=one(t,'    let clips = encoded.len();','    let clips = encoded.len();\n    crate::threadmark_confidence::begin_decode(clips);')
    a='            if token_id != blank_id {\n                found[i].tokens.push(token_id);'
    t=one(t,a,'            if token_id != blank_id {\n                if clips==1 { crate::threadmark_confidence::record(t[i],token_id,blank_id,logits); }\n                found[i].tokens.push(token_id);')
    a='                    result_tokens.push(crate::decoder::TimedToken {'
    d=one(d,a,'                    crate::threadmark_confidence::raw_index(i, token_id, frame);\n'+a)
    # Instrument the three actual output branches of native grouping; do
    # not reimplement grouping or associate tokens just by time proximity.
    a=s.index('pub(crate) fn group_by_words(');b=s.index('// Group words into sentences',a)
    g=s[a:b];g=one(g,'    let mut current_word_start = 0.0;','    let mut current_word_start = 0.0;\n    let mut confidence_first = 0usize;')
    g=one(g,'                words.push(TimedToken {\n                    text: current_word_text.clone(),','                crate::threadmark_confidence::group(confidence_first,i);\n                words.push(TimedToken {\n                    text: current_word_text.clone(),')
    g=one(g,'            words.push(TimedToken {\n                text: current_word_text.clone(),','            crate::threadmark_confidence::group(confidence_first,i);\n            words.push(TimedToken {\n                text: current_word_text.clone(),')
    g=one(g,'            current_word_start = token.start;','            current_word_start = token.start;\n            confidence_first = i;')
    g=one(g,'        words.push(TimedToken {\n            text: current_word_text,','        crate::threadmark_confidence::group(confidence_first,tokens.len());\n        words.push(TimedToken {\n            text: current_word_text,')
    s=s[:a]+g+s[b:]
    tr.write_text(t,encoding='utf8');td.write_text(d,encoding='utf8');ts.write_text(s,encoding='utf8');lib.write_text(l+'\n/// Threadmark research-only confidence instrumentation.\npub mod threadmark_confidence;\n',encoding='utf8');(src/'threadmark_confidence.rs').write_text(MODULE,encoding='utf8')

if __name__=='__main__':
    reg=Path(os.environ.get('CARGO_HOME',str(Path.home()/'.cargo')))/'registry/src';sources=list(reg.glob('*/parakeet-rs-0.6.0'))
    if len(sources)!=1:raise SystemExit('exact Cargo registry crate not located')
    dest=HYBRID/'target/threadmark-parakeet-163'
    if dest.exists():raise SystemExit('existing patch dir; refuse overwrite')
    shutil.copytree(sources[0],dest);patch(dest/'src');manifest=HYBRID/'Cargo.toml'
    if '[patch.crates-io]' in manifest.read_text():raise ValueError('existing crate patch')
    with manifest.open('a',encoding='utf8') as f:f.write('\n[patch.crates-io]\nparakeet-rs = { path = "target/threadmark-parakeet-163" }\n')
    print('CONFIDENCE163_PATCH_APPLIED',flush=True)
