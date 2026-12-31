"""Build-local patch for pinned parakeet-rs 0.6.0, research only.
Record at most two near-tie local token alternatives per <=18s pack, reuse
encoder activations, and leave the primary greedy output bit-for-bit intact.
No vendor source committed. Fail closed if exact crate anchors differ.
"""
from pathlib import Path
import shutil,sys,os,tempfile
ROOT=Path(__file__).resolve().parents[1];HYBRID=ROOT/'engine123/hybrid'
MODULE=r'''//! Bounded alternate acoustic token paths for Threadmark research.
use std::cell::RefCell;
#[derive(Debug,Clone,Default)]
pub struct TokenPath {
    pub tokens:Vec<usize>, pub frames:Vec<usize>, pub durations:Vec<usize>,
    pub first:usize, pub last:usize, pub gap:f32, pub steps:usize,
}
#[derive(Default)]
struct Policy { target:Vec<f32>, other:Vec<f32>, margin:f32, cap:usize, paths:Vec<TokenPath> }
thread_local!{static POLICY:RefCell<Policy>=RefCell::new(Policy::default());}
/// Enable one local packed decode. Zero cap disables the feature.
pub fn configure(target:&[f32],other:&[f32],margin:f32,cap:usize) {
    POLICY.with(|p|*p.borrow_mut()=Policy{target:target.to_vec(),other:other.to_vec(),margin,cap:cap.min(2),paths:Vec::new()});
}
pub fn cap()->usize{POLICY.with(|p|p.borrow().cap)}
/// Observe a near-tie token from the same joint logits. No token rewriting
/// or external language model; nonblank alternatives only.
pub fn choose(frame:usize,winner:usize,blank:usize,logits:&[f32])->Option<(usize,f32)> {
    POLICY.with(|p|{
        let p=p.borrow();
        if p.cap==0||p.target.get(frame).copied().unwrap_or(0.)<0.45||p.other.get(frame).copied().unwrap_or(0.)<0.18||blank>=logits.len()||winner>blank{return None;}
        let win=logits[winner];if !win.is_finite(){return None;}
        let (alt,v)=logits[..blank].iter().copied().enumerate().filter(|(i,v)|*i!=winner&&v.is_finite()).max_by(|a,b|a.1.total_cmp(&b.1))?;
        let gap=(win-v).max(0.);let limit=if winner==blank{p.margin}else{p.margin*0.6};
        if gap<=limit{Some((alt,gap))}else{None}
    })
}
pub(crate) fn record(path:TokenPath){POLICY.with(|p|{let mut p=p.borrow_mut();if p.paths.len()<p.cap{p.paths.push(path);}});}
/// Return and clear alternatives after this decode.
pub fn take()->Vec<TokenPath>{POLICY.with(|p|{let mut p=p.borrow_mut();let paths=std::mem::take(&mut p.paths);*p=Policy::default();paths})}
'''
SNAP=r'''
/// Bounded local alternate decoder state captured without altering the
/// greedy path. State corresponds to emitting the proposed token.
struct BranchSnapshot {
    frame:usize,prefix:usize,token:usize,duration:usize,gap:f32,priority:f32,
    h:Array3<f32>,c:Array3<f32>,
}
fn branch_path<M:Transducer>(model:&mut M,encoded:&Array2<f32>,greedy:&Hypothesis,s:BranchSnapshot)->Result<crate::threadmark_branch::TokenPath>{
    let blank=model.blank_id();
    let start=s.prefix.saturating_sub(8);
    let mut p=crate::threadmark_branch::TokenPath{
        tokens:greedy.tokens[start..s.prefix].to_vec(),frames:greedy.frames[start..s.prefix].to_vec(),durations:greedy.durations[start..s.prefix].to_vec(),
        first:s.frame,last:s.frame,gap:s.gap,steps:0,
    };
    p.tokens.push(s.token);p.frames.push(s.frame);p.durations.push(s.duration);
    let mut t=s.frame.saturating_add(s.duration);let mut last=s.token;let mut h=s.h;let mut c=s.c;let mut emitted=1_usize;
    let end=s.frame.saturating_add(10).min(encoded.ncols());let mut new_tokens=1;
    while t<end&&p.steps<12&&new_tokens<7{
        let mut frames=Array3::<f32>::zeros((1,encoded.nrows(),1));frames.slice_mut(s![0,..,0]).assign(&encoded.column(t));
        let (logits,nh,nc)=model.joint(frames,vec![last as i32],h.clone(),c.clone())?;
        let (token,duration)=pick(&logits,blank+1);p.steps+=1;
        if token!=blank{
            p.tokens.push(token);p.frames.push(t);p.durations.push(duration);last=token;h=nh;c=nc;emitted+=1;new_tokens+=1;
        }
        if duration>0{t=t.saturating_add(duration);emitted=0;}else if token==blank||emitted>=10{t+=1;emitted=0;}
    }
    p.last=t.max(s.frame+1).min(encoded.ncols());Ok(p)
}
'''
def one(s,a,b):
    if s.count(a)!=1:raise ValueError('exact crate anchor missing: '+a[:100])
    return s.replace(a,b)
def patch(src):
    tr=src/'transducer.rs';lib=src/'lib.rs';tdt=src/'parakeet_tdt.rs';s=tr.read_text(encoding='utf8');l=lib.read_text(encoding='utf8');t=tdt.read_text(encoding='utf8')
    if 'threadmark_branch' in s or 'threadmark_branch' in l:raise ValueError('already patched')
    s=one(s,'    let mut found = vec![Hypothesis::default(); clips];','    let mut found = vec![Hypothesis::default(); clips];\n    let mut alternate_snapshots:Vec<BranchSnapshot>=Vec::new();')
    s=one(s,'        let Some(&first) = live.first() else {\n            return Ok(found);\n        };',r'''        let Some(&first) = live.first() else {
            if clips==1 && crate::threadmark_branch::cap()>0 {
                alternate_snapshots.sort_by(|a,b|a.priority.total_cmp(&b.priority));
                let mut selected:Vec<usize>=Vec::new();
                for snapshot in alternate_snapshots.drain(..) {
                    if selected.len()>=crate::threadmark_branch::cap(){break;}
                    if selected.iter().any(|&f|f.abs_diff(snapshot.frame)<8){continue;}
                    selected.push(snapshot.frame);
                    // A failed optional branch may not corrupt the valid greedy result.
                    if let Ok(path)=branch_path(model,&encoded[0],&found[0],snapshot){crate::threadmark_branch::record(path);}
                }
            }
            return Ok(found);
        };''')
    anchor='            if token_id != blank_id {\n                found[i].tokens.push(token_id);'
    capture=r'''            if clips==1 && crate::threadmark_branch::cap()>0 {
                if let Some((alt,gap))=crate::threadmark_branch::choose(t[i],token_id,blank_id,logits){
                    let priority=gap-(if token_id==blank_id{0.30}else{0.0});
                    let snapshot=BranchSnapshot{frame:t[i],prefix:found[i].tokens.len(),token:alt,duration:duration_step,gap,priority,
                        h:new_h.index_axis(Axis(1),row).to_owned().insert_axis(Axis(1)),
                        c:new_c.index_axis(Axis(1),row).to_owned().insert_axis(Axis(1))};
                    // Keep best bounded candidates, separated by phase; select
                    // at end of primary greedy decode, not on first near tie.
                    if let Some(j)=alternate_snapshots.iter().position(|x|x.frame.abs_diff(snapshot.frame)<=2){
                        if priority<alternate_snapshots[j].priority{alternate_snapshots[j]=snapshot;}
                    }else if alternate_snapshots.len()<24{alternate_snapshots.push(snapshot);}
                    else if let Some((j,worst))=alternate_snapshots.iter().enumerate().max_by(|a,b|a.1.priority.total_cmp(&b.1.priority)){
                        if priority<worst.priority{alternate_snapshots[j]=snapshot;}
                    }
                }
            }
'''
    s=one(s,anchor,capture+anchor)
    s=one(s,'/// The token and the duration a joint output predicts:',SNAP+'\n/// The token and the duration a joint output predicts:')
    a='    fn to_text(&self, found: &Hypothesis, mode: TimestampMode) -> Result<TranscriptionResult> {'
    method=r'''    /// Convert the bounded native alternate paths using the original
    /// vocabulary, time mapper and word timestamp implementation.
    pub fn take_threadmark_alternatives(&self)->Result<Vec<(TranscriptionResult,usize,usize,f32,usize)>>{
        let paths=crate::threadmark_branch::take();
        paths.into_iter().map(|p|{
            let h=Hypothesis{tokens:p.tokens,frames:p.frames,durations:p.durations};
            Ok((self.to_text(&h,TimestampMode::Words)?,p.first,p.last,p.gap,p.steps))
        }).collect()
    }

'''
    t=one(t,a,method+a)
    tr.write_text(s,encoding='utf8');tdt.write_text(t,encoding='utf8');lib.write_text(l+'\n/// Threadmark research-only bounded alternate paths.\npub mod threadmark_branch;\n',encoding='utf8');(src/'threadmark_branch.rs').write_text(MODULE,encoding='utf8')
if __name__=='__main__':
    reg=Path(os.environ.get('CARGO_HOME',str(Path.home()/'.cargo')))/'registry/src';sources=list(reg.glob('*/parakeet-rs-0.6.0'))
    if len(sources)!=1:raise SystemExit('exact Cargo registry crate not located')
    dest=HYBRID/'target/threadmark-parakeet-156'
    if dest.exists():raise SystemExit('existing branch patch; refuse overwrite')
    shutil.copytree(sources[0],dest);patch(dest/'src');manifest=HYBRID/'Cargo.toml'
    if '[patch.crates-io]' in manifest.read_text():raise ValueError('existing crate patch')
    with manifest.open('a',encoding='utf8') as f:f.write('\n[patch.crates-io]\nparakeet-rs = { path = "target/threadmark-parakeet-156" }\n')
    print('BRANCH156_PATCH_APPLIED',flush=True)
