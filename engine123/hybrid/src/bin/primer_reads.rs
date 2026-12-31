// Experimental target-voice priming. The primer is *actual clear audio
// from the same recording*, never synthetic speech or reference labels;
// output tokens from it or the silence guard are discarded.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,TimestampMode,Transcriber};
use std::{env,fs,time::Instant};
const SR:usize=16000;const HOP:usize=1280;const GUARD:usize=5*HOP;
fn span(q:&serde_json::Value,n:usize)->Result<(usize,usize),Box<dyn std::error::Error>>{
 let l=q[0].as_u64().ok_or("span start")? as usize;let r=q[1].as_u64().ok_or("span end")? as usize;
 if r<=l||r>n{return Err("bad span".into());}Ok((l,r))
}
fn masks(turns:&[(usize,usize,usize)],speaker:usize,l:usize,r:usize,prime:usize,soft:bool)->(Vec<f32>,Vec<f32>){
 let prefix=if prime>0{prime+GUARD}else{0};let count=(prefix+r-l).div_ceil(HOP);
 let mut target=vec![0.;count];let mut other=vec![0.;count];
 for i in 0..prime/HOP{target[i]=1.;}
 for i in prefix/HOP..count{
  let a=l+i*HOP-prefix;let b=(a+HOP).min(r);
  if b<=a{continue;}
  let mut f=0usize;let mut g=0usize;
  for &(x,y,s) in turns{
   let n=b.min(y).saturating_sub(a.max(x));
   if s==speaker{f=f.max(n);}else{g=g.max(n);}
  }
  // Soft mask encodes within-frame activity, hard is paired conventional
  // target evidence. No soft value is called a confidence probability.
  let val=|q:usize|if q==0{0.}else if soft{((q as f32/(b-a)as f32)+0.12).min(1.)}else{1.};
  target[i]=val(f);other[i]=val(g);
 }
 (target,other)
}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();if a.len()!=6{return Err("usage: model pcm plan.json output.json hard|primed|soft-primed".into());}
 let mode=&a[5];if !["hard","primed","soft-primed"].contains(&mode.as_str()){return Err("bad variant".into());}
 let start=Instant::now();let bytes=fs::read(&a[2])?;
 if bytes.is_empty()||bytes.len()%4!=0||bytes.len()>180*SR*4{return Err("invalid audio".into());}
 let pcm:Vec<f32>=bytes.chunks_exact(4).map(|q|f32::from_le_bytes(q.try_into().unwrap())).collect();
 if pcm.iter().any(|x|!x.is_finite()){return Err("bad signal".into());}
 let plan:serde_json::Value=serde_json::from_slice(&fs::read(&a[3])?)?;
 let mut turns=Vec::new();
 for q in plan["turns"].as_array().ok_or("missing turns")?{
  let (l,r)=span(q,pcm.len())?;let s=q[2].as_u64().ok_or("speaker")?as usize;if s>=8{return Err("invalid voice index".into());}
  turns.push((l,r,s));
 }
 let jobs=plan["jobs"].as_array().ok_or("missing jobs")?;
 let env=parakeet_rs::ort::init().build()?;let cfg=ExecutionConfig::new().with_environment(env);
 let mut model=ParakeetTDT::from_pretrained_with_joint_config(&a[1],Some(cfg.clone().with_intra_threads(4)),Some(cfg.with_intra_threads(1)))?;
 let loaded=start.elapsed().as_secs_f64();let mut words=Vec::new();let mut rejected=0usize;let mut decoded=0usize;
 for j in jobs{
  let speaker=j["speaker"].as_u64().ok_or("job speaker")?as usize;
  let(l,r)=span(&j["window"],pcm.len())?;let(cl,cr)=span(&j["core"],pcm.len())?;
  if cl<l||cr>r{return Err("core context mismatch".into());}
  let(pl,pr)=span(&j["primer"],pcm.len())?;
  let nonoverlap=pr<=l||pl>=r; if !nonoverlap|| (pr-pl)%HOP!=0||pr-pl>3*SR{return Err("invalid primer bounds".into());}
  let prime=if mode=="hard"{0}else{pr-pl};
  let prefix=if prime==0{0}else{prime+GUARD};
  let mut signal=Vec::with_capacity(prefix+r-l);
  if prime>0{signal.extend_from_slice(&pcm[pl..pr]);signal.resize(prefix,0.);}
  signal.extend_from_slice(&pcm[l..r]);decoded+=signal.len();
  let m=masks(&turns,speaker,l,r,prime,mode=="soft-primed");
  model.set_speaker_targets(Some(m));
  let out=model.transcribe_samples(signal,SR as u32,1,Some(TimestampMode::Words))?;
  for w in out.tokens{
    let x=w.start as f64*SR as f64;let y=w.end as f64*SR as f64;
    if !x.is_finite()||!y.is_finite()||x<prefix as f64||y<x||y>(prefix+r-l) as f64+SR as f64*0.1{rejected+=1;continue;}
    let g=x-prefix as f64+l as f64;let h=y-prefix as f64+l as f64;
    if (g+h)/2.0 < cl as f64||(g+h)/2.0 >= cr as f64{continue;}
    words.push(serde_json::json!({"text":w.text,"start":g/SR as f64,"end":h/SR as f64,"speaker":speaker}));
  }
 }
 fs::write(&a[4],serde_json::to_vec(&serde_json::json!({"words":words,"seconds":start.elapsed().as_secs_f64(),"loaded":loaded,"rejectedPrimerOrClockTokens":rejected,"decodedSeconds":decoded as f64/SR as f64}))?)?;
 Ok(())
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn primer_is_not_background(){
   let turns=[(0,1280,0),(640,2560,1)];
   let (t,b)=masks(&turns,0,0,2560,1280,false);
   assert_eq!(t.len(),8);assert_eq!(t[0],1.);assert_eq!(b[0],0.);assert_eq!(t[5],0.);assert_eq!(t[6],1.);assert_eq!(b[6],1.);assert_eq!(t[7],0.);
 }
 #[test]fn soft_fraction(){let (t,b)=masks(&[(320,800,0)],0,0,1280,0,true);assert!(t[0]>0.4&&t[0]<0.6);assert_eq!(b[0],0.);}
}
