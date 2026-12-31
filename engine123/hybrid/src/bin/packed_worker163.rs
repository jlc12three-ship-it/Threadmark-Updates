// Research only: collect single-target windows with exact source clocks.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,TimestampMode,Transcriber};
use serde_json::{Value,json};
use std::{env,fs,time::Instant,io::{self,BufRead,Write},path::{Path,PathBuf}};
const SR:usize=16000;const HOP:usize=1280;const GUARD:usize=5*HOP;const MAX_PACK:usize=18*SR;
type Span=(usize,usize);
type Turn=(usize,usize,usize);
fn span(q:&Value,n:usize)->Result<Span,Box<dyn std::error::Error>>{
 let l=q[0].as_u64().ok_or("span start")? as usize;let r=q[1].as_u64().ok_or("span end")?as usize;
 if r<=l||r>n{return Err("invalid span".into());}Ok((l,r))
}
fn masks(turns:&[Turn],speaker:usize,l:usize,r:usize,soft:bool)->(Vec<f32>,Vec<f32>){
 let count=(r-l).div_ceil(HOP);let mut target=Vec::with_capacity(count);let mut other=Vec::with_capacity(count);
 for i in 0..count{
  let a=l+i*HOP;let b=(a+HOP).min(r);let mut f=0;let mut g=0;
  for &(x,y,s) in turns{let v=b.min(y).saturating_sub(a.max(x));if s==speaker{f=f.max(v);}else{g=g.max(v);}}
  let val=|q:usize|if q==0{0.0}else if soft{(q as f32/(b-a)as f32+0.12).min(1.0)}else{1.0};
  target.push(val(f));other.push(val(g));
 }(target,other)
}
// Transfer calibrated raw diarizer posteriors onto this exact warped
// audio clock. The original activity and support masks remain the prior.
fn posterior(p:&Value,t:&mut [f32],o:&mut [f32],contrast:bool)->Result<(),Box<dyn std::error::Error>>{
 let rows=p["posteriorMasks"].as_array().ok_or("missing posterior rows")?;
 if rows.len()!=t.len()||t.len()!=o.len(){return Err("posterior row count".into());}
 for (i,q) in rows.iter().enumerate(){
  let a=q.as_array().ok_or("invalid posterior pair")?;if a.len()!=2{return Err("posterior pair length".into());}
  let x=a[0].as_f64().ok_or("target posterior")?;let y=a[1].as_f64().ok_or("other posterior")?;
  if !(0.0..=1.0).contains(&x)||!(0.0..=1.0).contains(&y){return Err("invalid posterior value".into());}
  let (s,b)=(t[i],o[i]);let (x,y)=(x as f32,y as f32);
  t[i]=0.40*s+0.60*x;o[i]=0.40*b+0.60*y;
  if contrast&&s>=0.50&&b>=0.18{
   // Preserve genuine target support during interruptions; use actual
   // posterior evidence to soften a weaker competing activity gate.
   t[i]=t[i].max(0.82*s);o[i]*=(0.45+0.55*y).min(1.0);
  }
 }
 Ok(())
}
struct Piece{offset:usize,l:usize,r:usize,cores:Vec<Span>}
fn map_word(x:f64,y:f64,pieces:&[Piece])->Option<(f64,f64)>{
 if !x.is_finite()||!y.is_finite()||y<x{return None;}
 for p in pieces{
  if x<p.offset as f64||y>(p.offset+p.r-p.l)as f64{continue;}
  let a=x-p.offset as f64+p.l as f64;let b=y-p.offset as f64+p.l as f64;
  if p.cores.iter().any(|&(l,r)|(a+b)/2.0>=l as f64&&(a+b)/2.0<r as f64){return Some((a/SR as f64,b/SR as f64));}
 }None
}
fn guard(signal:&mut Vec<f32>,target:&mut Vec<f32>,other:&mut Vec<f32>){
 signal.resize(signal.len()+GUARD,0.0);target.resize(target.len()+GUARD/HOP,0.0);other.resize(other.len()+GUARD/HOP,0.0);
}
fn load(path:&str)->Result<ParakeetTDT,Box<dyn std::error::Error>>{
 let env=parakeet_rs::ort::init().build()?;let cfg=ExecutionConfig::new().with_environment(env);
 Ok(ParakeetTDT::from_pretrained_with_joint_config(path,Some(cfg.clone().with_intra_threads(4)),Some(cfg.with_intra_threads(1)))?)
}
fn run(model:&mut ParakeetTDT,pcm_path:&Path,plan_path:&Path,mode:&str)->Result<Value,Box<dyn std::error::Error>>{
 if !["hard","primed","soft-primed","posterior","posterior-contrast","posterior-confidence"].contains(&mode){return Err("invalid mode".into());}
 let start=Instant::now();
 if fs::metadata(pcm_path)?.len()>180*SR as u64*4||fs::metadata(plan_path)?.len()>2_000_000{return Err("request size bound".into());}
 let bytes=fs::read(pcm_path)?;
 if bytes.is_empty()||bytes.len()%4!=0||bytes.len()>180*SR*4{return Err("invalid audio".into());}
 let pcm:Vec<f32>=bytes.chunks_exact(4).map(|q|f32::from_le_bytes(q.try_into().unwrap())).collect();
 if pcm.iter().any(|x|!x.is_finite()){return Err("invalid signal".into());}
 let plan:Value=serde_json::from_slice(&fs::read(plan_path)?)?;
 // Optional bounded sidecar for time-preserving, verified target enhancement.
 // The plan cannot supply a filesystem path; only an offset into this
 // experiment's sibling file. Original mixed audio and primers are unchanged.
 let sidecar=plan_path.with_extension("f32");
 let enhanced:Vec<f32>=if sidecar.exists(){
   if fs::metadata(&sidecar)?.len()>180*SR as u64*4{return Err("enhanced file bound".into());}let b=fs::read(sidecar)?;if b.len()%4!=0||b.len()>180*SR*4{return Err("enhanced waveform bound".into());}
   let v:Vec<f32>=b.chunks_exact(4).map(|q|f32::from_le_bytes(q.try_into().unwrap())).collect();
   if v.iter().any(|x|!x.is_finite()){return Err("invalid enhanced waveform".into());}v
 }else{Vec::new()};
 let mut turns=Vec::new();
 for q in plan["turns"].as_array().ok_or("turns")?{let(l,r)=span(q,pcm.len())?;let s=q[2].as_u64().ok_or("speaker")?as usize;if s>=64{return Err("speaker".into());}turns.push((l,r,s));}
 let mut words=Vec::new();let mut decoded=0;let mut rejected=0;
 for pack in plan["packs"].as_array().ok_or("packs")?{
  let speaker=pack["speaker"].as_u64().ok_or("pack speaker")?as usize;
  let reserve=pack["reservedSamples"].as_u64().ok_or("reserve")?as usize;
  if reserve>MAX_PACK||speaker>=64{return Err("pack bound".into());}
  let mut signal=Vec::new();let mut target=Vec::new();let mut other=Vec::new();let mut pieces=Vec::new();
  let primer=if mode!="hard"&&!pack["primer"].is_null(){Some(span(&pack["primer"],pcm.len())?)}else{None};
  if let Some((l,r))=primer{
   if r-l!=16*HOP{return Err("primer length".into());}
   signal.extend_from_slice(&pcm[l..r]);target.resize((r-l)/HOP,1.0);other.resize((r-l)/HOP,0.0);guard(&mut signal,&mut target,&mut other);
  }
  let mut previous=0;
  for p in pack["pieces"].as_array().ok_or("pieces")?{
   let(l,r)=span(&p["window"],pcm.len())?;
   if l<previous||primer.is_some_and(|(x,y)|y>l&&x<r){return Err("overlapping source".into());}previous=r;
   let mut cores=Vec::new();for c in p["cores"].as_array().ok_or("cores")?{let(x,y)=span(c,pcm.len())?;if x<l||y>r{return Err("invalid core".into());}cores.push((x,y));}
   if cores.is_empty(){return Err("empty core".into());}
   if !pieces.is_empty(){guard(&mut signal,&mut target,&mut other);}
   let offset=signal.len();
   if let Some(start)=p.get("enhancedOffset").and_then(Value::as_u64){
    let a=usize::try_from(start)?;let b=a.checked_add(r-l).ok_or("enhanced offset overflow")?;
    if b>enhanced.len(){return Err("enhanced waveform clock mismatch".into());}
    signal.extend_from_slice(&enhanced[a..b]);
   }else{signal.extend_from_slice(&pcm[l..r]);}
   signal.resize(signal.len().div_ceil(HOP)*HOP,0.0);
   let (mut t,mut b)=masks(&turns,speaker,l,r,mode!="hard"&&mode!="primed");
   if mode.starts_with("posterior"){posterior(p,&mut t,&mut b,mode=="posterior-contrast")?;}
   target.extend(t);other.extend(b);
   pieces.push(Piece{offset,l,r,cores});
  }
  if pieces.is_empty()||signal.len()>reserve||signal.len()>MAX_PACK||target.len()*HOP!=signal.len()||target.len()!=other.len(){return Err("pack invariant".into());}
  decoded+=signal.len();if decoded>180*SR{return Err("total decode reservation bound".into());}
  model.set_speaker_targets(Some((target,other)));
  let measure=mode=="posterior-confidence";
  parakeet_rs::threadmark_confidence::configure(measure);
  let out=model.transcribe_samples(signal,SR as u32,1,Some(TimestampMode::Words))?;
  let confidence=parakeet_rs::threadmark_confidence::take(out.tokens.len());
  if measure&&confidence.is_none(){return Err("confidence-to-native-word alignment mismatch".into());}
  for (i,w) in out.tokens.into_iter().enumerate(){
   if let Some((x,y))=map_word(w.start as f64*SR as f64,w.end as f64*SR as f64,&pieces){
    let mut row=json!({"text":w.text,"start":x,"end":y,"speaker":speaker});
    if let Some(c)=confidence.as_ref().and_then(|v|v.get(i)){
      row["acousticConfidence"]=json!({"count":c.count,"minGap":c.min_gap,"meanGap":c.mean_gap,"minLogP":c.min_logp,"meanLogP":c.mean_logp,"minBlankMargin":c.min_blank_margin});
    }
    words.push(row);
   }else{rejected+=1;}
  }
 }
 model.set_speaker_targets(None);
 Ok(json!({"words":words,"seconds":start.elapsed().as_secs_f64(),"decodedSeconds":decoded as f64/SR as f64,"discarded":rejected}))
}
fn permitted(root:&Path,value:&Value)->Result<PathBuf,Box<dyn std::error::Error>>{
 let p=fs::canonicalize(value.as_str().ok_or("path must be a string")?)?;
 if !p.starts_with(root)||!p.is_file(){return Err("request outside local scratch directory".into());}Ok(p)
}
fn reply(v:Value)->Result<(),Box<dyn std::error::Error>>{
 let mut out=io::stdout().lock();writeln!(out,"TMWORKER {}",serde_json::to_string(&v)?)?;out.flush()?;Ok(())
}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();
 if a.len()!=4||a[2]!="--worker"{return Err("usage: packed_worker163 model --worker scratch_directory".into());}
 let root=fs::canonicalize(&a[3])?;if !root.is_dir(){return Err("scratch must be a directory".into());}
 let tick=Instant::now();let mut model=load(&a[1])?;
 reply(json!({"ready":true,"loadSeconds":tick.elapsed().as_secs_f64()}))?;
 let stdin=io::stdin();let mut last=0_u64;
 for line in stdin.lock().lines(){
  let line=line?;if line.len()>16_384{reply(json!({"ok":false,"error":"request too large"}))?;break;}
  let req:Value=match serde_json::from_str(&line){Ok(v)=>v,Err(_)=>{reply(json!({"ok":false,"error":"bad request JSON"}))?;break;}};
  if req["command"].as_str()==Some("stop"){break;}
  let id=req["id"].as_u64().ok_or("missing request id")?;
  if id<=last||req["command"].as_str()!=Some("read"){reply(json!({"id":id,"ok":false,"error":"bad request ordering"}))?;break;}last=id;
  let result=(||->Result<Value,Box<dyn std::error::Error>>{
   let pcm=permitted(&root,&req["pcm"])?;let plan=permitted(&root,&req["plan"])?;
   let side=plan.with_extension("f32");
   if side.exists()&&!fs::canonicalize(&side)?.starts_with(&root){return Err("sidecar outside scratch".into());}
   let mode=req["mode"].as_str().ok_or("mode missing")?;
   run(&mut model,&pcm,&plan,mode)
  })();
  match result{
   Ok(v)=>reply(json!({"id":id,"ok":true,"result":v}))?,
   Err(e)=>{model.set_speaker_targets(None);reply(json!({"id":id,"ok":false,"error":e.to_string().chars().take(180).collect::<String>()}))?;break;}
  }
 }
 Ok(())
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn no_cross_boundary_or_padding(){
  let p=vec![Piece{offset:1280,l:16000,r:17600,cores:vec![(16400,17500)]},Piece{offset:10240,l:32000,r:33280,cores:vec![(32000,33280)]}];
  assert_eq!(map_word(1680.0,2480.0,&p),Some((1.025,1.075)));
  assert!(map_word(0.0,1200.0,&p).is_none());assert!(map_word(2700.0,3000.0,&p).is_none());assert!(map_word(10000.0,10800.0,&p).is_none());
 }
 #[test]fn posterior_validation(){
  let mut t=vec![1.,0.];let mut o=vec![1.,1.];
  posterior(&json!({"posteriorMasks":[[0.8,0.4],[0.0,0.9]]}),&mut t,&mut o,true).unwrap();
  assert!(t[0]>=0.82&&o[0]<0.72&&t[1]==0.0);
  assert!(posterior(&json!({"posteriorMasks":[[0.8,0.4]]}),&mut t,&mut o,false).is_err());
  assert!(posterior(&json!({"posteriorMasks":[[1.1,0.4],[0.0,0.9]]}),&mut t,&mut o,false).is_err());
 }
 #[test]fn target_clock(){let(t,b)=masks(&[(0,1280,0),(640,2560,1)],0,0,2560,false);assert_eq!(t,vec![1.0,0.0]);assert_eq!(b,vec![1.0,1.0]);}
}
