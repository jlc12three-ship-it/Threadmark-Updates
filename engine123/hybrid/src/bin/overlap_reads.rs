// Research: direct conditioned decoding of only independently confirmed
// overlap regions, using known global anonymous speaker masks.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,MultitalkerTDT,MultitalkerTDTConfig};
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig,SpeakerSegment};
use std::{env,fs,time::Instant};
const SR:usize=16000;
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();if a.len()!=6{return Err("usage: conditional-model diarizer pcm plan.json out.json".into());}
 let start=Instant::now();let bytes=fs::read(&a[3])?;
 if bytes.is_empty()||bytes.len()%4!=0||bytes.len()>180*SR*4{return Err("invalid PCM".into());}
 let x:Vec<f32>=bytes.chunks_exact(4).map(|q|f32::from_le_bytes(q.try_into().unwrap())).collect();
 if x.iter().any(|v|!v.is_finite()){return Err("nonfinite PCM".into());}
 let plan:serde_json::Value=serde_json::from_slice(&fs::read(&a[4])?)?;
 let array=|key:&str|plan[key].as_array().ok_or("missing plan array");
 let mut turns=Vec::new();for t in array("turns")?{
  let l=t[0].as_u64().ok_or("turn start")?;let r=t[1].as_u64().ok_or("turn end")?;let who=t[2].as_u64().ok_or("turn voice")?;
  if r<=l||r>x.len()as u64||who>=8{return Err("invalid diarization span".into());}
  turns.push(SpeakerSegment{start:l,end:r,speaker_id:who as _});
 }
 let ranges=|key:&str|->Result<Vec<(usize,usize)>,Box<dyn std::error::Error>>{
  let mut out=Vec::new();for q in array(key)?{let l=q[0].as_u64().ok_or("range start")? as usize;let r=q[1].as_u64().ok_or("range end")? as usize;
   if r<=l||r>x.len()||out.last().map(|p:&(usize,usize)|p.1>l).unwrap_or(false){return Err("range clock or ordering".into());}
   out.push((l,r));}Ok(out)
 };
 let windows=ranges("windows")?;let cores=ranges("cores")?;
 if windows.iter().map(|p|p.1-p.0).sum::<usize>()>x.len()/2+SR/100{return Err("decode time budget exceeded".into());}
 if !cores.iter().all(|p|windows.iter().any(|q|q.0<=p.0&&q.1>=p.1)){return Err("core lacks decoding context".into());}
 let env=parakeet_rs::ort::init().build()?;let cfg=ExecutionConfig::new().with_environment(env);
 let diar=Sortformer::with_config(&a[2],Some(cfg.clone().with_intra_threads(2)),DiarizationConfig::default())?;
 let batch=std::env::var("TM_COND_BATCH").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(1).clamp(1,4);
 let cond=ParakeetTDT::from_pretrained_with_joint_config(&a[1],Some(cfg.clone().with_intra_threads(4).with_max_batch_size(batch)),Some(cfg.with_intra_threads(1).with_max_batch_size(batch)))?;
 let mut model=MultitalkerTDT::new(cond,diar).with_config(MultitalkerTDTConfig{chunk_seconds:12.,min_speech_seconds:0.08,..Default::default()});
 let loaded=start.elapsed().as_secs_f64();let mut selected=Vec::new();
 for (l,r) in windows{
   let local:Vec<_>=turns.iter().filter_map(|s|{
    let a=(s.start as usize).max(l);let b=(s.end as usize).min(r);
    if b<=a{None}else{Some(SpeakerSegment{start:(a-l)as u64,end:(b-l)as u64,speaker_id:s.speaker_id})}
   }).collect();
   let rows=model.transcribe_with_segments(&x[l..r],&local)?;let offset=l as f64/SR as f64;
   for u in rows{for w in u.words{let t=(w.start as f64+w.end as f64)/2.+offset;
    if cores.iter().any(|c|c.0 as f64/SR as f64<=t&&t<c.1 as f64/SR as f64){
     selected.push(serde_json::json!({"text":w.text,"start":w.start as f64+offset,"end":w.end as f64+offset,"speaker":u.speaker_id}));
    }
   }}
 }
 fs::write(&a[5],serde_json::to_vec(&serde_json::json!({"words":selected,"loadSeconds":loaded,"seconds":start.elapsed().as_secs_f64()}))?)?;
 Ok(())
}
